// C23 Vulkan 1.1 `VK_KHR_android_surface` renderer for `ui.android`.
//
// Loads `libvulkan.so` lazily on `create` (no link-time `-lvulkan` or Vulkan prototypes),
// unpacks geometry records via portable IEEE-754 binary16 decoding (avoiding
// soft-float `__gnu_h2f_ieee` on API 28 and GPU float16 extensions) into 144-byte
// per-instance `VkQuadGpu` vertices, and draws them with embedded Vulkan 1.1 SPIR-V.
//
// Synchronisation contract:
// - `BLOOD_VK_FRAMES` (2) frame slots each own a command pool, primary command buffer,
//   `image_available` semaphore, signaled-on-create `in_flight` fence, unsignaled
//   `acquire_fence` (paired with `vkAcquireNextImageKHR` so recovery/teardown never
//   destroy `image_available` while an async acquire signal is pending), and persistently
//   mapped host-visible/coherent vertex buffer.
// - Scratch partitioning, vertex buffer growth, and scene upload happen after
//   `vkWaitForFences(in_flight)` and before `vkAcquireNextImageKHR`, so OOM never strands
//   an acquired image or semaphore.
// - `in_flight` is reset only immediately before `vkQueueSubmit`, after command recording
//   succeeds; `OUT_OF_DATE` or timeout on acquire leaves the fence signaled.
// - Every `vkCreate*` / `vkAllocate*` writes into a local temporary handle and publishes
//   into renderer state only on `VK_SUCCESS`, because Vulkan leaves out-handles undefined
//   on error.
// - `VK_ERROR_DEVICE_LOST` (or a failed `vkDeviceWaitIdle` during mid-flight recovery) is
//   latched terminally so subsequent `present` calls return 0 without incrementing
//   `dropped_frames` or rescheduling vsync retries.
// - `BLOOD_VK_MAX_TEXT_PREPARE_FAILS` (3) consecutive non-`DEVICE_LOST` `blood_vk_text_prepare` failures latch `text_disabled` and fall through to geometry-only rendering without incrementing `dropped_frames` on or after the degrading frame; any successful `blood_vk_text_prepare` emitting `total_quads > 0` resets the counter.
// - `window` is retained by the host across `create..destroy` per `android_renderer.h`.
// - The scene renders into an offscreen `VkImage` matching the view format with the
//   existing `preTransform` rotation in the vertex push constants; the completed scene is
//   copied into the acquired swapchain image at frame end. Before each band carrying a
//   `QUAD_GLASS_MATERIAL` quad, the scene is copied to a full-resolution capture texture
//   and blurred with separable Gaussian passes into half-resolution ping-pong targets; the
//   band then continues on a LOAD render pass with glass quads drawn in original order.
//   Capture/blur textures, scene target, and glass pipelines are created lazily, reused
//   across glass bands, and recreated on extent/format loss.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "vulkan_android.h"

#include <dlfcn.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__ANDROID__)
#include <android/log.h>
#include <android/native_window.h>
#endif

#define VK_USE_PLATFORM_ANDROID_KHR
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "../../ui_clips.h"
#include "../../ui_icons.h"
#include "image_store.h"
#include "text_atlas_android.h"
#include "shaders_spv.h"
#include "shaders_card_spv.h"
#include "shaders_glass_spv.h"
#include "shaders_pagefx_spv.h"
#include "vulkan_text_android.h"

#define BLOOD_VK_FRAMES                     2u
#define BLOOD_VK_INITIAL_QUADS              256u
#define BLOOD_VK_MAX_QUADS                  262144u
#define BLOOD_VK_ACQUIRE_TIMEOUT_NS         1000000000uLL
#define BLOOD_VK_MAX_RECREATE_FAILS         3u
#define BLOOD_VK_MAX_TEXT_PREPARE_FAILS     3u

// Mirrors pkg/ui/gpu/abi.blood (kept local so ui_clips.h stays the shared clip/band header).
#define UI_KIND_GLASS                       2u
#define UI_KIND_GLASS_PILL                  3u
#define UI_KIND_GLASS_OPTICS                6u
#define UI_KIND_GLASS_SHAPE                 7u
#define UI_KIND_GLASS_INDICATOR             8u
#define UI_KIND_PAGE_PARAMS                 9u
#define UI_KIND_PAGE_GATHER                 10u
#define UI_KIND_PAGE_WAVE                   11u
#define UI_FLAG_GLASS_MATERIAL              128u
#define UI_PAGE_GATHER_MIPS                 5u
#define UI_WAVE_BLOCKS                      3u
#define BLOOD_VK_MAX_BLUR_ITERS             4u

typedef struct VkQuadGpu {
    float rect[4], clip[4], radii[4], border[4], fill[4], second_ink[4], shadow[4];
    uint32_t meta[2], pad[2];
    float clip_radii[4];
} VkQuadGpu;

_Static_assert(sizeof(VkQuadGpu) == 144u, "VkQuadGpu stride must be 144 bytes");
_Static_assert(offsetof(VkQuadGpu, rect) == 0u, "VkQuadGpu.rect offset");
_Static_assert(offsetof(VkQuadGpu, clip) == 16u, "VkQuadGpu.clip offset");
_Static_assert(offsetof(VkQuadGpu, radii) == 32u, "VkQuadGpu.radii offset");
_Static_assert(offsetof(VkQuadGpu, border) == 48u, "VkQuadGpu.border offset");
_Static_assert(offsetof(VkQuadGpu, fill) == 64u, "VkQuadGpu.fill offset");
_Static_assert(offsetof(VkQuadGpu, second_ink) == 80u, "VkQuadGpu.second_ink offset");
_Static_assert(offsetof(VkQuadGpu, shadow) == 96u, "VkQuadGpu.shadow offset");
_Static_assert(offsetof(VkQuadGpu, meta) == 112u, "VkQuadGpu.meta offset");
_Static_assert(offsetof(VkQuadGpu, clip_radii) == 128u, "VkQuadGpu.clip_radii offset");
_Static_assert(sizeof(blood_f16x4) == sizeof(uint16_t[4]), "blood_f16x4 must be 8 bytes");
_Static_assert(sizeof(blood_f32x4) == sizeof(float[4]), "blood_f32x4 must be 16 bytes");

typedef struct VkQuadPushConstants { float viewport_dp[2], scale; uint32_t flags; } VkQuadPushConstants;
_Static_assert(sizeof(VkQuadPushConstants) == 16u, "VkQuadPushConstants must be 16 bytes");

// Real Liquid Glass material push constants: viewport/scale/flags plus the seven
// companion optic vec4 slots (28 floats), exactly filling the Vulkan 1.1 128-byte limit.
typedef struct VkGlassPushConstants { float viewport_dp[2], scale; uint32_t flags; float opt[7][4]; } VkGlassPushConstants;
_Static_assert(sizeof(VkGlassPushConstants) == 128u, "VkGlassPushConstants must be 128 bytes");
_Static_assert(offsetof(VkGlassPushConstants, opt) == 16u, "VkGlassPushConstants.opt offset");

typedef struct VkBlurPushConstants { float dir[2], sigma, step; } VkBlurPushConstants;
_Static_assert(sizeof(VkBlurPushConstants) == 16u, "VkBlurPushConstants must be 16 bytes");

// Dynamic UBO record for one glass draw's QUAD_GLASS_INDICATOR (kind 8) companion, bound at
// glass descriptor set binding 2. Mirrors GLSL: vec4 ind; vec4 flags (flags.x = presence 1/0).
typedef struct VkGlassIndicator {
    float ind[4];   // activity, rim_thickness, rim_smoothing, ambient_rim
    float flags[4]; // x = presence flag (1 present, 0 absent), yzw = 0
} VkGlassIndicator;
_Static_assert(sizeof(VkGlassIndicator) == 32u, "VkGlassIndicator must be 32 bytes");
_Static_assert(offsetof(VkGlassIndicator, ind) == 0u, "VkGlassIndicator.ind offset");
_Static_assert(offsetof(VkGlassIndicator, flags) == 16u, "VkGlassIndicator.flags offset");

// Parsed QUAD_GLASS_SHAPE (kind 7) companion record: rect = [cx, cy, w, h] absolute points,
// clip = [kind, r_top, r_bottom, blend], radii = [index, count, 0, 0] decoded f16 lanes.
typedef struct VkGlassShape {
    float rect[4];
    float clip[4];
    float radii[4];
} VkGlassShape;

// Dynamic UBO record for one glass draw's kind-7 shape list, bound at glass descriptor set
// binding 3: up to four shape lanes (rect + clip) = 128 bytes, matching GLSL GlassShapeBuffer.
typedef struct VkGlassShapeLane {
    float rect[4];
    float clip[4];
} VkGlassShapeLane;
_Static_assert(sizeof(VkGlassShapeLane) == 32u, "VkGlassShapeLane must be 32 bytes");
_Static_assert(offsetof(VkGlassShapeLane, rect) == 0u, "VkGlassShapeLane.rect offset");
_Static_assert(offsetof(VkGlassShapeLane, clip) == 16u, "VkGlassShapeLane.clip offset");

typedef struct VkGlassShapesUbo {
    VkGlassShapeLane shapes[4];
} VkGlassShapesUbo;
_Static_assert(sizeof(VkGlassShapesUbo) == 128u, "VkGlassShapesUbo must be 128 bytes");
_Static_assert(offsetof(VkGlassShapesUbo, shapes) == 0u, "VkGlassShapesUbo.shapes offset");

typedef struct VkGlassItem {
    uint32_t quad;
    float opt[7][4];
    float ind[4];
    bool has_ind;
    VkGlassShape shapes[4];
    uint32_t shape_count;
    uint32_t shape_first;
} VkGlassItem;

// Parsed QUAD_PAGE_PARAMS (kind 9) companion for one QUAD_PAGE_GATHER (kind 10) draw.
// p[0..6] = rect, clip, radii, border, fill, second_ink, shadow lanes (28 floats).
typedef struct VkGatherItem {
    uint32_t quad;
    float p[7][4];
} VkGatherItem;

// Page-gather push constants: 16 B header (viewport_dp, dpr, rotation/encoded flags) plus
// the 28 companion lanes = 128 bytes, the Vulkan 1.1 minimum push-constant limit.
typedef struct VkGatherPushConstants {
    float viewport_dp[2];
    float dpr;
    uint32_t flags;
    float p[7][4];
} VkGatherPushConstants;
_Static_assert(sizeof(VkGatherPushConstants) == 128u, "VkGatherPushConstants must be 128 bytes");
_Static_assert(offsetof(VkGatherPushConstants, p) == 16u, "VkGatherPushConstants.p offset");

// Parsed 1..3 consecutive QUAD_PAGE_PARAMS (kind 9) blocks for one QUAD_PAGE_WAVE (kind 11) draw.
typedef struct VkWaveItem {
    uint32_t quad;
    float p[UI_WAVE_BLOCKS][7][4];
} VkWaveItem;

// Live-page wave UBO: up to three 28-lane kind-9 blocks, bound at wave descriptor-set binding 0
// (dynamic UBO; one dynamic-aligned slot per wave item per frame). 336 bytes, 16-byte aligned.
typedef struct VkWaveUbo {
    float p[UI_WAVE_BLOCKS][7][4];
} VkWaveUbo;
_Static_assert(sizeof(VkWaveUbo) == 336u, "VkWaveUbo must be 336 bytes");
_Static_assert(offsetof(VkWaveUbo, p) == 0u, "VkWaveUbo.p offset");

// Wave push constants: 16-byte header (viewport_dp, dpr, rotation/encoded flags). The three
// kind-9 blocks travel in VkWaveUbo at binding 0 because 84 floats exceed the 128-byte limit.
typedef struct VkWavePushConstants {
    float viewport_dp[2];
    float dpr;
    uint32_t flags;
} VkWavePushConstants;
_Static_assert(sizeof(VkWavePushConstants) == 16u, "VkWavePushConstants must be 16 bytes");

typedef struct VkMipPushConstants {
    float texel[2];
    float pad[2];
} VkMipPushConstants;
_Static_assert(sizeof(VkMipPushConstants) == 16u, "VkMipPushConstants must be 16 bytes");

typedef struct VkChosenFormat {
    VkFormat swapchain_format;
    VkFormat view_format;
    VkColorSpaceKHR color_space;
    bool mutable_format;
} VkChosenFormat;

#define BLOOD_VK_GLOBAL_FNS(X) \
    X(EnumerateInstanceVersion) X(EnumerateInstanceExtensionProperties) X(CreateInstance)

#define BLOOD_VK_INSTANCE_FNS(X) \
    X(DestroyInstance) X(GetDeviceProcAddr) X(EnumeratePhysicalDevices) \
    X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceFormatProperties) \
    X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceQueueFamilyProperties) \
    X(EnumerateDeviceExtensionProperties) X(GetPhysicalDeviceSurfaceSupportKHR) \
    X(GetPhysicalDeviceSurfaceCapabilitiesKHR) X(GetPhysicalDeviceSurfaceFormatsKHR) \
    X(CreateAndroidSurfaceKHR) X(DestroySurfaceKHR) X(CreateDevice)

#define BLOOD_VK_DEVICE_FNS(X) \
    X(DestroyDevice) X(DeviceWaitIdle) X(GetDeviceQueue) \
    X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetSwapchainImagesKHR) \
    X(AcquireNextImageKHR) X(QueuePresentKHR) \
    X(CreateImageView) X(DestroyImageView) \
    X(CreateRenderPass) X(DestroyRenderPass) \
    X(CreateFramebuffer) X(DestroyFramebuffer) \
    X(CreateShaderModule) X(DestroyShaderModule) \
    X(CreatePipelineLayout) X(DestroyPipelineLayout) \
    X(CreateGraphicsPipelines) X(DestroyPipeline) \
    X(CreateCommandPool) X(DestroyCommandPool) X(ResetCommandPool) \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) \
    X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdSetViewport) X(CmdSetScissor) \
    X(CmdBindPipeline) X(CmdPushConstants) X(CmdBindVertexBuffers) X(CmdDraw) \
    X(QueueSubmit) X(CreateSemaphore) X(DestroySemaphore) \
    X(CreateFence) X(DestroyFence) X(WaitForFences) X(ResetFences) \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) \
    X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) X(MapMemory) X(UnmapMemory) \
    X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(BindImageMemory) \
    X(CreateSampler) X(DestroySampler) \
    X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) \
    X(CreateDescriptorPool) X(DestroyDescriptorPool) \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) \
    X(CmdPipelineBarrier) X(CmdCopyBufferToImage) X(CmdBindDescriptorSets) \
    X(CmdCopyImage)

typedef struct BloodVkDispatch {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
#define BLOOD_VK_FIELD(s) PFN_vk##s s;
    BLOOD_VK_GLOBAL_FNS(BLOOD_VK_FIELD)
    BLOOD_VK_INSTANCE_FNS(BLOOD_VK_FIELD)
    BLOOD_VK_DEVICE_FNS(BLOOD_VK_FIELD)
#undef BLOOD_VK_FIELD
} BloodVkDispatch;

typedef struct BloodVkFrame {
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkSemaphore image_available;
    VkFence in_flight;
    VkFence acquire_fence;
    VkBuffer vb;
    VkDeviceMemory vb_mem;
    void *vb_mapped;
    uint32_t vb_capacity, pixel_capacity;
    VkDescriptorSet pixel_set;
    uint64_t generation;
    uint32_t offsets[ANDROID_IMAGE_SLOTS];
    bool acquire_fence_pending;
} BloodVkFrame;

enum {
    VK_CARD_ROTATE = 0x524f5400u,
    VK_CARD_STRETCH = 0x53545200u,
    VK_CARD_MAX_PIXELS = 16777216u, // 64 MiB at RGBA8; exact in IEEE-754 float (2^24).
    VK_MAX_CARDS = 4u,
};

_Static_assert(BLOOD_VK_FRAMES == 2u, "card fence wait assumes 2 frames in flight");

typedef struct CardPose {
    float viewport[2];
    uint32_t transform;
    float angle;
    float rect[4];
    float pivot[2];
    float stretch[2];
    float uv_scale[2];
    float scale;
    float fade_top;
    float clip[4];
    float clip_radii[4];
    float alpha;
    float _pad[3];
} CardPose;

_Static_assert(sizeof(CardPose) == 112u, "CardPose must be 112 bytes");
_Static_assert(sizeof(CardPose) <= 128u, "CardPose must fit Vulkan 1.1 push-constant minimum");
_Static_assert(offsetof(CardPose, alpha) == 96u, "CardPose.alpha offset");

typedef struct CardSlot {
    VkExtent2D size;
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    VkFramebuffer framebuffer;
    VkDescriptorSet set;
    uint64_t content, pending, key;
} CardSlot;

typedef struct Card {
    CardSlot slots[VK_MAX_CARDS];
    VkRenderPass pass;
    VkSampler sampler;
    VkDescriptorSetLayout bindings;
    VkDescriptorPool pool;
    VkPipelineLayout layout;
    VkPipeline pipeline;
} Card;

typedef struct CardMarkers {
    QuadInst items[VK_MAX_CARDS];
    ClipRect clips[VK_MAX_CARDS];
    uint32_t count;
    bool has_overflow;
    float overflow_alpha[BLOOD_VK_TEXT_BUCKETS];
} CardMarkers;

typedef struct SceneTarget {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
    VkFramebuffer fb;
    VkFramebuffer fb_load;
    VkExtent2D size;
    VkFormat format;
} SceneTarget;

typedef struct Glass {
    VkSampler sampler;
    VkDescriptorSetLayout glass_dsl, blur_dsl;
    VkDescriptorPool pool;
    VkPipelineLayout glass_layout, blur_layout;
    VkPipeline glass_pipeline, blur_pipeline;
    VkRenderPass blur_pass;
    VkDescriptorSet glass_sets[BLOOD_VK_FRAMES];
    VkDescriptorSet blur_sets[3];
    VkImage capture_image;
    VkDeviceMemory capture_memory;
    VkImageView capture_view;
    VkExtent2D capture_size;
    VkImage blur_image[2];
    VkDeviceMemory blur_memory[2];
    VkImageView blur_view[2];
    VkFramebuffer blur_fb[2];
    VkExtent2D blur_size;
    // Per-frame host-visible, mapped indicator UBO buffers (one dynamic-aligned slot per glass item).
    VkBuffer ind_buf[BLOOD_VK_FRAMES];
    VkDeviceMemory ind_mem[BLOOD_VK_FRAMES];
    VkGlassIndicator *ind_mapped[BLOOD_VK_FRAMES];
    uint32_t ind_cap[BLOOD_VK_FRAMES];
    uint32_t ind_stride;
    // Per-frame host-visible, mapped shape-list UBO buffers (binding 3, same slot ring).
    VkBuffer shape_buf[BLOOD_VK_FRAMES];
    VkDeviceMemory shape_mem[BLOOD_VK_FRAMES];
    VkGlassShapesUbo *shape_mapped[BLOOD_VK_FRAMES];
    uint32_t shape_cap[BLOOD_VK_FRAMES];
    uint32_t shape_stride;
    bool pipeline_ready;
    bool textures_ready;
} Glass;

typedef struct PageFx {
    VkSampler sampler;
    VkDescriptorSetLayout gather_dsl, mip_dsl, wave_dsl;
    VkDescriptorPool pool;
    VkPipelineLayout gather_layout, mip_layout, wave_layout;
    VkPipeline gather_pipeline, mip_pipeline, wave_pipeline;
    VkRenderPass mip_pass;
    VkDescriptorSet gather_set;
    VkDescriptorSet mip_sets[UI_PAGE_GATHER_MIPS];
    VkDescriptorSet wave_sets[BLOOD_VK_FRAMES];
    VkBuffer wave_buf[BLOOD_VK_FRAMES];
    VkDeviceMemory wave_mem[BLOOD_VK_FRAMES];
    VkWaveUbo *wave_mapped[BLOOD_VK_FRAMES];
    uint32_t wave_cap[BLOOD_VK_FRAMES];
    uint32_t wave_stride;
    VkImage capture_image;
    VkDeviceMemory capture_memory;
    VkImageView capture_view;
    VkExtent2D capture_size;
    VkImage mip_image[UI_PAGE_GATHER_MIPS];
    VkDeviceMemory mip_memory[UI_PAGE_GATHER_MIPS];
    VkImageView mip_view[UI_PAGE_GATHER_MIPS];
    VkFramebuffer mip_fb[UI_PAGE_GATHER_MIPS];
    VkExtent2D mip_size[UI_PAGE_GATHER_MIPS];
    bool pipeline_ready;
    bool textures_ready;
} PageFx;

struct BloodAndroidRenderer {
    Card card;
    Glass glass;
    PageFx pagefx;
    SceneTarget scene;
    VkRenderPass scene_load_pass;
    VkImage *swapchain_images;
    void *vk_lib;
    BloodVkDispatch vk;
    ANativeWindow *window;
    uint32_t width_px, height_px, queue_family, image_count, frame_index, max_image_dim_2d;
    uint32_t max_fb_width, max_fb_height, min_ubo_align;
    uint32_t recreate_fails, text_prepare_fails, quad_scratch_cap;
    float scale;
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys_device;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkDevice device;
    VkQueue queue;
    VkFormat swapchain_format, view_format;
    bool prefer_encoded, translucent;
    VkSurfaceTransformFlagBitsKHR pre_transform;
    VkExtent2D extent;
    bool has_mutable_swapchain, swapchain_dirty;
    bool surface_lost, surface_recreate_pending, device_lost, quad_cap_logged, text_disabled;
    VkSwapchainKHR swapchain;
    VkImageView *image_views;
    VkFramebuffer *framebuffers;
    VkSemaphore *render_finished;
    VkFence *images_in_flight;
    VkRenderPass render_pass;
    VkPipelineLayout pipeline_layout;
    VkDescriptorSetLayout pixel_layout;
    VkDescriptorPool pixel_pool;
    const AndroidImages *images;
    VkPipeline pipeline;
    BloodVkText *text_pass;
    QuadInst *quad_scratch;
    VkGlassItem *glass_scratch;
    uint32_t glass_scratch_cap;
    VkGatherItem *gather_scratch;
    uint32_t gather_scratch_cap;
    VkWaveItem *wave_scratch;
    uint32_t wave_scratch_cap;
    TextRun *text_run_scratch;
    uint8_t *text_byte_scratch;
    ClipRect *text_clip_scratch;
    size_t text_run_scratch_bytes, text_byte_scratch_bytes, text_clip_scratch_bytes;
    BloodVkFrame frames[BLOOD_VK_FRAMES];
    uint64_t dropped_frames;
    uint64_t wait_ns;
};

_Static_assert(BLOOD_VK_FRAMES == BLOOD_VK_TEXT_FRAMES, "frame slot count mismatch");

static pthread_mutex_t g_vk_jvm_mu = PTHREAD_MUTEX_INITIALIZER;
static JavaVM *g_vk_jvm = NULL;
static bool g_vk_jvm_explicit = false;

BLOOD_ANDROID_EXPORT void blood_android_vulkan_set_jvm(JavaVM *vm) {
    pthread_mutex_lock(&g_vk_jvm_mu);
    g_vk_jvm = vm;
    g_vk_jvm_explicit = true;
    pthread_mutex_unlock(&g_vk_jvm_mu);
}

static void blood_vk_on_activity_create(JavaVM *vm) {
    pthread_mutex_lock(&g_vk_jvm_mu);
    if (!g_vk_jvm_explicit && g_vk_jvm == NULL && vm != NULL) {
        g_vk_jvm = vm;
    }
    pthread_mutex_unlock(&g_vk_jvm_mu);
}

static JavaVM *vk_copy_jvm(void) {
    pthread_mutex_lock(&g_vk_jvm_mu);
    JavaVM *vm = g_vk_jvm;
    pthread_mutex_unlock(&g_vk_jvm_mu);
    return vm;
}

// Always assigns every resolving entry (no early return) so destroy pointers stay
// populated even if an unrelated entrypoint fails to resolve.
#define BLOOD_VK_LOAD_ONE(s)                                                    \
    do {                                                                        \
        _Static_assert(sizeof(r->vk.s) == sizeof(PFN_vkVoidFunction), "pfn");   \
        PFN_vkVoidFunction fn_ = loader_(handle_, "vk" #s);                     \
        if (fn_ == NULL) ok_ = false; else memcpy(&r->vk.s, &fn_, sizeof(fn_)); \
    } while (0);

static void *vk_alloc_n(uint32_t n, size_t sz) {
    return (n == 0u || sz == 0u || (size_t)n > SIZE_MAX / sz) ? NULL : calloc((size_t)n, sz);
}

static uint32_t vk_clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
static bool vk_finite4(const float v[4]) { return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]); }

static void vk_note_err(BloodAndroidRenderer *r, VkResult rc) {
    if (rc == VK_ERROR_DEVICE_LOST) {
        r->device_lost = true;
    } else if (rc == VK_ERROR_SURFACE_LOST_KHR) {
        r->surface_lost = true;
        r->swapchain_dirty = true;
        if (r->recreate_fails >= BLOOD_VK_MAX_RECREATE_FAILS) r->device_lost = true;
    }
}

// Waits for every frame slot's pending acquire fence without resetting it (callers reset
// before re-acquiring). Returns false and latches device_lost if any wait fails unexpectedly.
static bool vk_wait_all_acquire_fences(BloodAndroidRenderer *r) {
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
        const BloodVkFrame *f = &r->frames[i];
        if (!f->acquire_fence_pending || f->acquire_fence == VK_NULL_HANDLE) continue;
        if (r->vk.WaitForFences == NULL) { r->device_lost = true; return false; }
        VkResult rc = r->vk.WaitForFences(r->device, 1u, &f->acquire_fence, VK_TRUE, UINT64_MAX);
        if (rc == VK_ERROR_DEVICE_LOST) { r->device_lost = true; continue; }
        if (rc != VK_SUCCESS) { r->device_lost = true; return false; }
    }
    return true;
}

static bool vk_transform_swaps_axes(VkSurfaceTransformFlagBitsKHR t) {
    return t == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR || t == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
}

static uint32_t vk_transform_rot_bits(VkSurfaceTransformFlagBitsKHR t) {
    switch (t) {
        case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:  return 1u;
        case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR: return 2u;
        case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR: return 3u;
        default:                                      return 0u;
    }
}

static bool vk_pick_pre_transform(
    const VkSurfaceCapabilitiesKHR *caps, VkSurfaceTransformFlagBitsKHR *out) {
    const VkSurfaceTransformFlagsKHR k_rot =
        VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR |
        VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
    VkSurfaceTransformFlagsKHR cur = (VkSurfaceTransformFlagsKHR)caps->currentTransform;
    if (cur != 0u && (cur & (cur - 1u)) == 0u && (cur & k_rot) != 0u &&
        (caps->supportedTransforms & cur) == cur) {
        *out = caps->currentTransform;
        return true;
    }
    if ((caps->supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0u) {
        *out = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        return true;
    }
    return false;
}

// Match the window size used for layout, even if currentExtent still reports the
// previous size. A quarter-turn pre-transform swaps the buffer axes.
static VkExtent2D vk_pick_extent(
    const VkSurfaceCapabilitiesKHR *caps, VkSurfaceTransformFlagBitsKHR transform,
    uint32_t width_px, uint32_t height_px) {
    if (!width_px || !height_px || !caps->currentExtent.width || !caps->currentExtent.height)
        return (VkExtent2D){ 0u, 0u };
    bool swap_axes = vk_transform_swaps_axes(transform);
    uint32_t phys_w = swap_axes ? height_px : width_px;
    uint32_t phys_h = swap_axes ? width_px : height_px;
    return (VkExtent2D){
        vk_clamp_u32(phys_w, caps->minImageExtent.width, caps->maxImageExtent.width),
        vk_clamp_u32(phys_h, caps->minImageExtent.height, caps->maxImageExtent.height),
    };
}

// Keep triple-buffering when minImageCount < 3 without allocating an extra
// buffer on drivers that already require 3 or more (e.g. 4 on Adreno).
static uint32_t vk_pick_image_count(const VkSurfaceCapabilitiesKHR *caps) {
    uint32_t want = caps->minImageCount < 3u ? 3u : caps->minImageCount;
    if (caps->maxImageCount > 0u && want > caps->maxImageCount) want = caps->maxImageCount;
    if (want < caps->minImageCount) want = caps->minImageCount;
    return want;
}

static uint64_t vk_elapsed_us(struct timespec t0, struct timespec t1) {
    int64_t ds = (int64_t)t1.tv_sec - (int64_t)t0.tv_sec;
    int64_t dn = (int64_t)t1.tv_nsec - (int64_t)t0.tv_nsec;
    if (ds < 0 || (ds == 0 && dn <= 0)) return 1uLL;
    uint64_t us = (uint64_t)ds * 1000000uLL;
    if (dn >= 0) us += (uint64_t)dn / 1000uLL;
    else {
        uint64_t borrow = (uint64_t)((-dn + 999) / 1000);
        us = us > borrow ? us - borrow : 1uLL;
    }
    return us == 0uLL ? 1uLL : us;
}

static uint64_t vk_now_ns(void) {
    struct timespec ts = { 0 };
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0uLL;
    return (uint64_t)ts.tv_sec * 1000000000uLL + (uint64_t)ts.tv_nsec;
}

static void vk_add_wait_ns(BloodAndroidRenderer *r, uint64_t start_ns) {
    if (start_ns == 0uLL) return;
    uint64_t end_ns = vk_now_ns();
    if (end_ns <= start_ns) return;
    uint64_t delta = end_ns - start_ns;
    r->wait_ns = (UINT64_MAX - r->wait_ns < delta) ? UINT64_MAX : (r->wait_ns + delta);
}

#if defined(__aarch64__)
// Baseline ARMv8.0-A NEON fcvtl unpacks four IEEE-754 binary16 lanes (including
// subnormals and signed zero) without `__gnu_h2f_ieee`; mask non-finite lanes
// (all exponent bits set) to +0.0f to match the scalar path.
static void vk_unpack_f16x4(float out[4], const blood_f16x4 *src) {
    uint16x4_t raw;
    memcpy(&raw, src, sizeof(raw));
    float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(raw));
    uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t finite = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(f), exp_mask), exp_mask);
    vst1q_f32(out, vbslq_f32(finite, f, vdupq_n_f32(0.0f)));
}
#else
// Portable IEEE-754 binary16 -> binary32 bit unpack (no soft-float `__gnu_h2f_ieee`).
static float blood_vk_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t exp = (uint32_t)(h >> 10u) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t fexp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; fexp--; }
            bits = sign | (fexp << 23u) | ((mant & 0x03FFu) << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void vk_unpack_f16x4(float out[4], const blood_f16x4 *src) {
    uint16_t raw[4];
    memcpy(raw, src, sizeof(raw));
    for (uint32_t i = 0u; i < 4u; i++) {
        float v = blood_vk_f16_to_f32(raw[i]);
        out[i] = isfinite(v) ? v : 0.0f;
    }
}
#endif

static bool card_marker_bands(const QuadInst *m, uint32_t *first_out, uint32_t *last_out) {
    float data[4];
    memcpy(data, &m->clip, sizeof(data));
    if (!(data[3] >= 0.0f && data[3] <= 255.0f)) return false;
    uint32_t layer = (m->flags & UI_FLAG_OVERLAY) ? 256u : 0u;
    uint32_t first = layer + ui_draw_band(m->flags);
    uint32_t last = layer + (uint32_t)data[3];
    if (last < first || last >= BLOOD_VK_TEXT_BUCKETS) return false;
    *first_out = first;
    *last_out = last;
    return true;
}

static float card_marker_alpha(const QuadInst *m) {
    float border[4];
    vk_unpack_f16x4(border, &m->border);
    return border[0] > 0.0f ? (border[0] < 1.0f ? border[0] : 1.0f) : 0.0f;
}

// Decodes a QUAD_GLASS_OPTICS (kind 6) companion record into the seven vec4
// slots shared with VkGlassPushConstants opt[7][4].
static void vk_unpack_glass_optics(const QuadInst *companion, float opt[7][4]) {
    memcpy(opt[0], &companion->rect, sizeof(opt[0]));
    memcpy(opt[1], &companion->clip, sizeof(opt[1]));
    vk_unpack_f16x4(opt[2], &companion->radii);
    vk_unpack_f16x4(opt[3], &companion->border);
    vk_unpack_f16x4(opt[4], &companion->fill);
    vk_unpack_f16x4(opt[5], &companion->second_ink);
    vk_unpack_f16x4(opt[6], &companion->shadow);
    for (uint32_t k = 0u; k < 4u; k++) {
        if (!isfinite(opt[0][k])) opt[0][k] = 0.0f;
        if (!isfinite(opt[1][k])) opt[1][k] = 0.0f;
    }
    if (opt[0][0] < 0.0f) opt[0][0] = 0.0f;              // blur
    if (opt[0][1] < 0.0f) opt[0][1] = 0.0f;              // thickness
    if (opt[0][2] <= 0.0f) opt[0][2] = 1.0f;             // refractive index
    if (opt[0][3] < 0.0f) opt[0][3] = 0.0f;              // chromatic aberration
    if (opt[1][0] < 0.0f) opt[1][0] = 0.0f;              // saturation
    for (uint32_t s = 2u; s < 7u; s++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            if (!isfinite(opt[s][k])) opt[s][k] = 0.0f;
        }
    }
}

// Decodes a QUAD_GLASS_INDICATOR (kind 8) companion record into the four indicator lanes.
// Absent/NULL leaves neutral defaults (activity 1, rimThickness 0.5, rimSmoothing 1.5, ambientRim 0)
// with has_ind false. Non-finite lanes fall back to those defaults; activity and ambientRim clamp 0..1.
static void vk_unpack_glass_indicator(const QuadInst *companion, float ind[4], bool *has_ind) {
    ind[0] = 1.0f; ind[1] = 0.5f; ind[2] = 1.5f; ind[3] = 0.0f;
    *has_ind = false;
    if (companion == NULL) return;
    float raw[4];
    memcpy(raw, &companion->rect, sizeof(raw));
    if (isfinite(raw[0])) ind[0] = raw[0] < 0.0f ? 0.0f : (raw[0] > 1.0f ? 1.0f : raw[0]);
    if (isfinite(raw[1])) ind[1] = raw[1] > 0.0f ? raw[1] : 0.0f;
    if (isfinite(raw[2])) ind[2] = raw[2] > 0.0f ? raw[2] : 0.0f;
    if (isfinite(raw[3])) ind[3] = raw[3] < 0.0f ? 0.0f : (raw[3] > 1.0f ? 1.0f : raw[3]);
    *has_ind = true;
}

// Decodes a QUAD_GLASS_SHAPE (kind 7) companion record into rect ([cx, cy, w, h]), clip
// ([kind, r_top, r_bottom, blend]) and radii ([index, count, 0, 0]) lanes. Non-finite lanes
// become 0 and negative radii/blend clamp to 0 for shader safety.
static void vk_unpack_glass_shape(const QuadInst *companion, VkGlassShape *out) {
    memset(out, 0, sizeof(*out));
    memcpy(out->rect, &companion->rect, sizeof(out->rect));
    memcpy(out->clip, &companion->clip, sizeof(out->clip));
    for (uint32_t k = 0u; k < 4u; k++) {
        if (!isfinite(out->rect[k])) out->rect[k] = 0.0f;
        if (!isfinite(out->clip[k])) out->clip[k] = 0.0f;
    }
    if (out->clip[1] < 0.0f) out->clip[1] = 0.0f;
    if (out->clip[2] < 0.0f) out->clip[2] = 0.0f;
    if (out->clip[3] < 0.0f) out->clip[3] = 0.0f;
    vk_unpack_f16x4(out->radii, &companion->radii);
}

// Foundation page-gather defaults (ui.PageGather): span 420, reach 483, scale 1, width
// 0.5*reach/sqrt(28), pull 0.16, falloff 0.45, wave 40/22/8/14, split 2, keep softness 14.
static void vk_page_gather_defaults(float p[7][4]) {
    memset(p, 0, sizeof(float) * 7u * 4u);
    p[0][2] = 420.0f; p[0][3] = 483.0f;
    p[1][0] = 1.0f;
    p[2][0] = 45.63921f; p[2][2] = 0.16f; p[2][3] = 0.45f;
    p[3][0] = 40.0f; p[3][1] = 22.0f; p[3][2] = 8.0f; p[3][3] = 14.0f;
    p[4][0] = 2.0f; p[4][2] = 14.0f;
}

// Decodes a QUAD_PAGE_PARAMS (kind 9) companion into its seven vec4 lanes. Non-finite float
// lanes become 0 and non-finite f16 lanes are already 0 from vk_unpack_f16x4.
static void vk_unpack_page_params(const QuadInst *companion, float p[7][4]) {
    vk_page_gather_defaults(p);
    if (companion == NULL) return;
    memcpy(p[0], &companion->rect, sizeof(p[0]));
    memcpy(p[1], &companion->clip, sizeof(p[1]));
    vk_unpack_f16x4(p[2], &companion->radii);
    vk_unpack_f16x4(p[3], &companion->border);
    vk_unpack_f16x4(p[4], &companion->fill);
    vk_unpack_f16x4(p[5], &companion->second_ink);
    vk_unpack_f16x4(p[6], &companion->shadow);
    for (uint32_t s = 0u; s < 7u; s++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            if (!isfinite(p[s][k])) p[s][k] = 0.0f;
        }
    }
}

static uint32_t vk_unpack_quads_ex(
    VkQuadGpu *dst, const QuadInst *q, uint32_t nq, const ClipRect *clips, uint32_t fb_cn,
    uint32_t quad_band_counts[BLOOD_VK_TEXT_BUCKETS], CardMarkers *markers,
    VkGlassItem *glass, uint32_t glass_cap, uint32_t *glass_n,
    uint8_t glass_bands[BLOOD_VK_TEXT_BUCKETS], float glass_blur[BLOOD_VK_TEXT_BUCKETS],
    VkGatherItem *gather, uint32_t gather_cap, uint32_t *gather_n,
    uint8_t gather_bands[BLOOD_VK_TEXT_BUCKETS],
    VkWaveItem *wave, uint32_t wave_cap, uint32_t *wave_n,
    uint8_t wave_bands[BLOOD_VK_TEXT_BUCKETS]) {
    static const float k_hidden_clip[4] = { -1.0f, -1.0f, 0.0f, 0.0f };
    static const float k_zero_radii[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t out_n = 0u;
    bool has_companion = false;
    QuadInst companion = {0};
    bool has_indicator = false;
    QuadInst indicator = {0};
    VkGlassShape pending_shapes[4];
    memset(pending_shapes, 0, sizeof(pending_shapes));
    uint32_t pending_shape_n = 0u;
    float pending_page[UI_WAVE_BLOCKS][7][4];
    memset(pending_page, 0, sizeof(pending_page));
    vk_page_gather_defaults(pending_page[0]);
    uint32_t pending_page_count = 0u;
    for (uint32_t i = 0u; i < nq; i++) {
        uint32_t kind = q[i].kind;
        if (kind == VK_CARD_ROTATE || kind == VK_CARD_STRETCH) {
            if (markers->count < VK_MAX_CARDS) {
                markers->items[markers->count++] = q[i];
            } else if (kind == VK_CARD_ROTATE) {
                uint32_t first = 0u, last = 0u;
                float alpha = card_marker_alpha(&q[i]);
                if (alpha < 1.0f && card_marker_bands(&q[i], &first, &last)) {
                    if (!markers->has_overflow) {
                        for (uint32_t b = 0u; b < BLOOD_VK_TEXT_BUCKETS; b++) {
                            markers->overflow_alpha[b] = 1.0f;
                        }
                        markers->has_overflow = true;
                    }
                    for (uint32_t b = first; b <= last; b++) {
                        markers->overflow_alpha[b] *= alpha;
                    }
                }
            }
            continue;
        }
        if (kind == UI_KIND_PAGE_PARAMS) {
            // Up to three consecutive blocks precede a wave; block 0 also feeds kind 10 gather.
            if (pending_page_count < UI_WAVE_BLOCKS) {
                vk_unpack_page_params(&q[i], pending_page[pending_page_count]);
                pending_page_count++;
            }
            continue;
        }
        if (kind == UI_KIND_GLASS_SHAPE) {
            if (pending_shape_n < 4u) {
                vk_unpack_glass_shape(&q[i], &pending_shapes[pending_shape_n]);
                pending_shape_n++;
            }
            continue;
        }
        if (kind == UI_KIND_GLASS_INDICATOR) {
            indicator = q[i];
            has_indicator = true;
            continue;
        }
        if (kind == UI_KIND_GLASS_OPTICS) {
            companion = q[i];
            has_companion = true;
            continue;
        }
        uint32_t page_block_count = pending_page_count;
        pending_page_count = 0u;
        bool pending_companion = has_companion;
        has_companion = false;
        bool pending_indicator = has_indicator;
        has_indicator = false;
        uint32_t shape_n = pending_shape_n;
        pending_shape_n = 0u;
        float rect[4], clip[4], clip_radii[4];
        memcpy(rect, &q[i].rect, sizeof(rect));
        if (!vk_finite4(rect)) continue;
        uint32_t flags = q[i].flags;
        memcpy(clip_radii, k_zero_radii, sizeof(clip_radii));
        if ((flags & UI_FLAG_CLIP_INDEX) != 0u) {
            uint32_t ci = flags >> 16u;
            // Matches pkg/ui/gpu/abi.blood: all-zero means unclipped; (-1, -1, 0, 0) hides.
            if (clips != NULL && ci < fb_cn) {
                memcpy(clip, &clips[ci].rect, sizeof(clip));
                bool all_zero = (clip[0] == 0.0f && clip[1] == 0.0f && clip[2] == 0.0f && clip[3] == 0.0f);
                if (!all_zero && (!vk_finite4(clip) || !(clip[2] > 0.0f && clip[3] > 0.0f))) {
                    memcpy(clip, k_hidden_clip, sizeof(clip));
                } else if (!all_zero) {
                    float raw_r[4];
                    memcpy(raw_r, &clips[ci].radii, sizeof(raw_r));
                    for (uint32_t k = 0u; k < 4u; k++) {
                        clip_radii[k] = (isfinite(raw_r[k]) && raw_r[k] > 0.0f) ? raw_r[k] : 0.0f;
                    }
                }
            } else {
                memcpy(clip, k_hidden_clip, sizeof(clip));
            }
        } else {
            memcpy(clip, &q[i].clip, sizeof(clip));
            if (!vk_finite4(clip)) memcpy(clip, k_hidden_clip, sizeof(clip));
        }
        VkQuadGpu *g = &dst[out_n++];
        memcpy(g->rect, rect, sizeof(rect));
        memcpy(g->clip, clip, sizeof(clip));
        vk_unpack_f16x4(g->radii, &q[i].radii);
        vk_unpack_f16x4(g->border, &q[i].border);
        vk_unpack_f16x4(g->fill, &q[i].fill);
        vk_unpack_f16x4(g->second_ink, &q[i].second_ink);
        vk_unpack_f16x4(g->shadow, &q[i].shadow);
        // Custom desktop materials (kind >= 64) fall back to a solid quad.
        // They must never select an internal geometry or pixel-buffer operation.
        g->meta[0] = kind < 64 ? kind : 0;
        g->meta[1] = flags;
        g->pad[0] = 0u;
        g->pad[1] = 0u;
        bool material = pending_companion && (kind == UI_KIND_GLASS || kind == UI_KIND_GLASS_PILL) &&
                        (flags & UI_FLAG_GLASS_MATERIAL) != 0u && glass != NULL && glass_n != NULL;
        if (material) {
            uint32_t gi = *glass_n;
            if (gi < glass_cap) {
                glass[gi].quad = out_n - 1u;
                vk_unpack_glass_optics(&companion, glass[gi].opt);
                vk_unpack_glass_indicator(pending_indicator ? &indicator : NULL,
                    glass[gi].ind, &glass[gi].has_ind);
                memset(glass[gi].shapes, 0, sizeof(glass[gi].shapes));
                for (uint32_t s = 0u; s < shape_n && s < 4u; s++) {
                    glass[gi].shapes[s] = pending_shapes[s];
                }
                glass[gi].shape_count = shape_n < 4u ? shape_n : 4u;
                glass[gi].shape_first = 0u;
                if (shape_n > 0u) {
                    float first_idx = pending_shapes[0].radii[0];
                    glass[gi].shape_first = (isfinite(first_idx) && first_idx > 0.0f)
                        ? (uint32_t)(first_idx + 0.5f) : 0u;
                }
                *glass_n = gi + 1u;
                g->pad[0] = gi + 1u;
                uint32_t bucket = ((flags & UI_FLAG_OVERLAY) ? 256u : 0u) | ui_draw_band(flags);
                if (glass_bands != NULL) glass_bands[bucket] = 1u;
                if (glass_blur != NULL && glass[gi].opt[0][0] > glass_blur[bucket]) {
                    glass_blur[bucket] = glass[gi].opt[0][0];
                }
            }
        }
        if (kind == UI_KIND_PAGE_GATHER && gather != NULL && gather_n != NULL) {
            uint32_t gi = *gather_n;
            if (gi < gather_cap) {
                gather[gi].quad = out_n - 1u;
                if (page_block_count > 0u) {
                    memcpy(gather[gi].p, pending_page[0], sizeof(gather[gi].p));
                } else {
                    vk_page_gather_defaults(gather[gi].p);
                }
                *gather_n = gi + 1u;
                g->pad[0] = gi + 1u;
                if (gather_bands != NULL) {
                    uint32_t bucket = ((flags & UI_FLAG_OVERLAY) ? 256u : 0u) | ui_draw_band(flags);
                    gather_bands[bucket] = 1u;
                }
            }
        }
        if (kind == UI_KIND_PAGE_WAVE && wave != NULL && wave_n != NULL) {
            uint32_t wi = *wave_n;
            if (wi < wave_cap) {
                memset(&wave[wi], 0, sizeof(wave[wi]));
                wave[wi].quad = out_n - 1u;
                uint32_t blocks = page_block_count < UI_WAVE_BLOCKS ? page_block_count : UI_WAVE_BLOCKS;
                for (uint32_t b = 0u; b < blocks; b++) {
                    memcpy(wave[wi].p[b], pending_page[b], sizeof(wave[wi].p[b]));
                }
                *wave_n = wi + 1u;
                g->pad[0] = wi + 1u;
                if (wave_bands != NULL) {
                    uint32_t bucket = ((flags & UI_FLAG_OVERLAY) ? 256u : 0u) | ui_draw_band(flags);
                    wave_bands[bucket] = 1u;
                }
            }
        }
        memcpy(g->clip_radii, clip_radii, sizeof(clip_radii));
        if (quad_band_counts != NULL) {
            quad_band_counts[((flags & UI_FLAG_OVERLAY) != 0u ? 256u : 0u) | ui_draw_band(flags)]++;
        }
    }
    return out_n;
}

#if defined(TEST_VK_RENDERER)
static uint32_t vk_unpack_quads(
    VkQuadGpu *dst, const QuadInst *q, uint32_t nq, const ClipRect *clips, uint32_t fb_cn,
    uint32_t quad_band_counts[BLOOD_VK_TEXT_BUCKETS], CardMarkers *markers,
    VkGlassItem *glass, uint32_t glass_cap, uint32_t *glass_n,
    uint8_t glass_bands[BLOOD_VK_TEXT_BUCKETS], float glass_blur[BLOOD_VK_TEXT_BUCKETS]) {
    return vk_unpack_quads_ex(dst, q, nq, clips, fb_cn, quad_band_counts, markers,
        glass, glass_cap, glass_n, glass_bands, glass_blur, NULL, 0u, NULL, NULL, NULL, 0u, NULL, NULL);
}
#endif

static bool vk_has_ext(const VkExtensionProperties *exts, uint32_t n, const char *name) {
    for (uint32_t i = 0u; i < n; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) return true;
    }
    return false;
}

static bool vk_load_global(BloodAndroidRenderer *r) {
    r->vk_lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (r->vk_lib == NULL) return false;
    void *sym = dlsym(r->vk_lib, "vkGetInstanceProcAddr");
    if (sym == NULL) return false;
    memcpy(&r->vk.GetInstanceProcAddr, &sym, sizeof(sym));
    // Per Vulkan 1.1 spec, a NULL `vkEnumerateInstanceVersion` indicates Vulkan 1.0.
    bool ok_ = true;
    PFN_vkGetInstanceProcAddr loader_ = r->vk.GetInstanceProcAddr;
    VkInstance handle_ = VK_NULL_HANDLE;
    BLOOD_VK_GLOBAL_FNS(BLOOD_VK_LOAD_ONE)
    uint32_t ver = 0u;
    return ok_ && r->vk.EnumerateInstanceVersion(&ver) == VK_SUCCESS && ver >= VK_API_VERSION_1_1;
}

static bool vk_load_instance(BloodAndroidRenderer *r) {
    bool ok_ = true;
    PFN_vkGetInstanceProcAddr loader_ = r->vk.GetInstanceProcAddr;
    VkInstance handle_ = r->instance;
    BLOOD_VK_INSTANCE_FNS(BLOOD_VK_LOAD_ONE)
    return ok_;
}

static bool vk_load_device(BloodAndroidRenderer *r) {
    bool ok_ = true;
    PFN_vkGetDeviceProcAddr loader_ = r->vk.GetDeviceProcAddr;
    VkDevice handle_ = r->device;
    BLOOD_VK_DEVICE_FNS(BLOOD_VK_LOAD_ONE)
    return ok_;
}

static bool vk_create_instance(BloodAndroidRenderer *r) {
    uint32_t n = 0u;
    if (r->vk.EnumerateInstanceExtensionProperties(NULL, &n, NULL) != VK_SUCCESS || n == 0u) return false;
    VkExtensionProperties *exts = vk_alloc_n(n, sizeof(*exts));
    if (exts == NULL) return false;
    VkResult res = r->vk.EnumerateInstanceExtensionProperties(NULL, &n, exts);
    bool have = (res == VK_SUCCESS || res == VK_INCOMPLETE) &&
                vk_has_ext(exts, n, VK_KHR_SURFACE_EXTENSION_NAME) &&
                vk_has_ext(exts, n, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
    free(exts);
    if (!have) return false;
    static const char *const k_exts[] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME };
    const VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "Blood", .pEngineName = "BloodUI", .apiVersion = VK_API_VERSION_1_1 };
    const VkInstanceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app, .enabledExtensionCount = 2u, .ppEnabledExtensionNames = k_exts };
    VkInstance tmp = VK_NULL_HANDLE;
    if (r->vk.CreateInstance(&ci, NULL, &tmp) != VK_SUCCESS) return false;
    r->instance = tmp;
    return true;
}

static VkResult vk_create_surface(BloodAndroidRenderer *r) {
    const VkAndroidSurfaceCreateInfoKHR surf_ci = { .sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR, .window = r->window };
    VkSurfaceKHR tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateAndroidSurfaceKHR(r->instance, &surf_ci, NULL, &tmp);
    if (rc == VK_SUCCESS) r->surface = tmp;
    return rc;
}

static bool vk_dev_check_exts(const BloodAndroidRenderer *r, VkPhysicalDevice pd, bool *out_mutable) {
    *out_mutable = false;
    uint32_t n = 0u;
    if (r->vk.EnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != VK_SUCCESS || n == 0u) return false;
    VkExtensionProperties *exts = vk_alloc_n(n, sizeof(*exts));
    if (exts == NULL) return false;
    VkResult res = r->vk.EnumerateDeviceExtensionProperties(pd, NULL, &n, exts);
    bool found = (res == VK_SUCCESS || res == VK_INCOMPLETE) && vk_has_ext(exts, n, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (found) {
        *out_mutable = vk_has_ext(exts, n, VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME) &&
                       vk_has_ext(exts, n, VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
    }
    free(exts);
    return found;
}

static bool vk_pick_physical_device(BloodAndroidRenderer *r) {
    uint32_t n = 0u;
    if (r->vk.EnumeratePhysicalDevices(r->instance, &n, NULL) != VK_SUCCESS || n == 0u) return false;
    VkPhysicalDevice *devs = vk_alloc_n(n, sizeof(*devs));
    if (devs == NULL) return false;
    VkResult res = r->vk.EnumeratePhysicalDevices(r->instance, &n, devs);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) { free(devs); return false; }

    int best_score = -1;
    VkPhysicalDevice best_pd = VK_NULL_HANDLE;
    uint32_t best_qf = UINT32_MAX, best_max_dim = 0u, best_max_fb_w = 0u, best_max_fb_h = 0u;
    uint32_t best_min_ubo = 0u;
    bool best_mutable = false;
    for (uint32_t i = 0u; i < n; i++) {
        VkPhysicalDeviceProperties props;
        r->vk.GetPhysicalDeviceProperties(devs[i], &props);
        int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 4
                  : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3
                  : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 2
                  : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER ? 1 : 0;
        bool has_mut = false;
        if (props.apiVersion < VK_API_VERSION_1_1 || score <= best_score || !vk_dev_check_exts(r, devs[i], &has_mut)) continue;
        uint32_t qn = 0u;
        r->vk.GetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, NULL);
        VkQueueFamilyProperties *qfs = vk_alloc_n(qn, sizeof(*qfs));
        if (qfs == NULL) continue;
        r->vk.GetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qfs);
        for (uint32_t qi = 0u; qi < qn; qi++) {
            VkBool32 sup = VK_FALSE;
            if (qfs[qi].queueCount > 0u && (qfs[qi].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0u &&
                r->vk.GetPhysicalDeviceSurfaceSupportKHR(devs[i], qi, r->surface, &sup) == VK_SUCCESS && sup == VK_TRUE) {
                best_score = score; best_pd = devs[i]; best_qf = qi;
                best_max_dim = props.limits.maxImageDimension2D;
                best_max_fb_w = props.limits.maxFramebufferWidth;
                best_max_fb_h = props.limits.maxFramebufferHeight;
                best_min_ubo = props.limits.minUniformBufferOffsetAlignment;
                best_mutable = has_mut;
                break;
            }
        }
        free(qfs);
    }
    free(devs);
    if (best_pd == VK_NULL_HANDLE) return false;
    r->phys_device = best_pd;
    r->queue_family = best_qf;
    r->max_image_dim_2d = best_max_dim;
    r->max_fb_width = best_max_fb_w;
    r->max_fb_height = best_max_fb_h;
    r->min_ubo_align = best_min_ubo;
    r->has_mutable_swapchain = best_mutable;
    r->vk.GetPhysicalDeviceMemoryProperties(best_pd, &r->mem_props);
    return true;
}

static bool vk_make_render_pass(BloodAndroidRenderer *r, VkFormat fmt, VkAttachmentLoadOp load_op,
    VkImageLayout initial_layout, VkImageLayout final_layout, VkRenderPass *out) {
    const VkAttachmentDescription att = {
        .format = fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = load_op, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = initial_layout, .finalLayout = final_layout,
    };
    const VkAttachmentReference ref = { .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    const VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1u, .pColorAttachments = &ref };
    const VkSubpassDependency dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    };
    const VkRenderPassCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1u, .pAttachments = &att, .subpassCount = 1u, .pSubpasses = &sub,
        .dependencyCount = 1u, .pDependencies = &dep,
    };
    VkRenderPass tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateRenderPass(r->device, &ci, NULL, &tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    *out = tmp;
    return true;
}

// Scene clear pass: final layout stays COLOR_ATTACHMENT_OPTIMAL because the scene
// renders into an offscreen target and is copied to the swapchain after all bands.
static bool vk_create_render_pass(BloodAndroidRenderer *r, VkFormat fmt, bool card) {
    VkRenderPass pass = VK_NULL_HANDLE;
    VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_CLEAR;
    VkImageLayout initial = card ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkImageLayout final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    if (!vk_make_render_pass(r, fmt, load, initial, final_layout, &pass)) return false;
    if (card) r->card.pass = pass;
    else r->render_pass = pass;
    return true;
}

static bool vk_create_scene_load_pass(BloodAndroidRenderer *r, VkFormat fmt) {
    if (r->scene_load_pass != VK_NULL_HANDLE) return true;
    VkRenderPass pass = VK_NULL_HANDLE;
    if (!vk_make_render_pass(r, fmt, VK_ATTACHMENT_LOAD_OP_LOAD,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &pass)) {
        return false;
    }
    r->scene_load_pass = pass;
    return true;
}

static bool vk_create_material_pipeline(BloodAndroidRenderer *r,
    const uint32_t *vert_spv, size_t vert_size, const uint32_t *frag_spv, size_t frag_size,
    VkPipelineLayout layout, VkRenderPass render_pass, bool vertex_input, bool blend_enable,
    VkPipeline *out) {
    const VkShaderModuleCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vert_size, .pCode = vert_spv };
    const VkShaderModuleCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = frag_size, .pCode = frag_spv };
    VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE, mod_tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateShaderModule(r->device, &vci, NULL, &mod_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    vert = mod_tmp;
    mod_tmp = VK_NULL_HANDLE;
    rc = r->vk.CreateShaderModule(r->device, &fci, NULL, &mod_tmp);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.DestroyShaderModule(r->device, vert, NULL);
        return false;
    }
    frag = mod_tmp;
    const VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
    };
    const VkVertexInputBindingDescription binding = { 0u, sizeof(VkQuadGpu), VK_VERTEX_INPUT_RATE_INSTANCE };
    const VkVertexInputAttributeDescription attrs[9] = {
        { 0u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, rect) },
        { 1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, clip) },
        { 2u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, radii) },
        { 3u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, border) },
        { 4u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, fill) },
        { 5u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, second_ink) },
        { 6u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, shadow) },
        { 7u, 0u, VK_FORMAT_R32G32_UINT,         (uint32_t)offsetof(VkQuadGpu, meta) },
        { 8u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(VkQuadGpu, clip_radii) },
    };
    const VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    const VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = 1u, .pVertexBindingDescriptions = &binding, .vertexAttributeDescriptionCount = 9u, .pVertexAttributeDescriptions = attrs };
    const VkPipelineVertexInputStateCreateInfo empty = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    const VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    const VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1u, .scissorCount = 1u };
    const VkPipelineDynamicStateCreateInfo dyn = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2u, .pDynamicStates = dyn_states };
    const VkPipelineRasterizationStateCreateInfo rast = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_CLOCKWISE, .lineWidth = 1.0f };
    const VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    const VkPipelineColorBlendAttachmentState batt = {
        .blendEnable = blend_enable ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blend = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1u, .pAttachments = &batt };
    const VkGraphicsPipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2u, .pStages = stages, .pVertexInputState = vertex_input ? &vi : &empty, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast, .pMultisampleState = &ms,
        .pColorBlendState = &blend, .pDynamicState = &dyn, .layout = layout, .renderPass = render_pass,
    };
    VkPipeline pipe_tmp = VK_NULL_HANDLE;
    rc = r->vk.CreateGraphicsPipelines(r->device, VK_NULL_HANDLE, 1u, &ci, NULL, &pipe_tmp);
    r->vk.DestroyShaderModule(r->device, frag, NULL);
    r->vk.DestroyShaderModule(r->device, vert, NULL);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    *out = pipe_tmp;
    return true;
}

static bool vk_create_pipeline(BloodAndroidRenderer *r, bool card) {
    const uint32_t *vs = card ? card_vert : k_blood_android_quad_vert_spv;
    size_t vs_size = card ? sizeof(card_vert) : sizeof(k_blood_android_quad_vert_spv);
    const uint32_t *fs = card ? card_frag : k_blood_android_quad_frag_spv;
    size_t fs_size = card ? sizeof(card_frag) : sizeof(k_blood_android_quad_frag_spv);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!vk_create_material_pipeline(r, vs, vs_size, fs, fs_size,
            card ? r->card.layout : r->pipeline_layout, r->render_pass, !card, true, &pipe)) {
        return false;
    }
    if (card) r->card.pipeline = pipe;
    else r->pipeline = pipe;
    return true;
}

static bool vk_blend_supported(const BloodAndroidRenderer *r, VkFormat fmt) {
    VkFormatProperties fp;
    r->vk.GetPhysicalDeviceFormatProperties(r->phys_device, fmt, &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0u;
}

static bool vk_encoded(VkFormat fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_UNORM;
}

static bool vk_choose_format(BloodAndroidRenderer *r, VkChosenFormat *out) {
    uint32_t n = 0u;
    VkResult res = r->vk.GetPhysicalDeviceSurfaceFormatsKHR(r->phys_device, r->surface, &n, NULL);
    if (res != VK_SUCCESS || n == 0u) {
        if (res != VK_SUCCESS) vk_note_err(r, res);
        return false;
    }
    VkSurfaceFormatKHR *fmts = vk_alloc_n(n, sizeof(*fmts));
    if (fmts == NULL) return false;
    res = r->vk.GetPhysicalDeviceSurfaceFormatsKHR(r->phys_device, r->surface, &n, fmts);
    if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || n == 0u) {
        if (res != VK_SUCCESS && res != VK_INCOMPLETE) vk_note_err(r, res);
        free(fmts);
        return false;
    }
    if (r->prefer_encoded) {
        for (uint32_t i = 0; i < n; ++i) {
            VkSurfaceFormatKHR fmt = fmts[i];
            if (fmt.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
                vk_encoded(fmt.format) && vk_blend_supported(r, fmt.format)) {
                *out = (VkChosenFormat){ fmt.format, fmt.format, fmt.colorSpace, false };
                free(fmts);
                return true;
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (fmts[i].colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) continue;
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_SRGB || fmts[i].format == VK_FORMAT_B8G8R8A8_SRGB) {
            *out = (VkChosenFormat){ fmts[i].format, fmts[i].format, fmts[i].colorSpace, false };
            free(fmts);
            return true;
        }
    }
    if (r->has_mutable_swapchain) {
        for (uint32_t i = 0u; i < n; i++) {
            if (fmts[i].colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) continue;
            VkFormat srgb = fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM ? VK_FORMAT_R8G8B8A8_SRGB
                          : fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM ? VK_FORMAT_B8G8R8A8_SRGB
                          : VK_FORMAT_UNDEFINED;
            if (srgb != VK_FORMAT_UNDEFINED && vk_blend_supported(r, srgb)) {
                *out = (VkChosenFormat){ fmts[i].format, srgb, fmts[i].colorSpace, true };
                free(fmts);
                return true;
            }
        }
    }
    free(fmts);
    return false;
}

static bool vk_choose_alpha(VkCompositeAlphaFlagsKHR sup, VkCompositeAlphaFlagBitsKHR *out) {
    static const VkCompositeAlphaFlagBitsKHR k_order[4] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
    };
    for (uint32_t i = 0u; i < 4u; i++) {
        if ((sup & k_order[i]) != 0u) { *out = k_order[i]; return true; }
    }
    return false;
}

// The card and the swapchain share attachment format, samples and subpass.
// Existing scene and text pipelines therefore work in either pass.
static void card_free_slot(BloodAndroidRenderer *r, uint32_t slot) {
    if (slot >= VK_MAX_CARDS) return;
    CardSlot *cs = &r->card.slots[slot];
    VkDevice d = r->device;
    if (cs->framebuffer) r->vk.DestroyFramebuffer(d, cs->framebuffer, NULL);
    if (cs->view) r->vk.DestroyImageView(d, cs->view, NULL);
    if (cs->image) r->vk.DestroyImage(d, cs->image, NULL);
    if (cs->memory) r->vk.FreeMemory(d, cs->memory, NULL);
    cs->framebuffer = VK_NULL_HANDLE;
    cs->view = VK_NULL_HANDLE;
    cs->image = VK_NULL_HANDLE;
    cs->memory = VK_NULL_HANDLE;
    cs->size = (VkExtent2D){0};
    cs->pending = cs->content = cs->key = 0u;
}

static void card_free_all_textures(BloodAndroidRenderer *r) {
    for (uint32_t i = 0u; i < VK_MAX_CARDS; i++) card_free_slot(r, i);
}

static void card_destroy(BloodAndroidRenderer *r) {
    card_free_all_textures(r);
    Card *c = &r->card;
    VkDevice d = r->device;
    if (c->pipeline) r->vk.DestroyPipeline(d, c->pipeline, NULL);
    if (c->layout) r->vk.DestroyPipelineLayout(d, c->layout, NULL);
    if (c->pool) r->vk.DestroyDescriptorPool(d, c->pool, NULL);
    if (c->bindings) r->vk.DestroyDescriptorSetLayout(d, c->bindings, NULL);
    if (c->sampler) r->vk.DestroySampler(d, c->sampler, NULL);
    if (c->pass) r->vk.DestroyRenderPass(d, c->pass, NULL);
    *c = (Card){0};
}

// Compiles the card render pass, descriptor layout/set, and pipeline for r->view_format.
// Kept across same-format swapchain recreations and pre-warmed on renderer init so the
// first overscroll, rotation, or scroll fade avoids a shader-compilation stall.
static bool card_ensure_pipeline(BloodAndroidRenderer *r) {
    Card *c = &r->card;
    if (c->pass && c->pipeline) return true;
    VkDevice d = r->device;
    VkFormatProperties fp;
    r->vk.GetPhysicalDeviceFormatProperties(r->phys_device, r->view_format, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) return false;
    VkResult rc = VK_SUCCESS;
#define CARD_CREATE(fn, info, field) do { \
    rc = r->vk.fn(d, &info, NULL, &c->field); \
    if (rc != VK_SUCCESS) { c->field = VK_NULL_HANDLE; goto fail; } \
} while (0)
    if (!c->pass && !vk_create_render_pass(r, r->view_format, true)) goto fail;
    if (!c->pipeline) {
        VkSamplerCreateInfo sampler = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE };
        CARD_CREATE(CreateSampler, sampler, sampler);
        VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo bindings = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1, .pBindings = &binding };
        CARD_CREATE(CreateDescriptorSetLayout, bindings, bindings);
        VkDescriptorPoolSize count = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_MAX_CARDS};
        VkDescriptorPoolCreateInfo pool = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .poolSizeCount = 1, .pPoolSizes = &count, .maxSets = VK_MAX_CARDS };
        CARD_CREATE(CreateDescriptorPool, pool, pool);
        VkDescriptorSetAllocateInfo sets = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = c->pool, .descriptorSetCount = 1, .pSetLayouts = &c->bindings };
        for (uint32_t i = 0u; i < VK_MAX_CARDS; i++) {
            rc = r->vk.AllocateDescriptorSets(d, &sets, &c->slots[i].set);
            if (rc != VK_SUCCESS) { c->slots[i].set = VK_NULL_HANDLE; goto fail; }
        }
        VkPushConstantRange range = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(CardPose)};
        VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &c->bindings, .pushConstantRangeCount = 1, .pPushConstantRanges = &range };
        CARD_CREATE(CreatePipelineLayout, layout, layout);
        if (!vk_create_pipeline(r, true)) goto fail;
    }
#undef CARD_CREATE
    return true;
fail:
    if (rc != VK_SUCCESS) vk_note_err(r, rc);
    card_destroy(r);
    return false;
}

static bool card_create(BloodAndroidRenderer *r, uint32_t slot, VkExtent2D size) {
    if (slot >= VK_MAX_CARDS || !card_ensure_pipeline(r)) return false;
    Card *c = &r->card;
    CardSlot *cs = &c->slots[slot];
    VkDevice d = r->device;
    VkImageCreateInfo image = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = r->view_format, .extent = {size.width, size.height, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT };
    VkResult rc = VK_SUCCESS;
#define CARD_CREATE(fn, info, field) do { \
    rc = r->vk.fn(d, &info, NULL, &cs->field); \
    if (rc != VK_SUCCESS) { cs->field = VK_NULL_HANDLE; goto fail; } \
} while (0)
    CARD_CREATE(CreateImage, image, image);
    VkMemoryRequirements req;
    r->vk.GetImageMemoryRequirements(d, cs->image, &req);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < r->mem_props.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        mt = i;
        if (r->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
    }
    if (mt == UINT32_MAX) goto fail;
    VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt };
    CARD_CREATE(AllocateMemory, alloc, memory);
    rc = r->vk.BindImageMemory(d, cs->image, cs->memory, 0);
    if (rc != VK_SUCCESS) goto fail;
    VkImageViewCreateInfo view = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = cs->image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = r->view_format,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
    CARD_CREATE(CreateImageView, view, view);
    VkFramebufferCreateInfo fb = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = c->pass,
        .attachmentCount = 1, .pAttachments = &cs->view, .width = size.width, .height = size.height, .layers = 1 };
    CARD_CREATE(CreateFramebuffer, fb, framebuffer);
    VkDescriptorImageInfo sample = {c->sampler, cs->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = cs->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &sample };
    r->vk.UpdateDescriptorSets(d, 1, &write, 0, NULL);
#undef CARD_CREATE
    cs->size = size;
    return true;
fail:
    if (rc != VK_SUCCESS) vk_note_err(r, rc);
    card_free_slot(r, slot);
    return false;
}

static uint32_t vk_pick_image_memory_type(const BloodAndroidRenderer *r, const VkMemoryRequirements *req) {
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0u; i < r->mem_props.memoryTypeCount; i++) {
        if (!(req->memoryTypeBits & (1u << i))) continue;
        mt = i;
        if (r->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
    }
    return mt;
}

static void vk_destroy_image_resource(BloodAndroidRenderer *r, VkImage *image,
    VkDeviceMemory *memory, VkImageView *view) {
    if (view != NULL && *view != VK_NULL_HANDLE) {
        if (r->vk.DestroyImageView != NULL) r->vk.DestroyImageView(r->device, *view, NULL);
        *view = VK_NULL_HANDLE;
    }
    if (memory != NULL && *memory != VK_NULL_HANDLE) {
        if (r->vk.FreeMemory != NULL) r->vk.FreeMemory(r->device, *memory, NULL);
        *memory = VK_NULL_HANDLE;
    }
    if (image != NULL && *image != VK_NULL_HANDLE) {
        if (r->vk.DestroyImage != NULL) r->vk.DestroyImage(r->device, *image, NULL);
        *image = VK_NULL_HANDLE;
    }
}

// Publishes all three handles only on success; cleans up partially created handles.
static bool vk_create_image_resource(BloodAndroidRenderer *r, VkExtent2D size, VkFormat fmt,
    VkImageUsageFlags usage, VkImage *out_image, VkDeviceMemory *out_memory, VkImageView *out_view) {
    if (size.width == 0u || size.height == 0u) return false;
    const VkImageCreateInfo image_ci = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
        .extent = { size.width, size.height, 1u }, .mipLevels = 1u, .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateImage(r->device, &image_ci, NULL, &image);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    VkMemoryRequirements req;
    r->vk.GetImageMemoryRequirements(r->device, image, &req);
    uint32_t mt = vk_pick_image_memory_type(r, &req);
    if (mt == UINT32_MAX) { vk_destroy_image_resource(r, &image, &memory, &view); return false; }
    const VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt };
    rc = r->vk.AllocateMemory(r->device, &alloc, NULL, &memory);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); vk_destroy_image_resource(r, &image, &memory, &view); return false; }
    rc = r->vk.BindImageMemory(r->device, image, memory, 0u);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); vk_destroy_image_resource(r, &image, &memory, &view); return false; }
    const VkImageViewCreateInfo view_ci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u } };
    rc = r->vk.CreateImageView(r->device, &view_ci, NULL, &view);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); vk_destroy_image_resource(r, &image, &memory, &view); return false; }
    *out_image = image;
    *out_memory = memory;
    *out_view = view;
    return true;
}

static bool vk_create_framebuffer(BloodAndroidRenderer *r, VkRenderPass pass, VkImageView view,
    VkExtent2D size, VkFramebuffer *out) {
    if (pass == VK_NULL_HANDLE || view == VK_NULL_HANDLE || size.width == 0u || size.height == 0u) return false;
    const VkFramebufferCreateInfo fb_ci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = pass, .attachmentCount = 1u, .pAttachments = &view,
        .width = size.width, .height = size.height, .layers = 1u };
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateFramebuffer(r->device, &fb_ci, NULL, &fb);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    *out = fb;
    return true;
}

static void vk_scene_destroy(BloodAndroidRenderer *r) {
    if (r->scene.fb_load != VK_NULL_HANDLE && r->vk.DestroyFramebuffer != NULL)
        r->vk.DestroyFramebuffer(r->device, r->scene.fb_load, NULL);
    if (r->scene.fb != VK_NULL_HANDLE && r->vk.DestroyFramebuffer != NULL)
        r->vk.DestroyFramebuffer(r->device, r->scene.fb, NULL);
    vk_destroy_image_resource(r, &r->scene.image, &r->scene.memory, &r->scene.view);
    r->scene = (SceneTarget){0};
}

// Ensures the offscreen scene target matches the given swapchain extent and view format.
static bool vk_ensure_scene_target(BloodAndroidRenderer *r, VkExtent2D extent) {
    if (r->scene.image != VK_NULL_HANDLE && r->scene.format == r->view_format &&
        r->scene.size.width == extent.width && r->scene.size.height == extent.height) {
        if (r->scene_load_pass != VK_NULL_HANDLE && r->scene.fb_load == VK_NULL_HANDLE) {
            if (!vk_create_framebuffer(r, r->scene_load_pass, r->scene.view, extent, &r->scene.fb_load)) return false;
        }
        return true;
    }
    vk_scene_destroy(r);
    if (r->render_pass == VK_NULL_HANDLE) return false;
    if (extent.width == 0u || extent.height == 0u ||
        extent.width > r->max_image_dim_2d || extent.height > r->max_image_dim_2d ||
        extent.width > r->max_fb_width || extent.height > r->max_fb_height) return false;
    if (!vk_create_image_resource(r, extent, r->view_format,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &r->scene.image, &r->scene.memory, &r->scene.view)) {
        return false;
    }
    if (!vk_create_framebuffer(r, r->render_pass, r->scene.view, extent, &r->scene.fb)) {
        vk_scene_destroy(r);
        return false;
    }
    if (r->scene_load_pass != VK_NULL_HANDLE &&
        !vk_create_framebuffer(r, r->scene_load_pass, r->scene.view, extent, &r->scene.fb_load)) {
        vk_scene_destroy(r);
        return false;
    }
    r->scene.size = extent;
    r->scene.format = r->view_format;
    return true;
}

static void vk_glass_destroy_textures(BloodAndroidRenderer *r) {
    Glass *g = &r->glass;
    for (uint32_t i = 0u; i < 2u; i++) {
        if (g->blur_fb[i] != VK_NULL_HANDLE && r->vk.DestroyFramebuffer != NULL)
            r->vk.DestroyFramebuffer(r->device, g->blur_fb[i], NULL);
        g->blur_fb[i] = VK_NULL_HANDLE;
        vk_destroy_image_resource(r, &g->blur_image[i], &g->blur_memory[i], &g->blur_view[i]);
    }
    vk_destroy_image_resource(r, &g->capture_image, &g->capture_memory, &g->capture_view);
    g->capture_size = (VkExtent2D){0};
    g->blur_size = (VkExtent2D){0};
    g->textures_ready = false;
}

// Dynamic UBO offset stride for one per-glass-item slot: `base` rounded up to the device's
// minUniformBufferOffsetAlignment (256 when unknown, per common desktop/mobile limit).
static uint32_t vk_glass_dyn_stride(const BloodAndroidRenderer *r, uint32_t base) {
    uint32_t align = r->min_ubo_align > 0u ? r->min_ubo_align : 256u;
    if (align < 16u) align = 16u;
    if (align > 4096u) align = 4096u;
    uint32_t stride = (base + align - 1u) / align * align;
    return stride < base ? base : stride;
}

static uint32_t vk_glass_ind_stride(const BloodAndroidRenderer *r) {
    return vk_glass_dyn_stride(r, (uint32_t)sizeof(VkGlassIndicator));
}

static uint32_t vk_glass_shape_stride(const BloodAndroidRenderer *r) {
    return vk_glass_dyn_stride(r, (uint32_t)sizeof(VkGlassShapesUbo));
}

static void vk_glass_destroy_ind(BloodAndroidRenderer *r, uint32_t slot) {
    Glass *g = &r->glass;
    if (g->ind_mem[slot] != VK_NULL_HANDLE) {
        if (g->ind_mapped[slot] != NULL && r->vk.UnmapMemory != NULL)
            r->vk.UnmapMemory(r->device, g->ind_mem[slot]);
        if (r->vk.FreeMemory != NULL) r->vk.FreeMemory(r->device, g->ind_mem[slot], NULL);
        g->ind_mem[slot] = VK_NULL_HANDLE;
    }
    g->ind_mapped[slot] = NULL;
    if (g->ind_buf[slot] != VK_NULL_HANDLE) {
        if (r->vk.DestroyBuffer != NULL) r->vk.DestroyBuffer(r->device, g->ind_buf[slot], NULL);
        g->ind_buf[slot] = VK_NULL_HANDLE;
    }
    g->ind_cap[slot] = 0u;
}

static void vk_glass_destroy_shapes(BloodAndroidRenderer *r, uint32_t slot) {
    Glass *g = &r->glass;
    if (g->shape_mem[slot] != VK_NULL_HANDLE) {
        if (g->shape_mapped[slot] != NULL && r->vk.UnmapMemory != NULL)
            r->vk.UnmapMemory(r->device, g->shape_mem[slot]);
        if (r->vk.FreeMemory != NULL) r->vk.FreeMemory(r->device, g->shape_mem[slot], NULL);
        g->shape_mem[slot] = VK_NULL_HANDLE;
    }
    g->shape_mapped[slot] = NULL;
    if (g->shape_buf[slot] != VK_NULL_HANDLE) {
        if (r->vk.DestroyBuffer != NULL) r->vk.DestroyBuffer(r->device, g->shape_buf[slot], NULL);
        g->shape_buf[slot] = VK_NULL_HANDLE;
    }
    g->shape_cap[slot] = 0u;
}

static void vk_glass_destroy_pipeline(BloodAndroidRenderer *r) {
    Glass *g = &r->glass;
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
        vk_glass_destroy_ind(r, i);
        vk_glass_destroy_shapes(r, i);
    }
    g->ind_stride = 0u;
    g->shape_stride = 0u;
    if (g->glass_pipeline != VK_NULL_HANDLE && r->vk.DestroyPipeline != NULL)
        r->vk.DestroyPipeline(r->device, g->glass_pipeline, NULL);
    if (g->blur_pipeline != VK_NULL_HANDLE && r->vk.DestroyPipeline != NULL)
        r->vk.DestroyPipeline(r->device, g->blur_pipeline, NULL);
    if (g->glass_layout != VK_NULL_HANDLE && r->vk.DestroyPipelineLayout != NULL)
        r->vk.DestroyPipelineLayout(r->device, g->glass_layout, NULL);
    if (g->blur_layout != VK_NULL_HANDLE && r->vk.DestroyPipelineLayout != NULL)
        r->vk.DestroyPipelineLayout(r->device, g->blur_layout, NULL);
    if (g->pool != VK_NULL_HANDLE && r->vk.DestroyDescriptorPool != NULL)
        r->vk.DestroyDescriptorPool(r->device, g->pool, NULL);
    if (g->glass_dsl != VK_NULL_HANDLE && r->vk.DestroyDescriptorSetLayout != NULL)
        r->vk.DestroyDescriptorSetLayout(r->device, g->glass_dsl, NULL);
    if (g->blur_dsl != VK_NULL_HANDLE && r->vk.DestroyDescriptorSetLayout != NULL)
        r->vk.DestroyDescriptorSetLayout(r->device, g->blur_dsl, NULL);
    if (g->sampler != VK_NULL_HANDLE && r->vk.DestroySampler != NULL)
        r->vk.DestroySampler(r->device, g->sampler, NULL);
    if (g->blur_pass != VK_NULL_HANDLE && r->vk.DestroyRenderPass != NULL)
        r->vk.DestroyRenderPass(r->device, g->blur_pass, NULL);
    g->glass_pipeline = g->blur_pipeline = VK_NULL_HANDLE;
    g->glass_layout = g->blur_layout = VK_NULL_HANDLE;
    g->pool = VK_NULL_HANDLE;
    g->glass_dsl = g->blur_dsl = VK_NULL_HANDLE;
    g->sampler = VK_NULL_HANDLE;
    g->blur_pass = VK_NULL_HANDLE;
    g->glass_sets[0] = g->glass_sets[1] = VK_NULL_HANDLE;
    g->blur_sets[0] = g->blur_sets[1] = g->blur_sets[2] = VK_NULL_HANDLE;
    g->pipeline_ready = false;
}

static void vk_glass_destroy(BloodAndroidRenderer *r) {
    vk_glass_destroy_textures(r);
    vk_glass_destroy_pipeline(r);
}

static void vk_pagefx_destroy_textures(BloodAndroidRenderer *r) {
    PageFx *p = &r->pagefx;
    for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) {
        if (p->mip_fb[i] != VK_NULL_HANDLE && r->vk.DestroyFramebuffer != NULL)
            r->vk.DestroyFramebuffer(r->device, p->mip_fb[i], NULL);
        p->mip_fb[i] = VK_NULL_HANDLE;
        vk_destroy_image_resource(r, &p->mip_image[i], &p->mip_memory[i], &p->mip_view[i]);
        p->mip_size[i] = (VkExtent2D){ 0u, 0u };
    }
    vk_destroy_image_resource(r, &p->capture_image, &p->capture_memory, &p->capture_view);
    p->capture_size = (VkExtent2D){ 0u, 0u };
    p->textures_ready = false;
}

static void vk_pagefx_destroy_wave_buf(BloodAndroidRenderer *r, uint32_t slot) {
    PageFx *p = &r->pagefx;
    if (p->wave_mem[slot] != VK_NULL_HANDLE) {
        if (p->wave_mapped[slot] != NULL && r->vk.UnmapMemory != NULL)
            r->vk.UnmapMemory(r->device, p->wave_mem[slot]);
        if (r->vk.FreeMemory != NULL) r->vk.FreeMemory(r->device, p->wave_mem[slot], NULL);
        p->wave_mem[slot] = VK_NULL_HANDLE;
    }
    p->wave_mapped[slot] = NULL;
    if (p->wave_buf[slot] != VK_NULL_HANDLE) {
        if (r->vk.DestroyBuffer != NULL) r->vk.DestroyBuffer(r->device, p->wave_buf[slot], NULL);
        p->wave_buf[slot] = VK_NULL_HANDLE;
    }
    p->wave_cap[slot] = 0u;
}

static void vk_pagefx_destroy_pipeline(BloodAndroidRenderer *r) {
    PageFx *p = &r->pagefx;
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) vk_pagefx_destroy_wave_buf(r, i);
    p->wave_stride = 0u;
    if (p->gather_pipeline != VK_NULL_HANDLE && r->vk.DestroyPipeline != NULL)
        r->vk.DestroyPipeline(r->device, p->gather_pipeline, NULL);
    if (p->mip_pipeline != VK_NULL_HANDLE && r->vk.DestroyPipeline != NULL)
        r->vk.DestroyPipeline(r->device, p->mip_pipeline, NULL);
    if (p->wave_pipeline != VK_NULL_HANDLE && r->vk.DestroyPipeline != NULL)
        r->vk.DestroyPipeline(r->device, p->wave_pipeline, NULL);
    if (p->gather_layout != VK_NULL_HANDLE && r->vk.DestroyPipelineLayout != NULL)
        r->vk.DestroyPipelineLayout(r->device, p->gather_layout, NULL);
    if (p->mip_layout != VK_NULL_HANDLE && r->vk.DestroyPipelineLayout != NULL)
        r->vk.DestroyPipelineLayout(r->device, p->mip_layout, NULL);
    if (p->wave_layout != VK_NULL_HANDLE && r->vk.DestroyPipelineLayout != NULL)
        r->vk.DestroyPipelineLayout(r->device, p->wave_layout, NULL);
    if (p->pool != VK_NULL_HANDLE && r->vk.DestroyDescriptorPool != NULL)
        r->vk.DestroyDescriptorPool(r->device, p->pool, NULL);
    if (p->gather_dsl != VK_NULL_HANDLE && r->vk.DestroyDescriptorSetLayout != NULL)
        r->vk.DestroyDescriptorSetLayout(r->device, p->gather_dsl, NULL);
    if (p->mip_dsl != VK_NULL_HANDLE && r->vk.DestroyDescriptorSetLayout != NULL)
        r->vk.DestroyDescriptorSetLayout(r->device, p->mip_dsl, NULL);
    if (p->wave_dsl != VK_NULL_HANDLE && r->vk.DestroyDescriptorSetLayout != NULL)
        r->vk.DestroyDescriptorSetLayout(r->device, p->wave_dsl, NULL);
    if (p->sampler != VK_NULL_HANDLE && r->vk.DestroySampler != NULL)
        r->vk.DestroySampler(r->device, p->sampler, NULL);
    if (p->mip_pass != VK_NULL_HANDLE && r->vk.DestroyRenderPass != NULL)
        r->vk.DestroyRenderPass(r->device, p->mip_pass, NULL);
    p->gather_pipeline = p->mip_pipeline = p->wave_pipeline = VK_NULL_HANDLE;
    p->gather_layout = p->mip_layout = p->wave_layout = VK_NULL_HANDLE;
    p->pool = VK_NULL_HANDLE;
    p->gather_dsl = p->mip_dsl = p->wave_dsl = VK_NULL_HANDLE;
    p->sampler = VK_NULL_HANDLE;
    p->mip_pass = VK_NULL_HANDLE;
    p->gather_set = VK_NULL_HANDLE;
    for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) p->mip_sets[i] = VK_NULL_HANDLE;
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) p->wave_sets[i] = VK_NULL_HANDLE;
    p->pipeline_ready = false;
}

static void vk_pagefx_destroy(BloodAndroidRenderer *r) {
    vk_pagefx_destroy_textures(r);
    vk_pagefx_destroy_pipeline(r);
}

// Caller must ensure the device is idle (or lost) before calling.
static void vk_destroy_swapchain(BloodAndroidRenderer *r) {
    card_free_all_textures(r);
    vk_scene_destroy(r);
    vk_glass_destroy_textures(r);
    vk_pagefx_destroy_textures(r);
    for (uint32_t i = 0u; i < r->image_count; i++) {
        if (r->framebuffers && r->framebuffers[i] != VK_NULL_HANDLE) r->vk.DestroyFramebuffer(r->device, r->framebuffers[i], NULL);
        if (r->image_views && r->image_views[i] != VK_NULL_HANDLE) r->vk.DestroyImageView(r->device, r->image_views[i], NULL);
        if (r->render_finished && r->render_finished[i] != VK_NULL_HANDLE) r->vk.DestroySemaphore(r->device, r->render_finished[i], NULL);
    }
    free(r->framebuffers); free(r->image_views); free(r->render_finished); free(r->images_in_flight);
    r->framebuffers = NULL; r->image_views = NULL; r->render_finished = NULL; r->images_in_flight = NULL;
    free(r->swapchain_images);
    r->swapchain_images = NULL;
    r->image_count = 0u; r->extent = (VkExtent2D){ 0u, 0u };
    r->swapchain_format = VK_FORMAT_UNDEFINED;
    if (r->swapchain != VK_NULL_HANDLE) {
        r->vk.DestroySwapchainKHR(r->device, r->swapchain, NULL);
        r->swapchain = VK_NULL_HANDLE;
    }
}

static bool vk_ensure_pipeline(BloodAndroidRenderer *r, VkFormat view_fmt) {
    if (r->view_format == view_fmt && r->render_pass != VK_NULL_HANDLE && r->pipeline != VK_NULL_HANDLE) return true;
    bool had_card = r->card.pipeline != VK_NULL_HANDLE;
    card_destroy(r);
    vk_glass_destroy(r);
    vk_pagefx_destroy(r);
    vk_scene_destroy(r);
    if (r->pipeline != VK_NULL_HANDLE) { r->vk.DestroyPipeline(r->device, r->pipeline, NULL); r->pipeline = VK_NULL_HANDLE; }
    if (r->scene_load_pass != VK_NULL_HANDLE) {
        r->vk.DestroyRenderPass(r->device, r->scene_load_pass, NULL);
        r->scene_load_pass = VK_NULL_HANDLE;
    }
    if (r->render_pass != VK_NULL_HANDLE) { r->vk.DestroyRenderPass(r->device, r->render_pass, NULL); r->render_pass = VK_NULL_HANDLE; }
    r->view_format = VK_FORMAT_UNDEFINED;
    if (!vk_create_render_pass(r, view_fmt, false) || !vk_create_pipeline(r, false)) return false;
    r->view_format = view_fmt;
    if (had_card && !card_ensure_pipeline(r) && r->device_lost) return false;
    bool text_dev_lost = false;
    if (r->text_pass != NULL && !r->text_disabled && !blood_vk_text_rebuild_pipeline(r->text_pass, r->render_pass, vk_encoded(view_fmt), &text_dev_lost)) {
        if (text_dev_lost) {
            r->device_lost = true;
            return false;
        }
#if defined(__ANDROID__)
        __android_log_print(ANDROID_LOG_WARN, BLOOD_VK_LOG_TAG,
            "failed to rebuild Vulkan text pipeline; continuing in geometry-only mode");
#endif
    }
    return true;
}

// Caller must destroy the swapchain first while the device is idle.
static bool vk_recreate_surface(BloodAndroidRenderer *r) {
    if (r->surface != VK_NULL_HANDLE) {
        r->vk.DestroySurfaceKHR(r->instance, r->surface, NULL);
        r->surface = VK_NULL_HANDLE;
    }
    VkResult rc = vk_create_surface(r);
    if (rc != VK_SUCCESS) {
        if (rc == VK_ERROR_DEVICE_LOST) r->device_lost = true;
        return false;
    }
    VkBool32 sup = VK_FALSE;
    rc = r->vk.GetPhysicalDeviceSurfaceSupportKHR(r->phys_device, r->queue_family, r->surface, &sup);
    if (rc != VK_SUCCESS || sup != VK_TRUE) {
        r->vk.DestroySurfaceKHR(r->instance, r->surface, NULL);
        r->surface = VK_NULL_HANDLE;
        if (rc == VK_ERROR_DEVICE_LOST) r->device_lost = true;
        return false;
    }
    r->surface_lost = false;
    return true;
}

static bool vk_recreate_swapchain(BloodAndroidRenderer *r) {
    VkImage *imgs = NULL;
    if (r->device == VK_NULL_HANDLE || r->device_lost) return false;
    bool need_surface = r->surface_lost || r->surface == VK_NULL_HANDLE;
    bool counted = r->surface_recreate_pending && !need_surface;
    if (r->recreate_fails >= BLOOD_VK_MAX_RECREATE_FAILS && !counted) {
        r->device_lost = true;
        return false;
    }
    if (!vk_wait_all_acquire_fences(r)) return false;
    VkResult wait_rc = r->vk.DeviceWaitIdle(r->device);
    if (wait_rc == VK_ERROR_DEVICE_LOST || (wait_rc == VK_SUCCESS && r->device_lost)) {
        vk_destroy_swapchain(r);
        r->device_lost = true;
        return false;
    }
    if (wait_rc != VK_SUCCESS) {
        r->device_lost = true;
        return false;
    }
    vk_destroy_swapchain(r);
    if (need_surface) {
        r->surface_recreate_pending = false;
        counted = true;
        r->recreate_fails++;
        if (!vk_recreate_surface(r)) goto fail;
    }
#if defined(__ANDROID__)
    // The last swapchain pinned its buffer size on the window, and `currentExtent` reports that pin,
    // so a window resized in place (a SurfaceView) would keep the old extent and be stretched.
    (void)ANativeWindow_setBuffersGeometry(r->window, (int32_t)r->width_px, (int32_t)r->height_px, 0);
#endif

    VkSurfaceCapabilitiesKHR caps;
    VkResult rc = r->vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(r->phys_device, r->surface, &caps);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto fail; }
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0u ||
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0u) {
        r->surface_lost = true;
        goto fail;
    }
    VkSurfaceTransformFlagBitsKHR pre_transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    if (!vk_pick_pre_transform(&caps, &pre_transform)) {
        r->surface_lost = true;
        goto fail;
    }
    VkExtent2D extent = vk_pick_extent(&caps, pre_transform, r->width_px, r->height_px);
    if (extent.width == 0u || extent.height == 0u) {
        r->surface_recreate_pending = counted;
        return false;
    }
    VkChosenFormat fmt;
    VkCompositeAlphaFlagBitsKHR alpha;
    if (!vk_choose_format(r, &fmt) || !vk_choose_alpha(caps.supportedCompositeAlpha, &alpha)) {
        if (!r->device_lost) r->surface_lost = true;
        goto fail;
    }

    uint32_t req_imgs = vk_pick_image_count(&caps);
    if (req_imgs == 0u) {
        r->surface_lost = true;
        goto fail;
    }

    if (r->translucent && (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR))
        alpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
    const VkFormat view_fmts[2] = { fmt.swapchain_format, fmt.view_format };
    const VkImageFormatListCreateInfoKHR fmt_list = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO_KHR,
        .viewFormatCount = 2u, .pViewFormats = view_fmts,
    };
    const VkSwapchainCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = fmt.mutable_format ? &fmt_list : NULL,
        .flags = fmt.mutable_format ? VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR : 0u,
        .surface = r->surface, .minImageCount = req_imgs,
        .imageFormat = fmt.swapchain_format, .imageColorSpace = fmt.color_space, .imageExtent = extent,
        .imageArrayLayers = 1u, .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE, .preTransform = pre_transform,
        .compositeAlpha = alpha, .presentMode = VK_PRESENT_MODE_FIFO_KHR, .clipped = VK_TRUE,
    };
    VkSwapchainKHR sc_tmp = VK_NULL_HANDLE;
    rc = r->vk.CreateSwapchainKHR(r->device, &sci, NULL, &sc_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto fail; }
    r->swapchain = sc_tmp;

    uint32_t n = 0u;
    if (!vk_ensure_pipeline(r, fmt.view_format)) goto fail;
    if (!vk_ensure_scene_target(r, extent)) goto fail;
    rc = r->vk.GetSwapchainImagesKHR(r->device, r->swapchain, &n, NULL);
    if (rc != VK_SUCCESS || n == 0u) { if (rc != VK_SUCCESS) vk_note_err(r, rc); goto fail; }

    imgs = vk_alloc_n(n, sizeof(*imgs));
    r->swapchain_images = vk_alloc_n(n, sizeof(*r->swapchain_images));
    r->image_views = vk_alloc_n(n, sizeof(*r->image_views));
    r->framebuffers = vk_alloc_n(n, sizeof(*r->framebuffers));
    r->render_finished = vk_alloc_n(n, sizeof(*r->render_finished));
    r->images_in_flight = vk_alloc_n(n, sizeof(*r->images_in_flight));
    r->image_count = n;
    if (!imgs || !r->swapchain_images || !r->image_views || !r->framebuffers || !r->render_finished || !r->images_in_flight) goto fail;
    rc = r->vk.GetSwapchainImagesKHR(r->device, r->swapchain, &n, imgs);
    if (rc != VK_SUCCESS || n != r->image_count) { if (rc != VK_SUCCESS) vk_note_err(r, rc); goto fail; }
    memcpy(r->swapchain_images, imgs, (size_t)n * sizeof(*imgs));

    const VkSemaphoreCreateInfo sem_ci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (uint32_t i = 0u; i < n; i++) {
        const VkImageViewCreateInfo iv = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = imgs[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt.view_format,
            .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1u, .layerCount = 1u },
        };
        VkImageView iv_tmp = VK_NULL_HANDLE;
        rc = r->vk.CreateImageView(r->device, &iv, NULL, &iv_tmp);
        if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto fail; }
        r->image_views[i] = iv_tmp;

        const VkFramebufferCreateInfo fb = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = r->render_pass,
            .attachmentCount = 1u, .pAttachments = &r->image_views[i],
            .width = extent.width, .height = extent.height, .layers = 1u,
        };
        VkFramebuffer fb_tmp = VK_NULL_HANDLE;
        rc = r->vk.CreateFramebuffer(r->device, &fb, NULL, &fb_tmp);
        if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto fail; }
        r->framebuffers[i] = fb_tmp;

        VkSemaphore sem_tmp = VK_NULL_HANDLE;
        rc = r->vk.CreateSemaphore(r->device, &sem_ci, NULL, &sem_tmp);
        if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto fail; }
        r->render_finished[i] = sem_tmp;
    }
    free(imgs);
    r->swapchain_format = fmt.swapchain_format;
    r->pre_transform = pre_transform;
    r->extent = extent;
    r->surface_recreate_pending = false;
    r->swapchain_dirty = false;
    return true;
fail:
    free(imgs);
    vk_destroy_swapchain(r);
    r->surface_recreate_pending = false;
    if (!counted && !r->device_lost) r->recreate_fails++;
    if (r->recreate_fails >= BLOOD_VK_MAX_RECREATE_FAILS) r->device_lost = true;
    return false;
}

static bool vk_check_suboptimal(BloodAndroidRenderer *r) {
    VkSurfaceCapabilitiesKHR caps;
    VkResult rc = r->vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(r->phys_device, r->surface, &caps);
    if (rc == VK_ERROR_SURFACE_LOST_KHR || rc == VK_ERROR_DEVICE_LOST) {
        vk_note_err(r, rc);
        return !r->device_lost;
    }
    if (rc != VK_SUCCESS) return false;
    VkSurfaceTransformFlagBitsKHR want_t = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    if (!vk_pick_pre_transform(&caps, &want_t)) {
        r->surface_lost = true;
        r->swapchain_dirty = true;
        if (r->recreate_fails >= BLOOD_VK_MAX_RECREATE_FAILS) {
            r->device_lost = true;
            return false;
        }
        return true;
    }
    VkExtent2D want_e = vk_pick_extent(&caps, want_t, r->width_px, r->height_px);
    if (want_t != r->pre_transform || want_e.width != r->extent.width || want_e.height != r->extent.height) {
        r->swapchain_dirty = true;
        return true;
    }
    return false;
}

static bool vk_create_pixel_sets(BloodAndroidRenderer *r) {
    VkDescriptorSetLayoutBinding binding = { .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT };
    VkDescriptorSetLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1, .pBindings = &binding };
    VkDescriptorSetLayout layout_tmp = VK_NULL_HANDLE;
    if (r->vk.CreateDescriptorSetLayout(r->device, &layout, NULL, &layout_tmp) != VK_SUCCESS) return false;
    r->pixel_layout = layout_tmp;
    VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, BLOOD_VK_FRAMES };
    VkDescriptorPoolCreateInfo pool = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = BLOOD_VK_FRAMES, .poolSizeCount = 1, .pPoolSizes = &size };
    VkDescriptorPool pool_tmp = VK_NULL_HANDLE;
    if (r->vk.CreateDescriptorPool(r->device, &pool, NULL, &pool_tmp) != VK_SUCCESS) return false;
    r->pixel_pool = pool_tmp;
    VkDescriptorSetAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = r->pixel_pool, .descriptorSetCount = 1, .pSetLayouts = &r->pixel_layout };
    for (uint32_t i = 0; i < BLOOD_VK_FRAMES; i++) {
        VkDescriptorSet alloc_tmp = VK_NULL_HANDLE;
        if (r->vk.AllocateDescriptorSets(r->device, &alloc, &alloc_tmp) != VK_SUCCESS) return false;
        r->frames[i].pixel_set = alloc_tmp;
    }
    return true;
}

static bool vk_create_frames(BloodAndroidRenderer *r) {
    const VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = r->queue_family };
    const VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    const VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT };
    const VkFenceCreateInfo afci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
        BloodVkFrame *f = &r->frames[i];
        VkCommandPool cp_tmp = VK_NULL_HANDLE;
        if (r->vk.CreateCommandPool(r->device, &pci, NULL, &cp_tmp) != VK_SUCCESS) return false;
        f->cmd_pool = cp_tmp;
        const VkCommandBufferAllocateInfo aci = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = f->cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u };
        VkCommandBuffer cb_tmp = VK_NULL_HANDLE;
        if (r->vk.AllocateCommandBuffers(r->device, &aci, &cb_tmp) != VK_SUCCESS) return false;
        f->cmd_buf = cb_tmp;
        VkSemaphore sem_tmp = VK_NULL_HANDLE;
        if (r->vk.CreateSemaphore(r->device, &sci, NULL, &sem_tmp) != VK_SUCCESS) return false;
        f->image_available = sem_tmp;
        VkFence fen_tmp = VK_NULL_HANDLE;
        if (r->vk.CreateFence(r->device, &fci, NULL, &fen_tmp) != VK_SUCCESS) return false;
        f->in_flight = fen_tmp;
        VkFence acq_tmp = VK_NULL_HANDLE;
        if (r->vk.CreateFence(r->device, &afci, NULL, &acq_tmp) != VK_SUCCESS) return false;
        f->acquire_fence = acq_tmp;
        f->acquire_fence_pending = false;
    }
    return true;
}

// The stable partitions reuse this allocation one geometry type at a time.
static_assert(sizeof(TriInst) <= sizeof(QuadInst) && _Alignof(TriInst) <= _Alignof(QuadInst));
static_assert(sizeof(ImageInst) <= sizeof(QuadInst) && _Alignof(ImageInst) <= _Alignof(QuadInst));
static_assert(sizeof(StrokeInst) <= sizeof(QuadInst) && _Alignof(StrokeInst) <= _Alignof(QuadInst));

static bool vk_ensure_scratch(BloodAndroidRenderer *r, uint32_t needed) {
    if (needed == 0u || needed <= r->quad_scratch_cap) return true;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t cap = r->quad_scratch_cap == 0u ? BLOOD_VK_INITIAL_QUADS : r->quad_scratch_cap;
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if ((size_t)cap > SIZE_MAX / sizeof(QuadInst)) return false;
    size_t align = _Alignof(QuadInst) < sizeof(void *) ? sizeof(void *) : _Alignof(QuadInst);
    void *mem = NULL;
    if (posix_memalign(&mem, align, (size_t)cap * sizeof(QuadInst)) != 0 || mem == NULL) return false;
    free(r->quad_scratch);
    r->quad_scratch = (QuadInst *)mem;
    r->quad_scratch_cap = cap;
    return true;
}

static bool vk_ensure_glass_scratch(BloodAndroidRenderer *r, uint32_t needed) {
    if (needed == 0u || needed <= r->glass_scratch_cap) return true;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t cap = r->glass_scratch_cap == 0u ? BLOOD_VK_INITIAL_QUADS : r->glass_scratch_cap;
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if ((size_t)cap > SIZE_MAX / sizeof(VkGlassItem)) return false;
    size_t align = _Alignof(VkGlassItem) < sizeof(void *) ? sizeof(void *) : _Alignof(VkGlassItem);
    void *mem = NULL;
    if (posix_memalign(&mem, align, (size_t)cap * sizeof(VkGlassItem)) != 0 || mem == NULL) return false;
    free(r->glass_scratch);
    r->glass_scratch = (VkGlassItem *)mem;
    r->glass_scratch_cap = cap;
    return true;
}

static bool vk_ensure_gather_scratch(BloodAndroidRenderer *r, uint32_t needed) {
    if (needed == 0u || needed <= r->gather_scratch_cap) return true;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t cap = r->gather_scratch_cap == 0u ? BLOOD_VK_INITIAL_QUADS : r->gather_scratch_cap;
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if ((size_t)cap > SIZE_MAX / sizeof(VkGatherItem)) return false;
    size_t align = _Alignof(VkGatherItem) < sizeof(void *) ? sizeof(void *) : _Alignof(VkGatherItem);
    void *mem = NULL;
    if (posix_memalign(&mem, align, (size_t)cap * sizeof(VkGatherItem)) != 0 || mem == NULL) return false;
    free(r->gather_scratch);
    r->gather_scratch = (VkGatherItem *)mem;
    r->gather_scratch_cap = cap;
    return true;
}

static bool vk_ensure_wave_scratch(BloodAndroidRenderer *r, uint32_t needed) {
    if (needed == 0u || needed <= r->wave_scratch_cap) return true;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t cap = r->wave_scratch_cap == 0u ? BLOOD_VK_INITIAL_QUADS : r->wave_scratch_cap;
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if ((size_t)cap > SIZE_MAX / sizeof(VkWaveItem)) return false;
    size_t align = _Alignof(VkWaveItem) < sizeof(void *) ? sizeof(void *) : _Alignof(VkWaveItem);
    void *mem = NULL;
    if (posix_memalign(&mem, align, (size_t)cap * sizeof(VkWaveItem)) != 0 || mem == NULL) return false;
    free(r->wave_scratch);
    r->wave_scratch = (VkWaveItem *)mem;
    r->wave_scratch_cap = cap;
    return true;
}

static void vk_destroy_vb(const BloodAndroidRenderer *r, BloodVkFrame *f) {
    if (f->vb_mem != VK_NULL_HANDLE) {
        if (f->vb_mapped != NULL) { r->vk.UnmapMemory(r->device, f->vb_mem); f->vb_mapped = NULL; }
        r->vk.FreeMemory(r->device, f->vb_mem, NULL);
        f->vb_mem = VK_NULL_HANDLE;
    }
    if (f->vb != VK_NULL_HANDLE) { r->vk.DestroyBuffer(r->device, f->vb, NULL); f->vb = VK_NULL_HANDLE; }
    f->vb_capacity = 0u;
}

// Prefer HOST_CACHED while keeping HOST_COHERENT so rotated-card CPU readback
// avoids uncached memory without requiring explicit flush/invalidate calls.
static uint32_t vk_pick_vb_memory_type(const VkPhysicalDeviceMemoryProperties *props, uint32_t type_bits) {
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cached = want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    uint32_t mt = UINT32_MAX;
    uint32_t mcount = props->memoryTypeCount < VK_MAX_MEMORY_TYPES ? props->memoryTypeCount : VK_MAX_MEMORY_TYPES;
    for (uint32_t i = 0u; i < mcount; i++) {
        if ((type_bits & (1u << i)) == 0u) continue;
        VkMemoryPropertyFlags flags = props->memoryTypes[i].propertyFlags;
        if ((flags & cached) == cached) return i;
        if (mt == UINT32_MAX && (flags & want) == want) mt = i;
    }
    return mt;
}

// Ensures the current frame slot's mapped indicator UBO can hold `needed` dynamic-offset slots
// and (re)writes binding 2 of that frame's glass descriptor set after any grow.
static bool vk_glass_ensure_ind_buf(BloodAndroidRenderer *r, uint32_t slot, uint32_t needed) {
    if (slot >= BLOOD_VK_FRAMES) return false;
    Glass *g = &r->glass;
    if (needed == 0u) needed = 1u;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t stride = vk_glass_ind_stride(r);
    if (g->ind_buf[slot] != VK_NULL_HANDLE && g->ind_mapped[slot] != NULL &&
        needed <= g->ind_cap[slot] && g->ind_stride == stride) {
        return true;
    }
    uint32_t cap = g->ind_cap[slot] == 0u ? 16u : g->ind_cap[slot];
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if (cap < needed || (size_t)cap > SIZE_MAX / (size_t)stride) return false;
    VkDeviceSize size = (VkDeviceSize)cap * (VkDeviceSize)stride;

    const VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer buf_tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateBuffer(r->device, &bci, NULL, &buf_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    VkBuffer buf = buf_tmp;

    VkMemoryRequirements req;
    r->vk.GetBufferMemoryRequirements(r->device, buf, &req);
    uint32_t mt = vk_pick_vb_memory_type(&r->mem_props, req.memoryTypeBits);
    if (mt == UINT32_MAX) { r->vk.DestroyBuffer(r->device, buf, NULL); return false; }

    const VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt };
    VkDeviceMemory mem_tmp = VK_NULL_HANDLE;
    rc = r->vk.AllocateMemory(r->device, &mai, NULL, &mem_tmp);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    VkDeviceMemory mem = mem_tmp;

    rc = r->vk.BindBufferMemory(r->device, buf, mem, 0u);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    void *mapped_tmp = NULL;
    rc = r->vk.MapMemory(r->device, mem, 0u, req.size, 0u, &mapped_tmp);
    if (rc != VK_SUCCESS || mapped_tmp == NULL) {
        if (rc == VK_SUCCESS && r->vk.UnmapMemory != NULL) r->vk.UnmapMemory(r->device, mem);
        else if (rc != VK_SUCCESS) vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    memset(mapped_tmp, 0, (size_t)req.size);

    vk_glass_destroy_ind(r, slot);
    g->ind_buf[slot] = buf;
    g->ind_mem[slot] = mem;
    g->ind_mapped[slot] = (VkGlassIndicator *)mapped_tmp;
    g->ind_cap[slot] = cap;
    g->ind_stride = stride;

    VkDescriptorBufferInfo info = { .buffer = buf, .offset = 0u, .range = (VkDeviceSize)sizeof(VkGlassIndicator) };
    VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = g->glass_sets[slot], .dstBinding = 2u, .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &info };
    r->vk.UpdateDescriptorSets(r->device, 1u, &write, 0u, NULL);
    return true;
}

// Copies one glass item's indicator lanes into its mapped dynamic UBO slot: absent items write the
// neutral defaults (activity 1, rimThickness 0.5, rimSmoothing 1.5, ambientRim 0, presence 0).
static void vk_pack_glass_indicator(const VkGlassItem *item, VkGlassIndicator *out) {
    out->ind[0] = 1.0f; out->ind[1] = 0.5f; out->ind[2] = 1.5f; out->ind[3] = 0.0f;
    out->flags[0] = 0.0f; out->flags[1] = 0.0f; out->flags[2] = 0.0f; out->flags[3] = 0.0f;
    if (item != NULL && item->has_ind) {
        memcpy(out->ind, item->ind, sizeof(out->ind));
        out->flags[0] = 1.0f;
    }
}

// Ensures the current frame slot's mapped shape-list UBO can hold `needed` dynamic-offset slots
// and (re)writes binding 3 of that frame's glass descriptor set after any grow.
static bool vk_glass_ensure_shape_buf(BloodAndroidRenderer *r, uint32_t slot, uint32_t needed) {
    if (slot >= BLOOD_VK_FRAMES) return false;
    Glass *g = &r->glass;
    if (needed == 0u) needed = 1u;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t stride = vk_glass_shape_stride(r);
    if (g->shape_buf[slot] != VK_NULL_HANDLE && g->shape_mapped[slot] != NULL &&
        needed <= g->shape_cap[slot] && g->shape_stride == stride) {
        return true;
    }
    uint32_t cap = g->shape_cap[slot] == 0u ? 16u : g->shape_cap[slot];
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if (cap < needed || (size_t)cap > SIZE_MAX / (size_t)stride) return false;
    VkDeviceSize size = (VkDeviceSize)cap * (VkDeviceSize)stride;

    const VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer buf_tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateBuffer(r->device, &bci, NULL, &buf_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    VkBuffer buf = buf_tmp;

    VkMemoryRequirements req;
    r->vk.GetBufferMemoryRequirements(r->device, buf, &req);
    uint32_t mt = vk_pick_vb_memory_type(&r->mem_props, req.memoryTypeBits);
    if (mt == UINT32_MAX) { r->vk.DestroyBuffer(r->device, buf, NULL); return false; }

    const VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt };
    VkDeviceMemory mem_tmp = VK_NULL_HANDLE;
    rc = r->vk.AllocateMemory(r->device, &mai, NULL, &mem_tmp);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    VkDeviceMemory mem = mem_tmp;

    rc = r->vk.BindBufferMemory(r->device, buf, mem, 0u);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    void *mapped_tmp = NULL;
    rc = r->vk.MapMemory(r->device, mem, 0u, req.size, 0u, &mapped_tmp);
    if (rc != VK_SUCCESS || mapped_tmp == NULL) {
        if (rc == VK_SUCCESS && r->vk.UnmapMemory != NULL) r->vk.UnmapMemory(r->device, mem);
        else if (rc != VK_SUCCESS) vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    memset(mapped_tmp, 0, (size_t)req.size);

    vk_glass_destroy_shapes(r, slot);
    g->shape_buf[slot] = buf;
    g->shape_mem[slot] = mem;
    g->shape_mapped[slot] = (VkGlassShapesUbo *)mapped_tmp;
    g->shape_cap[slot] = cap;
    g->shape_stride = stride;

    VkDescriptorBufferInfo info = { .buffer = buf, .offset = 0u, .range = (VkDeviceSize)sizeof(VkGlassShapesUbo) };
    VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = g->glass_sets[slot], .dstBinding = 3u, .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &info };
    r->vk.UpdateDescriptorSets(r->device, 1u, &write, 0u, NULL);
    return true;
}

// Copies one glass item's up to four shape records into its mapped dynamic UBO slot; absent
// items write an all-zero slot (pc.flags bit 3 stays clear so the shader ignores it).
static void vk_pack_glass_shapes(const VkGlassItem *item, VkGlassShapesUbo *out) {
    memset(out, 0, sizeof(*out));
    if (item == NULL || item->shape_count == 0u) return;
    uint32_t n = item->shape_count < 4u ? item->shape_count : 4u;
    for (uint32_t i = 0u; i < n; i++) {
        memcpy(out->shapes[i].rect, item->shapes[i].rect, sizeof(out->shapes[i].rect));
        memcpy(out->shapes[i].clip, item->shapes[i].clip, sizeof(out->shapes[i].clip));
    }
}

static uint32_t vk_pagefx_wave_stride(const BloodAndroidRenderer *r) {
    return vk_glass_dyn_stride(r, (uint32_t)sizeof(VkWaveUbo));
}

// Ensures the current frame slot's mapped wave UBO can hold `needed` dynamic-aligned slots and
// (re)writes binding 0 of that frame's wave descriptor set after any grow.
static bool vk_pagefx_ensure_wave_buf(BloodAndroidRenderer *r, uint32_t slot, uint32_t needed) {
    if (slot >= BLOOD_VK_FRAMES) return false;
    PageFx *p = &r->pagefx;
    if (needed == 0u) needed = 1u;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t stride = vk_pagefx_wave_stride(r);
    if (p->wave_buf[slot] != VK_NULL_HANDLE && p->wave_mapped[slot] != NULL &&
        needed <= p->wave_cap[slot] && p->wave_stride == stride) {
        return true;
    }
    uint32_t cap = p->wave_cap[slot] == 0u ? 16u : p->wave_cap[slot];
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;
    if (cap < needed || (size_t)cap > SIZE_MAX / (size_t)stride) return false;
    VkDeviceSize size = (VkDeviceSize)cap * (VkDeviceSize)stride;

    const VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer buf_tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateBuffer(r->device, &bci, NULL, &buf_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    VkBuffer buf = buf_tmp;

    VkMemoryRequirements req;
    r->vk.GetBufferMemoryRequirements(r->device, buf, &req);
    uint32_t mt = vk_pick_vb_memory_type(&r->mem_props, req.memoryTypeBits);
    if (mt == UINT32_MAX) { r->vk.DestroyBuffer(r->device, buf, NULL); return false; }

    const VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt };
    VkDeviceMemory mem_tmp = VK_NULL_HANDLE;
    rc = r->vk.AllocateMemory(r->device, &mai, NULL, &mem_tmp);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    VkDeviceMemory mem = mem_tmp;

    rc = r->vk.BindBufferMemory(r->device, buf, mem, 0u);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    void *mapped_tmp = NULL;
    rc = r->vk.MapMemory(r->device, mem, 0u, req.size, 0u, &mapped_tmp);
    if (rc != VK_SUCCESS || mapped_tmp == NULL) {
        if (rc == VK_SUCCESS && r->vk.UnmapMemory != NULL) r->vk.UnmapMemory(r->device, mem);
        else if (rc != VK_SUCCESS) vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    memset(mapped_tmp, 0, (size_t)req.size);

    vk_pagefx_destroy_wave_buf(r, slot);
    p->wave_buf[slot] = buf;
    p->wave_mem[slot] = mem;
    p->wave_mapped[slot] = (VkWaveUbo *)mapped_tmp;
    p->wave_cap[slot] = cap;
    p->wave_stride = stride;

    VkDescriptorBufferInfo info = { .buffer = buf, .offset = 0u, .range = (VkDeviceSize)sizeof(VkWaveUbo) };
    VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = p->wave_sets[slot], .dstBinding = 0u, .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &info };
    r->vk.UpdateDescriptorSets(r->device, 1u, &write, 0u, NULL);
    return true;
}

static bool vk_ensure_vb(BloodAndroidRenderer *r, BloodVkFrame *f, uint32_t needed) {
    uint32_t pixels = r->images ? r->images->bytes : 0;
    if (needed == 0 || (needed <= f->vb_capacity && pixels <= f->pixel_capacity)) return true;
    uint32_t prefix = f->pixel_capacity ? f->pixel_capacity : 16;
    while (prefix < pixels) prefix *= 2;
    if (needed > BLOOD_VK_MAX_QUADS) return false;
    uint32_t cap = f->vb_capacity == 0u ? BLOOD_VK_INITIAL_QUADS : f->vb_capacity;
    while (cap < needed) cap = cap > BLOOD_VK_MAX_QUADS / 2u ? BLOOD_VK_MAX_QUADS : cap * 2u;

    const VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = prefix + (VkDeviceSize)cap * sizeof(VkQuadGpu), .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer buf_tmp = VK_NULL_HANDLE;
    VkResult rc = r->vk.CreateBuffer(r->device, &bci, NULL, &buf_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    VkBuffer buf = buf_tmp;

    VkMemoryRequirements req;
    r->vk.GetBufferMemoryRequirements(r->device, buf, &req);
    uint32_t mt = vk_pick_vb_memory_type(&r->mem_props, req.memoryTypeBits);
    if (mt == UINT32_MAX) { r->vk.DestroyBuffer(r->device, buf, NULL); return false; }

    const VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = mt };
    VkDeviceMemory mem_tmp = VK_NULL_HANDLE;
    rc = r->vk.AllocateMemory(r->device, &mai, NULL, &mem_tmp);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); r->vk.DestroyBuffer(r->device, buf, NULL); return false; }
    VkDeviceMemory mem = mem_tmp;

    rc = r->vk.BindBufferMemory(r->device, buf, mem, 0u);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); r->vk.FreeMemory(r->device, mem, NULL); r->vk.DestroyBuffer(r->device, buf, NULL); return false; }

    void *mapped_tmp = NULL;
    rc = r->vk.MapMemory(r->device, mem, 0u, bci.size, 0u, &mapped_tmp);
    if (rc != VK_SUCCESS || mapped_tmp == NULL) {
        if (rc == VK_SUCCESS) r->vk.UnmapMemory(r->device, mem);
        else vk_note_err(r, rc);
        r->vk.FreeMemory(r->device, mem, NULL);
        r->vk.DestroyBuffer(r->device, buf, NULL);
        return false;
    }
    vk_destroy_vb(r, f);
    f->vb = buf; f->vb_mem = mem; f->vb_mapped = mapped_tmp; f->vb_capacity = cap;
    f->pixel_capacity = prefix;
    f->generation = 0;
    VkDescriptorBufferInfo info = { .buffer = buf, .range = prefix };
    VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = f->pixel_set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &info };
    r->vk.UpdateDescriptorSets(r->device, 1, &write, 0, NULL);
    return true;
}

// The fence protects both the packed RGBA8 prefix and the instance data that
// follows it. A fresh renderer or buffer starts with no uploaded generation.
static void vk_upload_images(BloodVkFrame *f, const AndroidImages *images) {
    if (!images || f->generation == images->generation) return;
    uint32_t offset = 0;
    for (uint32_t i = 0; i < ANDROID_IMAGE_SLOTS; i++) {
        AndroidImage image = images->slots[i];
        if (!image.rgba) continue;
        f->offsets[i] = offset / 4;
        memcpy((uint8_t *)f->vb_mapped + offset, image.rgba, android_image_bytes(image));
        offset += android_image_bytes(image);
    }
    f->generation = images->generation;
}

enum { RECT, TRIANGLE, IMAGE, STROKE, DRAW_TYPES };
typedef struct VkDraws {
    CardMarkers cards;
    uint32_t first[DRAW_TYPES];
    uint32_t counts[DRAW_TYPES][BLOOD_VK_TEXT_BUCKETS];
    uint8_t glass_band[BLOOD_VK_TEXT_BUCKETS];
    float glass_blur[BLOOD_VK_TEXT_BUCKETS];
    VkGlassItem *glass;
    uint32_t glass_count;
    uint8_t gather_band[BLOOD_VK_TEXT_BUCKETS];
    VkGatherItem *gather;
    uint32_t gather_count;
    uint8_t wave_band[BLOOD_VK_TEXT_BUCKETS];
    VkWaveItem *wave;
    uint32_t wave_count;
} VkDraws;

// Additional kinds use the existing instance layout. Only the vertex shader
// interprets rect as two vertices for triangles, or control points for strokes.
enum { VK_TRI = 100, VK_IMAGE = 101, VK_STROKE = 102 };

static void vk_set_clip(VkQuadGpu *g, const ClipRect *clips, uint32_t ix) {
    if (ix == UI_NO_CLIP) return;
    memcpy(g->clip, &clips[ix].rect, sizeof(g->clip));
    memcpy(g->clip_radii, &clips[ix].radii, sizeof(g->clip_radii));
}

static uint32_t vk_pack_scene(BloodAndroidRenderer *r, BloodVkFrame *f, VkDraws *draws,
    const QuadInst *q, uint32_t nq, const TriInst *tri, uint32_t nt, const ImageInst *images,
    uint32_t nm, const StrokeInst *lines, uint32_t nl, const ClipRect *clips, uint32_t nc) {
    VkQuadGpu *dst = (VkQuadGpu *)((uint8_t *)f->vb_mapped + f->pixel_capacity);
    uint32_t base, ov;
    void *scratch = r->quad_scratch;
    ui_partition_quads_banded(q, nq, nc, scratch, nq, &base, NULL, NULL, &ov, NULL, NULL);
    draws->glass = r->glass_scratch;
    draws->glass_count = 0u;
    draws->gather = r->gather_scratch;
    draws->gather_count = 0u;
    memset(draws->gather_band, 0, sizeof(draws->gather_band));
    draws->wave = r->wave_scratch;
    draws->wave_count = 0u;
    memset(draws->wave_band, 0, sizeof(draws->wave_band));
    uint32_t n = vk_unpack_quads_ex(dst, scratch, base + ov, clips, nc, draws->counts[RECT], &draws->cards,
        draws->glass, r->glass_scratch_cap, &draws->glass_count, draws->glass_band, draws->glass_blur,
        draws->gather, r->gather_scratch_cap, &draws->gather_count, draws->gather_band,
        draws->wave, r->wave_scratch_cap, &draws->wave_count, draws->wave_band);
    for (uint32_t mi = 0u; mi < draws->cards.count; mi++) {
        const QuadInst *mk = &draws->cards.items[mi];
        if (mk->kind == VK_CARD_STRETCH && (mk->flags & UI_FLAG_CLIP_INDEX) != 0u) {
            uint32_t ci = mk->flags >> 16u;
            if (clips != NULL && ci < nc) draws->cards.clips[mi] = clips[ci];
        }
    }
    draws->first[TRIANGLE] = n;
    ui_partition_tris_banded(tri, nt, nc, scratch, nt, &base, NULL, NULL, &ov, NULL, NULL);
    const TriInst *tris = scratch;
    for (uint32_t i = 0; i < base + ov; i++) {
        const TriInst *t = &tris[i];
        VkQuadGpu *g = &dst[n++];
        *g = (VkQuadGpu){ .meta = { VK_TRI }, .rect = { t->a[0], t->a[1], t->b[0], t->b[1] },
                          .radii = { t->c[0], t->c[1] } };
        vk_unpack_f16x4(g->fill, &t->ink_a);
        vk_unpack_f16x4(g->second_ink, &t->ink_b);
        vk_unpack_f16x4(g->shadow, &t->ink_c);
        vk_set_clip(g, clips, t->meta[0]);
        draws->counts[TRIANGLE][(i < base ? 0 : 256) + ui_tri_band(t)]++;
    }
    draws->first[IMAGE] = n;
    ui_partition_images_banded(images, nm, nc, scratch, nm, &base, NULL, NULL, &ov, NULL, NULL);
    const ImageInst *sorted = scratch;
    for (uint32_t i = 0; i < base + ov; i++) {
        const ImageInst *m = &sorted[i];
        if (!r->images || !m->image || m->image > ANDROID_IMAGE_SLOTS) continue;
        uint32_t ix = m->image - 1;
        AndroidImage image = r->images->slots[ix];
        if (!image.rgba) continue;
        VkQuadGpu *g = &dst[n++];
        *g = (VkQuadGpu){ .meta = { VK_IMAGE, f->offsets[ix] }, .border = { image.width, image.height } };
        memcpy(g->rect, &m->rect, sizeof(g->rect));
        memcpy(g->radii, &m->uv, sizeof(g->radii));
        vk_unpack_f16x4(g->fill, &m->tint);
        if (m->flags & UI_FLAG_CLIP_INDEX) vk_set_clip(g, clips, m->flags >> 16);
        else memcpy(g->clip, &m->clip, sizeof(g->clip));
        draws->counts[IMAGE][(i < base ? 0 : 256) + ui_draw_band(m->flags)]++;
    }
    draws->first[STROKE] = n;
    ui_partition_strokes_banded(lines, nl, nc, scratch, nl, &base, NULL, NULL, &ov, NULL, NULL);
    const StrokeInst *strokes = scratch;
    for (uint32_t i = 0; i < base + ov; i++) {
        const StrokeInst *line = &strokes[i];
        VkQuadGpu *g = &dst[n++];
        *g = (VkQuadGpu){ .meta = { VK_STROKE, line->meta[2] }, .shadow = { line->meta[1], line->meta[3] } };
        memcpy(g->rect, &line->ctrl, sizeof(g->rect));
        memcpy(g->radii, &line->end_w, sizeof(g->radii));
        vk_unpack_f16x4(g->border, &line->arc);
        vk_unpack_f16x4(g->fill, &line->ink);
        vk_set_clip(g, clips, line->meta[0]);
        draws->counts[STROKE][(i < base ? 0 : 256) + ui_stroke_band(line)]++;
    }
    return n;
}

typedef struct CardRange {
    uint32_t slot, first, last;
    VkExtent2D size;
    CardPose pose;
} CardRange;

typedef struct CardCand {
    uint32_t marker_ix, slot, first, last;
    bool is_stretch;
    float alpha, origin[2];
    float box[4], data[4];
    VkExtent2D size;
    uint64_t key;
} CardCand;

typedef struct CardTextSnap {
    uint32_t first, last;
    float dx, dy;
} CardTextSnap;

// Snap an axis-aligned card origin (in dp) down to an integer physical pixel.
// Rejects non-finite values and coordinates past 2^24 px where float32 stops
// representing every integer pixel.
static bool card_snap_origin(float bx, float by, float s, float *sx_out, float *sy_out) {
    if (!isfinite(bx) || !isfinite(by) || !(isfinite(s) && s > 0.0f)) return false;
    double ds = (double)s;
    double x0 = floor((double)bx * ds);
    double y0 = floor((double)by * ds);
    if (!isfinite(x0) || !isfinite(y0) ||
        fabs(x0) > 16777216.0 || fabs(y0) > 16777216.0) {
        return false;
    }
    double sx_d = x0 / ds;
    double sy_d = y0 / ds;
    if (!(fabs(sx_d) <= (double)FLT_MAX) || !(fabs(sy_d) <= (double)FLT_MAX)) {
        return false;
    }
    *sx_out = (float)sx_d;
    *sy_out = (float)sy_d;
    return true;
}

// Axis-aligned VK_CARD_ROTATE (angle == 0) snaps its offscreen origin and
// padded extent to integer physical pixels so every texel maps 1:1 to a
// screen pixel under the linear card sampler, avoiding bilinear blur on
// group_opacity handoff to direct draw.
static bool card_snap_bounds(const float box[4], float s, float pad,
    float *ox_out, float *oy_out, float *w_out, float *h_out) {
    if (!vk_finite4(box) || !(box[2] > 0.0f) || !(box[3] > 0.0f) ||
        !(isfinite(s) && s > 0.0f) || !(isfinite(pad) && pad >= 0.0f)) {
        return false;
    }
    double ds = (double)s;
    double dp = (double)pad;
    double x0 = floor((double)box[0] * ds);
    double y0 = floor((double)box[1] * ds);
    double x1 = ceil(((double)box[0] + (double)box[2]) * ds);
    double y1 = ceil(((double)box[1] + (double)box[3]) * ds);
    double ox_px = x0 - dp;
    double oy_px = y0 - dp;
    double w = (x1 - x0) + 2.0 * dp;
    double h = (y1 - y0) + 2.0 * dp;
    if (!isfinite(x0) || !isfinite(y0) ||
        !isfinite(ox_px) || !isfinite(oy_px) || !isfinite(w) || !isfinite(h)) {
        return false;
    }
    if (fabs(x0) > 16777216.0 || fabs(y0) > 16777216.0 ||
        fabs(ox_px) > 16777216.0 || fabs(oy_px) > 16777216.0) {
        return false;
    }
    if (!(w >= 1.0 && w <= (double)VK_CARD_MAX_PIXELS) ||
        !(h >= 1.0 && h <= (double)VK_CARD_MAX_PIXELS)) {
        return false;
    }
    double ox_d = ox_px / ds;
    double oy_d = oy_px / ds;
    if (!(fabs(x0 / ds) <= (double)FLT_MAX) || !(fabs(y0 / ds) <= (double)FLT_MAX) ||
        !(fabs(ox_d) <= (double)FLT_MAX) || !(fabs(oy_d) <= (double)FLT_MAX) ||
        !(fabs(w / ds) <= (double)FLT_MAX) || !(fabs(h / ds) <= (double)FLT_MAX)) {
        return false;
    }
    *ox_out = (float)ox_d;
    *oy_out = (float)oy_d;
    *w_out = (float)w;
    *h_out = (float)h;
    return true;
}

static uint64_t card_hash(uint64_t h, const void *bytes, size_t n) {
    const unsigned char *p = bytes;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * UINT64_C(1099511628211);
    return h;
}

// Remove translation from both the draw and its key. Quantize local
// coordinates to ignore roundoff from subtracting the card's world origin.
static void card_point(float p[2], float x, float y) {
    p[0] = roundf((p[0] - x) * 1024) / 1024;
    p[1] = roundf((p[1] - y) * 1024) / 1024;
}

static uint32_t card_grow_dim(uint32_t cur, uint32_t need, uint32_t limit) {
    uint32_t want = need > cur ? need : cur;
    if (cur > 0u && need > cur && cur <= VK_CARD_MAX_PIXELS) {
        uint32_t grown = cur + cur / 2u;
        if (grown > want) want = grown;
    }
    return want > limit ? limit : want;
}

// When an offscreen group-opacity card cannot be allocated or exceeds device
// limits, scale the already-unpacked premultiplied draws in [first, last] so
// the subtree falls back to per-primitive alpha instead of popping to opaque.
static void card_scale_fallback_alpha(const BloodVkFrame *f, const VkDraws *draws,
    const BloodVkTextFramePrep *text, uint32_t first, uint32_t last, float alpha) {
    if (!(alpha < 1.0f)) return;
    VkQuadGpu *q = (VkQuadGpu *)((uint8_t *)f->vb_mapped + f->pixel_capacity);
    uint32_t idx[DRAW_TYPES], t = 0;
    memcpy(idx, draws->first, sizeof(idx));
    for (uint32_t b = 0; b <= last; b++) {
        for (uint32_t type = 0; type < DRAW_TYPES; type++) {
            uint32_t n = draws->counts[type][b];
            if (b >= first && n) {
                for (uint32_t i = idx[type]; i < idx[type] + n; i++) {
                    VkQuadGpu *g = &q[i];
                    for (uint32_t k = 0; k < 4u; k++) g->fill[k] *= alpha;
                    if (type == RECT) {
                        for (uint32_t k = 0; k < 4u; k++) g->second_ink[k] *= alpha;
                        if (g->meta[0] == 0u) g->shadow[3] *= alpha;
                        else if (g->meta[0] == 5u) g->shadow[1] *= alpha;
                    } else if (type == TRIANGLE) {
                        for (uint32_t k = 0; k < 4u; k++) {
                            g->second_ink[k] *= alpha;
                            g->shadow[k] *= alpha;
                        }
                    }
                }
            }
            idx[type] += n;
        }
        uint32_t end = t + text->band_counts[b];
        if (b >= first) {
            for (uint32_t i = t; i < end; i++) {
                for (uint32_t k = 0; k < 4u; k++) text->vertices[i].color[k] *= alpha;
            }
        }
        t = end;
    }
}

static uint64_t card_marker_key(const QuadInst *m) {
    uint64_t r_bits = 0u, s_bits = 0u;
    memcpy(&r_bits, &m->radii, sizeof(r_bits));
    memcpy(&s_bits, &m->shadow, sizeof(s_bits));
    uint64_t tag = ((uint64_t)m->kind << 1u) | ((m->flags & UI_FLAG_OVERLAY) ? 1u : 0u);
    uint64_t k = r_bits ^ (s_bits * UINT64_C(0x9e3779b97f4a7c15)) ^ (tag * UINT64_C(0xbf58476d1ce4e5b9));
    return k ? k : 1u;
}

static uint64_t card_other_pixels(const Card *c, uint32_t skip) {
    uint64_t total = 0u;
    for (uint32_t i = 0u; i < VK_MAX_CARDS; i++) {
        if (i == skip || !c->slots[i].image) continue;
        uint64_t px = (uint64_t)c->slots[i].size.width * (uint64_t)c->slots[i].size.height;
        if (px > UINT64_MAX - total) return UINT64_MAX;
        total += px;
    }
    return total;
}

static bool card_wait_other_frame(BloodAndroidRenderer *r, bool *waited, bool *failed) {
    if (*failed) return false;
    if (*waited) return true;
    // The preceding frame may still sample card textures being freed or resized.
    VkFence fence = r->frames[(r->frame_index + 1u) % BLOOD_VK_FRAMES].in_flight;
    VkResult rc = r->vk.WaitForFences(r->device, 1u, &fence, VK_TRUE, UINT64_MAX);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        *failed = true;
        return false;
    }
    *waited = true;
    return true;
}

static uint64_t card_localize_and_hash(const BloodVkFrame *f, const VkDraws *draws,
    const BloodVkTextFramePrep *text, float s, VkExtent2D size,
    uint32_t first, uint32_t last, float x, float y) {
    uint64_t hash = card_hash(UINT64_C(14695981039346656037), &s, sizeof(s));
    hash = card_hash(hash, &size, sizeof(size));
    VkQuadGpu *q = (VkQuadGpu *)((uint8_t *)f->vb_mapped + f->pixel_capacity);
    uint32_t idx[DRAW_TYPES], t = 0u;
    memcpy(idx, draws->first, sizeof(idx));
    for (uint32_t b = 0u; b <= last; b++) {
        for (uint32_t type = 0u; type < DRAW_TYPES; type++) {
            uint32_t n = draws->counts[type][b];
            if (b >= first && n) {
                hash = card_hash(hash, &n, sizeof(n));
                if (type == IMAGE) hash = card_hash(hash, &f->generation, sizeof(f->generation));
                for (uint32_t i = idx[type]; i < idx[type] + n; i++) {
                    VkQuadGpu *g = &q[i];
                    card_point(g->rect, x, y);
                    if (type == TRIANGLE || (type == STROKE && g->shadow[1] != 2.0f)) {
                        card_point(g->rect + 2, x, y);
                        card_point(g->radii, x, y);
                    }
                    if (g->clip[2] > 0) card_point(g->clip, x, y);
                    hash = card_hash(hash, g, sizeof(*g));
                }
            }
            idx[type] += n;
        }
        uint32_t end = t + text->band_counts[b];
        if (b >= first) {
            for (uint32_t i = t; i < end; i++) {
                VkTextQuadGpu *g = &text->vertices[i];
                card_point(g->rect, x, y);
                if (g->clip[2] > 0) card_point(g->clip, x, y);
                if (g->fade[0] > 0) g->fade[1] = roundf((g->fade[1] - y) * 1024) / 1024;
                // Atlas slots can be reused after a reset. New glyphs elsewhere
                // in the same atlas leave the card's pixels unchanged.
                uint64_t generation = g->color[3] < 0 ? text->color_generation : text->mask_generation;
                hash = card_hash(hash, &generation, sizeof(generation));
                hash = card_hash(hash, g, sizeof(*g));
            }
        }
        t = end;
    }
    return hash | 1u;
}

static uint32_t card_prepare_all(BloodAndroidRenderer *r, const BloodVkFrame *f, VkDraws *draws,
    const BloodVkTextFramePrep *text, float s, CardRange ranges[VK_MAX_CARDS]) {
    Card *c = &r->card;
    // Reset pending to last submitted content so a prior failed submit cannot leak forward.
    for (uint32_t i = 0u; i < VK_MAX_CARDS; i++) {
        c->slots[i].pending = c->slots[i].content;
    }
    if (draws->cards.has_overflow) {
        uint32_t b = 0u;
        while (b < BLOOD_VK_TEXT_BUCKETS) {
            float a = draws->cards.overflow_alpha[b];
            if (!(a < 1.0f)) { b++; continue; }
            uint32_t end = b;
            while (end + 1u < BLOOD_VK_TEXT_BUCKETS && draws->cards.overflow_alpha[end + 1u] == a) {
                end++;
            }
            card_scale_fallback_alpha(f, draws, text, b, end, a);
            b = end + 1u;
        }
    }
    uint32_t max_w = r->max_image_dim_2d < r->max_fb_width ? r->max_image_dim_2d : r->max_fb_width;
    uint32_t max_h = r->max_image_dim_2d < r->max_fb_height ? r->max_image_dim_2d : r->max_fb_height;
    // Capping at 2^24 keeps (float)max_w/max_h exact so the cast below cannot overflow.
    if (max_w > VK_CARD_MAX_PIXELS) max_w = VK_CARD_MAX_PIXELS;
    if (max_h > VK_CARD_MAX_PIXELS) max_h = VK_CARD_MAX_PIXELS;

    CardCand cand[VK_MAX_CARDS];
    uint32_t cand_n = 0u;
    uint32_t mcount = draws->cards.count < VK_MAX_CARDS ? draws->cards.count : VK_MAX_CARDS;
    for (uint32_t mi = 0u; mi < mcount; mi++) {
        const QuadInst *marker = &draws->cards.items[mi];
        if (marker->kind != VK_CARD_ROTATE && marker->kind != VK_CARD_STRETCH) continue;
        bool is_stretch = marker->kind == VK_CARD_STRETCH;
        uint32_t first = 0u, last = 0u;
        if (!card_marker_bands(marker, &first, &last)) continue;
        float alpha = is_stretch ? 1.0f : card_marker_alpha(marker);
        float box[4], data[4];
        memcpy(box, &marker->rect, sizeof(box));
        memcpy(data, &marker->clip, sizeof(data));
        if (!vk_finite4(box) || !vk_finite4(data) || !(box[2] > 0.0f) || !(box[3] > 0.0f) ||
            !(isfinite(s) && s > 0.0f)) {
            if (!is_stretch && alpha < 1.0f) card_scale_fallback_alpha(f, draws, text, first, last, alpha);
            continue;
        }
        bool overlaps = false;
        for (uint32_t j = 0u; j < cand_n; j++) {
            if (first <= cand[j].last && last >= cand[j].first) { overlaps = true; break; }
        }
        if (overlaps) {
            if (!is_stretch && alpha < 1.0f) card_scale_fallback_alpha(f, draws, text, first, last, alpha);
            continue;
        }
        float pad = is_stretch ? 0.0f : 2.0f;
        if (!is_stretch) {
            // Match quad.vert's full shadow support, plus a transparent filter gutter.
            VkQuadGpu *q = (VkQuadGpu *)((uint8_t *)f->vb_mapped + f->pixel_capacity);
            uint32_t at = 0u;
            for (uint32_t b = 0u; b <= last; b++) {
                uint32_t end = at + draws->counts[RECT][b];
                if (b >= first) {
                    for (uint32_t i = at; i < end; i++) {
                        float *sh = q[i].shadow;
                        if (sh[0] > 0 && sh[3] > 0) {
                            pad = fmaxf(pad, sh[0] * 2.4f + fabsf(sh[1]) + fmaxf(sh[2], 0) + 3);
                        }
                    }
                }
                at = end;
            }
            pad = ceilf(pad * s) + 2;
        }
        float ox = 0.0f, oy = 0.0f, w = 0.0f, h = 0.0f;
        if (!is_stretch && data[0] == 0.0f) {
            if (!card_snap_bounds(box, s, pad, &ox, &oy, &w, &h)) {
                if (alpha < 1.0f) card_scale_fallback_alpha(f, draws, text, first, last, alpha);
                continue;
            }
        } else {
            w = ceilf(box[2] * s) + 2 * pad;
            h = ceilf(box[3] * s) + 2 * pad;
            ox = box[0] - pad / s;
            oy = box[1] - pad / s;
        }
        if (!(w >= 1.0f && w <= (float)max_w) || !(h >= 1.0f && h <= (float)max_h)) {
            if (!is_stretch && alpha < 1.0f) card_scale_fallback_alpha(f, draws, text, first, last, alpha);
            continue;
        }
        uint32_t uw = (uint32_t)w, uh = (uint32_t)h;
        if ((uint64_t)uw * (uint64_t)uh > VK_CARD_MAX_PIXELS) {
            if (!is_stretch && alpha < 1.0f) card_scale_fallback_alpha(f, draws, text, first, last, alpha);
            continue;
        }
        CardCand *cc = &cand[cand_n++];
        *cc = (CardCand){
            .marker_ix = mi, .slot = UINT32_MAX, .first = first, .last = last,
            .is_stretch = is_stretch, .alpha = alpha, .origin = { ox, oy },
            .size = { uw, uh }, .key = card_marker_key(marker),
        };
        memcpy(cc->box, box, sizeof(box));
        memcpy(cc->data, data, sizeof(data));
    }

    // Stable slot matching: (1) exact key, (2) smallest fitting texture, (3) empty, (4) remaining.
    bool slot_used[VK_MAX_CARDS] = {0};
    for (uint32_t ci = 0u; ci < cand_n; ci++) {
        for (uint32_t si = 0u; si < VK_MAX_CARDS; si++) {
            if (!slot_used[si] && c->slots[si].image && c->slots[si].key == cand[ci].key) {
                cand[ci].slot = si;
                slot_used[si] = true;
                break;
            }
        }
    }
    for (uint32_t ci = 0u; ci < cand_n; ci++) {
        if (cand[ci].slot != UINT32_MAX) continue;
        uint32_t best = UINT32_MAX;
        uint64_t best_px = UINT64_MAX;
        for (uint32_t si = 0u; si < VK_MAX_CARDS; si++) {
            if (slot_used[si] || !c->slots[si].image) continue;
            if (c->slots[si].size.width >= cand[ci].size.width &&
                c->slots[si].size.height >= cand[ci].size.height) {
                uint64_t px = (uint64_t)c->slots[si].size.width * (uint64_t)c->slots[si].size.height;
                if (best == UINT32_MAX || px < best_px) { best = si; best_px = px; }
            }
        }
        if (best != UINT32_MAX) { cand[ci].slot = best; slot_used[best] = true; }
    }
    for (uint32_t ci = 0u; ci < cand_n; ci++) {
        if (cand[ci].slot != UINT32_MAX) continue;
        for (uint32_t si = 0u; si < VK_MAX_CARDS; si++) {
            if (!slot_used[si] && !c->slots[si].image) {
                cand[ci].slot = si;
                slot_used[si] = true;
                break;
            }
        }
    }
    for (uint32_t ci = 0u; ci < cand_n; ci++) {
        if (cand[ci].slot != UINT32_MAX) continue;
        for (uint32_t si = 0u; si < VK_MAX_CARDS; si++) {
            if (!slot_used[si]) {
                cand[ci].slot = si;
                slot_used[si] = true;
                break;
            }
        }
    }

    // Free unused slot textures first so their pixels return to the aggregate budget.
    bool waited = false, fence_failed = false;
    for (uint32_t si = 0u; si < VK_MAX_CARDS; si++) {
        if (slot_used[si] || !c->slots[si].image) continue;
        if (!card_wait_other_frame(r, &waited, &fence_failed)) break;
        card_free_slot(r, si);
    }

    uint32_t out_n = 0u;
    for (uint32_t ci = 0u; ci < cand_n; ci++) {
        const CardCand *cc = &cand[ci];
        uint32_t si = cc->slot;
        CardSlot *cs = &c->slots[si];
        VkExtent2D size = cc->size;
        uint64_t other_px = card_other_pixels(c, si);
        uint64_t budget = other_px < VK_CARD_MAX_PIXELS ? ((uint64_t)VK_CARD_MAX_PIXELS - other_px) : 0u;
        uint64_t need_px = (uint64_t)size.width * (uint64_t)size.height;
        if (need_px > budget) {
            if (!cc->is_stretch && cc->alpha < 1.0f) {
                card_scale_fallback_alpha(f, draws, text, cc->first, cc->last, cc->alpha);
            }
            continue;
        }
        VkExtent2D alloc = size;
        if (cs->image && (size.width > cs->size.width || size.height > cs->size.height)) {
            uint32_t gw = card_grow_dim(cs->size.width, size.width, max_w);
            uint32_t gh = card_grow_dim(cs->size.height, size.height, max_h);
            if ((uint64_t)gw * (uint64_t)gh <= budget) {
                alloc = (VkExtent2D){ gw, gh };
            } else {
                uint32_t kw = size.width > cs->size.width ? size.width : cs->size.width;
                uint32_t kh = size.height > cs->size.height ? size.height : cs->size.height;
                if (kw <= max_w && kh <= max_h && (uint64_t)kw * (uint64_t)kh <= budget) {
                    alloc = (VkExtent2D){ kw, kh };
                }
            }
            if (!card_wait_other_frame(r, &waited, &fence_failed)) {
                if (!cc->is_stretch && cc->alpha < 1.0f) {
                    card_scale_fallback_alpha(f, draws, text, cc->first, cc->last, cc->alpha);
                }
                continue;
            }
            card_free_slot(r, si);
        } else if (cs->image && (uint64_t)cs->size.width * (uint64_t)cs->size.height > budget) {
            if (!cc->is_stretch && cc->alpha < 1.0f) {
                card_scale_fallback_alpha(f, draws, text, cc->first, cc->last, cc->alpha);
            }
            continue;
        }
        if (!cs->image) {
            if (r->device_lost || (!card_create(r, si, alloc) &&
                (r->device_lost || (alloc.width == size.width && alloc.height == size.height) ||
                 !card_create(r, si, size)))) {
                if (!cc->is_stretch && cc->alpha < 1.0f) {
                    card_scale_fallback_alpha(f, draws, text, cc->first, cc->last, cc->alpha);
                }
                continue;
            }
        }
        cs->key = cc->key;
        CardRange *range = &ranges[out_n++];
        range->slot = si;
        range->first = cc->first;
        range->last = cc->last;
        range->size = size;
        float x = cc->origin[0], y = cc->origin[1];
        if (cc->is_stretch) {
            range->pose = (CardPose){
                .rect = { cc->box[0], cc->box[1], cc->box[2], cc->box[3] },
                .pivot = { cc->box[0], cc->box[1] },
                .stretch = { cc->data[0], cc->data[1] },
                .uv_scale = { (cc->box[2] * s) / (float)cs->size.width, (cc->box[3] * s) / (float)cs->size.height },
                .scale = s,
                .fade_top = cc->data[2] > 1e-3f ? cc->data[2] : 0.0f,
                .alpha = 1.0f,
            };
            float mc[4], mr[4];
            memcpy(mc, &draws->cards.clips[cc->marker_ix].rect, sizeof(mc));
            memcpy(mr, &draws->cards.clips[cc->marker_ix].radii, sizeof(mr));
            if (vk_finite4(mc) && mc[2] > 0.0f && mc[3] > 0.0f) {
                memcpy(range->pose.clip, mc, sizeof(mc));
                for (uint32_t k = 0u; k < 4u; k++) {
                    range->pose.clip_radii[k] = (isfinite(mr[k]) && mr[k] > 0.0f) ? mr[k] : 0.0f;
                }
            }
        } else {
            range->pose = (CardPose){
                .angle = cc->data[0] * 0.01745329252f,
                .rect = { x, y, (float)size.width / s, (float)size.height / s },
                .pivot = { cc->box[0] + cc->data[1] * cc->box[2], cc->box[1] + cc->data[2] * cc->box[3] },
                .uv_scale = { (float)size.width / (float)cs->size.width, (float)size.height / (float)cs->size.height },
                .scale = s,
                .alpha = cc->alpha,
            };
        }
        cs->pending = card_localize_and_hash(f, draws, text, s, size, cc->first, cc->last, x, y);
    }
    return out_n;
}

static void vk_glass_blur_extent(VkExtent2D full, VkExtent2D *out) {
    out->width = full.width > 0u ? (full.width + 1u) / 2u : 1u;
    out->height = full.height > 0u ? (full.height + 1u) / 2u : 1u;
    if (out->width == 0u) out->width = 1u;
    if (out->height == 0u) out->height = 1u;
}

// Separable Gaussian schedule at half-point resolution. sigma_half is the
// requested blur sigma in half-res texels; repeated passes each use sigma/sqrt(iters)
// so the combined kernel matches the requested sigma while keeping every pass narrow.
static void vk_glass_blur_params(float blur_pt, float scale, uint32_t *iters_out,
    float *sigma_out, float *step_out) {
    float s = (isfinite(scale) && scale > 0.0f) ? scale : 1.0f;
    float sigma_half = (isfinite(blur_pt) && blur_pt > 0.001f) ? blur_pt * s * 0.5f : 0.0f;
    if (!(sigma_half > 0.001f)) {
        *iters_out = 0u;
        *sigma_out = 0.0f;
        *step_out = 1.0f;
        return;
    }
    uint32_t iters = 1u;
    while (iters < BLOOD_VK_MAX_BLUR_ITERS && sigma_half > 8.0f * (float)iters) iters++;
    float sigma_pass = sigma_half / sqrtf((float)iters);
    if (!(sigma_pass > 0.0001f)) sigma_pass = 0.0001f;
    float step = sigma_pass * 3.0f / 8.0f;
    if (step < 1.0f) step = 1.0f;
    *iters_out = iters;
    *sigma_out = sigma_pass;
    *step_out = step;
}

static void vk_barrier_image(BloodAndroidRenderer *r, VkCommandBuffer cmd, VkImage image,
    VkImageLayout old_layout, VkImageLayout new_layout,
    VkPipelineStageFlags src_stage, VkAccessFlags src_access,
    VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    if (r->vk.CmdPipelineBarrier == NULL) return;
    const VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access, .dstAccessMask = dst_access,
        .oldLayout = old_layout, .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u } };
    r->vk.CmdPipelineBarrier(cmd, src_stage, dst_stage, 0u, 0u, NULL, 0u, NULL, 1u, &b);
}

static bool vk_glass_ensure_pipeline(BloodAndroidRenderer *r) {
    Glass *g = &r->glass;
    if (g->pipeline_ready) return true;
    if (r->view_format == VK_FORMAT_UNDEFINED || r->render_pass == VK_NULL_HANDLE) return false;
    VkFormatProperties fp;
    r->vk.GetPhysicalDeviceFormatProperties(r->phys_device, r->view_format, &fp);
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((fp.optimalTilingFeatures & need) != need) return false;
    if (!vk_create_scene_load_pass(r, r->view_format)) return false;
    if (r->scene.view != VK_NULL_HANDLE && r->scene.fb_load == VK_NULL_HANDLE &&
        !vk_create_framebuffer(r, r->scene_load_pass, r->scene.view, r->extent, &r->scene.fb_load)) {
        return false;
    }
    if (g->blur_pass == VK_NULL_HANDLE &&
        !vk_make_render_pass(r, r->view_format, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            &g->blur_pass)) {
        vk_glass_destroy_pipeline(r);
        return false;
    }
    VkResult rc = VK_SUCCESS;
#define GLASS_CREATE(fn, info, field) do { \
    rc = r->vk.fn(r->device, &info, NULL, &g->field); \
    if (rc != VK_SUCCESS) { g->field = VK_NULL_HANDLE; goto fail; } \
} while (0)
    if (g->sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo sampler = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .minLod = 0.0f, .maxLod = 0.0f };
        GLASS_CREATE(CreateSampler, sampler, sampler);
    }
    if (g->glass_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding bindings[4] = {
            { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        VkDescriptorSetLayoutCreateInfo dsl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 4u, .pBindings = bindings };
        GLASS_CREATE(CreateDescriptorSetLayout, dsl, glass_dsl);
    }
    if (g->blur_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding binding = { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo dsl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1u, .pBindings = &binding };
        GLASS_CREATE(CreateDescriptorSetLayout, dsl, blur_dsl);
    }
    if (g->pool == VK_NULL_HANDLE) {
        VkDescriptorPoolSize sizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u * BLOOD_VK_FRAMES + 3u },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2u * BLOOD_VK_FRAMES },
        };
        VkDescriptorPoolCreateInfo pool = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = BLOOD_VK_FRAMES + 3u, .poolSizeCount = 2u, .pPoolSizes = sizes };
        GLASS_CREATE(CreateDescriptorPool, pool, pool);
        VkDescriptorSetAllocateInfo sets = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = g->pool, .descriptorSetCount = 1u, .pSetLayouts = &g->glass_dsl };
        for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
            rc = r->vk.AllocateDescriptorSets(r->device, &sets, &g->glass_sets[i]);
            if (rc != VK_SUCCESS) { g->glass_sets[i] = VK_NULL_HANDLE; goto fail; }
        }
        sets.pSetLayouts = &g->blur_dsl;
        for (uint32_t i = 0u; i < 3u; i++) {
            rc = r->vk.AllocateDescriptorSets(r->device, &sets, &g->blur_sets[i]);
            if (rc != VK_SUCCESS) { g->blur_sets[i] = VK_NULL_HANDLE; goto fail; }
        }
    }
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
        if (!vk_glass_ensure_ind_buf(r, i, 1u)) goto fail;
        if (!vk_glass_ensure_shape_buf(r, i, 1u)) goto fail;
    }
    if (g->glass_layout == VK_NULL_HANDLE) {
        VkPushConstantRange range = { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(VkGlassPushConstants) };
        VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &g->glass_dsl,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &range };
        GLASS_CREATE(CreatePipelineLayout, layout, glass_layout);
    }
    if (g->blur_layout == VK_NULL_HANDLE) {
        VkPushConstantRange range = { VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(VkBlurPushConstants) };
        VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &g->blur_dsl,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &range };
        GLASS_CREATE(CreatePipelineLayout, layout, blur_layout);
    }
    if (g->glass_pipeline == VK_NULL_HANDLE) {
        if (!vk_create_material_pipeline(r, k_blood_android_glass_vert_spv, sizeof(k_blood_android_glass_vert_spv),
                k_blood_android_glass_frag_spv, sizeof(k_blood_android_glass_frag_spv),
                g->glass_layout, r->render_pass, true, true, &g->glass_pipeline)) {
            goto fail;
        }
    }
    if (g->blur_pipeline == VK_NULL_HANDLE) {
        if (!vk_create_material_pipeline(r, k_blood_android_blur_vert_spv, sizeof(k_blood_android_blur_vert_spv),
                k_blood_android_blur_frag_spv, sizeof(k_blood_android_blur_frag_spv),
                g->blur_layout, g->blur_pass, false, false, &g->blur_pipeline)) {
            goto fail;
        }
    }
#undef GLASS_CREATE
    g->pipeline_ready = true;
    return true;
fail:
    if (rc != VK_SUCCESS) vk_note_err(r, rc);
    vk_glass_destroy_pipeline(r);
    return false;
}

static bool vk_glass_ensure_textures(BloodAndroidRenderer *r) {
    Glass *g = &r->glass;
    if (!g->pipeline_ready) return false;
    if (g->textures_ready && g->capture_size.width == r->extent.width &&
        g->capture_size.height == r->extent.height) return true;
    vk_glass_destroy_textures(r);
    if (r->extent.width == 0u || r->extent.height == 0u ||
        r->extent.width > r->max_image_dim_2d || r->extent.height > r->max_image_dim_2d) {
        return false;
    }
    VkExtent2D blur_ext;
    vk_glass_blur_extent(r->extent, &blur_ext);
    if (blur_ext.width > r->max_image_dim_2d || blur_ext.height > r->max_image_dim_2d ||
        blur_ext.width > r->max_fb_width || blur_ext.height > r->max_fb_height) {
        return false;
    }
    if (!vk_create_image_resource(r, r->extent, r->view_format,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &g->capture_image, &g->capture_memory, &g->capture_view)) {
        goto fail;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        if (!vk_create_image_resource(r, blur_ext, r->view_format,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                &g->blur_image[i], &g->blur_memory[i], &g->blur_view[i])) {
            goto fail;
        }
        if (!vk_create_framebuffer(r, g->blur_pass, g->blur_view[i], blur_ext, &g->blur_fb[i])) goto fail;
    }
    const VkDescriptorImageInfo cap = { g->sampler, g->capture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const VkDescriptorImageInfo blur_a = { g->sampler, g->blur_view[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const VkDescriptorImageInfo blur_b = { g->sampler, g->blur_view[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkWriteDescriptorSet writes[7] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->glass_sets[0], .dstBinding = 0u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &cap },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->glass_sets[0], .dstBinding = 1u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &blur_b },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->glass_sets[1], .dstBinding = 0u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &cap },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->glass_sets[1], .dstBinding = 1u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &blur_b },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->blur_sets[0], .dstBinding = 0u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &cap },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->blur_sets[1], .dstBinding = 0u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &blur_a },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->blur_sets[2], .dstBinding = 0u,
          .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &blur_b },
    };
    r->vk.UpdateDescriptorSets(r->device, 7u, writes, 0u, NULL);
    g->capture_size = r->extent;
    g->blur_size = blur_ext;
    g->textures_ready = true;
    return true;
fail:
    vk_glass_destroy_textures(r);
    return false;
}

// One separable blur pass restricted to `region` (half-resolution texel coordinates). The
// viewport still spans the whole blur texture so the fullscreen triangle's UVs stay exact; the
// render area + scissor only touch the tiles around the band's glass.
static void vk_record_blur_pass(BloodAndroidRenderer *r, VkCommandBuffer cmd, uint32_t target_idx,
    uint32_t source_set_idx, float dir_x, float dir_y, float sigma, float step, VkRect2D region) {
    Glass *g = &r->glass;
    VkImage target = g->blur_image[target_idx];
    vk_barrier_image(r, cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    const VkClearValue clear = { .color = { .float32 = { 0, 0, 0, 0 } } };
    const VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = g->blur_pass, .framebuffer = g->blur_fb[target_idx],
        .renderArea = region, .clearValueCount = 1u, .pClearValues = &clear };
    const VkViewport vp = { 0.0f, 0.0f, (float)g->blur_size.width, (float)g->blur_size.height, 0.0f, 1.0f };
    const VkRect2D sc = region;
    // Offsets are measured in half-resolution output texels; the sampler's
    // bilinear filter reads the full-res capture or the half-res ping-pong source.
    const VkBlurPushConstants pc = {
        { dir_x / (float)g->blur_size.width, dir_y / (float)g->blur_size.height }, sigma, step };
    r->vk.CmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    r->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
    r->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
    r->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g->blur_pipeline);
    r->vk.CmdPushConstants(cmd, g->blur_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(pc), &pc);
    r->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g->blur_layout,
        0u, 1u, &g->blur_sets[source_set_idx], 0u, NULL);
    r->vk.CmdDraw(cmd, 3u, 1u, 0u, 0u);
    r->vk.CmdEndRenderPass(cmd);
    vk_barrier_image(r, cmd, target, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

// Copies the current offscreen scene into the capture texture and refreshes the
// half-resolution blur ping-pong result (blur_image[1]) for one glass band. `region` is the
// target-pixel rectangle the band's glass can sample (glass rects expanded by refraction and
// blur reach); NULL captures and blurs the whole target.
static void vk_record_glass_capture(BloodAndroidRenderer *r, VkCommandBuffer cmd, float blur_pt,
    const VkRect2D *region_in) {
    Glass *g = &r->glass;
    VkRect2D full = { .offset = { 0, 0 }, .extent = r->extent };
    const VkRect2D R = region_in != NULL ? *region_in : full;
    const VkImageCopy region = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .srcOffset = { R.offset.x, R.offset.y, 0u },
        .dstOffset = { R.offset.x, R.offset.y, 0u },
        .extent = { R.extent.width, R.extent.height, 1u },
    };
    vk_barrier_image(r, cmd, r->scene.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vk_barrier_image(r, cmd, g->capture_image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    r->vk.CmdCopyImage(cmd, r->scene.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        g->capture_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
    vk_barrier_image(r, cmd, g->capture_image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vk_barrier_image(r, cmd, r->scene.image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    uint32_t iters = 0u;
    float sigma = 0.0f, step = 1.0f;
    vk_glass_blur_params(blur_pt, r->scale, &iters, &sigma, &step);
    if (iters == 0u) {
        // Keep the blur texture's descriptor layout consistent even though the
        // glass shader's blur branch is statically present.
        vk_barrier_image(r, cmd, g->blur_image[1],
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        return;
    }
    uint32_t bx0 = (uint32_t)R.offset.x / 2u;
    uint32_t by0 = (uint32_t)R.offset.y / 2u;
    uint32_t bx1 = ((uint32_t)R.offset.x + R.extent.width + 1u) / 2u;
    uint32_t by1 = ((uint32_t)R.offset.y + R.extent.height + 1u) / 2u;
    if (bx1 > g->blur_size.width) bx1 = g->blur_size.width;
    if (by1 > g->blur_size.height) by1 = g->blur_size.height;
    VkRect2D b_region;
    if (bx0 < bx1 && by0 < by1) {
        b_region = (VkRect2D){ .offset = { (int32_t)bx0, (int32_t)by0 },
                              .extent = { bx1 - bx0, by1 - by0 } };
    } else {
        b_region = (VkRect2D){ .offset = { 0, 0 }, .extent = g->blur_size };
    }
    for (uint32_t it = 0u; it < iters; it++) {
        uint32_t h_source_set = it == 0u ? 0u : 2u;
        vk_record_blur_pass(r, cmd, 0u, h_source_set, 1.0f, 0.0f, sigma, step, b_region);
        vk_record_blur_pass(r, cmd, 1u, 1u, 0.0f, 1.0f, sigma, step, b_region);
    }
}

// Compiles the page-fx gather/mip pipelines and their descriptor layouts. Set 0 bindings 0..5
// are the page snapshot pyramid (capture + 5 mip levels); the mip pass binds one source image at
// binding 0. Push constants carry the 28 kind-9 lanes plus the 16-byte header (128 B total).
static bool vk_pagefx_ensure_pipeline(BloodAndroidRenderer *r) {
    PageFx *p = &r->pagefx;
    if (p->pipeline_ready) return true;
    if (r->view_format == VK_FORMAT_UNDEFINED || r->render_pass == VK_NULL_HANDLE) return false;
    VkFormatProperties fp;
    r->vk.GetPhysicalDeviceFormatProperties(r->phys_device, r->view_format, &fp);
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((fp.optimalTilingFeatures & need) != need) return false;
    if (!vk_create_scene_load_pass(r, r->view_format)) return false;
    if (r->scene.view != VK_NULL_HANDLE && r->scene.fb_load == VK_NULL_HANDLE &&
        !vk_create_framebuffer(r, r->scene_load_pass, r->scene.view, r->extent, &r->scene.fb_load)) {
        return false;
    }
    if (p->mip_pass == VK_NULL_HANDLE &&
        !vk_make_render_pass(r, r->view_format, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            &p->mip_pass)) {
        vk_pagefx_destroy_pipeline(r);
        return false;
    }
    VkResult rc = VK_SUCCESS;
#define PAGEFX_CREATE(fn, info, field) do { \
    rc = r->vk.fn(r->device, &info, NULL, &p->field); \
    if (rc != VK_SUCCESS) { p->field = VK_NULL_HANDLE; goto fail; } \
} while (0)
    if (p->sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo sampler = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .minLod = 0.0f, .maxLod = 0.0f };
        PAGEFX_CREATE(CreateSampler, sampler, sampler);
    }
    if (p->gather_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding bindings[6];
        for (uint32_t i = 0u; i < 6u; i++) {
            bindings[i] = (VkDescriptorSetLayoutBinding){
                i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        }
        VkDescriptorSetLayoutCreateInfo dsl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 6u, .pBindings = bindings };
        PAGEFX_CREATE(CreateDescriptorSetLayout, dsl, gather_dsl);
    }
    if (p->mip_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding binding = { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
            VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo dsl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1u, .pBindings = &binding };
        PAGEFX_CREATE(CreateDescriptorSetLayout, dsl, mip_dsl);
    }
    if (p->wave_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding binding = { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u,
            VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo dsl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1u, .pBindings = &binding };
        PAGEFX_CREATE(CreateDescriptorSetLayout, dsl, wave_dsl);
    }
    if (p->pool == VK_NULL_HANDLE) {
        VkDescriptorPoolSize sizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6u + UI_PAGE_GATHER_MIPS },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, BLOOD_VK_FRAMES },
        };
        VkDescriptorPoolCreateInfo pool = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1u + UI_PAGE_GATHER_MIPS + BLOOD_VK_FRAMES,
            .poolSizeCount = 2u, .pPoolSizes = sizes };
        PAGEFX_CREATE(CreateDescriptorPool, pool, pool);
        VkDescriptorSetAllocateInfo sets = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = p->pool, .descriptorSetCount = 1u, .pSetLayouts = &p->gather_dsl };
        rc = r->vk.AllocateDescriptorSets(r->device, &sets, &p->gather_set);
        if (rc != VK_SUCCESS) { p->gather_set = VK_NULL_HANDLE; goto fail; }
        sets.pSetLayouts = &p->mip_dsl;
        for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) {
            rc = r->vk.AllocateDescriptorSets(r->device, &sets, &p->mip_sets[i]);
            if (rc != VK_SUCCESS) { p->mip_sets[i] = VK_NULL_HANDLE; goto fail; }
        }
        sets.pSetLayouts = &p->wave_dsl;
        for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
            rc = r->vk.AllocateDescriptorSets(r->device, &sets, &p->wave_sets[i]);
            if (rc != VK_SUCCESS) { p->wave_sets[i] = VK_NULL_HANDLE; goto fail; }
        }
    }
    if (p->gather_layout == VK_NULL_HANDLE) {
        VkPushConstantRange range = { VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(VkGatherPushConstants) };
        VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &p->gather_dsl,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &range };
        PAGEFX_CREATE(CreatePipelineLayout, layout, gather_layout);
    }
    if (p->mip_layout == VK_NULL_HANDLE) {
        VkPushConstantRange range = { VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(VkMipPushConstants) };
        VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &p->mip_dsl,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &range };
        PAGEFX_CREATE(CreatePipelineLayout, layout, mip_layout);
    }
    if (p->wave_layout == VK_NULL_HANDLE) {
        VkPushConstantRange range = { VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(VkWavePushConstants) };
        VkPipelineLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &p->wave_dsl,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &range };
        PAGEFX_CREATE(CreatePipelineLayout, layout, wave_layout);
    }
    if (p->gather_pipeline == VK_NULL_HANDLE) {
        if (!vk_create_material_pipeline(r,
                k_blood_android_pagefx_gather_vert_spv, sizeof(k_blood_android_pagefx_gather_vert_spv),
                k_blood_android_pagefx_gather_frag_spv, sizeof(k_blood_android_pagefx_gather_frag_spv),
                p->gather_layout, r->render_pass, false, true, &p->gather_pipeline)) {
            goto fail;
        }
    }
    if (p->mip_pipeline == VK_NULL_HANDLE) {
        if (!vk_create_material_pipeline(r,
                k_blood_android_blur_vert_spv, sizeof(k_blood_android_blur_vert_spv),
                k_blood_android_pagefx_mip_frag_spv, sizeof(k_blood_android_pagefx_mip_frag_spv),
                p->mip_layout, p->mip_pass, false, false, &p->mip_pipeline)) {
            goto fail;
        }
    }
    if (p->wave_pipeline == VK_NULL_HANDLE) {
        if (!vk_create_material_pipeline(r,
                k_blood_android_pagefx_wave_vert_spv, sizeof(k_blood_android_pagefx_wave_vert_spv),
                k_blood_android_pagefx_wave_frag_spv, sizeof(k_blood_android_pagefx_wave_frag_spv),
                p->wave_layout, r->render_pass, false, true, &p->wave_pipeline)) {
            goto fail;
        }
    }
    for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
        if (!vk_pagefx_ensure_wave_buf(r, i, 1u)) goto fail;
    }
#undef PAGEFX_CREATE
    p->pipeline_ready = true;
    return true;
fail:
    if (rc != VK_SUCCESS) vk_note_err(r, rc);
    vk_pagefx_destroy_pipeline(r);
    return false;
}

static bool vk_pagefx_ensure_textures(BloodAndroidRenderer *r) {
    PageFx *p = &r->pagefx;
    if (!p->pipeline_ready) return false;
    if (p->textures_ready && p->capture_size.width == r->extent.width &&
        p->capture_size.height == r->extent.height) return true;
    vk_pagefx_destroy_textures(r);
    if (r->extent.width == 0u || r->extent.height == 0u ||
        r->extent.width > r->max_image_dim_2d || r->extent.height > r->max_image_dim_2d) return false;
    if (!vk_create_image_resource(r, r->extent, r->view_format,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &p->capture_image, &p->capture_memory, &p->capture_view)) {
        goto fail;
    }
    VkExtent2D size = r->extent;
    for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) {
        size.width = size.width > 1u ? (size.width + 1u) / 2u : 1u;
        size.height = size.height > 1u ? (size.height + 1u) / 2u : 1u;
        if (size.width > r->max_image_dim_2d || size.height > r->max_image_dim_2d ||
            size.width > r->max_fb_width || size.height > r->max_fb_height) goto fail;
        if (!vk_create_image_resource(r, size, r->view_format,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                &p->mip_image[i], &p->mip_memory[i], &p->mip_view[i])) {
            goto fail;
        }
        if (!vk_create_framebuffer(r, p->mip_pass, p->mip_view[i], size, &p->mip_fb[i])) goto fail;
        p->mip_size[i] = size;
    }
    VkDescriptorImageInfo images[6];
    images[0] = (VkDescriptorImageInfo){ p->sampler, p->capture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) {
        images[i + 1u] = (VkDescriptorImageInfo){ p->sampler, p->mip_view[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    }
    VkWriteDescriptorSet writes[6 + UI_PAGE_GATHER_MIPS];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0u; i < 6u; i++) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->gather_set, .dstBinding = i,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &images[i] };
    }
    for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) {
        writes[6u + i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->mip_sets[i], .dstBinding = 0u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &images[i] };
    }
    r->vk.UpdateDescriptorSets(r->device, 6u + UI_PAGE_GATHER_MIPS, writes, 0u, NULL);
    p->capture_size = r->extent;
    p->textures_ready = true;
    return true;
fail:
    vk_pagefx_destroy_textures(r);
    return false;
}

static void vk_record_mip_pass(BloodAndroidRenderer *r, VkCommandBuffer cmd, uint32_t level,
    VkExtent2D src_size) {
    PageFx *p = &r->pagefx;
    VkImage target = p->mip_image[level];
    VkExtent2D size = p->mip_size[level];
    vk_barrier_image(r, cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    const VkClearValue clear = { .color = { .float32 = { 0, 0, 0, 0 } } };
    const VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = p->mip_pass, .framebuffer = p->mip_fb[level],
        .renderArea = { .extent = size }, .clearValueCount = 1u, .pClearValues = &clear };
    const VkViewport vp = { 0.0f, 0.0f, (float)size.width, (float)size.height, 0.0f, 1.0f };
    const VkRect2D sc = { .extent = size };
    const VkMipPushConstants pc = {
        { 1.0f / (float)src_size.width, 1.0f / (float)src_size.height }, { 0.0f, 0.0f } };
    r->vk.CmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    r->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
    r->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
    r->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->mip_pipeline);
    r->vk.CmdPushConstants(cmd, p->mip_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(pc), &pc);
    r->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->mip_layout,
        0u, 1u, &p->mip_sets[level], 0u, NULL);
    r->vk.CmdDraw(cmd, 3u, 1u, 0u, 0u);
    r->vk.CmdEndRenderPass(cmd);
    vk_barrier_image(r, cmd, target, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

// Copies the whole offscreen scene into pagefx.capture_image and builds its 5-level mip chain.
// Unlike glass capture this is never region-scoped: a kind-10 band always snapshots the full target.
static void vk_record_pagefx_capture(BloodAndroidRenderer *r, VkCommandBuffer cmd) {
    PageFx *p = &r->pagefx;
    VkExtent2D full = r->extent;
    const VkImageCopy region = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .srcOffset = { 0, 0, 0u },
        .dstOffset = { 0, 0, 0u },
        .extent = { full.width, full.height, 1u },
    };
    vk_barrier_image(r, cmd, r->scene.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vk_barrier_image(r, cmd, p->capture_image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    r->vk.CmdCopyImage(cmd, r->scene.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        p->capture_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
    vk_barrier_image(r, cmd, p->capture_image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vk_barrier_image(r, cmd, r->scene.image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    VkExtent2D src_size = p->capture_size;
    for (uint32_t i = 0u; i < UI_PAGE_GATHER_MIPS; i++) {
        vk_record_mip_pass(r, cmd, i, src_size);
        src_size = p->mip_size[i];
    }
}

// Maps logical points through the glass/quad vertex shader's rotation + viewport onto
// offscreen-target pixels (Vulkan top-left origin).
static void vk_pt_to_target(float x, float y, float vp_w, float vp_h, uint32_t rot,
    VkExtent2D ext, float *px, float *py) {
    float nx = (x / vp_w) * 2.0f - 1.0f;
    float ny = (y / vp_h) * 2.0f - 1.0f;
    float rx = nx, ry = ny;
    if (rot == 1u) { rx = -ny; ry = nx; }
    else if (rot == 2u) { rx = -nx; ry = -ny; }
    else if (rot == 3u) { rx = ny; ry = -nx; }
    *px = (rx * 0.5f + 0.5f) * (float)ext.width;
    *py = (ry * 0.5f + 0.5f) * (float)ext.height;
}

// Capture margin (points) around a glass quad: the blur tap reach plus resampling slack. The
// shader's refraction displacement (crystal bend, paraxial, exact Snell and the 2.5 pt rim
// hairline) always samples inside the quad or its rim, so only the blur neighbourhood extends
// past the geometry.
static float vk_glass_margin_pt(const VkQuadGpu *g, const float opt[7][4]) {
    (void)g;
    float blur = opt[0][0] > 0.0f ? opt[0][0] : 0.0f;
    return blur * 2.0f + 8.0f;
}

// Union of the glass quads in one draw band, expanded by the capture margin, mapped to
// offscreen-target pixels and aligned to even texels (the half-resolution blur grid). This is
// the only backdrop region the band's glass can sample. Returns false when the band has no
// measurable glass so the caller falls back to a full capture.
static bool vk_band_glass_region(const VkQuadGpu *verts, const VkDraws *draws, uint32_t band,
    float scale, float vp_w, float vp_h, uint32_t rot, VkExtent2D ext, VkRect2D *out) {
    (void)scale;
    if (draws == NULL) return false;
    if (!(vp_w > 0.0f) || !(vp_h > 0.0f) || ext.width == 0u || ext.height == 0u) return false;
    if (band < BLOOD_VK_TEXT_BUCKETS && draws->gather_band[band]) {
        // A kind-10 page-fx band always snapshots the full target, never a glass-quad region.
        out->offset = (VkOffset2D){ 0, 0 };
        out->extent = ext;
        return true;
    }
    if (verts == NULL || draws->glass == NULL) return false;
    bool any = false;
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    for (uint32_t i = 0u; i < draws->glass_count; i++) {
        uint32_t qi = draws->glass[i].quad;
        const VkQuadGpu *g = &verts[qi];
        uint32_t flags = g->meta[1];
        if ((((flags & UI_FLAG_OVERLAY) ? 256u : 0u) | ui_draw_band(flags)) != band) continue;
        float rw = g->rect[2], rh = g->rect[3];
        if (!(rw > 0.0f) || !(rh > 0.0f) || !isfinite(rw) || !isfinite(rh) ||
            !isfinite(g->rect[0]) || !isfinite(g->rect[1])) continue;
        float m = vk_glass_margin_pt(g, draws->glass[i].opt);
        float gx0 = g->rect[0] - m, gy0 = g->rect[1] - m;
        float gx1 = g->rect[0] + rw + m, gy1 = g->rect[1] + rh + m;
        const float cx[4] = { gx0, gx1, gx0, gx1 };
        const float cy[4] = { gy0, gy0, gy1, gy1 };
        for (uint32_t k = 0u; k < 4u; k++) {
            float px, py;
            vk_pt_to_target(cx[k], cy[k], vp_w, vp_h, rot, ext, &px, &py);
            if (!any) { x0 = x1 = px; y0 = y1 = py; any = true; }
            else {
                if (px < x0) x0 = px;
                if (px > x1) x1 = px;
                if (py < y0) y0 = py;
                if (py > y1) y1 = py;
            }
        }
    }
    if (!any) return false;
    // 0.01 px slack keeps exact even boundaries from slipping a texel to float rounding.
    int ix0 = ((int)floorf(x0 + 0.01f)) & ~1;
    int iy0 = ((int)floorf(y0 + 0.01f)) & ~1;
    int ix1 = (((int)ceilf(x1 - 0.01f)) + 1) & ~1;
    int iy1 = (((int)ceilf(y1 - 0.01f)) + 1) & ~1;
    if (ix0 < 0) ix0 = 0;
    if (iy0 < 0) iy0 = 0;
    if (ix0 > (int)ext.width) ix0 = (int)ext.width;
    if (iy0 > (int)ext.height) iy0 = (int)ext.height;
    if (ix1 > (int)ext.width) ix1 = (int)ext.width;
    if (iy1 > (int)ext.height) iy1 = (int)ext.height;
    if (ix1 - ix0 < 2 || iy1 - iy0 < 2) return false;
    out->offset.x = ix0;
    out->offset.y = iy0;
    out->extent.width = (uint32_t)(ix1 - ix0);
    out->extent.height = (uint32_t)(iy1 - iy0);
    return true;
}

static bool vk_draws_have_glass(const VkDraws *draws, const CardRange ranges[], uint32_t card_n) {
    for (uint32_t b = 0u; b < BLOOD_VK_TEXT_BUCKETS; b++) {
        if (!draws->glass_band[b]) continue;
        bool covered = false;
        for (uint32_t k = 0u; k < card_n; k++) {
            if (b >= ranges[k].first && b <= ranges[k].last) { covered = true; break; }
        }
        if (!covered) return true;
    }
    return false;
}

static bool vk_draws_have_gather(const VkDraws *draws, const CardRange ranges[], uint32_t card_n) {
    for (uint32_t b = 0u; b < BLOOD_VK_TEXT_BUCKETS; b++) {
        if (!draws->gather_band[b]) continue;
        bool covered = false;
        for (uint32_t k = 0u; k < card_n; k++) {
            if (b >= ranges[k].first && b <= ranges[k].last) { covered = true; break; }
        }
        if (!covered) return true;
    }
    return false;
}

static bool vk_draws_have_wave(const VkDraws *draws, const CardRange ranges[], uint32_t card_n) {
    for (uint32_t b = 0u; b < BLOOD_VK_TEXT_BUCKETS; b++) {
        if (!draws->wave_band[b]) continue;
        bool covered = false;
        for (uint32_t k = 0u; k < card_n; k++) {
            if (b >= ranges[k].first && b <= ranges[k].last) { covered = true; break; }
        }
        if (!covered) return true;
    }
    return false;
}

static void vk_scene_begin(BloodAndroidRenderer *r, VkCommandBuffer cmd, bool load,
    const VkClearValue *clear, VkExtent2D size) {
    const VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = load ? r->scene_load_pass : r->render_pass,
        .framebuffer = load ? r->scene.fb_load : r->scene.fb,
        .renderArea = { .extent = size }, .clearValueCount = 1u, .pClearValues = clear };
    const VkViewport vp = { 0.0f, 0.0f, (float)size.width, (float)size.height, 0.0f, 1.0f };
    const VkRect2D sc = { .extent = size };
    r->vk.CmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    r->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
    r->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
}

static void vk_scene_bind_quad(BloodAndroidRenderer *r, VkCommandBuffer cmd, const BloodVkFrame *f,
    const VkQuadPushConstants *pc) {
    const VkDeviceSize off = f->pixel_capacity;
    r->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r->pipeline);
    r->vk.CmdPushConstants(cmd, r->pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0u, sizeof(*pc), pc);
    r->vk.CmdBindVertexBuffers(cmd, 0u, 1u, &f->vb, &off);
    r->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        r->pipeline_layout, 0u, 1u, &f->pixel_set, 0u, NULL);
}

static bool vk_record_frame(
    BloodAndroidRenderer *r, const BloodVkFrame *f, uint32_t frame_idx, uint32_t img_idx,
    VkDraws *draws,
    const BloodVkTextFramePrep *tprep) {
    if (r->scene.fb == VK_NULL_HANDLE || r->scene.image == VK_NULL_HANDLE ||
        r->swapchain_images == NULL || img_idx >= r->image_count) {
        return false;
    }
    const VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VkResult rc = r->vk.ResetCommandPool(r->device, f->cmd_pool, 0u);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    rc = r->vk.BeginCommandBuffer(f->cmd_buf, &bi);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    if (tprep->has_upload) {
        blood_vk_text_record_upload(r->text_pass, f->cmd_buf, frame_idx, tprep->upload_y0, tprep->upload_y1);
    }
    float s = (isfinite(r->scale) && r->scale > 0.0f) ? r->scale : 1.0f;
    CardRange ranges[VK_MAX_CARDS] = {0};
    Card *c = &r->card;
    uint32_t card_n = card_prepare_all(r, f, draws, tprep, s, ranges);
    bool need_barrier = false;
    for (uint32_t i = 0u; i < card_n; i++) {
        const CardSlot *cs = &c->slots[ranges[i].slot];
        if (cs->pending != cs->content && cs->content != 0u) {
            need_barrier = true;
            break;
        }
    }
    if (need_barrier) {
        r->vk.CmdPipelineBarrier(f->cmd_buf, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 0, NULL);
    }

    // Offscreen card passes (rotation/stretch/scroll-fade/group-opacity) draw their
    // band range into a card texture before the main scene pass composites it.
    for (uint32_t pass = 0u; pass < card_n; pass++) {
        CardRange *cur = &ranges[pass];
        CardSlot *cs = &c->slots[cur->slot];
        if (cs->pending == cs->content) continue;
        VkExtent2D size = cur->size;
        // Widen renderArea by 1 px inside the backing image to clear the linear-filter neighbor texel.
        VkExtent2D area = size;
        if (area.width < cs->size.width) area.width += 1u;
        if (area.height < cs->size.height) area.height += 1u;
        const VkClearValue clear = { .color = { .float32 = { 0, 0, 0, 0.0f } } };
        const VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = c->pass, .framebuffer = cs->framebuffer,
            .renderArea = { .extent = area }, .clearValueCount = 1, .pClearValues = &clear };
        const VkViewport vp = { 0, 0, (float)size.width, (float)size.height, 0, 1 };
        const VkRect2D sc = { .extent = size };
        r->vk.CmdBeginRenderPass(f->cmd_buf, &rp, VK_SUBPASS_CONTENTS_INLINE);
        r->vk.CmdSetViewport(f->cmd_buf, 0, 1, &vp);
        r->vk.CmdSetScissor(f->cmd_buf, 0, 1, &sc);
        float vp_w = (float)size.width / s;
        float vp_h = (float)size.height / s;
        const VkQuadPushConstants pc = { { vp_w, vp_h }, s, vk_encoded(r->view_format) ? 4u : 0u };
        const BloodVkTextPush tpc = { { vp_w, vp_h }, s, 0u };
        uint32_t bound = 0u, t_off = 0u;
        uint32_t first[DRAW_TYPES];
        memcpy(first, draws->first, sizeof(first));
        for (uint32_t b = 0u; b < BLOOD_VK_TEXT_BUCKETS; b++) {
            if (b > cur->last) break;
            if (b < cur->first) {
                for (uint32_t type = 0; type < DRAW_TYPES; type++) first[type] += draws->counts[type][b];
                t_off += tprep->band_counts[b];
                continue;
            }
            for (uint32_t type = 0u; type < DRAW_TYPES; type++) {
                uint32_t count = draws->counts[type][b];
                if (!count) continue;
                if (bound != 1u) {
                    vk_scene_bind_quad(r, f->cmd_buf, f, &pc);
                    bound = 1u;
                }
                r->vk.CmdDraw(f->cmd_buf, type == TRIANGLE ? 3 : 6, count, 0, first[type]);
                first[type] += count;
            }
            if (tprep->band_counts[b] > 0u) {
                if (bound != 2u) {
                    blood_vk_text_bind(r->text_pass, f->cmd_buf, frame_idx, &tpc);
                    bound = 2u;
                }
                r->vk.CmdDraw(f->cmd_buf, 6u, tprep->band_counts[b], 0u, t_off);
                t_off += tprep->band_counts[b];
            }
        }
        r->vk.CmdEndRenderPass(f->cmd_buf);
        VkImageMemoryBarrier read = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = cs->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
        r->vk.CmdPipelineBarrier(f->cmd_buf, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &read);
    }

    bool glass_ready = false;
    if (vk_draws_have_glass(draws, ranges, card_n)) {
        glass_ready = vk_glass_ensure_pipeline(r) && vk_glass_ensure_textures(r);
        if (glass_ready && (r->scene_load_pass == VK_NULL_HANDLE || r->scene.fb_load == VK_NULL_HANDLE)) {
            glass_ready = false;
        }
        if (glass_ready && frame_idx < BLOOD_VK_FRAMES && draws->glass_count > 0u) {
            if (!vk_glass_ensure_ind_buf(r, frame_idx, draws->glass_count)) glass_ready = false;
            if (glass_ready && !vk_glass_ensure_shape_buf(r, frame_idx, draws->glass_count)) glass_ready = false;
        }
    }
    bool gather_ready = false;
    bool wave_ready = false;
    bool have_gather = vk_draws_have_gather(draws, ranges, card_n);
    bool have_wave = vk_draws_have_wave(draws, ranges, card_n);
    if (have_gather || have_wave) {
        bool page_pipe = vk_pagefx_ensure_pipeline(r);
        if (page_pipe && have_gather) {
            gather_ready = vk_pagefx_ensure_textures(r);
            if (gather_ready && (r->scene_load_pass == VK_NULL_HANDLE || r->scene.fb_load == VK_NULL_HANDLE)) {
                gather_ready = false;
            }
        }
        if (page_pipe && have_wave && frame_idx < BLOOD_VK_FRAMES &&
            draws->wave_count <= r->pagefx.wave_cap[frame_idx] && r->pagefx.wave_mapped[frame_idx] != NULL) {
            wave_ready = true;
        } else if (page_pipe && have_wave && frame_idx < BLOOD_VK_FRAMES) {
            wave_ready = vk_pagefx_ensure_wave_buf(r, frame_idx,
                draws->wave_count > 0u ? draws->wave_count : 1u);
        }
        if (wave_ready && draws->wave != NULL && draws->wave_count > 0u &&
            r->pagefx.wave_stride >= sizeof(VkWaveUbo)) {
            uint8_t *base = (uint8_t *)r->pagefx.wave_mapped[frame_idx];
            for (uint32_t i = 0u; i < draws->wave_count; i++) {
                memcpy(base + (size_t)i * r->pagefx.wave_stride, draws->wave[i].p, sizeof(VkWaveUbo));
            }
        }
    }

    // Main scene pass on the offscreen target; split with load passes around glass captures.
    VkExtent2D size = r->extent;
    bool swap_axes = vk_transform_swaps_axes(r->pre_transform);
    float vp_w = (float)(swap_axes ? size.height : size.width) / s;
    float vp_h = (float)(swap_axes ? size.width : size.height) / s;
    uint32_t rot = vk_transform_rot_bits(r->pre_transform);
    const VkQuadPushConstants pc = { { vp_w, vp_h }, s, rot | (vk_encoded(r->view_format) ? 4u : 0u) };
    const BloodVkTextPush tpc = { { vp_w, vp_h }, s, rot };
    const VkClearValue clear_main = { .color = { .float32 = { 0, 0, 0, r->translucent ? 0.0f : 1.0f } } };
    vk_barrier_image(r, f->cmd_buf, r->scene.image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    vk_scene_begin(r, f->cmd_buf, false, &clear_main, size);
    uint32_t bound = 0u, t_off = 0u;
    uint32_t first[DRAW_TYPES];
    memcpy(first, draws->first, sizeof(first));
    VkQuadGpu *verts = (VkQuadGpu *)((uint8_t *)f->vb_mapped + f->pixel_capacity);
    for (uint32_t b = 0u; b < BLOOD_VK_TEXT_BUCKETS; b++) {
        if (card_n > 0u) {
            uint32_t hit = UINT32_MAX;
            for (uint32_t k = 0u; k < card_n; k++) {
                if (b >= ranges[k].first && b <= ranges[k].last) { hit = k; break; }
            }
            if (hit != UINT32_MAX) {
                if (b == ranges[hit].first) {
                    CardRange *hr = &ranges[hit];
                    CardSlot *hs = &c->slots[hr->slot];
                    hr->pose.viewport[0] = vp_w;
                    hr->pose.viewport[1] = vp_h;
                    hr->pose.transform = rot;
                    r->vk.CmdBindPipeline(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, c->pipeline);
                    r->vk.CmdPushConstants(f->cmd_buf, c->layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(CardPose), &hr->pose);
                    r->vk.CmdBindDescriptorSets(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, c->layout, 0, 1, &hs->set, 0, NULL);
                    r->vk.CmdDraw(f->cmd_buf, 6, 1, 0, 0);
                    bound = 0u;
                }
                for (uint32_t type = 0; type < DRAW_TYPES; type++) first[type] += draws->counts[type][b];
                t_off += tprep->band_counts[b];
                continue;
            }
        }
        if (draws->glass_band[b] && glass_ready) {
            // Finish lower bands, snapshot the scene region under this band's glass, blur it,
            // then continue on a LOAD pass.
            r->vk.CmdEndRenderPass(f->cmd_buf);
            VkRect2D g_region;
            const VkRect2D *region = vk_band_glass_region(verts, draws, b, s, vp_w, vp_h, rot, size, &g_region)
                ? &g_region : NULL;
            vk_record_glass_capture(r, f->cmd_buf, draws->glass_blur[b], region);
            vk_scene_begin(r, f->cmd_buf, true, &clear_main, size);
            bound = 0u;
        }
        if (draws->gather_band[b] && gather_ready) {
            // Page gather always snapshots the full target (never a glass region) and builds its
            // own capture + mip pyramid, so glass and gather captures never clobber each other.
            // Both captures run before this band draws: toast glass in the same band refracts the
            // pre-gather page; draw toast glass in a later band to refract the gathered page.
            r->vk.CmdEndRenderPass(f->cmd_buf);
            vk_record_pagefx_capture(r, f->cmd_buf);
            vk_scene_begin(r, f->cmd_buf, true, &clear_main, size);
            bound = 0u;
        }
        uint32_t rect_count = draws->counts[RECT][b];
        if (rect_count > 0u) {
            uint32_t rect_first = first[RECT];
            uint32_t run_start = rect_first, run_count = 0u;
            for (uint32_t qi = 0u; qi < rect_count; qi++) {
                uint32_t gi = rect_first + qi;
                VkQuadGpu *g = &verts[gi];
                uint32_t wave_ix = wave_ready && draws->wave != NULL ? g->pad[0] : 0u;
                bool is_wave = g->meta[0] == UI_KIND_PAGE_WAVE && wave_ix != 0u &&
                               wave_ix - 1u < draws->wave_count &&
                               draws->wave[wave_ix - 1u].quad == gi;
                if (is_wave) {
                    if (run_count > 0u) {
                        if (bound != 1u) { vk_scene_bind_quad(r, f->cmd_buf, f, &pc); bound = 1u; }
                        r->vk.CmdDraw(f->cmd_buf, 6u, run_count, 0u, run_start);
                        run_count = 0u;
                    }
                    if (bound != 5u) {
                        r->vk.CmdBindPipeline(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, r->pagefx.wave_pipeline);
                        bound = 5u;
                    }
                    VkWavePushConstants wpc;
                    wpc.viewport_dp[0] = vp_w;
                    wpc.viewport_dp[1] = vp_h;
                    wpc.dpr = s;
                    wpc.flags = rot | (vk_encoded(r->view_format) ? 4u : 0u);
                    r->vk.CmdPushConstants(f->cmd_buf, r->pagefx.wave_layout,
                        VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(wpc), &wpc);
                    uint32_t dyn_off = (wave_ix - 1u) * r->pagefx.wave_stride;
                    r->vk.CmdBindDescriptorSets(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        r->pagefx.wave_layout, 0u, 1u, &r->pagefx.wave_sets[frame_idx], 1u, &dyn_off);
                    r->vk.CmdDraw(f->cmd_buf, 3u, 1u, 0u, 0u);
                    continue;
                }
                uint32_t gather_ix = gather_ready && draws->gather != NULL ? g->pad[0] : 0u;
                bool is_gather = g->meta[0] == UI_KIND_PAGE_GATHER && gather_ix != 0u &&
                                 gather_ix - 1u < draws->gather_count &&
                                 draws->gather[gather_ix - 1u].quad == gi;
                if (is_gather) {
                    if (run_count > 0u) {
                        if (bound != 1u) { vk_scene_bind_quad(r, f->cmd_buf, f, &pc); bound = 1u; }
                        r->vk.CmdDraw(f->cmd_buf, 6u, run_count, 0u, run_start);
                        run_count = 0u;
                    }
                    if (bound != 4u) {
                        r->vk.CmdBindPipeline(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, r->pagefx.gather_pipeline);
                        bound = 4u;
                    }
                    const VkGatherItem *gitem = &draws->gather[gather_ix - 1u];
                    VkGatherPushConstants gpc;
                    gpc.viewport_dp[0] = vp_w;
                    gpc.viewport_dp[1] = vp_h;
                    gpc.dpr = s;
                    gpc.flags = rot | (vk_encoded(r->view_format) ? 4u : 0u);
                    memcpy(gpc.p, gitem->p, sizeof(gpc.p));
                    r->vk.CmdPushConstants(f->cmd_buf, r->pagefx.gather_layout,
                        VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(gpc), &gpc);
                    r->vk.CmdBindDescriptorSets(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        r->pagefx.gather_layout, 0u, 1u, &r->pagefx.gather_set, 0u, NULL);
                    r->vk.CmdDraw(f->cmd_buf, 3u, 1u, 0u, 0u);
                    continue;
                }
                uint32_t glass_ix = glass_ready ? g->pad[0] : 0u;
                bool is_glass = glass_ix != 0u && draws->glass != NULL &&
                                glass_ix - 1u < draws->glass_count &&
                                draws->glass[glass_ix - 1u].quad == gi;
                if (!is_glass) {
                    if (run_count == 0u) run_start = gi;
                    run_count++;
                    continue;
                }
                if (run_count > 0u) {
                    if (bound != 1u) { vk_scene_bind_quad(r, f->cmd_buf, f, &pc); bound = 1u; }
                    r->vk.CmdDraw(f->cmd_buf, 6u, run_count, 0u, run_start);
                    run_count = 0u;
                }
                if (bound != 3u) {
                    const VkDeviceSize g_off = f->pixel_capacity;
                    r->vk.CmdBindPipeline(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, r->glass.glass_pipeline);
                    r->vk.CmdBindVertexBuffers(f->cmd_buf, 0u, 1u, &f->vb, &g_off);
                    bound = 3u;
                }
                const VkGlassItem *gitem = &draws->glass[glass_ix - 1u];
                uint32_t gslot = glass_ix - 1u;
                VkGlassIndicator *ind_dst = &r->glass.ind_mapped[frame_idx][gslot];
                vk_pack_glass_indicator(gitem, ind_dst);
                VkGlassShapesUbo *shape_dst = &r->glass.shape_mapped[frame_idx][gslot];
                vk_pack_glass_shapes(gitem, shape_dst);
                uint32_t dyn_offs[2] = { gslot * r->glass.ind_stride, gslot * r->glass.shape_stride };
                r->vk.CmdBindDescriptorSets(f->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    r->glass.glass_layout, 0u, 1u, &r->glass.glass_sets[frame_idx], 2u, dyn_offs);
                VkGlassPushConstants gpc;
                gpc.viewport_dp[0] = vp_w;
                gpc.viewport_dp[1] = vp_h;
                gpc.scale = s;
                gpc.flags = rot | (vk_encoded(r->view_format) ? 4u : 0u);
                if (gitem->shape_count > 0u) {
                    uint32_t sc = gitem->shape_count < 4u ? gitem->shape_count : 4u;
                    gpc.flags |= 8u | ((sc & 0xFu) << 8u);
                }
                memcpy(gpc.opt, draws->glass[glass_ix - 1u].opt, sizeof(gpc.opt));
                r->vk.CmdPushConstants(f->cmd_buf, r->glass.glass_layout,
                    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(gpc), &gpc);
                r->vk.CmdDraw(f->cmd_buf, 6u, 1u, 0u, gi);
            }
            if (run_count > 0u) {
                if (bound != 1u) { vk_scene_bind_quad(r, f->cmd_buf, f, &pc); bound = 1u; }
                r->vk.CmdDraw(f->cmd_buf, 6u, run_count, 0u, run_start);
            }
            first[RECT] += rect_count;
        }
        for (uint32_t type = TRIANGLE; type < DRAW_TYPES; type++) {
            uint32_t count = draws->counts[type][b];
            if (!count) continue;
            if (bound != 1u) {
                vk_scene_bind_quad(r, f->cmd_buf, f, &pc);
                bound = 1u;
            }
            r->vk.CmdDraw(f->cmd_buf, type == TRIANGLE ? 3 : 6, count, 0, first[type]);
            first[type] += count;
        }
        if (tprep->band_counts[b] > 0u) {
            if (bound != 2u) {
                blood_vk_text_bind(r->text_pass, f->cmd_buf, frame_idx, &tpc);
                bound = 2u;
            }
            r->vk.CmdDraw(f->cmd_buf, 6u, tprep->band_counts[b], 0u, t_off);
            t_off += tprep->band_counts[b];
        }
    }
    r->vk.CmdEndRenderPass(f->cmd_buf);

    // Copy the completed offscreen scene into the acquired swapchain image.
    VkImage swap_img = r->swapchain_images[img_idx];
    const VkImageCopy region = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .extent = { r->extent.width, r->extent.height, 1u },
    };
    vk_barrier_image(r, f->cmd_buf, r->scene.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vk_barrier_image(r, f->cmd_buf, swap_img,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0u,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    r->vk.CmdCopyImage(f->cmd_buf, r->scene.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        swap_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
    vk_barrier_image(r, f->cmd_buf, swap_img,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0u);
    rc = r->vk.EndCommandBuffer(f->cmd_buf);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); return false; }
    return true;
}

// Caller must have already observed f->acquire_fence signaled (WaitForFences == VK_SUCCESS).
static bool vk_reset_acquire_fence(BloodAndroidRenderer *r, BloodVkFrame *f) {
    VkResult rc = r->vk.ResetFences(r->device, 1u, &f->acquire_fence);
    if (rc == VK_SUCCESS) return true;
    vk_note_err(r, rc);
    r->vk.DestroyFence(r->device, f->acquire_fence, NULL);
    f->acquire_fence = VK_NULL_HANDLE;
    if (r->device_lost) return false;
    const VkFenceCreateInfo afci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence acq_tmp = VK_NULL_HANDLE;
    if (r->vk.CreateFence(r->device, &afci, NULL, &acq_tmp) != VK_SUCCESS) {
        r->device_lost = true;
        return false;
    }
    f->acquire_fence = acq_tmp;
    return true;
}

static bool vk_recover_sync(BloodAndroidRenderer *r, BloodVkFrame *f, bool reset_fence) {
    bool waited_acq = false;
    if (f->acquire_fence_pending && f->acquire_fence != VK_NULL_HANDLE) {
        VkResult acq_wait = r->vk.WaitForFences(r->device, 1u, &f->acquire_fence, VK_TRUE, UINT64_MAX);
        if (acq_wait == VK_SUCCESS) {
            waited_acq = true;
            f->acquire_fence_pending = false;
        } else if (acq_wait == VK_ERROR_DEVICE_LOST) {
            f->acquire_fence_pending = false;
            r->device_lost = true;
        } else {
            // Async acquire signal may still be pending; leave image_available and acquire_fence intact.
            r->device_lost = true;
            return false;
        }
    }
    VkResult wait_rc = r->vk.DeviceWaitIdle(r->device);
    if (wait_rc != VK_SUCCESS && wait_rc != VK_ERROR_DEVICE_LOST) {
        // In-flight sync objects may still be referenced by the device; leave them for teardown.
        r->device_lost = true;
        return false;
    }
    if (f->image_available != VK_NULL_HANDLE) {
        r->vk.DestroySemaphore(r->device, f->image_available, NULL);
        f->image_available = VK_NULL_HANDLE;
    }
    if (reset_fence) {
        VkFence old = f->in_flight;
        if (r->images_in_flight != NULL) {
            for (uint32_t i = 0u; i < r->image_count; i++) {
                if (r->images_in_flight[i] == old) r->images_in_flight[i] = VK_NULL_HANDLE;
            }
        }
        if (old != VK_NULL_HANDLE) {
            r->vk.DestroyFence(r->device, old, NULL);
            f->in_flight = VK_NULL_HANDLE;
        }
    }
    if (wait_rc == VK_ERROR_DEVICE_LOST || r->device_lost) {
        r->device_lost = true;
        return false;
    }
    if (waited_acq && !vk_reset_acquire_fence(r, f)) return false;
    const VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkSemaphore sem_tmp = VK_NULL_HANDLE;
    if (r->vk.CreateSemaphore(r->device, &sci, NULL, &sem_tmp) != VK_SUCCESS) {
        r->device_lost = true;
        return false;
    }
    f->image_available = sem_tmp;
    if (reset_fence) {
        const VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT };
        VkFence fen_tmp = VK_NULL_HANDLE;
        if (r->vk.CreateFence(r->device, &fci, NULL, &fen_tmp) != VK_SUCCESS) {
            r->device_lost = true;
            return false;
        }
        f->in_flight = fen_tmp;
    }
    return true;
}

static void blood_vk_destroy(BloodAndroidRenderer *r) {
    if (r == NULL) return;
    bool safe_to_destroy = true;
    if (r->device != VK_NULL_HANDLE) {
        if (r->vk.DestroyDevice == NULL) {
            safe_to_destroy = false;
        } else if (r->queue != VK_NULL_HANDLE) {
            bool acq_ok = vk_wait_all_acquire_fences(r);
            VkResult wait_rc = (r->vk.DeviceWaitIdle != NULL)
                ? r->vk.DeviceWaitIdle(r->device)
                : VK_ERROR_OUT_OF_HOST_MEMORY;
            safe_to_destroy = acq_ok && (wait_rc == VK_SUCCESS || wait_rc == VK_ERROR_DEVICE_LOST);
        }
        if (safe_to_destroy) {
            blood_vk_text_destroy(r->text_pass, true);
            r->text_pass = NULL;
            vk_destroy_swapchain(r);
            card_destroy(r);
            vk_glass_destroy(r);
            vk_pagefx_destroy(r);
            if (r->scene_load_pass != VK_NULL_HANDLE && r->vk.DestroyRenderPass != NULL) {
                r->vk.DestroyRenderPass(r->device, r->scene_load_pass, NULL);
                r->scene_load_pass = VK_NULL_HANDLE;
            }
            if (r->pipeline != VK_NULL_HANDLE && r->vk.DestroyPipeline != NULL) r->vk.DestroyPipeline(r->device, r->pipeline, NULL);
            if (r->pixel_pool) r->vk.DestroyDescriptorPool(r->device, r->pixel_pool, NULL);
            if (r->pixel_layout) r->vk.DestroyDescriptorSetLayout(r->device, r->pixel_layout, NULL);
            if (r->pipeline_layout != VK_NULL_HANDLE && r->vk.DestroyPipelineLayout != NULL) r->vk.DestroyPipelineLayout(r->device, r->pipeline_layout, NULL);
            if (r->render_pass != VK_NULL_HANDLE && r->vk.DestroyRenderPass != NULL) r->vk.DestroyRenderPass(r->device, r->render_pass, NULL);
            for (uint32_t i = 0u; i < BLOOD_VK_FRAMES; i++) {
                BloodVkFrame *f = &r->frames[i];
                vk_destroy_vb(r, f);
                if (f->in_flight != VK_NULL_HANDLE && r->vk.DestroyFence != NULL) r->vk.DestroyFence(r->device, f->in_flight, NULL);
                if (f->acquire_fence != VK_NULL_HANDLE && r->vk.DestroyFence != NULL) r->vk.DestroyFence(r->device, f->acquire_fence, NULL);
                if (f->image_available != VK_NULL_HANDLE && r->vk.DestroySemaphore != NULL) r->vk.DestroySemaphore(r->device, f->image_available, NULL);
                if (f->cmd_pool != VK_NULL_HANDLE && r->vk.DestroyCommandPool != NULL) r->vk.DestroyCommandPool(r->device, f->cmd_pool, NULL);
            }
            if (r->vk.DestroyDevice != NULL) r->vk.DestroyDevice(r->device, NULL);
        } else {
#if defined(__ANDROID__)
            __android_log_print(ANDROID_LOG_WARN, BLOOD_VK_LOG_TAG, "skipping Vulkan teardown: %s",
                r->vk.DestroyDevice == NULL ? "DestroyDevice missing" : "idle wait failed");
#endif
            blood_vk_text_destroy(r->text_pass, false);
            r->text_pass = NULL;
            free(r->framebuffers);
            free(r->image_views);
            free(r->render_finished);
            free(r->images_in_flight);
        }
    }
    if (safe_to_destroy) {
        if (r->surface != VK_NULL_HANDLE && r->instance != VK_NULL_HANDLE && r->vk.DestroySurfaceKHR != NULL)
            r->vk.DestroySurfaceKHR(r->instance, r->surface, NULL);
        if (r->instance != VK_NULL_HANDLE && r->vk.DestroyInstance != NULL) r->vk.DestroyInstance(r->instance, NULL);
        if (r->vk_lib != NULL) (void)dlclose(r->vk_lib);
    }
    free(r->text_clip_scratch);
    free(r->text_byte_scratch);
    free(r->text_run_scratch);
    free(r->quad_scratch);
    free(r->glass_scratch);
    free(r->gather_scratch);
    free(r->wave_scratch);
    free(r->swapchain_images);
    free(r);
}

BloodAndroidRenderer *blood_android_vulkan_create_view(ANativeWindow *window, uint32_t w_px, uint32_t h_px,
                                                       float scale, bool encoded, bool translucent) {
    if (window == NULL || w_px == 0u || h_px == 0u || !isfinite(scale) || scale <= 0.0f) return NULL;
    BloodAndroidRenderer *r = calloc(1u, sizeof(*r));
    if (r == NULL) return NULL;
    r->prefer_encoded = encoded;
    r->translucent = translucent;
    r->window = window; r->width_px = w_px; r->height_px = h_px; r->scale = scale;
    r->swapchain_format = VK_FORMAT_UNDEFINED; r->view_format = VK_FORMAT_UNDEFINED;
    r->pre_transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    r->queue_family = UINT32_MAX;

    if (!vk_load_global(r) || !vk_create_instance(r) || !vk_load_instance(r) ||
        vk_create_surface(r) != VK_SUCCESS || !vk_pick_physical_device(r)) goto fail;

    const float prio = 1.0f;
    static const char *const k_dev_exts[3] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME,
        VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
    };
    const VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = r->queue_family, .queueCount = 1u, .pQueuePriorities = &prio };
    const VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1u, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = r->has_mutable_swapchain ? 3u : 1u, .ppEnabledExtensionNames = k_dev_exts,
    };
    const VkPushConstantRange pcr = { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(VkQuadPushConstants) };
    const VkPipelineLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &r->pixel_layout, .pushConstantRangeCount = 1u, .pPushConstantRanges = &pcr };
    VkDevice dev_tmp = VK_NULL_HANDLE;
    if (r->vk.CreateDevice(r->phys_device, &dci, NULL, &dev_tmp) != VK_SUCCESS) goto fail;
    r->device = dev_tmp;
    if (!vk_load_device(r)) goto fail;
    r->vk.GetDeviceQueue(r->device, r->queue_family, 0u, &r->queue);
    if (!vk_create_frames(r) || !vk_create_pixel_sets(r)) goto fail;
    VkPipelineLayout layout_tmp = VK_NULL_HANDLE;
    if (r->vk.CreatePipelineLayout(r->device, &lci, NULL, &layout_tmp) != VK_SUCCESS) goto fail;
    r->pipeline_layout = layout_tmp;
    if (!vk_recreate_swapchain(r)) goto fail;
    if (!card_ensure_pipeline(r) && r->device_lost) goto fail;
    JavaVM *vm = vk_copy_jvm();
    if (vm != NULL) {
        BloodVkTextVk tvk = { .encoded = vk_encoded(r->view_format), .device = r->device, .mem_props = r->mem_props };
#define BLOOD_VK_COPY_TEXT_FN(s) tvk.s = r->vk.s;
        BLOOD_VK_TEXT_FNS(BLOOD_VK_COPY_TEXT_FN)
#undef BLOOD_VK_COPY_TEXT_FN
        bool text_dev_lost = false;
        r->text_pass = blood_vk_text_create(
            vm, scale, r->max_image_dim_2d, &tvk, r->render_pass, &text_dev_lost);
        if (text_dev_lost) {
            r->device_lost = true;
            goto fail;
        }
#if defined(__ANDROID__)
        if (r->text_pass == NULL) {
            __android_log_print(ANDROID_LOG_WARN, BLOOD_VK_LOG_TAG,
                "failed to initialize Vulkan text pass; continuing in geometry-only mode");
        }
#endif
    }
    return r;
fail:
    blood_vk_destroy(r);
    return NULL;
}

static void blood_vk_resize(BloodAndroidRenderer *r, uint32_t w_px, uint32_t h_px, float scale) {
    if (r == NULL || r->device_lost || w_px == 0u || h_px == 0u || !isfinite(scale) || scale <= 0.0f) return;
    r->width_px = w_px; r->height_px = h_px; r->scale = scale; r->swapchain_dirty = true;
    if (r->text_pass != NULL && !r->text_disabled) blood_vk_text_set_scale(r->text_pass, scale);
}

// Use the same Unicode fallback as Linux. Rasterize at the current display scale
// through Paint, so a density change invalidates symbols along with regular text.
static bool vk_icon_run(BloodAndroidRenderer *r, const IconRun *ic, const uint8_t *bytes,
    uint64_t nb, uint32_t nc, TextRun *tr, const char **glyph) {
    uint8_t kind = ic->kind & UI_ICON_KIND_MASK;
    if (kind == UI_ICON_PREWARM || !ic->rgba[3] || !ic->byte_len ||
        (uint64_t)ic->byte_off + ic->byte_len > nb || ic->byte_len > BLOOD_ANDROID_ATLAS_MAX_KEY_BYTES ||
        !vk_finite4((const float *)&ic->rect) || ic->rect[2] <= 1 || ic->rect[3] <= 1) return false;
    *tr = (TextRun){ .rect = ic->rect, .clip = ic->clip, .align = 1u | UI_RUN_TRIM_CAP,
                     .byte_off = ic->byte_off, .byte_len = ic->byte_len };
    if (ic->kind & UI_ICON_OVERLAY) tr->align |= 0x80u;
    if (ic->kind & UI_ICON_CLIP_INDEX) {
        uint32_t ix;
        memcpy(&ix, &ic->clip, sizeof(ix));
        if (ix >= nc) return false;
        tr->align |= UI_RUN_CLIP_INDEX;
    }
    memcpy(tr->rgba, ic->rgba, 4);
    if ((kind != UI_ICON_SYMBOL || (ic->weight & UI_ICON_MULTICOLOR)) &&
        !(tr->rgba[0] | tr->rgba[1] | tr->rgba[2])) memset(tr->rgba, 128, 3);

    const uint8_t *name = bytes + ic->byte_off;
    *glyph = NULL;
    if (kind == UI_ICON_FILE) {
        *glyph = ui_icon_is_folder(name, ic->byte_len) ? "■" : "□";
    } else if (kind == UI_ICON_SYMBOL && name[0] < 128 && !ui_is_ascii_keycap(name, ic->byte_len)) {
        *glyph = ui_lookup_symbol(name, ic->byte_len);
    }
    if (*glyph) tr->byte_len = (uint32_t)strlen(*glyph);
    float side = fminf(ic->rect[2], ic->rect[3]);
    float pt = side * (kind == UI_ICON_EMOJI ? 0.65f : 0.8f);
    if (kind == UI_ICON_SYMBOL && ic->size_milli) pt = fminf(ic->size_milli / 64.0f, side * 0.95f);
    pt = fminf(pt, 1023.984375f);
    float advance = blood_vk_text_measure(r->text_pass, *glyph ? (const uint8_t *)*glyph : name,
                                          tr->byte_len, pt, 0, NULL, 0);
    if (advance > side) pt *= side * 0.96f / advance;
    tr->size_milli = (uint16_t)lroundf(fmaxf(pt, 1.0f) * 64.0f);
    return true;
}

// Grow-only scratch buffer that skips copying stale bytes from the previous frame.
// Returns NULL on overflow or OOM while leaving cur and *cap intact.
static void *vk_grow_scratch(void *cur, size_t *cap, size_t count, size_t elem, size_t max_bytes) {
    if (count == 0u || elem == 0u || count > max_bytes / elem) return NULL;
    size_t need = count * elem;
    if (need <= *cap) return cur;
    size_t next = *cap == 0u ? need : *cap;
    while (next < need) {
        if (next > max_bytes / 2u) { next = max_bytes; break; }
        next *= 2u;
    }
    void *mem = malloc(next);
    if (mem == NULL) return NULL;
    free(cur);
    *cap = next;
    return mem;
}

// encode.blood shifts card TextRuns by the raw card origin (rect -= at, shift += at)
// so text_atlas_android.c snaps glyphs relative to the card texture. For snapped
// axis-aligned VK_CARD_ROTATE cards, move the fractional remainder (at - snapped)
// back into rect so glyphs snap to the exact same screen pixels as direct draw.
static void vk_snap_card_text_runs(TextRun *runs, uint32_t nr,
    const CardTextSnap *snaps, uint32_t snap_n) {
    for (uint32_t i = 0u; i < nr; i++) {
        TextRun *tr = &runs[i];
        if (tr->size_milli == 0u) continue;
        uint32_t bucket = ((tr->align & 0x80u) ? 256u : 0u) + ui_run_band(tr);
        for (uint32_t si = 0u; si < snap_n; si++) {
            if (bucket < snaps[si].first || bucket > snaps[si].last) continue;
            float rx = tr->rect[0] + snaps[si].dx;
            float ry = tr->rect[1] + snaps[si].dy;
            float sx = tr->shift[0] - snaps[si].dx;
            float sy = tr->shift[1] - snaps[si].dy;
            if (isfinite(rx) && isfinite(ry) && isfinite(sx) && isfinite(sy)) {
                tr->rect[0] = rx;
                tr->rect[1] = ry;
                tr->shift[0] = sx;
                tr->shift[1] = sy;
            }
            break;
        }
    }
}

static bool vk_prepare_text(BloodAndroidRenderer *r, const IconRun *icons, uint32_t ni,
    const TextRun *runs, uint32_t nr, const uint8_t *bytes, uint64_t nb, const ClipRect *clips,
    uint32_t nc, const CardMarkers *cards, BloodVkTextFramePrep *prep) {
    const size_t max_input_bytes = 16u * 1024u * 1024u;
    const size_t max_run_bytes = (size_t)BLOOD_ANDROID_ATLAS_MAX_RUNS * sizeof(TextRun);
    float s = (isfinite(r->scale) && r->scale > 0.0f) ? r->scale : 1.0f;
    uint32_t mcount = 0u;
    if (cards != NULL) {
        mcount = cards->count < VK_MAX_CARDS ? cards->count : VK_MAX_CARDS;
    }
    CardTextSnap snaps[VK_MAX_CARDS];
    uint32_t snap_n = 0u;
    uint32_t seen_first[VK_MAX_CARDS], seen_last[VK_MAX_CARDS], seen_ix[VK_MAX_CARDS], seen_n = 0u;
    for (uint32_t mi = 0u; mi < mcount; mi++) {
        const QuadInst *mk = &cards->items[mi];
        if (mk->kind != VK_CARD_ROTATE && mk->kind != VK_CARD_STRETCH) continue;
        uint32_t first = 0u, last = 0u;
        if (!card_marker_bands(mk, &first, &last)) continue;
        float box[4], data[4];
        memcpy(box, &mk->rect, sizeof(box));
        memcpy(data, &mk->clip, sizeof(data));
        if (!vk_finite4(box) || !vk_finite4(data) || !(box[2] > 0.0f) || !(box[3] > 0.0f)) continue;
        bool overlaps = false;
        for (uint32_t j = 0u; j < seen_n; j++) {
            if (first <= seen_last[j] && last >= seen_first[j]) { overlaps = true; break; }
        }
        if (overlaps) continue;
        seen_first[seen_n] = first;
        seen_last[seen_n] = last;
        seen_ix[seen_n] = mi;
        seen_n++;
        if (mk->kind != VK_CARD_ROTATE || data[0] != 0.0f) continue;
        float sx = 0.0f, sy = 0.0f;
        if (!card_snap_origin(box[0], box[1], s, &sx, &sy)) continue;
        float dx = box[0] - sx, dy = box[1] - sy;
        if (dx != 0.0f || dy != 0.0f) {
            snaps[snap_n++] = (CardTextSnap){ first, last, dx, dy };
        }
    }
    // Leave caller text intact when there is no room for the icon prefix.
    if (!icons || !ni || !bytes || nb > max_input_bytes || (nr && !runs) ||
        nr >= BLOOD_ANDROID_ATLAS_MAX_RUNS) {
        if (snap_n > 0u && nr > 0u && runs != NULL && nr <= BLOOD_ANDROID_ATLAS_MAX_RUNS) {
            TextRun *copy = vk_grow_scratch(r->text_run_scratch, &r->text_run_scratch_bytes,
                nr, sizeof(TextRun), max_run_bytes);
            if (!copy) return false;
            r->text_run_scratch = copy;
            memcpy(copy, runs, (size_t)nr * sizeof(TextRun));
            vk_snap_card_text_runs(copy, nr, snaps, snap_n);
            runs = copy;
        }
        return blood_vk_text_prepare(r->text_pass, r->frame_index, runs, nr, bytes, nb, clips, nc, prep);
    }
    if (ni > BLOOD_ANDROID_ATLAS_MAX_RUNS - nr) ni = BLOOD_ANDROID_ATLAS_MAX_RUNS - nr;
    if (nc > UI_CLIP_CAP) nc = UI_CLIP_CAP;
    uint32_t cap = ni < UI_CLIP_CAP - nc ? nc + ni : UI_CLIP_CAP;
    const size_t max_text_bytes = max_input_bytes + (size_t)BLOOD_ANDROID_ATLAS_MAX_RUNS * 4u;
    const size_t max_clip_bytes = (size_t)UI_CLIP_CAP * sizeof(ClipRect);
    TextRun *merged = vk_grow_scratch(r->text_run_scratch, &r->text_run_scratch_bytes,
        (size_t)ni + nr, sizeof(TextRun), max_run_bytes);
    if (!merged) return false;
    r->text_run_scratch = merged;
    uint8_t *text = vk_grow_scratch(r->text_byte_scratch, &r->text_byte_scratch_bytes,
        (size_t)nb + (size_t)ni * 4u, 1u, max_text_bytes);
    if (!text) return false;
    r->text_byte_scratch = text;
    ClipRect *slots = vk_grow_scratch(r->text_clip_scratch, &r->text_clip_scratch_bytes,
        cap, sizeof(ClipRect), max_clip_bytes);
    if (!slots) return false;
    r->text_clip_scratch = slots;
    if (nb) memcpy(text, bytes, (size_t)nb);
    if (nc) memcpy(slots, clips, nc * sizeof(ClipRect));
    uint32_t count = 0, used = nc;
    uint64_t len = nb;
    for (uint32_t i = 0; i < ni; i++) {
        TextRun tr;
        const char *glyph;
        if (!vk_icon_run(r, &icons[i], bytes, nb, nc, &tr, &glyph)) continue;
        uint32_t band = ui_icon_band(&icons[i]);
        uint32_t bucket = ((icons[i].kind & UI_ICON_OVERLAY) ? 256u : 0u) + band;
        for (uint32_t j = 0u; j < seen_n; j++) {
            if (bucket < seen_first[j] || bucket > seen_last[j]) continue;
            const QuadInst *mk = &cards->items[seen_ix[j]];
            float sx = mk->rect[0], sy = mk->rect[1];
            if (mk->kind == VK_CARD_ROTATE && mk->clip[0] == 0.0f) {
                if (!card_snap_origin(sx, sy, s, &sx, &sy)) break;
            }
            tr.shift[0] = sx;
            tr.shift[1] = sy;
            tr.rect[0] -= sx;
            tr.rect[1] -= sy;
            break;
        }
        if (band) {
            uint32_t slot = UI_NO_CLIP;
            if (tr.align & UI_RUN_CLIP_INDEX) {
                memcpy(&slot, &tr.clip, sizeof(slot));
            } else if (tr.clip[0] || tr.clip[1] || tr.clip[2] || tr.clip[3]) {
                if (used == cap) continue;
                slot = used++;
                slots[slot] = (ClipRect){ .rect = tr.clip };
            }
            tr.align |= UI_RUN_BANDED | UI_RUN_CLIP_INDEX;
            uint32_t lanes[4] = { slot, band };
            memcpy(&tr.clip, lanes, sizeof(lanes));
        }
        if (glyph) {
            if (tr.byte_len > 4) continue;
            tr.byte_off = (uint32_t)len;
            memcpy(text + len, glyph, tr.byte_len);
            len += tr.byte_len;
        }
        merged[count++] = tr;
    }
    if (nr) {
        memcpy(merged + count, runs, nr * sizeof(TextRun));
        if (snap_n > 0u) vk_snap_card_text_runs(merged + count, nr, snaps, snap_n);
    }
    return blood_vk_text_prepare(r->text_pass, r->frame_index, merged, count + nr, text, len, slots, used, prep);
}

static uint64_t blood_vk_present(
    BloodAndroidRenderer *r, const QuadInst *q, uint32_t nq, const TriInst *tri, uint32_t nt,
    const IconRun *icons, uint32_t ni, const TextRun *runs, uint32_t nr, const uint8_t *bytes,
    uint64_t nb, const StrokeInst *lines, uint32_t nl, const ImageInst *images, uint32_t nm,
    const ClipRect *clips, uint32_t nc, bool offscreen) {
    if ((nt && !tri) || (nm && !images) || (nl && !lines)) return 0;
    if (r == NULL || offscreen || r->device_lost || (nq > 0u && q == NULL)) return 0uLL;

    struct timespec t0 = { 0 };
    bool have_t0 = clock_gettime(CLOCK_MONOTONIC, &t0) == 0;
    uint32_t dst_cap = nq;
    if (dst_cap > BLOOD_VK_MAX_QUADS) {
        dst_cap = BLOOD_VK_MAX_QUADS;
        if (!r->quad_cap_logged) {
            r->quad_cap_logged = true;
#if defined(__ANDROID__)
            __android_log_print(ANDROID_LOG_WARN, BLOOD_VK_LOG_TAG, "clamping quad batch from %u to %u", nq, BLOOD_VK_MAX_QUADS);
#endif
        }
    }

    BloodVkFrame *f = &r->frames[r->frame_index];
    if (f->in_flight == VK_NULL_HANDLE || f->image_available == VK_NULL_HANDLE ||
        f->acquire_fence == VK_NULL_HANDLE) {
        r->device_lost = true;
        return 0uLL;
    }
    uint64_t w0 = vk_now_ns();
    VkResult rc = r->vk.WaitForFences(r->device, 1u, &f->in_flight, VK_TRUE, UINT64_MAX);
    vk_add_wait_ns(r, w0);
    if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto drop; }
    if ((r->surface_lost || r->surface == VK_NULL_HANDLE || r->swapchain == VK_NULL_HANDLE || r->swapchain_dirty) &&
        !vk_recreate_swapchain(r)) goto drop;

    // Partition, grow, and upload before acquiring so OOM never strands an acquired image or semaphore.
    uint32_t fb_cn = (clips == NULL) ? 0u : (nc > UI_CLIP_CAP ? UI_CLIP_CAP : nc);
    VkDraws draws = {0};
    nq = dst_cap;
    if (nt > BLOOD_VK_MAX_QUADS - nq) nt = BLOOD_VK_MAX_QUADS - nq;
    if (nm > BLOOD_VK_MAX_QUADS - nq - nt) nm = BLOOD_VK_MAX_QUADS - nq - nt;
    if (nl > BLOOD_VK_MAX_QUADS - nq - nt - nm) nl = BLOOD_VK_MAX_QUADS - nq - nt - nm;
    uint32_t total = nq + nt + nm + nl;
    if (total) {
        if (!vk_ensure_scratch(r, total) || !vk_ensure_vb(r, f, total)) goto drop;
        // Every material glass quad needs its preceding kind-6 companion, so the
        // frame can contain at most nq / 2 glass items. Only allocate for frames
        // that actually carry glass records; allocation failure falls back to legacy.
        bool has_glass_records = false;
        uint32_t page_needed = 0u;
        uint32_t wave_needed = 0u;
        for (uint32_t i = 0u; i < nq; i++) {
            uint32_t kind = q[i].kind;
            if (!has_glass_records &&
                (kind == UI_KIND_GLASS_OPTICS || kind == UI_KIND_GLASS_SHAPE ||
                 ((q[i].flags & UI_FLAG_GLASS_MATERIAL) != 0u &&
                  (kind == UI_KIND_GLASS || kind == UI_KIND_GLASS_PILL)))) {
                has_glass_records = true;
            }
            if (kind == UI_KIND_PAGE_GATHER) page_needed++;
            if (kind == UI_KIND_PAGE_WAVE) wave_needed++;
        }
        if (has_glass_records) (void)vk_ensure_glass_scratch(r, (nq + 1u) / 2u);
        if (page_needed > 0u) (void)vk_ensure_gather_scratch(r, page_needed);
        if (wave_needed > 0u) (void)vk_ensure_wave_scratch(r, wave_needed);
        if (nm) vk_upload_images(f, r->images);
        (void)vk_pack_scene(r, f, &draws, q, nq, tri, nt, images, nm, lines, nl, clips, fb_cn);
    }
    BloodVkTextFramePrep tprep = { 0 };
    if (r->text_pass != NULL && !r->text_disabled) {
        bool text_ok = vk_prepare_text(r, icons, ni, runs, nr, bytes, nb, clips, fb_cn, &draws.cards, &tprep);
        if (tprep.device_lost) {
            r->device_lost = true;
            goto drop;
        }
        if (!text_ok) {
            memset(&tprep, 0, sizeof(tprep));
            if (r->text_prepare_fails < BLOOD_VK_MAX_TEXT_PREPARE_FAILS) r->text_prepare_fails++;
            if (r->text_prepare_fails >= BLOOD_VK_MAX_TEXT_PREPARE_FAILS) {
                r->text_disabled = true;
#if defined(__ANDROID__)
                __android_log_print(ANDROID_LOG_WARN, BLOOD_VK_LOG_TAG,
                    "Vulkan text prepare failed %u consecutive times; continuing in geometry-only mode",
                    r->text_prepare_fails);
#endif
            } else {
                goto drop;
            }
        } else if (tprep.total_quads > 0u) {
            r->text_prepare_fails = 0u;
        }
    }

    if (f->acquire_fence_pending) {
        w0 = vk_now_ns();
        rc = r->vk.WaitForFences(r->device, 1u, &f->acquire_fence, VK_TRUE, UINT64_MAX);
        vk_add_wait_ns(r, w0);
        if (rc != VK_SUCCESS) { vk_note_err(r, rc); goto drop; }
        f->acquire_fence_pending = false;
        if (!vk_reset_acquire_fence(r, f)) goto drop;
    }
    uint32_t img_idx = 0u;
    w0 = vk_now_ns();
    VkResult acq = r->vk.AcquireNextImageKHR(
        r->device, r->swapchain, BLOOD_VK_ACQUIRE_TIMEOUT_NS, f->image_available, f->acquire_fence, &img_idx);
    vk_add_wait_ns(r, w0);
    if (acq == VK_TIMEOUT || acq == VK_NOT_READY) goto drop;
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        vk_note_err(r, acq);
        if (!r->device_lost) r->swapchain_dirty = true;
        goto drop;
    }
    f->acquire_fence_pending = true;
    if (img_idx >= r->image_count) {
        (void)vk_recover_sync(r, f, false);
        if (!r->device_lost) r->swapchain_dirty = true;
        goto drop;
    }
    bool suboptimal = (acq == VK_SUBOPTIMAL_KHR);
    if (r->images_in_flight[img_idx] != VK_NULL_HANDLE && r->images_in_flight[img_idx] != f->in_flight) {
        w0 = vk_now_ns();
        rc = r->vk.WaitForFences(r->device, 1u, &r->images_in_flight[img_idx], VK_TRUE, UINT64_MAX);
        vk_add_wait_ns(r, w0);
        if (rc != VK_SUCCESS) {
            vk_note_err(r, rc);
            (void)vk_recover_sync(r, f, false);
            if (!r->device_lost) r->swapchain_dirty = true;
            goto drop;
        }
    }
    r->images_in_flight[img_idx] = f->in_flight;

    if (!vk_record_frame(r, f, r->frame_index, img_idx, &draws, &tprep)) {
        (void)vk_recover_sync(r, f, false);
        if (!r->device_lost) r->swapchain_dirty = true;
        goto drop;
    }
    rc = r->vk.ResetFences(r->device, 1u, &f->in_flight);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        (void)vk_recover_sync(r, f, true);
        if (!r->device_lost) r->swapchain_dirty = true;
        goto drop;
    }
    const VkPipelineStageFlags wait_stage =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1u, .pWaitSemaphores = &f->image_available, .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1u, .pCommandBuffers = &f->cmd_buf,
        .signalSemaphoreCount = 1u, .pSignalSemaphores = &r->render_finished[img_idx],
    };
    rc = r->vk.QueueSubmit(r->queue, 1u, &submit, f->in_flight);
    if (rc != VK_SUCCESS) {
        vk_note_err(r, rc);
        (void)vk_recover_sync(r, f, true);
        if (!r->device_lost) r->swapchain_dirty = true;
        goto drop;
    }
    for (uint32_t i = 0u; i < VK_MAX_CARDS; i++) {
        r->card.slots[i].content = r->card.slots[i].pending;
    }
    if (r->text_pass != NULL && !r->text_disabled && tprep.has_upload) blood_vk_text_commit_submit(r->text_pass, true);
    const VkPresentInfoKHR pres_ci = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1u, .pWaitSemaphores = &r->render_finished[img_idx],
        .swapchainCount = 1u, .pSwapchains = &r->swapchain, .pImageIndices = &img_idx,
    };
    w0 = vk_now_ns();
    VkResult pres = r->vk.QueuePresentKHR(r->queue, &pres_ci);
    vk_add_wait_ns(r, w0);
    r->frame_index = (r->frame_index + 1u) % BLOOD_VK_FRAMES;
    if (pres != VK_SUCCESS && pres != VK_SUBOPTIMAL_KHR) {
        vk_note_err(r, pres);
        if (!r->device_lost) r->swapchain_dirty = true;
        goto drop;
    }
    bool need_redraw = false;
    if (pres == VK_SUBOPTIMAL_KHR || suboptimal) need_redraw = vk_check_suboptimal(r);
    if (r->device_lost) return 0uLL;
    if (!r->surface_lost && !r->swapchain_dirty) r->recreate_fails = 0u;
    if (need_redraw) {
        if (r->recreate_fails >= BLOOD_VK_MAX_RECREATE_FAILS) {
            r->device_lost = true;
            return 0uLL;
        }
        r->dropped_frames++;
    }

    struct timespec t1 = { 0 };
    return (have_t0 && clock_gettime(CLOCK_MONOTONIC, &t1) == 0) ? vk_elapsed_us(t0, t1) : 1uLL;
drop:
    if (!r->device_lost) r->dropped_frames++;
    return 0uLL;
}

static float blood_vk_measure_text(
    BloodAndroidRenderer *r, const uint8_t *p, uint64_t n, float pt,
    uint32_t weight, const uint8_t *family, uint64_t len) {
    return (r != NULL && r->text_pass != NULL)
        ? blood_vk_text_measure(r->text_pass, p, n, pt, weight, family, len)
        : 0.0f;
}

static bool blood_vk_font_metrics(BloodAndroidRenderer *r, float size_pt, uint32_t face, float out[4]) {
    return (r != NULL && r->text_pass != NULL)
        ? blood_vk_text_font_metrics(r->text_pass, size_pt, face, out)
        : false;
}

static uint64_t blood_vk_dropped_frames(BloodAndroidRenderer *r) { return r != NULL ? r->dropped_frames : 0uLL; }

static void blood_vk_set_fonts(BloodAndroidRenderer *r, struct BloodAndroidFonts *fonts) {
    blood_vk_text_set_fonts(r->text_pass, fonts);
}

static void blood_vk_set_images(BloodAndroidRenderer *r, const AndroidImages *images) {
    r->images = images;
}

static BloodAndroidRenderer *blood_vk_create(ANativeWindow *w, uint32_t width, uint32_t height, float scale) {
    return blood_android_vulkan_create_view(w, width, height, scale, false, false);
}

static const BloodAndroidRendererOps k_blood_android_vulkan_ops = {
    .create = blood_vk_create,
    .resize = blood_vk_resize,
    .destroy = blood_vk_destroy,
    .present = blood_vk_present,
    .measure_text = blood_vk_measure_text,
    .font_metrics = blood_vk_font_metrics,
    .dropped_frames = blood_vk_dropped_frames,
    .on_activity_create = blood_vk_on_activity_create,
    .set_fonts = blood_vk_set_fonts,
    .set_images = blood_vk_set_images,
};

uint64_t blood_android_vulkan_take_wait_ns(BloodAndroidRenderer *r) {
    if (r == NULL) return 0uLL;
    uint64_t ns = r->wait_ns;
    r->wait_ns = 0uLL;
    return ns;
}

BLOOD_ANDROID_EXPORT const BloodAndroidRendererOps *blood_android_vulkan_renderer_ops(void) {
    return &k_blood_android_vulkan_ops;
}
