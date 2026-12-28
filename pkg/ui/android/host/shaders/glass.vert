#version 450

layout(push_constant) uniform Pc {
    vec2 viewport_dp;
    float scale;
    uint flags;
    vec4 opt[7];
} pc;

layout(location = 0) in vec4 in_rect;
layout(location = 1) in vec4 in_clip;
layout(location = 2) in vec4 in_radii;
layout(location = 3) in vec4 in_border;
layout(location = 4) in vec4 in_fill;
layout(location = 5) in vec4 in_second_ink;
layout(location = 6) in vec4 in_shadow;
layout(location = 7) in uvec2 in_meta;
layout(location = 8) in vec4 in_clip_radii;

layout(location = 0) out vec2 v_pt;
layout(location = 1) flat out vec4 v_rect;
layout(location = 2) flat out vec4 v_clip;
layout(location = 3) flat out vec4 v_radii;
layout(location = 4) flat out vec4 v_fill;
layout(location = 5) flat out uvec2 v_meta;
layout(location = 6) flat out vec4 v_clip_radii;

// Bits 0..1 of pc.flags encode swapchain preTransform rotation (0/90/180/270 deg CW).
const uint PC_ROT_MASK = 3u;

const vec2 k_corners[6] = vec2[6](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 1.0)
);

void main() {
    v_rect = in_rect;
    v_clip = in_clip;
    v_radii = in_radii;
    v_fill = in_fill;
    v_meta = in_meta;
    v_clip_radii = in_clip_radii;

    uint kind = in_meta.x;
    if (!(in_rect.z > 0.0 && in_rect.w > 0.0) || kind == 1u || kind == 6u || kind == 7u || kind == 8u || kind == 9u || kind == 10u || kind == 11u ||
        !(pc.viewport_dp.x > 0.0 && pc.viewport_dp.y > 0.0)) {
        v_pt = vec2(0.0);
        gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
        return;
    }
    float pad = 1.5;
    vec2 pt = mix(in_rect.xy - pad, in_rect.xy + in_rect.zw + pad, k_corners[gl_VertexIndex]);
    vec2 vp = max(pc.viewport_dp, vec2(1.0));
    v_pt = pt;
    // Vulkan NDC has top-left (-1, -1) and bottom-right (+1, +1), matching logical dp.
    vec2 ndc = (pt / vp) * 2.0 - 1.0;
    uint rot = pc.flags & PC_ROT_MASK;
    if (rot == 1u) {
        ndc = vec2(-ndc.y, ndc.x);
    } else if (rot == 2u) {
        ndc = -ndc;
    } else if (rot == 3u) {
        ndc = vec2(ndc.y, -ndc.x);
    }
    gl_Position = vec4(ndc, 0.0, 1.0);
}
