#version 450

layout(push_constant) uniform Pc {
    vec2 viewport_dp;
    float dpr;
    uint flags;
    vec4 p[7];
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_page0;
layout(set = 0, binding = 1) uniform sampler2D u_page1;
layout(set = 0, binding = 2) uniform sampler2D u_page2;
layout(set = 0, binding = 3) uniform sampler2D u_page3;
layout(set = 0, binding = 4) uniform sampler2D u_page4;
layout(set = 0, binding = 5) uniform sampler2D u_page5;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// Port of Foundation's liquid_glass_widgets shaders/glass_gather.frag (MIT, Noman Ijaz) and
// glass_gather_field.dart, matching mac/shaders.metal.inc fs_gather.
// Push constant lanes: p[0] rect = [origin.x, origin.y, span, reach];
// p[1] clip = [scale, gather, haze, front]; p[2] radii = [width, ring, pull, falloff];
// p[3] wave = [haze, crest, trough, wake]; p[4] fill = [split, keepR, keepSoft, keepFlag];
// p[5] keep = [keep.cx, keep.cy, keep.w, keep.h] (half size); p[6] shadow = [mode, slot, 0, 0].
const uint PC_ROT_MASK = 3u;

// Logical point -> offscreen capture UV, applying swapchain preTransform rotation like glass.
vec2 capture_uv(vec2 world_pt) {
    vec2 vp = max(pc.viewport_dp, vec2(1.0));
    vec2 ndc = (world_pt / vp) * 2.0 - 1.0;
    uint rot = pc.flags & PC_ROT_MASK;
    if (rot == 1u) {
        ndc = vec2(-ndc.y, ndc.x);
    } else if (rot == 2u) {
        ndc = -ndc;
    } else if (rot == 3u) {
        ndc = vec2(ndc.y, -ndc.x);
    }
    return ndc * 0.5 + 0.5;
}

// Physical fullscreen UV -> logical point (inverse of the rotation above).
vec2 logical_pt_from_uv(vec2 uv) {
    vec2 ndc = uv * 2.0 - 1.0;
    uint rot = pc.flags & PC_ROT_MASK;
    if (rot == 1u) {
        ndc = vec2(ndc.y, -ndc.x);
    } else if (rot == 2u) {
        ndc = -ndc;
    } else if (rot == 3u) {
        ndc = vec2(-ndc.y, ndc.x);
    }
    vec2 vp = max(pc.viewport_dp, vec2(1.0));
    return (ndc * 0.5 + 0.5) * vp;
}

vec4 page_level(vec2 p, float level) {
    vec2 uv = clamp(capture_uv(p), vec2(0.0), vec2(1.0));
    if (level < 0.5) return texture(u_page0, uv);
    if (level < 1.5) return texture(u_page1, uv);
    if (level < 2.5) return texture(u_page2, uv);
    if (level < 3.5) return texture(u_page3, uv);
    if (level < 4.5) return texture(u_page4, uv);
    return texture(u_page5, uv);
}

vec4 page(vec2 p, float lod) {
    float l = clamp(lod, 0.0, 5.0);
    float lo = floor(l);
    float f = l - lo;
    if (f < 0.02) return page_level(p, lo);
    return mix(page_level(p, lo), page_level(p, min(lo + 1.0, 5.0)), f);
}

vec4 soft_page(vec2 p, float r) {
    if (r < 0.4) return page(p, 0.0);
    float lod = max(0.0, log2(r * max(pc.dpr, 1e-4) / 5.0));
    vec4 acc = page(p, lod);
    for (int i = 1; i < 16; i++) {
        float fi = float(i);
        float a = fi * 2.39996;
        acc += page(p + vec2(cos(a), sin(a)) * sqrt(fi / 16.0) * r, lod);
    }
    return acc / 16.0;
}

void main() {
    vec4 g_rect = pc.p[0];
    vec4 g_clip = pc.p[1];
    vec4 g_radii = pc.p[2];
    vec4 g_wave = pc.p[3];
    vec4 g_fill = pc.p[4];
    vec4 g_keep = pc.p[5];
    float span = max(g_rect.z, 0.001);
    float reach = g_rect.w;
    if (!(reach > 0.0) || !(g_rect.z > 0.0)) {
        out_color = vec4(0.0);
        return;
    }
    vec2 px = logical_pt_from_uv(v_uv);
    vec2 d = px - g_rect.xy;
    float dist = length(d);
    vec2 dir = dist > 0.001 ? d / dist : vec2(0.0);
    float within = 1.0 - smoothstep(0.6 * reach, reach, dist);

    float near = exp(-dist / max(g_radii.w * span, 0.001));
    vec2 move = d * g_clip.y * g_radii.z * near;
    float blur = g_clip.z * g_wave.x * g_clip.x * near * near
               * smoothstep(48.0, 48.0 + 0.22 * span, dist);

    float u = (dist - g_clip.w) / max(g_radii.x, 0.001);
    float crest = exp(-u * u);
    float trough_arg = (u + 2.6) / 1.4;
    float trough = exp(-trough_arg * trough_arg);
    move -= dir * (crest * g_wave.y - trough * g_wave.z) * g_radii.y * g_clip.x;
    float wake_arg = (u * 0.5 + 0.2) / 0.9;
    blur += g_wave.w * g_clip.x * g_radii.y * exp(-wake_arg * wake_arg);

    move *= within;
    blur *= within;

    float shown = smoothstep(0.2, 1.2, length(move) + blur);
    if (g_fill.w > 0.5 && g_keep.z > 0.0) {
        vec2 q = abs(px - g_keep.xy) - g_keep.zw + g_fill.y;
        shown *= smoothstep(-0.5 - g_fill.z, 0.5,
            length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - g_fill.y);
    }
    if (shown <= 0.0) {
        out_color = vec4(0.0);
        return;
    }

    vec2 sp = px + move;
    vec4 col = soft_page(sp, blur);
    float split = crest * g_radii.y * g_fill.x * g_clip.x * within;
    if (split > 0.3) {
        float lod = blur > 0.0 ? max(0.0, log2(blur * max(pc.dpr, 1e-4) / 5.0)) : 0.0;
        col.r = page(sp + dir * split, lod).r;
        col.b = page(sp - dir * split, lod).b;
    }
    out_color = vec4(col.rgb * shown, shown);
}
