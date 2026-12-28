// Owned Metal shaders for ui (libs/ui/mac/shaders.metal.inc):
// - Instanced 80-byte QuadInst: continuous squircle corners, crisp 1px borders,
//   Wallace analytical Gaussian box shadows (polynomial erf), rounded clip, Jimenez dither.
// - Instanced 32-byte GlyphInst: CoreText R8 4-subpixel-bin atlas with linear-premultiplied blend,
//   a run in motion moved between pixels by its fractional origin, BGRA8 color-glyph atlas
//   (color_glyph_fs), and BGRA8 icon/symbol/emoji atlas (icon_fs) sharing glyph_vs.
// - Instanced 64-byte StrokeInst: quadratic Bézier and circle-arc distance fields, an arc-length
//   window with a feathered tail, dashes, and round caps, so a canvas line is one instance.
// - Glass quads (kind 2 a surface, 3 a pill): a smooth outward normal, a top-down wash, a Fresnel edge
//   glow and an inner specular rim lit from above and at the corners.
// - Instanced 64-byte ImageInst: an uploaded RGBA8 texture or an external texture slot stretched over
//   a rect, clipped and tinted.
// - Frosted backdrop: a 9-tap separable Gaussian ping-pong at half-point resolution, laid inside the
//   rounded rect of each QUAD_FROST overlay quad, bent toward its centre at the rim, adding no
//   light of its own.
// QuadInst, GlyphInst, StrokeInst, ImageInst, FrameUniforms and FrostUniforms, with their layout asserts,
// are ui_types.metal.inc, derived from libs/ui/gpu_abi.blood with the same layouts as ui_types.h.
#ifndef UI_TYPES_METAL
#include "ui_types.metal.inc"
#endif
#pragma METAL fp contract(off)

struct QuadVOut {
    float4 pos       [[position]];
    float2 pt;
    uint   iid       [[flat]];
};

// Dual-source output for quad_fs: index(0) is premultiplied color, index(1).a is the
// destination attenuation factor (out = color + dst * (1 - mask.a)). Regular quads set
// mask.a = color.a (standard premul source-over); QUAD_VIBRANCY sets mask.a = fill_cov
// so it punches a true anti-aliased alpha hole even over opaque background quads.
struct QuadFOut {
    float4 color [[color(0), index(0)]];
    float4 mask  [[color(0), index(1)]];
};

static inline QuadFOut quad_over(float4 c) {
    return QuadFOut { c, float4(0.0f, 0.0f, 0.0f, c.a) };
}

static inline float2 to_ndc_pt(float2 pt, float2 viewport_pt) {
    float2 vp = max(viewport_pt, float2(1.0f));
    return float2((pt.x / vp.x) * 2.0f - 1.0f, 1.0f - (pt.y / vp.y) * 2.0f);
}

// Derive logical point coordinates directly from the rasterized fragment position instead of
// barycentrically interpolated vertex attributes, so every primitive sharing a pixel center
// computes the exact same bit-for-bit `pt` for clipping and sharp rectangle coverage (b1839).
static inline float2 frag_pt(float4 pos, float2 viewport_pt, float2 target_px, float scale) {
    float s = max(scale, 1e-4f);
    float2 vp = max(viewport_pt, float2(1.0f));
    float2 px = max(target_px, float2(1.0f));
    return select((pos.xy * vp) / px, pos.xy / s, px == vp * s);
}

// Slots in the clip table the host uploads (UI_CLIP_CAP in ui_clips.h / MAX_CLIPS in the hosts).
// A clip index at or past this bound is treated as unclipped here, but the hosts drop it first.
// Half-open [x0, x1) x [y0, y1) prevents double-blending or 1px gaps at fractional-scale edges.
static inline bool clip_reject(float4 c, float2 pt) {
    if (!any(c != 0.0f)) return false;
    return !(c.z > 0.0f) || !(c.w > 0.0f) ||
           pt.x < c.x || pt.x >= c.x + c.z ||
           pt.y < c.y || pt.y >= c.y + c.w;
}

// Exact 4-corner CSG intersection clip coverage in [0, 1].
// All-zero rect is unclipped (1.0); max(radii) <= 0.01 keeps the exact AABB fast path (0 or 1).
// Inherited radii are never shrunk to the sub-rect, avoiding bleed on short lines/nested clips
// and eliminating midline discontinuities when r_i > min(w, h) * 0.5.
static inline float clip_coverage(ClipRect cr, float2 pt, float aa) {
    float4 c = cr.rect;
    if (!any(c != 0.0f)) return 1.0f;
    float x0 = c.x, y0 = c.y, x1 = c.x + c.z, y1 = c.y + c.w;
    if (!(c.z > 0.0f && c.w > 0.0f && c.z < 1e9f && c.w < 1e9f) ||
        !(pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1)) {
        return 0.0f;
    }
    float tl = (cr.radii.x > 0.01f && cr.radii.x < 1e9f) ? cr.radii.x : 0.0f;
    float tr = (cr.radii.y > 0.01f && cr.radii.y < 1e9f) ? cr.radii.y : 0.0f;
    float br = (cr.radii.z > 0.01f && cr.radii.z < 1e9f) ? cr.radii.z : 0.0f;
    float bl = (cr.radii.w > 0.01f && cr.radii.w < 1e9f) ? cr.radii.w : 0.0f;
    float max_r = max(max(tl, tr), max(br, bl));
    if (max_r <= 0.01f) return (pt.x < x1 && pt.y < y1) ? 1.0f : 0.0f;
    float2 qbox = float2(max(x0 - pt.x, pt.x - x1), max(y0 - pt.y, pt.y - y1));
    float d = length(max(qbox, float2(0.0f))) + min(max(qbox.x, qbox.y), 0.0f);
    if (tl > 0.0f && pt.x < x0 + tl && pt.y < y0 + tl) d = max(d, length(pt - float2(x0 + tl, y0 + tl)) - tl);
    if (tr > 0.0f && pt.x > x1 - tr && pt.y < y0 + tr) d = max(d, length(pt - float2(x1 - tr, y0 + tr)) - tr);
    if (br > 0.0f && pt.x > x1 - br && pt.y > y1 - br) d = max(d, length(pt - float2(x1 - br, y1 - br)) - br);
    if (bl > 0.0f && pt.x < x0 + bl && pt.y > y1 - bl) d = max(d, length(pt - float2(x0 + bl, y1 - bl)) - bl);
    return clamp(0.5f - d / (2.0f * aa), 0.0f, 1.0f);
}

struct GlyphVOut {
    float4 pos       [[position]];
    float2 uv;
    float2 pt;
    // The pixel's place in the glyph's bitmap, in texels from its top left.
    float2 cell;
    half4  color     [[flat]];
    uint   clip_ix   [[flat]];
    // How far right of and below the pixel grid the glyph sits, 0..1 pixels: zero for text at rest.
    float2 frac      [[flat]];
    float2 size      [[flat]];
    float4 uv_rect   [[flat]];
};


struct StrokeVOut {
    float4 pos      [[position]];
    float2 pt;
    uint   iid      [[flat]];
};

struct ImageVOut {
    float4 pos      [[position]];
    float2 pt;
    float2 uv;
    uint   iid      [[flat]];
};

// Abramowitz & Stegun 7.1.26 polynomial erf (max error < 1.5e-7) for Wallace analytical box shadows.
static inline float poly_erf(float x) {
    float s = sign(x);
    float a = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}

// Analytical Gaussian-convolved rounded box shadow. Straight edges stay flush with the box
// (half-plane erf at signed distance d); rounded corners add a 3-point tangential Gauss-Hermite
// curvature correction for the corner arc, smoothed into the straight-edge segments.
static inline float shadow_rounded_box(float2 p, float2 half_size, float r, float sigma, bool sharp) {
    float s = max(sigma * 0.5f, 0.5f);
    float inv_s = 1.0f / (1.41421356f * s);
    float2 qa = abs(p);
    // Sharp rectangle: exact separable Wallace convolution across the entire quad.
    if (sharp) {
        float gx = 0.5f * (poly_erf((half_size.x - qa.x) * inv_s) + poly_erf((half_size.x + qa.x) * inv_s));
        float gy = 0.5f * (poly_erf((half_size.y - qa.y) * inv_s) + poly_erf((half_size.y + qa.y) * inv_s));
        return clamp(gx * gy, 0.0f, 1.0f);
    }
    float rad = clamp(r, 0.0f, min(half_size.x, half_size.y));
    float2 q = qa - (half_size - float2(rad));
    float2 qp = max(q, float2(0.0f));
    float d = length(qp) + min(max(q.x, q.y), 0.0f) - rad;
    float base = 0.5f * (1.0f - poly_erf(d * inv_s));
    float delta = 3.0f * s * s / (2.0f * max(rad, 1e-3f));
    float arc = 0.6666667f * base + 0.3333333f * (0.5f * (1.0f - poly_erf((d + delta) * inv_s)));
    float corner_w = 0.0f;
    if (q.x > 0.0f && q.y > 0.0f) {
        corner_w = 1.0f;
    } else if (q.y > 0.0f) {
        corner_w = clamp(0.5f + q.x * (0.5f / s), 0.0f, 1.0f);
    } else if (q.x > 0.0f) {
        corner_w = clamp(0.5f + q.y * (0.5f / s), 0.0f, 1.0f);
    }
    return clamp(mix(base, arc, corner_w), 0.0f, 1.0f);
}

// Continuous Apple-style squircle SDF: gentle p=2.7 superellipse for cards/panes, blending
// smoothly to a true circular arc (p=2.0) by rad >= 0.95 * min_half so pills/switches stay round.
static inline float sdf_rrect(float2 p, float2 half_size, float r, bool squircle) {
    float min_half = min(half_size.x, half_size.y);
    float rad = min(r, min_half);
    float2 q = abs(p) - (half_size - float2(rad));
    float2 qp = max(q, float2(0.0f));
    float outer;
    if (squircle && rad > 1.5f && rad < min_half * 0.95f && qp.x > 0.0f && qp.y > 0.0f) {
        float ratio = rad / max(min_half, 1e-4f);
        float exp_p = mix(2.7f, 2.0f, smoothstep(0.55f, 0.95f, ratio));
        float2 u = qp / rad;
        outer = pow(pow(u.x, exp_p) + pow(u.y, exp_p), 1.0f / exp_p) * rad;
    } else {
        outer = length(qp);
    }
    return outer + min(max(q.x, q.y), 0.0f) - rad;
}

// Selects the quadrant corner radius for p from (TL, TR, BR, BL) = (x, y, z, w).
static inline float quad_corner_radius(float2 p, half4 radii) {
    half2 pair = (p.x > 0.0f) ? radii.yz : radii.xw;
    return max(float((p.y > 0.0f) ? pair.y : pair.x), 0.0f);
}

// Smoothly interpolates corner radii across the Gaussian blur scale so asymmetric shadows
// remain C1-continuous across sp.x == 0 and sp.y == 0 (exact r when all four corners match).
static inline float shadow_corner_radius(float2 sp, half4 radii, float sigma) {
    float s = max(sigma * 0.5f, 0.5f);
    float tx = smoothstep(-s, s, sp.x);
    float ty = smoothstep(-s, s, sp.y);
    float top_r = mix(max(float(radii.x), 0.0f), max(float(radii.y), 0.0f), tx);
    float bot_r = mix(max(float(radii.w), 0.0f), max(float(radii.z), 0.0f), tx);
    return mix(top_r, bot_r, ty);
}

// Jimenez interleaved gradient noise against 8-bit banding on color ramps.
static inline float ign_dither(float2 pixel_pos) {
    float n = fract(52.9829189f * fract(dot(pixel_pos, float2(0.06711056f, 0.00583715f))));
    return (n - 0.5f) / 255.0f;
}

// Scale linear-space IGN dither by the local inverse sRGB OETF derivative (dL/dE) so noise
// stays within +-0.5 sRGB LSB across the ramp instead of amplifying by 12.92x near black.
static inline float3 ign_dither_srgb(float2 pixel_pos, float4 premul) {
    float d = ign_dither(pixel_pos);
    float3 unpre = premul.rgb / max(premul.a, 1e-6f);
    float3 slope = clamp(2.27488f * pow(max(unpre, float3(0.0031308f)), float3(7.0f / 12.0f)),
                         float3(1.0f / 12.92f), float3(1.0f));
    return max(premul.rgb + d * slope * premul.a, float3(0.0f));
}

vertex QuadVOut quad_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const QuadInst *quads [[buffer(0)]],
    constant FrameUniforms &u    [[buffer(1)]]
) {
    device const QuadInst &q = quads[iid];
    float blur = float(q.shadow.x);
    float dy   = float(q.shadow.y);
    // Only a plain rect casts a shadow: a glass quad keeps its rim light in the shadow lanes.
    float pad  = (q.kind == 0u && blur > 0.01f && float(q.shadow.w) > 0.001f) ? (blur * 2.4f + abs(dy) + 2.0f) : 1.5f;

    float x0 = q.rect.x - pad;
    float y0 = q.rect.y - pad;
    float x1 = q.rect.x + q.rect.z + pad;
    float y1 = q.rect.y + q.rect.w + pad;

    float2 corners[6] = {
        float2(x0, y0), float2(x1, y0), float2(x0, y1),
        float2(x1, y0), float2(x1, y1), float2(x0, y1)
    };
    float2 pt = corners[vid];
    float2 ndc = to_ndc_pt(pt, u.viewport_pt);
    QuadVOut out;
    out.pos = float4(ndc, 0.0f, 1.0f);
    out.pt = pt;
    out.iid = iid;
    return out;
}

fragment QuadFOut quad_fs(
    QuadVOut in                    [[stage_in]],
    device const QuadInst *quads   [[buffer(0)]],
    constant FrameUniforms &u      [[buffer(1)]],
    device const ClipRect *clips   [[buffer(2)]],
    constant float2 &target_px     [[buffer(4)]]
) {
    device const QuadInst &q = quads[in.iid];
    if (q.kind == 6u || q.kind == 7u || q.kind == 8u || q.kind == 9u || q.kind == 10u || q.kind == 11u) discard_fragment();
    float2 pt = frag_pt(in.pos, u.viewport_pt, target_px, u.scale);
    float aa = 0.5f / max(u.scale, 1.0f);
    // Per-instance clip: bit 5 (UI_FLAG_CLIP_INDEX) selects clips[flags >> 16] (rounded);
    // otherwise q.clip is an inline AABB where all-zero is none and zero-area hides the quad.
    float clip_cov = 1.0f;
    if ((q.flags & 32u) != 0u) {
        uint cslot = q.flags >> 16u;
        if (cslot >= 16384u) discard_fragment();
        clip_cov = clip_coverage(clips[cslot], pt, aa);
        if (clip_cov <= 0.0005f) discard_fragment();
    } else if (clip_reject(q.clip, pt)) {
        discard_fragment();
    }

    float2 center = q.rect.xy + q.rect.zw * 0.5f;
    float2 half_sz = q.rect.zw * 0.5f;
    float2 p = pt - center;
    float rad = quad_corner_radius(p, q.radii);
    float max_rad = max(max(float(q.radii.x), float(q.radii.y)), max(float(q.radii.z), float(q.radii.w)));
    bool squircle = (q.flags & 1u) != 0u;

    float d = sdf_rrect(p, half_sz, rad, squircle);
    // Sharp axis-aligned rectangles (panes, 1px hairlines, scrims) use direct half-open corner
    // bounds against `pt` (avoiding `center +/- half_sz` rounding drift) so adjacent quads share
    // an exact boundary with zero 1px gaps or double-blended seams.
    float fill_cov = (max_rad <= 0.01f)
        ? ((pt.x >= q.rect.x && pt.x < q.rect.x + q.rect.z &&
            pt.y >= q.rect.y && pt.y < q.rect.y + q.rect.w) ? 1.0f : 0.0f)
        : clamp(0.5f - d / (2.0f * aa), 0.0f, 1.0f);

    // Vibrancy hole: punch alpha (or replace with optional translucent tint) via dual-source
    // mask = fill_cov so NSVisualEffectView shines through even over earlier opaque quads.
    if (q.kind == 1u) {
        float vc = fill_cov * clip_cov;
        if (vc <= 0.0005f) discard_fragment();
        return QuadFOut { float4(q.fill) * vc, float4(0.0f, 0.0f, 0.0f, vc) };
    }

    // Radial Gaussian glow (kind 4): rect = center/half-extents, fill = peak premul linear sRGB, shadow.x = sigma.
    if (q.kind == 4u) {
        float2 ur = p / max(half_sz, float2(1e-4f));
        float d2 = dot(ur, ur);
        if (d2 >= 1.0f) discard_fragment();
        float s0 = float(q.shadow.x);
        float sigma = (s0 > 0.01f) ? s0 : 0.45f;
        float k = 0.5f / (sigma * sigma);
        float edge = exp(-k);
        float fall = clamp((exp(-k * d2) - edge) / max(1.0f - edge, 1e-5f), 0.0f, 1.0f) * (1.0f - d2);
        float4 out_col = float4(q.fill) * (fall * clip_cov);
        if (out_col.a <= 0.0005f) discard_fragment();
        out_col.rgb = ign_dither_srgb(in.pos.xy, out_col);
        return quad_over(out_col);
    }

    // Glass (kind 2 a surface, kind 3 a pill). border: rim width, glow spread, glow strength;
    // shadow: rim sheen, corner catch-light, top-down wash; second_ink: the rim's light.
    if (q.kind == 2u || q.kind == 3u) {
        if (fill_cov <= 0.0005f) discard_fragment();
        float inset = max(-d, 0.0f);
        float bw = max(float(q.border.x), 0.5f);
        float glow_spread = max(float(q.border.y), 1.0f);
        float glow_str = float(q.border.z);
        float top_sheen = float(q.shadow.x);
        float corner_boost = float(q.shadow.y);
        float wash = float(q.shadow.z);

        // A C-infinity smooth two-sided outward normal inside the rounded rect (max_rad prevents midline steps on asymmetric radii).
        float2 k = min(float2(max(max_rad * 1.25f, 12.0f)), max(half_sz * 0.85f, float2(2.0f)));
        float2 d_pos = max(half_sz - p, float2(0.0f));
        float2 d_neg = max(half_sz + p, float2(0.0f));
        float2 raw_n = exp(-d_pos / k) - exp(-d_neg / k);
        float2 n = raw_n / sqrt(dot(raw_n, raw_n) + 0.015f);
        float top_light = clamp(-n.y, 0.0f, 1.0f);
        float bot_bounce = clamp(n.y, 0.0f, 1.0f);
        float diag_tl = pow(clamp(dot(n, normalize(float2(-0.65f, -0.76f))), 0.0f, 1.0f), 2.1f);
        float diag_br = pow(clamp(dot(n, normalize(float2(0.65f, 0.76f))), 0.0f, 1.0f), 2.4f);

        // The highlight takes the rim's hue at full brightness: white when the rim is neutral.
        float3 hi_tint = float3(1.0f);
        if (float(q.second_ink.w) > 0.0005f) {
            float3 unpre = clamp(float3(q.second_ink.rgb) / max(float(q.second_ink.w), 0.0005f), float3(0.0f), float3(1.0f));
            float mx = max(max(unpre.r, unpre.g), max(unpre.b, 0.001f));
            hi_tint = unpre / mx;
        }

        float4 out_col = float4(q.fill) * fill_cov;
        if (wash > 0.0005f) {
            // Cap the e-fold in points so a tall sheet is lit no deeper than a button.
            float wash_span = min(max(q.rect.w, 1.0f) / 5.2f, 6.0f);
            float sheen = exp(-max(pt.y - q.rect.y, 0.0f) / wash_span) * wash * fill_cov;
            out_col.rgb += hi_tint * sheen;
            out_col.a = clamp(out_col.a + sheen * 0.4f, 0.0f, 1.0f);
        }
        if (glow_str > 0.0005f) {
            float fresnel = exp(-inset / (glow_spread * 0.36f)) * fill_cov;
            float dir_w = (q.kind == 3u)
                ? (0.45f + 0.65f * top_light)
                : (0.72f + 0.28f * top_light + 0.14f * bot_bounce + corner_boost * (0.25f * diag_tl + 0.18f * diag_br));
            float g_amt = fresnel * glow_str * dir_w;
            float4 gc = float4(hi_tint * g_amt, clamp(g_amt * 0.82f, 0.0f, 0.88f));
            out_col = gc + out_col * (1.0f - gc.a);
        }
        float inner_cov = clamp(0.5f - (d + bw) / (2.0f * aa), 0.0f, 1.0f);
        float ring = clamp(fill_cov - inner_cov, 0.0f, 1.0f);
        if (ring > 0.0005f && float(q.second_ink.w) > 0.0005f) {
            float rim_w = (q.kind == 3u)
                ? (0.30f + 0.85f * top_light)
                : (0.45f + 0.55f * top_light + 0.25f * bot_bounce + top_sheen * (0.35f * diag_tl + 0.22f * diag_br));
            float4 bc = float4(q.second_ink) * (ring * rim_w);
            // Optional chromatic prism dispersion packed in border.w when QUAD_FROST (bit 4) is unset.
            if ((q.flags & 16u) == 0u && float(q.border.w) > 0.0005f) {
                float prism = float(q.border.w) * ring * (0.35f + 0.65f * (diag_tl + diag_br));
                float3 disp = float3(clamp(-n.x, 0.0f, 1.0f), clamp(abs(n.y), 0.0f, 1.0f) * 0.5f, clamp(n.x, 0.0f, 1.0f));
                bc.rgb += disp * (prism * 0.35f);
            }
            out_col = bc + out_col * (1.0f - clamp(bc.a, 0.0f, 1.0f));
        }
        out_col *= clip_cov;
        if (out_col.a <= 0.0005f) discard_fragment();
        out_col.rgb = ign_dither_srgb(in.pos.xy, out_col);
        return quad_over(out_col);
    }

    // Rounded 2-stop linear gradient (kind 5): fill -> second_ink, shadow.x > 0.5 vertical,
    // border.x + shadow.y optional inner rim.
    if (q.kind == 5u) {
        if (fill_cov <= 0.0005f) discard_fragment();
        float t = (float(q.shadow.x) > 0.5f)
            ? clamp((pt.y - q.rect.y) / max(q.rect.w, 1.0f), 0.0f, 1.0f)
            : clamp((pt.x - q.rect.x) / max(q.rect.z, 1.0f), 0.0f, 1.0f);
        float4 grad = mix(float4(q.fill), float4(q.second_ink), t);
        float bw = float(q.border.x);
        float rim_a = float(q.shadow.y);
        float ra = 0.0f;
        if (bw > 0.01f && rim_a > 0.001f) {
            float inner_cov = clamp(0.5f - (d + bw) / (2.0f * aa), 0.0f, 1.0f);
            float ring = clamp(fill_cov - inner_cov, 0.0f, 1.0f);
            ra = clamp(rim_a * ring, 0.0f, 1.0f);
        }
        float4 out_col = float4(ra, ra, ra, ra) + grad * max(fill_cov - ra, 0.0f);
        out_col *= clip_cov;
        if (out_col.a <= 0.0005f) discard_fragment();
        out_col.rgb = ign_dither_srgb(in.pos.xy, out_col);
        return quad_over(out_col);
    }

    // 1. Wallace analytical Gaussian box shadow (exterior only; box covers its own shadow).
    float4 out_col = float4(0.0f);
    float blur = float(q.shadow.x);
    float sh_alpha = float(q.shadow.w);
    bool has_shadow = blur > 0.01f && sh_alpha > 0.001f && fill_cov < 1.0f;
    if (has_shadow) {
        float2 sp = p - float2(0.0f, float(q.shadow.y));
        float sh = shadow_rounded_box(sp, half_sz, shadow_corner_radius(sp, q.radii, blur), blur, max_rad <= 0.01f) * sh_alpha;
        // Premultiplied black shadow.
        out_col = float4(0.0f, 0.0f, 0.0f, sh);
    }

    // 2. Partition the shared outer SDF coverage between border ring, interior fill, and exterior
    //    shadow so outer AA is never double-counted and translucent fills stay unshadowed.
    float4 bc = float4(0.0f);
    float bw = float(q.border.x);
    if (bw > 0.01f && float(q.second_ink.w) > 0.001f) {
        float inner_d = d + bw;
        float inner_cov = clamp(0.5f - inner_d / (2.0f * aa), 0.0f, 1.0f);
        float ring = clamp(fill_cov - inner_cov, 0.0f, 1.0f);
        bc = float4(q.second_ink) * ring;
    }
    float4 quad_col = bc + float4(q.fill) * max(fill_cov - bc.a, 0.0f);
    out_col = quad_col + out_col * (1.0f - fill_cov);

    out_col *= clip_cov;
    if (out_col.a <= 0.0005f) discard_fragment();
    // A constant fill has no ramp to band; dither only where the shadow ramp is visible.
    if (has_shadow) {
        out_col.rgb = ign_dither_srgb(in.pos.xy, out_col);
    }
    return quad_over(out_col);
}

static inline float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }

static inline float tri_edge_cov(float d, float2 e, float sgn, float aa, bool sharp) {
    if (!sharp) return clamp(0.5f + d / (2.0f * aa), 0.0f, 1.0f);
    float2 dir = e * sgn;
    bool tl = (dir.y < 0.0f) || (dir.y == 0.0f && dir.x > 0.0f);
    return (d > 0.0f || (d == 0.0f && tl)) ? 1.0f : 0.0f;
}

// One 64-byte Gouraud-shaded triangle over its padded bounding quad for analytical edge AA.
vertex QuadVOut tri_vs(
    uint vid [[vertex_id]], uint iid [[instance_id]],
    device const TriInst *tris [[buffer(0)]], constant FrameUniforms &u [[buffer(1)]]
) {
    device const TriInst &t = tris[iid];
    float2 lo = min(t.a, min(t.b, t.c)) - 1.5f, hi = max(t.a, max(t.b, t.c)) + 1.5f;
    float2 c[6] = { { lo.x, lo.y }, { hi.x, lo.y }, { lo.x, hi.y }, { hi.x, lo.y }, { hi.x, hi.y }, { lo.x, hi.y } };
    float2 pt = c[vid];
    float2 ndc = to_ndc_pt(pt, u.viewport_pt);
    return QuadVOut { float4(ndc, 0.0f, 1.0f), pt, iid };
}

fragment float4 tri_fs(
    QuadVOut in                  [[stage_in]],
    device const TriInst *tris   [[buffer(0)]],
    constant FrameUniforms &u    [[buffer(1)]],
    device const ClipRect *clips [[buffer(2)]],
    constant float2 &target_px   [[buffer(4)]]
) {
    device const TriInst &t = tris[in.iid];
    float2 pt = frag_pt(in.pos, u.viewport_pt, target_px, u.scale);
    float aa = 0.5f / max(u.scale, 1.0f);
    float clip_cov = 1.0f;
    uint cix = t.meta.x;
    if (cix != 0xFFFFFFFFu && cix < 16384u) {
        clip_cov = clip_coverage(clips[cix], pt, aa);
        if (clip_cov <= 0.0005f) discard_fragment();
    }
    float2 e0 = t.b - t.a, e1 = t.c - t.b, e2 = t.a - t.c;
    float area2 = cross2(e0, t.c - t.a);
    if (abs(area2) < 1e-5f) discard_fragment();
    float sgn = area2 >= 0.0f ? 1.0f : -1.0f;
    uint fl = t.meta.y;
    float c0 = tri_edge_cov(sgn * cross2(e0, pt - t.a) / max(length(e0), 1e-5f), e0, sgn, aa, (fl & 8u) != 0u);
    float c1 = tri_edge_cov(sgn * cross2(e1, pt - t.b) / max(length(e1), 1e-5f), e1, sgn, aa, (fl & 16u) != 0u);
    float c2 = tri_edge_cov(sgn * cross2(e2, pt - t.c) / max(length(e2), 1e-5f), e2, sgn, aa, (fl & 32u) != 0u);
    float cov = min(c0, min(c1, c2)) * clip_cov;
    if (cov <= 0.0005f) discard_fragment();
    float wa = cross2(e1, pt - t.b) / area2;
    float wc = cross2(e0, pt - t.a) / area2;
    float3 w = max(float3(wa, 1.0f - wa - wc, wc), float3(0.0f));
    w /= max(w.x + w.y + w.z, 1e-6f);
    float4 col = (float4(t.ink_a) * w.x + float4(t.ink_b) * w.y + float4(t.ink_c) * w.z) * cov;
    if (col.a <= 0.0005f) discard_fragment();
    if (!(all(t.ink_a == t.ink_b) && all(t.ink_a == t.ink_c))) {
        col.rgb = ign_dither_srgb(in.pos.xy, col);
    }
    return col;
}

vertex GlyphVOut glyph_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const GlyphInst *glyphs [[buffer(0)]],
    constant FrameUniforms &u      [[buffer(1)]]
) {
    device const GlyphInst &g = glyphs[iid];
    // Text at rest and every icon sit on whole pixels, where px0 is g.pos and frac and grow are
    // zero. A run in motion (TextRun.shift) sits between pixels: its quad stays on the grid, a
    // pixel wider and taller, and glyph_fs moves the coverage by frac inside it.
    float2 px0 = floor(g.pos);
    float2 frac = g.pos - px0;
    float2 grow = ceil(frac);
    float2 sz  = float2(g.size);
    float2 uv0 = float2(g.uv_pos);
    float2 uvs = float2(g.uv_size);

    float2 offs[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f),
        float2(1.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
    };
    float2 o = offs[vid];
    float2 px = px0 + o * sz + o * grow;
    float2 pt = px / max(u.scale, 1e-4f);
    float2 ndc = to_ndc_pt(pt, u.viewport_pt);
    GlyphVOut out;
    out.pos = float4(ndc, 0.0f, 1.0f);
    out.uv = uv0 + o * uvs + o * grow * (uvs / max(sz, float2(1e-4f)));
    out.pt = pt;
    out.cell = o * sz + o * grow;
    out.color = g.color;
    out.clip_ix = g.clip_ix;
    out.frac = frac;
    out.size = sz;
    out.uv_rect = float4(uv0, uvs);
    return out;
}

static inline float txb_srgb_encode(float l) {
    return (l <= 0.0031308f) ? (l * 12.92f) : (1.055f * pow(max(l, 0.0031308f), 1.0f / 2.4f) - 0.055f);
}

static inline float txb_srgb_decode(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow(max(c + 0.055f, 0.09545f) / 1.055f, 2.4f);
}

static inline float txb_srgb_cov(float a, float ink_lin, float ink_srgb, float bg_srgb) {
    float bg_lin = txb_srgb_decode(bg_srgb);
    float denom = ink_lin - bg_lin;
    if (abs(denom) < 0.02f) return a;
    float target_lin = txb_srgb_decode(mix(bg_srgb, ink_srgb, a));
    return saturate((target_lin - bg_lin) / denom);
}

// Linear-light *_sRGB coverage transfer: analytically solves (1 - b) * bg_lin + b * ink_lin =
// srgb_decode(mix(bg_srgb, ink_srgb, a)) so hardware linear blending matches CoreGraphics sRGB
// stem weight on both light backdrops (pol == 1, bg_srgb = 0.94) and dark backdrops (pol == 2,
// bg_srgb = 0.06), including shared mid-luminance inks (#73787F) and theme accents.
static inline float txb_text_coverage(float cov, float luminance, uint pol) {
    float a = saturate(cov);
    float ink_lin = saturate(luminance);
    float ink_srgb = txb_srgb_encode(ink_lin);
    if (pol == 1u) return txb_srgb_cov(a, ink_lin, ink_srgb, 0.94f);
    if (pol == 2u) return txb_srgb_cov(a, ink_lin, ink_srgb, 0.06f);
    float t = smoothstep(0.35f, 0.65f, ink_srgb);
    return mix(txb_srgb_cov(a, ink_lin, ink_srgb, 0.94f), txb_srgb_cov(a, ink_lin, ink_srgb, 0.06f), t);
}

// Sample a glyph strictly inside its own [uv0, uv0 + uvs) texel rectangle, including fractional
// motion taps when presentation scaling makes one screen pixel span multiple atlas texels.
static inline float4 sample_glyph_atlas(texture2d<float> tex, GlyphVOut in) {
    constexpr sampler s(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    float2 half_texel = 0.5f / float2(tex.get_width(), tex.get_height());
    float2 uv_min = in.uv_rect.xy + half_texel;
    float2 uv_max = max(uv_min, in.uv_rect.xy + in.uv_rect.zw - half_texel);
    if (in.frac.x <= 0.0f && in.frac.y <= 0.0f) {
        return tex.sample(s, clamp(in.uv, uv_min, uv_max));
    }
    float2 uv_step = in.uv_rect.zw / max(in.size, float2(1e-4f));
    float2 here = float2(in.cell < in.size);
    float2 back = step(float2(1.0f), in.cell);
    float4 c00 = (here.x * here.y > 0.0f)
        ? tex.sample(s, clamp(in.uv, uv_min, uv_max)) : float4(0.0f);
    float4 c10 = (in.frac.x > 0.0f && back.x * here.y > 0.0f)
        ? tex.sample(s, clamp(in.uv - float2(uv_step.x, 0.0f), uv_min, uv_max)) : float4(0.0f);
    float4 c01 = (in.frac.y > 0.0f && here.x * back.y > 0.0f)
        ? tex.sample(s, clamp(in.uv - float2(0.0f, uv_step.y), uv_min, uv_max)) : float4(0.0f);
    float4 c11 = (in.frac.x > 0.0f && in.frac.y > 0.0f && back.x * back.y > 0.0f)
        ? tex.sample(s, clamp(in.uv - uv_step, uv_min, uv_max)) : float4(0.0f);
    return mix(mix(c00, c10, in.frac.x), mix(c01, c11, in.frac.x), in.frac.y);
}

fragment float4 glyph_fs(
    GlyphVOut in                  [[stage_in]],
    constant FrameUniforms &u     [[buffer(1)]],
    texture2d<float> atlas        [[texture(0)]],
    device const ClipRect *clips  [[buffer(2)]],
    constant float2 &target_px    [[buffer(4)]]
) {
    float coverage_scale = 1.0f;
    // Bits 0..15 select one of MAX_CLIPS (0xFFFF = none); bits 16..29 carry a 14-bit vertical
    // edge feather in 1/64 pt; bits 30..31 carry backdrop polarity (0/3 auto, 1 light, 2 dark).
    uint pol = in.clip_ix >> 30;
    uint slot = in.clip_ix & 0xFFFFu;
    if (slot < 16384u) {
        float2 pt = frag_pt(in.pos, u.viewport_pt, target_px, u.scale);
        ClipRect cr = clips[slot];
        float aa = 0.5f / max(u.scale, 1.0f);
        float cc = clip_coverage(cr, pt, aa);
        if (cc <= 0.0005f) discard_fragment();
        coverage_scale = cc;
        float4 box = cr.rect;
        uint feather = (in.clip_ix >> 16) & 0x3FFFu;
        if (feather != 0u) {
            float edge = min(pt.y - box.y, box.y + box.w - pt.y);
            coverage_scale *= saturate(edge * (64.0f / float(feather)));
        }
    }
    float cov = sample_glyph_atlas(atlas, in).r;
    if (cov <= 0.002f) discard_fragment();
    // Unpremultiply the linear run colour to judge polarity, then apply polarity-aware coverage.
    float4 lin = float4(in.color);
    float alpha = max(lin.a, 1e-6f);
    float luminance = saturate(dot(lin.rgb / alpha, float3(0.2126f, 0.7152f, 0.0722f)));
    float boosted = txb_text_coverage(cov, luminance, pol) * coverage_scale;
    if (boosted <= 0.002f) discard_fragment();
    return lin * boosted;
}

// One color-glyph instance (e.g. AppleColorEmoji) from the sRGB-premultiplied BGRA8 color-glyph
// atlas or a dedicated oversized BGRA8 glyph texture, sharing glyph_vs, clip/feather handling,
// and fractional-pixel motion with glyph_fs while preserving the glyph's own colors scaled by
// the run's opacity (in.color.a).
fragment float4 color_glyph_fs(
    GlyphVOut in                  [[stage_in]],
    constant FrameUniforms &u     [[buffer(1)]],
    texture2d<float> color_atlas  [[texture(0)]],
    device const ClipRect *clips  [[buffer(2)]],
    constant float2 &target_px    [[buffer(4)]]
) {
    float clip_cov = 1.0f;
    uint slot = in.clip_ix & 0xFFFFu;
    if (slot < 16384u) {
        float2 pt = frag_pt(in.pos, u.viewport_pt, target_px, u.scale);
        ClipRect cr = clips[slot];
        float aa = 0.5f / max(u.scale, 1.0f);
        float cc = clip_coverage(cr, pt, aa);
        if (cc <= 0.0005f) discard_fragment();
        clip_cov = cc;
        float4 box = cr.rect;
        uint feather = (in.clip_ix >> 16) & 0x3FFFu;
        if (feather != 0u) {
            float edge = min(pt.y - box.y, box.y + box.w - pt.y);
            clip_cov *= saturate(edge * (64.0f / float(feather)));
            if (clip_cov <= 0.0005f) discard_fragment();
        }
    }
    float4 tex = sample_glyph_atlas(color_atlas, in);
    if (tex.a <= 0.002f) discard_fragment();
    float alpha = saturate(float(in.color.a));
    float scale = alpha * clip_cov;
    if (tex.a * scale <= 0.002f) discard_fragment();
    float3 sr = clamp(tex.rgb / tex.a, float3(0.0f), float3(1.0f));
    float3 tex_lin = float3(txb_srgb_decode(sr.r), txb_srgb_decode(sr.g), txb_srgb_decode(sr.b)) * tex.a;
    return float4(tex_lin, tex.a) * scale;
}

// One icon instance from the BGRA8 icon atlas (sRGB-premultiplied, sampled unorm so bilinear
// filtering never applies sRGB decode to c_srgb * alpha), positioned by glyph_vs: positive color.a
// tints an alpha-mask symbol with linear-premultiplied color; negative color.a scales a full-color
// icon's opacity by -color.a; zero draws the decoded linear-premultiplied texel at full opacity.
fragment float4 icon_fs(
    GlyphVOut in                  [[stage_in]],
    constant FrameUniforms &u     [[buffer(1)]],
    texture2d<float> icon_atlas   [[texture(0)]],
    device const ClipRect *clips  [[buffer(2)]],
    constant float2 &target_px    [[buffer(4)]]
) {
    float clip_cov = 1.0f;
    if (in.clip_ix != 0xFFFFFFFFu && in.clip_ix < 16384u) {
        float aa = 0.5f / max(u.scale, 1.0f);
        clip_cov = clip_coverage(clips[in.clip_ix], frag_pt(in.pos, u.viewport_pt, target_px, u.scale), aa);
        if (clip_cov <= 0.0005f) discard_fragment();
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 tex = icon_atlas.sample(s, in.uv);
    if (tex.a <= 0.002f) discard_fragment();
    float4 tint = float4(in.color);
    if (tint.a > 0.001f) {
        return tint * (tex.a * clip_cov);
    }
    float op = tint.a < -0.001f ? -tint.a : 1.0f;
    float3 sr = clamp(tex.rgb / tex.a, float3(0.0f), float3(1.0f));
    float3 lin = float3(txb_srgb_decode(sr.r), txb_srgb_decode(sr.g), txb_srgb_decode(sr.b)) * tex.a;
    return float4(lin, tex.a) * (op * clip_cov);
}

// One stroke instance covers its curve's bounding box plus a point of feather; the fragment shader
// keeps only what lies within half_width of the centre line and inside the arc window.
vertex StrokeVOut stroke_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const StrokeInst *strokes [[buffer(0)]],
    constant FrameUniforms &u      [[buffer(1)]]
) {
    device const StrokeInst &s = strokes[iid];
    float pad = float(s.end_w.z) + 2.0f;
    float2 lo;
    float2 hi;
    if (s.meta.w == 2u) {
        float2 c = s.ctrl.xy;
        float r = float(s.end_w.x) + pad;
        lo = c - r;
        hi = c + r;
    } else {
        float2 p0 = s.ctrl.xy;
        float2 p1 = s.ctrl.zw;
        float2 p2 = s.end_w.xy;
        lo = min(p0, min(p1, p2)) - pad;
        hi = max(p0, max(p1, p2)) + pad;
    }
    float2 corners[6] = {
        float2(lo.x, lo.y), float2(hi.x, lo.y), float2(lo.x, hi.y),
        float2(hi.x, lo.y), float2(hi.x, hi.y), float2(lo.x, hi.y)
    };
    float2 pt = corners[vid];
    float2 ndc = to_ndc_pt(pt, u.viewport_pt);
    StrokeVOut out;
    out.pos = float4(ndc, 0.0f, 1.0f);
    out.pt = pt;
    out.iid = iid;
    return out;
}

static inline float2 bezier_at(float2 p0, float2 p1, float2 p2, float t) {
    float m = 1.0f - t;
    return m * m * p0 + 2.0f * m * t * p1 + t * t * p2;
}

// The t on a quadratic Bézier nearest p, by five Newton steps from the midpoint.
static inline float bezier_t(float2 p, float2 p0, float2 p1, float2 p2) {
    float t = 0.5f;
    for (int i = 0; i < 5; i++) {
        float u = 1.0f - t;
        float2 b = bezier_at(p0, p1, p2, t);
        float2 db = 2.0f * u * (p1 - p0) + 2.0f * t * (p2 - p1);
        t = clamp(t - dot(b - p, db) / (dot(db, db) + 1e-5f), 0.0f, 1.0f);
    }
    return t;
}

// Antiderivative of sqrt(u^2 + d2) for exact quadratic Bézier arc length (factor of 2 cancels).
static inline float bezier_speed_int(float u, float d2, float eps) {
    float r = sqrt(u * u + d2);
    float lt = (d2 > eps) ? (d2 * sign(u) * log(max((abs(u) + r) / sqrt(d2), 1.0f))) : 0.0f;
    return 0.5f * (u * r + lt);
}

// Half-arc-length integral int_0^t |a + x*b| dx where a = p1 - p0, b = p0 - 2*p1 + p2.
static inline float bezier_arc_len(float2 a, float2 b, float t) {
    float c2 = dot(a, a);
    float a2 = dot(b, b);
    if (a2 <= 1e-4f * c2) return t * length(a + (0.5f * t) * b);
    float sa = sqrt(a2);
    float u0 = dot(a, b) / sa;
    float u1 = u0 + sa * t;
    float d2 = max(c2 - u0 * u0, 0.0f);
    float eps = 1e-10f * max(c2, a2);
    return max((bezier_speed_int(u1, d2, eps) - bezier_speed_int(u0, d2, eps)) / sa, 0.0f);
}

// Safeguarded Newton inversion of normalized arc length target in (0, 1) to parameter t.
static inline float bezier_t_for_s(float2 a, float2 b, float total, float target) {
    if (target <= 0.0f || target >= 1.0f || total <= 1e-6f) return target;
    float goal = target * total;
    float lo = 0.0f;
    float hi = 1.0f;
    float t = target;
    for (int i = 0; i < 6; i++) {
        float err = bezier_arc_len(a, b, t) - goal;
        if (abs(err) <= 1e-5f * total) return t;
        if (err < 0.0f) { lo = t; } else { hi = t; }
        float spd = length(a + t * b);
        float cand = (spd > 1e-5f) ? (t - err / spd) : (0.5f * (lo + hi));
        t = (cand > lo && cand < hi) ? cand : (0.5f * (lo + hi));
    }
    return t;
}

fragment float4 stroke_fs(
    StrokeVOut in                    [[stage_in]],
    device const StrokeInst *strokes [[buffer(0)]],
    constant FrameUniforms &u        [[buffer(1)]],
    device const ClipRect *clips     [[buffer(2)]],
    constant float2 &target_px       [[buffer(4)]]
) {
    device const StrokeInst &s = strokes[in.iid];
    float aa = 0.75f / max(u.scale, 1.0f);
    float clip_cov = 1.0f;
    uint cix = s.meta.x;
    float2 pt = frag_pt(in.pos, u.viewport_pt, target_px, u.scale);
    if (cix != 0xFFFFFFFFu && cix < 16384u) {
        clip_cov = clip_coverage(clips[cix], pt, 0.5f / max(u.scale, 1.0f));
        if (clip_cov <= 0.0005f) discard_fragment();
    }
    float hw = float(s.end_w.z);
    float len = float(s.end_w.w);
    float2 p = pt;
    float s0 = float(s.arc.x);
    float s1 = float(s.arc.y);
    float feather = float(s.arc.z);
    float period = float(s.arc.w);
    bool dashed = (s.meta.z & 16u) != 0u && period > 0.01f;
    bool is_arc = (s.meta.w == 2u);
    float d;
    float t;
    if (is_arc) {
        // Where p falls along the swept angle, as a fraction of the sweep. Wrapping forward into
        // [0, 2*pi), or back into (-2*pi, 0] when the sweep runs the other way, keeps a sweep past
        // 180 degrees whole: rounding to the nearest full turn folds anything wider than a half
        // circle back on itself and cuts its far side off.
        float2 c = s.ctrl.xy;
        float2 v = p - c;
        d = abs(length(v) - float(s.end_w.x));
        float a0 = s.ctrl.z;
        float sweep = s.ctrl.w - a0;
        float ang = (dot(v, v) < 1e-12f) ? a0 : atan2(v.y, v.x);
        float rel = fmod(ang - a0, 6.2831853f);
        if (sweep >= 0.0f) {
            if (rel < 0.0f) rel += 6.2831853f;
        } else if (rel > 0.0f) {
            rel -= 6.2831853f;
        }
        t = (sweep == 0.0f) ? 0.0f : rel / sweep;
    } else {
        float2 p0 = s.ctrl.xy;
        float2 p1 = s.ctrl.zw;
        float2 p2 = s.end_w.xy;
        t = bezier_t(p, p0, p1, p2);
        d = length(p - bezier_at(p0, p1, p2, t));
    }
    bool use_arc_len = false;
    float2 ba = float2(0.0f);
    float2 bb = float2(0.0f);
    float bez_total = 0.0f;
    float t_raw = t;
    if (!is_arc && (s0 > 0.0f || s1 < 1.0f || feather > 0.01f || dashed)) {
        float2 p0 = s.ctrl.xy;
        float2 p1 = s.ctrl.zw;
        float2 p2 = s.end_w.xy;
        ba = p1 - p0;
        bb = p0 - 2.0f * p1 + p2;
        if (dot(bb, bb) > 1e-4f * dot(ba, ba)) {
            bez_total = bezier_arc_len(ba, bb, 1.0f);
            if (bez_total > 1e-6f) {
                use_arc_len = true;
                t = (t_raw <= 0.0f) ? 0.0f : ((t_raw >= 1.0f) ? 1.0f : clamp(bezier_arc_len(ba, bb, t_raw) / bez_total, 0.0f, 1.0f));
            }
        }
    }
    // A round cap is a disc of the half width at each end of the visible window, so its distance
    // folds in before the window discards anything: a sliced line and a ring alike keep a clean
    // round end instead of a butt cut, and only the ends the window actually shows get a cap.
    if ((s.meta.z & 1u) != 0u) {
        float2 e0;
        float2 e1;
        if (is_arc) {
            float2 c = s.ctrl.xy;
            float r = float(s.end_w.x);
            float a0 = s.ctrl.z;
            float sweep = s.ctrl.w - a0;
            e0 = c + r * float2(cos(a0 + sweep * s0), sin(a0 + sweep * s0));
            e1 = c + r * float2(cos(a0 + sweep * s1), sin(a0 + sweep * s1));
        } else {
            float2 p0 = s.ctrl.xy;
            float2 p1 = s.ctrl.zw;
            float2 p2 = s.end_w.xy;
            float t0 = use_arc_len ? bezier_t_for_s(ba, bb, bez_total, s0) : s0;
            float t1 = use_arc_len ? bezier_t_for_s(ba, bb, bez_total, s1) : s1;
            e0 = bezier_at(p0, p1, p2, t0);
            e1 = bezier_at(p0, p1, p2, t1);
        }
        float d0 = length(p - e0);
        float d1 = length(p - e1);
        float cap_d = min(d0, d1);
        if (t < s0 || t > s1) {
            if (cap_d > hw + aa) discard_fragment();
            d = cap_d;
            t = (d0 <= d1) ? s0 : s1;
        } else {
            d = min(d, cap_d);
        }
    } else {
        if (t < s0 || t > s1) discard_fragment();
        if (!is_arc) {
            float2 p0 = s.ctrl.xy;
            float2 p1 = s.ctrl.zw;
            float2 p2 = s.end_w.xy;
            if (s0 <= 0.0f && t_raw <= 0.0f) {
                float2 tg0 = p1 - p0;
                if (dot(tg0, tg0) < 1e-8f) tg0 = p2 - p0;
                if (dot(p - p0, tg0) < 0.0f) discard_fragment();
            }
            if (s1 >= 1.0f && t_raw >= 1.0f) {
                float2 tg1 = p2 - p1;
                if (dot(tg1, tg1) < 1e-8f) tg1 = p2 - p0;
                if (dot(p - p2, tg1) > 0.0f) discard_fragment();
            }
        }
    }
    float cov = clamp((hw + 0.5f * aa - d) / max(aa, 1e-4f), 0.0f, 1.0f) * clip_cov;
    if (cov <= 0.002f) discard_fragment();
    float fade = 1.0f;
    if (feather > 0.01f) {
        float span = max(len * u.scale, 1e-3f);
        fade = clamp((t - s0) * span / feather, 0.0f, 1.0f);
        fade = fade * fade;
    }
    if (dashed) {
        float duty = float(s.meta.y) / 255.0f;
        if (fract(t * len / period) > duty) discard_fragment();
    }
    float4 ink = float4(s.ink);
    float a = ink.a * cov * fade;
    if (a <= 0.0005f) discard_fragment();
    float4 out_col = float4(ink.rgb * cov * fade, a);
    if (feather > 0.01f) {
        out_col.rgb = ign_dither_srgb(in.pos.xy, out_col);
    }
    return out_col;
}

// One image instance is its rect as two triangles, its texture coordinates spread across it.
vertex ImageVOut image_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const ImageInst *images [[buffer(0)]],
    constant FrameUniforms &u      [[buffer(1)]]
) {
    device const ImageInst &m = images[iid];
    float2 offs[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f),
        float2(1.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
    };
    float2 o = offs[vid];
    float2 pt = m.rect.xy + o * m.rect.zw;
    float2 ndc = to_ndc_pt(pt, u.viewport_pt);
    ImageVOut out;
    out.pos = float4(ndc, 0.0f, 1.0f);
    out.pt = pt;
    out.uv = mix(m.uv.xy, m.uv.zw, o);
    out.iid = iid;
    return out;
}

// The texture holds sRGB texels the sampler reads back linear, straight alpha unless bit 0 of
// `texels` says an external texture's are premultiplied already: premultiply, then tint.
fragment float4 image_fs(
    ImageVOut in                   [[stage_in]],
    device const ImageInst *images [[buffer(0)]],
    constant uint &texels          [[buffer(1)]],
    device const ClipRect *clips   [[buffer(2)]],
    constant FrameUniforms &u      [[buffer(3)]],
    constant float2 &target_px     [[buffer(4)]],
    texture2d<float> tex           [[texture(0)]]
) {
    device const ImageInst &m = images[in.iid];
    float clip_cov = 1.0f;
    float2 pt = frag_pt(in.pos, u.viewport_pt, target_px, u.scale);
    if ((m.flags & 32u) != 0u) {
        uint cslot = m.flags >> 16u;
        if (cslot >= 16384u) discard_fragment();
        clip_cov = clip_coverage(clips[cslot], pt, 0.5f / max(u.scale, 1.0f));
        if (clip_cov <= 0.0005f) discard_fragment();
    } else if (clip_reject(m.clip, pt)) {
        discard_fragment();
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 c = tex.sample(s, in.uv);
    float4 pm = (texels & 1u) != 0u ? c : float4(c.rgb * c.a, c.a);
    float4 out_col = pm * float4(m.tint) * clip_cov;
    if (out_col.a <= 0.0005f) discard_fragment();
    return out_col;
}

// Frosted backdrop. vs_fullscreen covers the target with one triangle; fs_blur is one direction of a
// 9-tap separable Gaussian whose taps are texel_step apart, so six ping-pong passes at three spacings
// (horizontal then vertical each) on half-point (quarter-Retina) targets give a wide, smooth blur. The
// source is linear-premultiplied, so the blur is too.
struct FullscreenVOut {
    float4 pos [[position]];
    float2 uv;
};

constant float BLUR_WEIGHTS[5] = { 0.2270270270f, 0.1945945946f, 0.1216216216f, 0.0540540541f, 0.0162162162f };

vertex FullscreenVOut vs_fullscreen(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1u) & 2u), float(vid & 2u));
    FullscreenVOut out;
    out.pos = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
    out.uv = float2(p.x, 1.0f - p.y);
    return out;
}

fragment float4 fs_blur(
    FullscreenVOut in            [[stage_in]],
    texture2d<float> src         [[texture(0)]],
    constant float2 &texel_step  [[buffer(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 acc = src.sample(s, in.uv) * BLUR_WEIGHTS[0];
    for (uint i = 1u; i < 5u; i++) {
        float2 o = texel_step * float(i);
        acc += (src.sample(s, in.uv + o) + src.sample(s, in.uv - o)) * BLUR_WEIGHTS[i];
    }
    return acc;
}

// Page-gather mip downsample: one fullscreen triangle writes a half-resolution level as the
// average of four bilinear taps at the source texel centers of the 2x2 block (odd dimensions
// clamp at the edge). Mirrors Foundation's 2x box downsample of the page snapshot.
fragment float4 fs_mip(
    FullscreenVOut in            [[stage_in]],
    texture2d<float> src         [[texture(0)]],
    constant float2 &texel       [[buffer(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 o = texel * 0.5f;
    float4 c = src.sample(s, in.uv + float2(-o.x, -o.y))
             + src.sample(s, in.uv + float2( o.x, -o.y))
             + src.sample(s, in.uv + float2(-o.x,  o.y))
             + src.sample(s, in.uv + float2( o.x,  o.y));
    return c * 0.25f;
}

// ---- Foundation page gather / ripple (Toast arrival) ----------------
// Port of Foundation's liquid_glass_widgets shaders/glass_gather.frag (MIT, Noman Ijaz) and
// glass_gather_field.dart. The six page textures are the full-resolution capture (level 0) plus
// five half-resolution mip levels, sampled trilinearly by gather_page(); gather_soft_page() reads
// them in a 16-tap golden-angle spiral at the mip level that fits the tap radius. The output is
// premultiplied over the live page and only shows where the picture differs from it.
struct GatherUniforms {
    float4 rect;     // origin.x, origin.y, span, reach (logical pt)
    float4 clip;     // displacement scale, gather, haze, front
    float4 radii;    // crest half width, ring, pull (lean.x), falloff (lean.y)
    float4 wave;     // blur haze, crest, trough, wake (logical pt)
    float4 fill;     // chromatic split, keep corner radius, keep softness, keep enabled
    float4 keep;     // kept rect centre xy and half size zw (logical pt)
    float4 shadow;   // mode, slot, 0, 0
    float4 viewport; // logical viewport xy, device pixel ratio, 0
};

// ---- Foundation Sweep live-page wave (QUAD_PAGE_WAVE) ----------------
// Port of Foundation's liquid_glass_widgets glass_wave.frag live-page path (content <= 0.5)
// plus glass_wave_model.dart's front geometry, palette expansion from four base colours,
// procedural rim lumps and procedural particles. The two kind-9 companion blocks follow
// ui.engine.page_wave_params; hosts accept up to three blocks. Geometry runs in Foundation's
// virtual units (screen point / k, k = clamp(sqrt(W*H/(393*852)), 0.6, 2.2)).
struct WaveUniforms {
    float4 p[3][7]; // up to three 28-lane kind-9 blocks (rect, clip, radii, border, fill, second_ink, shadow)
    float4 viewport; // logical viewport xy (pt), device pixel ratio, flags (> 0.5 = encoded target)
};

struct WaveData {
    float ox, oy, bx, by, bw, bh, progress, time;
    float kind, radius, spine, squash;
    float tilt, swell, energy, gravity;
    float glow, clear, rim, hold;
    float launched, hair_clear, amplitude, lens_width;
    float aberration, blur, blur_ahead, blur_behind;
    float lead, tail, strength, near_sigma;
    float seed, ring, light, moved;
    float rim_width, rim_softness, rim_uneven, rim_pulse;
    float hair_w, hair_o, hair_white;
    float3 c0, c1, c2, c3;
};

struct WaveField {
    float d;
    float2 n;
    float2 q;
    float2 raw;
    float g;
};

struct WavePal {
    float3 c[7];
    float3 ahead;
    float3 behind;
};

struct WaveSpot {
    float2 pos;
    float a;
    float radius;
};

constant float WAVE_PI = 3.14159265f;

static inline float wave_lane(constant WaveUniforms &wu, int block, int lane) {
    return wu.p[block][lane >> 2][lane & 3];
}

static inline float wave_smooth(float a, float b, float x) {
    float t = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline WaveData wave_unpack(constant WaveUniforms &wu, float k) {
    WaveData d;
    float inv = 1.0f / max(k, 1e-4f);
    d.ox = wave_lane(wu, 0, 0) * inv;
    d.oy = wave_lane(wu, 0, 1) * inv;
    d.bx = wave_lane(wu, 0, 2) * inv;
    d.by = wave_lane(wu, 0, 3) * inv;
    d.bw = wave_lane(wu, 0, 4) * inv;
    d.bh = wave_lane(wu, 0, 5) * inv;
    d.progress = wave_lane(wu, 0, 6);
    d.time = wave_lane(wu, 0, 7);
    d.kind = wave_lane(wu, 0, 8);
    d.radius = wave_lane(wu, 0, 9) * inv;
    d.spine = wave_lane(wu, 0, 10) * inv;
    d.squash = wave_lane(wu, 0, 11);
    d.tilt = wave_lane(wu, 0, 12);
    d.swell = wave_lane(wu, 0, 13) * inv;
    d.energy = wave_lane(wu, 0, 14);
    d.gravity = wave_lane(wu, 0, 15) * inv;
    d.glow = wave_lane(wu, 0, 16);
    d.clear = wave_lane(wu, 0, 17) * inv;
    d.rim = wave_lane(wu, 0, 18);
    d.hold = wave_lane(wu, 0, 19) * inv;
    d.launched = wave_lane(wu, 0, 20);
    d.hair_clear = wave_lane(wu, 0, 21) * inv;
    d.amplitude = wave_lane(wu, 0, 22) * inv;
    d.lens_width = wave_lane(wu, 0, 23) * inv;
    d.aberration = wave_lane(wu, 0, 24);
    d.blur = wave_lane(wu, 0, 25) * inv;
    d.blur_ahead = wave_lane(wu, 0, 26) * inv;
    d.blur_behind = wave_lane(wu, 0, 27) * inv;
    d.lead = wave_lane(wu, 1, 0) * inv;
    d.tail = wave_lane(wu, 1, 1) * inv;
    d.strength = wave_lane(wu, 1, 2);
    d.near_sigma = wave_lane(wu, 1, 3) * inv;
    d.seed = wave_lane(wu, 1, 4);
    d.ring = wave_lane(wu, 1, 5);
    d.light = wave_lane(wu, 1, 6);
    d.moved = wave_lane(wu, 1, 7);
    d.rim_width = wave_lane(wu, 1, 8) * inv;
    d.rim_softness = wave_lane(wu, 1, 9) * inv;
    d.rim_uneven = wave_lane(wu, 1, 10);
    d.rim_pulse = wave_lane(wu, 1, 11);
    d.hair_w = wave_lane(wu, 1, 12) * inv;
    d.hair_o = wave_lane(wu, 1, 13);
    d.hair_white = wave_lane(wu, 1, 14);
    float c0r = clamp(wave_lane(wu, 1, 16), 0.0f, 1.0f);
    float c0g = clamp(wave_lane(wu, 1, 17), 0.0f, 1.0f);
    float c0b = clamp(wave_lane(wu, 1, 18), 0.0f, 1.0f);
    float c1r = clamp(wave_lane(wu, 1, 19), 0.0f, 1.0f);
    float c1g = clamp(wave_lane(wu, 1, 20), 0.0f, 1.0f);
    float c1b = clamp(wave_lane(wu, 1, 21), 0.0f, 1.0f);
    float c2r = clamp(wave_lane(wu, 1, 22), 0.0f, 1.0f);
    float c2g = clamp(wave_lane(wu, 1, 23), 0.0f, 1.0f);
    float c2b = clamp(wave_lane(wu, 1, 24), 0.0f, 1.0f);
    float c3r = clamp(wave_lane(wu, 1, 25), 0.0f, 1.0f);
    float c3g = clamp(wave_lane(wu, 1, 26), 0.0f, 1.0f);
    float c3b = clamp(wave_lane(wu, 1, 27), 0.0f, 1.0f);
    d.c0 = float3(c0r, c0g, c0b);
    d.c1 = float3(c1r, c1g, c1b);
    d.c2 = float3(c2r, c2g, c2b);
    d.c3 = float3(c3r, c3g, c3b);
    return d;
}

static inline float wave_dither(float2 pixel_pos) {
    float n = fract(52.9829189f * fract(dot(pixel_pos, float2(0.06711056f, 0.00583715f))));
    return n - 0.5f;
}

static inline float3 wave_srgb_to_linear(float3 c) {
    float3 x = clamp(c, float3(0.0f), float3(1.0f));
    return mix(x / 12.92f, pow((x + float3(0.055f)) / 1.055f, float3(2.4f)),
               step(float3(0.04045f), x));
}

static inline float3 wave_oklab_from_srgb(float3 rgb) {
    float r = rgb.x <= 0.04045f ? rgb.x / 12.92f : pow((rgb.x + 0.055f) / 1.055f, 2.4f);
    float g = rgb.y <= 0.04045f ? rgb.y / 12.92f : pow((rgb.y + 0.055f) / 1.055f, 2.4f);
    float b = rgb.z <= 0.04045f ? rgb.z / 12.92f : pow((rgb.z + 0.055f) / 1.055f, 2.4f);
    float l = pow(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 1.0f / 3.0f);
    float m = pow(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 1.0f / 3.0f);
    float s = pow(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 1.0f / 3.0f);
    return float3(
        0.2104542553f * l + 0.793617785f * m - 0.0040720468f * s,
        1.9779984951f * l - 2.428592205f * m + 0.4505937099f * s,
        0.0259040371f * l + 0.7827717662f * m - 0.808675766f * s
    );
}

static inline float3 wave_oklab_to_srgb(float3 c) {
    float l = c.x + 0.3963377774f * c.y + 0.2158037573f * c.z;
    float m = c.x - 0.1055613458f * c.y - 0.0638541728f * c.z;
    float s = c.x - 0.0894841775f * c.y - 1.2914855480f * c.z;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    float3 lin = clamp(float3(
        4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s
    ), float3(0.0f), float3(1.0f));
    float3 hi = 1.055f * pow(lin, float3(1.0f / 2.4f)) - 0.055f;
    return mix(12.92f * lin, hi, step(float3(0.0031308f), lin));
}

static inline WavePal wave_make_palette(WaveData d) {
    WavePal p;
    p.c[0] = wave_oklab_from_srgb(d.c1);
    p.c[1] = wave_oklab_from_srgb(d.c2);
    p.c[2] = wave_oklab_from_srgb(d.c0);
    p.c[3] = wave_oklab_from_srgb(d.c3);
    p.c[4] = p.c[0];
    p.c[5] = wave_oklab_from_srgb(mix(d.c2, d.c3, 0.5f));
    p.c[6] = wave_oklab_from_srgb(mix(d.c1, d.c0, 0.5f));
    p.ahead = wave_oklab_from_srgb(d.c3);
    p.behind = wave_oklab_from_srgb(d.c0);
    return p;
}

static inline float3 wave_palette_pick(int i, WavePal p) {
    if (i <= 0) return p.c[0];
    if (i == 1) return p.c[1];
    if (i == 2) return p.c[2];
    if (i == 3) return p.c[3];
    if (i == 4) return p.c[4];
    if (i == 5) return p.c[5];
    return p.c[6];
}

static inline float3 wave_palette_at(float u, WavePal p) {
    float x = fract(u) * 7.0f;
    int i = min(int(x), 6);
    int j = i == 6 ? 0 : i + 1;
    float m = fract(x);
    m = m * m * (3.0f - 2.0f * m);
    return mix(wave_palette_pick(i, p), wave_palette_pick(j, p), m);
}

static inline WaveField wave_field_at(WaveData d, float2 p) {
    float2 raw = p - float2(d.ox, d.oy);
    float cs = cos(d.tilt);
    float sn = sin(d.tilt);
    float2 q = float2(cs * raw.x + sn * raw.y, -sn * raw.x + cs * raw.y);
    float mx = q.x * d.squash;
    float2 v = float2(max(fabs(mx) - d.spine, 0.0f), q.y);
    float l = max(length(v), 1e-3f);
    float2 grad = float2(v.x * sign(q.x) * d.squash, v.y) / l;
    float g = max(length(grad), 1e-3f);
    float bend;
    if (d.ring > 0.5f) {
        float a = atan2(q.y, q.x);
        bend = 0.62f * sin(2.0f * a + d.time * 1.1f)
             + 0.38f * sin(3.0f * a - d.time * 1.5f + 1.7f);
    } else {
        float s = mx * 0.0058f;
        bend = 0.62f * sin(s + d.time * 1.1f)
             + 0.38f * sin(s * 2.1f - d.time * 1.5f + 1.7f);
    }
    float2 n = grad / g;
    WaveField o;
    o.d = (l - d.radius) / g + d.swell * bend;
    o.n = float2(cs * n.x - sn * n.y, sn * n.x + cs * n.y);
    o.q = q;
    o.raw = raw;
    o.g = g;
    return o;
}

static inline float wave_held_at(WaveData d, float2 p) {
    if (d.hold <= 0.0f) return 1.0f;
    return smoothstep(d.hold * 0.9f, d.hold * 1.8f, length(p - float2(d.ox, d.oy)));
}

static inline float wave_edge_sdf_box(float2 p, float2 half_size) {
    float2 q = fabs(p) - half_size;
    return length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f);
}

static inline float2 wave_perimeter_at(float2 p, float2 half_size, float r) {
    float ex = max(half_size.x - r, 0.0f);
    float ey = max(half_size.y - r, 0.0f);
    float arc = 0.5f * WAVE_PI * r;
    float P = 4.0f * (ex + ey + arc);
    float ax = fabs(p.x);
    float ay = fabs(p.y);
    if (ax > ex && ay > ey) {
        float2 v = p - float2(sign(p.x) * ex, sign(p.y) * ey);
        float a;
        float base;
        if (p.x >= 0.0f && p.y < 0.0f) {
            a = atan2(v.x, -v.y);
            base = ex;
        } else if (p.x >= 0.0f) {
            a = atan2(v.y, v.x);
            base = ex + arc + 2.0f * ey;
        } else if (p.y >= 0.0f) {
            a = atan2(-v.x, v.y);
            base = 3.0f * ex + 2.0f * arc + 2.0f * ey;
        } else {
            a = atan2(-v.y, -v.x);
            base = 3.0f * ex + 3.0f * arc + 4.0f * ey;
        }
        return float2(base + r * clamp(a, 0.0f, 0.5f * WAVE_PI), P);
    }
    bool side_hit = ax > ex ? true : (ay > ey ? false : (half_size.x - ax) < (half_size.y - ay));
    if (side_hit) {
        return float2(
            p.x >= 0.0f
                ? ex + arc + (p.y + ey)
                : 3.0f * ex + 3.0f * arc + 2.0f * ey + (ey - p.y),
            P
        );
    }
    return float2(
        p.y < 0.0f
            ? (p.x >= 0.0f ? p.x : P + p.x)
            : ex + 2.0f * arc + 2.0f * ey + (ex - p.x),
        P
    );
}

static inline float wave_lump_hash(float i, float a, float b) {
    float v = sin(i * a + b) * 43758.5453f;
    return v - floor(v);
}

static inline float wave_lump_term(float s, float P, float lx, float ly, float lz) {
    float ds = s - lx;
    ds -= P * floor(ds / P + 0.5f);
    float k = ds / max(ly, 1e-3f);
    return lz * exp(-k * k);
}

static inline float wave_rim_thickness(float s, float P, WaveData d) {
    float t = 0.08f;
    for (int i = 0; i < 7; i++) {
        float fi = (float)i + d.seed;
        float a = wave_lump_hash(fi, 12.9898f, 1.3f);
        float b = wave_lump_hash(fi, 78.233f, 4.1f);
        float c = wave_lump_hash(fi, 39.425f, 2.7f);
        float centre = (P * ((float)i + 0.35f * a)) / 7.0f
            + d.time * (-22.0f + 44.0f * b) * (1.0f + 2.0f * d.rim_pulse);
        float len = (P / 7.0f) * (0.2f + 0.25f * c);
        float breath = (0.25f + 0.3f * d.rim_pulse)
            * sin(d.time * (1.1f + 1.2f * a) * (1.0f + d.rim_pulse) + (float)i * 2.4f);
        float z = (0.2f + 2.6f * b) * (1.0f + breath);
        t += wave_lump_term(s, P, centre, len, z);
    }
    return t / 1.0498f;
}

static inline float wave_scatter(float i, float step) {
    float v = i * step;
    return v - floor(v);
}

static inline float wave_particle_hash(float i, float n, float salt) {
    float v = sin(i * 12.9898f + n * 78.233f + salt * 37.719f) * 43758.5453f;
    return v - floor(v);
}

static inline WaveSpot wave_particle_at(float index, WaveData d, float4 source, float k) {
    float is_ring = d.ring > 0.5f ? 1.0f : 0.0f;
    bool sideways = is_ring < 0.5f && d.kind > 2.5f && d.kind < 4.5f;
    float anticipation = is_ring > 0.5f ? 0.25f : 0.5f;
    float particle_gap = is_ring > 0.5f ? 11.0f : 24.0f;
    float particle_reach = is_ring > 0.5f ? 90.0f : 150.0f;
    float particle_flight = is_ring > 0.5f ? 18.0f : 30.0f;
    float spread = is_ring > 0.5f ? 0.64f : 1.0f;
    float life_base = is_ring > 0.5f ? 3.93f : 2.19f;
    float small = wave_scatter(index, 0.5497004779f);
    float v754 = wave_scatter(index, 0.7548776662f);
    float column = (v754 * 2.0f - 1.0f) * 0.92f;
    float heading = v754 * 2.0f * WAVE_PI;
    float pace = 0.35f + 0.72f * sqrt(wave_scatter(index, 0.8191725134f));
    float drift = 15.0f + 50.0f * wave_scatter(index, 0.6710436067f);
    float sway = 3.0f + 11.0f * wave_scatter(index, 0.4142135624f);
    float sway_rate = 2.5f + 3.5f * wave_scatter(index, 0.7320508076f);
    float twinkle_rate = 8.0f + 12.0f * wave_scatter(index, 0.2360679775f);
    float phase = wave_scatter(index, 0.6180339887f) * 2.0f * WAVE_PI;
    float life = life_base * (0.4f + 0.6f * wave_scatter(index, 0.6457513111f));
    float particle_size = 1.8f / sqrt(k);
    float size = particle_size * (0.55f + 0.45f * small * small);
    float brightness = 0.3f + 0.7f * wave_scatter(index, 0.6055512755f);
    float hop = 0.16f + 0.14f * wave_scatter(index, 0.1231056256f);
    float hop_offset = wave_scatter(index, 0.472135955f);
    float twinkle = 0.5f + 0.5f * sin(d.time * twinkle_rate + phase);
    float glint = brightness * (0.7f + 0.3f * twinkle);
    float mid_x = source.x + source.z * 0.5f;
    float mid_y = source.y + source.w * 0.5f;
    WaveSpot spot;
    spot.pos = float2(0.0f);
    spot.a = 0.0f;
    spot.radius = max(size * 0.5f, 0.35f / max(k, 1e-4f));
    if (d.launched <= 0.5f) {
        if (is_ring > 0.5f) return spot; // gatherDots = 0 around a centre ring
        float hops = d.time / hop + hop_offset;
        float count = floor(hops);
        float along = hops - count;
        float hopping = wave_smooth(0.0f, 0.25f, along) * (1.0f - wave_smooth(0.55f, 1.0f, along));
        float ending = 1.0f - wave_smooth(anticipation * 0.75f, anticipation, d.time);
        float sparkle = wave_smooth(0.0f, max(anticipation, 0.001f) * 0.35f, d.time);
        float a = sparkle * hopping * ending * glint;
        float half_w = sideways ? source.w * 0.5f : source.z * 0.5f;
        float face = sideways ? source.z * 0.5f : source.w * 0.5f;
        float x = (wave_particle_hash(index, count, 1.0f) * 2.0f - 1.0f) * (half_w + 24.0f);
        float nearest = particle_gap + particle_flight;
        float away = nearest + max(particle_reach - nearest, 0.0f)
            * wave_particle_hash(index, count, 2.0f);
        float corner = min(source.z, source.w) * 0.5f;
        float far = face + away;
        float landing = min(max(x, -half_w + corner), half_w - corner);
        float start_x = sideways ? mid_x + far : mid_x + x;
        float start_y = sideways ? mid_y + x : mid_y - far;
        float dx = (sideways ? mid_x + face : mid_x + landing) - start_x;
        float dy = (sideways ? mid_y + landing : mid_y - face) - start_y;
        float len = max(sqrt(dx * dx + dy * dy), 1.0f);
        float travelled = particle_flight * along * along;
        spot.pos = float2(start_x + (dx / len) * travelled, start_y + (dy / len) * travelled);
        spot.a = a;
        return spot;
    }
    float flying = max(d.time - anticipation, 0.0f);
    float burning = 1.0f - wave_smooth(life * 0.55f, life, flying);
    float a = burning * glint;
    float swaying = sway * sin(sway_rate * flying + phase) * min(flying / 0.25f, 1.0f);
    if (is_ring > 0.5f) {
        float edge = min(source.z, source.w) * 0.5f;
        float dist = edge + ((d.radius - edge) * pace + drift * flying) * spread;
        float dx = cos(heading);
        float dy = sin(heading);
        spot.pos = float2(d.ox + dx * dist - dy * swaying, d.oy + dy * dist + dx * swaying);
        spot.a = a;
        return spot;
    }
    float start = min(source.z, source.w) * 0.5f;
    float widening = 1.0f + 0.22f * d.moved * pace * spread;
    float xx = ((column * (sideways ? source.w : source.z)) * 0.5f) * widening + swaying;
    float h = (start + (d.radius - start) * pace * spread)
        * (1.0f - 0.3f * column * column) + drift * flying * spread;
    float cs = cos(d.tilt);
    float sn = sin(d.tilt);
    spot.pos = float2(d.ox + cs * xx + sn * h, d.oy + sn * xx - cs * h);
    spot.a = a;
    return spot;
}

fragment float4 fs_wave(
    FullscreenVOut in            [[stage_in]],
    constant WaveUniforms &wu    [[buffer(0)]]
) {
    float2 vp = max(wu.viewport.xy, float2(1.0f));
    float dpr = max(wu.viewport.z, 1.0f);
    float k = clamp(sqrt((vp.x * vp.y) / (393.0f * 852.0f)), 0.6f, 2.2f);
    float2 size = vp / k;
    WaveData d = wave_unpack(wu, k);
    float2 pt = in.uv * vp;
    float2 p = pt / k;
    // Foundation's top/right sweeps flip the virtual page before evaluating the field.
    if (d.kind > 0.5f && d.kind < 1.5f) p.y = size.y - p.y;
    else if (d.kind > 3.5f && d.kind < 4.5f) p.x = size.x - p.x;
    float4 source = float4(d.bx, d.by, d.bw, d.bh);
    if (d.ring > 0.5f && !(d.bw > 0.0f && d.bh > 0.0f)) {
        source = float4(size.x * 0.5f - 29.0f, size.y * 0.5f - 29.0f, 58.0f, 58.0f);
    } else if (d.ring <= 0.5f && d.kind > 0.5f && d.kind < 2.5f) {
        source = float4(24.0f, size.y - 20.0f, size.x - 48.0f, 40.0f);
    } else if (d.ring <= 0.5f && d.kind > 2.5f && d.kind < 4.5f) {
        source = float4(-20.0f, 24.0f, 40.0f, size.y - 48.0f);
    }
    float anticipation = d.ring > 0.5f ? 0.25f : 0.5f;
    bool launched = d.launched > 0.5f;
    float particle_life_base = d.ring > 0.5f ? 3.93f : 2.19f;
    bool dots_active = d.time > 0.0f &&
        (launched ? (d.time - anticipation) < particle_life_base : d.ring < 0.5f);
    bool ring = d.ring > 0.5f;
    float time = d.time;
    float glow = d.glow;
    float rim = d.rim;
    float2 c = p - size * 0.5f;
    float inset = max(-wave_edge_sdf_box(c, size * 0.5f), 0.0f);
    float rim_width = d.rim_width;
    float rim_uneven = d.rim_uneven;
    float hair_w = d.hair_w;
    bool near_edge = rim > 0.0f &&
        inset < max(rim_width * 2.2f * (1.0f + 1.9f * rim_uneven), hair_w * 0.5f + 0.75f);

    float3 rgb = float3(0.0f);
    float over = 0.0f;
    if (glow > 0.0f || near_edge) {
        WaveField w = wave_field_at(d, p);
        float held = wave_held_at(d, p);
        float turn = atan2(w.q.y, w.q.x);
        float along = w.q.x * 0.0068f;
        float lobes = ring
            ? 0.5f + 0.5f * sin(2.0f * turn + time * 1.4f) * cos(turn - time * 0.7f + 1.2f)
            : 0.5f + 0.5f * sin(along * 1.3f + time * 1.4f) * cos(along * 0.6f - time * 0.7f + 1.2f);
        float bandA = 0.0f;
        if (glow > 0.0f && w.d < d.lead) {
            if (w.d >= 0.0f) {
                float kk = 1.0f - w.d / max(d.lead, 1e-3f);
                bandA = kk * kk * kk * (kk * (kk * 6.0f - 15.0f) + 10.0f);
            } else {
                bandA = pow(1.0f - clamp(-w.d / max(d.tail * mix(0.6f, 1.3f, lobes), 1e-3f), 0.0f, 1.0f), 2.3f);
            }
            bandA *= glow * d.strength * mix(0.6f, 1.0f, exp(-inset / 140.0f)) * held;
        }
        float rimA = 0.0f;
        float hairA = 0.0f;
        float shimmer = 0.5f;
        if (near_edge) {
            float2 edge = wave_perimeter_at(c, size * 0.5f, 0.0f);
            float thickness = 1.0f;
            if (rim_uneven > 0.0f) {
                thickness = max(1.0f + (wave_rim_thickness(edge.x, edge.y, d) - 1.0f) * rim_uneven, 0.04f);
            }
            float hk = inset / max(rim_width * thickness, 1e-3f);
            float hug = exp(-hk * hk);
            float reached = 1.0f - smoothstep(-d.lead * 0.7f, d.lead * 0.5f, w.d);
            float kept = smoothstep(-d.rim_softness, d.rim_softness, w.d + (d.radius - d.clear) / w.g);
            shimmer = 0.5f + 0.5f * sin(time * 3.4f - edge.x / max(edge.y, 1e-3f) * 4.0f * WAVE_PI);
            rimA = hug * reached * kept * rim * mix(1.0f, 0.7f + 0.3f * shimmer, d.rim_pulse);
            if (hair_w > 0.0f) {
                float line = 1.0f - smoothstep(hair_w * 0.5f, hair_w * 0.5f + 0.75f, inset);
                float hair_kept = smoothstep(-d.rim_softness, d.rim_softness,
                    w.d + (d.radius - d.hair_clear) / w.g);
                hairA = line * reached * hair_kept * rim * d.hair_o
                    * mix(0.5f, 1.0f, smoothstep(0.1f, 1.5f, thickness))
                    * mix(1.0f, 0.55f + 0.45f * shimmer, d.rim_pulse);
            }
        }
        float a = 1.0f - (1.0f - bandA) * (1.0f - rimA);
        float total = 1.0f - (1.0f - a) * (1.0f - hairA);
        if (total > 0.0005f) {
            float aroundA = atan2(c.y / size.y, c.x / size.x);
            float flow = 0.62f
                + (ring ? turn / (2.0f * WAVE_PI) : along * 0.2f)
                + time * 0.13f + w.d * 0.0015f
                + (ring ? 0.0f : 0.05f * sin(w.q.y * 0.009f + time));
            WavePal pal = wave_make_palette(d);
            float3 lab = wave_palette_at(flow, pal);
            float da = (w.d - 30.0f) / 50.0f;
            float db = (w.d + 84.0f) / 72.0f;
            lab = mix(lab, pal.ahead, 0.5f * exp(-da * da));
            lab = mix(lab, pal.behind, 0.5f * exp(-db * db));
            lab.y *= 1.22f;
            lab.z *= 1.22f;
            float dr = (w.d + 8.0f) / 26.0f;
            lab = mix(lab, float3(0.99f, 0.0f, 0.0f), 0.7f * (1.0f - d.light) * exp(-dr * dr));
            float3 rim_lab = wave_palette_at(
                aroundA / (2.0f * WAVE_PI) + time * (0.12f + 0.25f * d.rim_pulse) + inset * 0.0012f,
                pal
            );
            rim_lab.y *= 1.1f;
            rim_lab.z *= 1.1f;
            lab = mix(lab, rim_lab, rimA / (rimA + bandA + 1e-4f));
            rgb = wave_oklab_to_srgb(lab);
            if (hairA > 0.0f) {
                float3 hair = mix(
                    wave_oklab_to_srgb(rim_lab),
                    mix(float3(1.0f), float3(0.05f), d.light),
                    d.hair_white * (0.5f + 0.5f * shimmer)
                );
                rgb = (rgb * a * (1.0f - hairA) + hair * hairA) / max(total, 1e-4f);
            }
            float noise = wave_dither(in.pos.xy) * 2.0f / 255.0f;
            over = clamp(total + noise, 0.0f, 1.0f);
            rgb = clamp(rgb + noise, 0.0f, 1.0f);
        }
    }

    if (dots_active) {
        float3 dot_color = d.light > 0.5f ? float3(13.0f / 255.0f) : float3(1.0f);
        float aa = 1.0f / (k * dpr);
        // Simplification: the shader draws the first 32 of the model's 64/89 dots
        // (glassWaveModel.makeGlassWaveParticles) instead of a separate per-frame dot pass.
        for (int j = 0; j < 32; j++) {
            float index = (float)j + 1.0f;
            WaveSpot sp = wave_particle_at(index, d, source, k);
            float pa = clamp(sp.a, 0.0f, 1.0f);
            if (pa <= 0.002f) continue;
            float dist = length(p - sp.pos);
            float cov = clamp((sp.radius - dist) / max(aa, 1e-4f) + 0.5f, 0.0f, 1.0f);
            float alpha = pa * cov;
            if (alpha > 0.0005f) {
                float new_over = alpha + over * (1.0f - alpha);
                if (new_over > 1e-6f) {
                    rgb = (dot_color * alpha + rgb * over * (1.0f - alpha)) / new_over;
                }
                over = new_over;
            }
        }
    }
    if (over <= 0.0005f) return float4(0.0f);
    float3 srgb = clamp(rgb, float3(0.0f), float3(1.0f));
    if (wu.viewport.w > 0.5f) {
        // Encoded (UNORM) target: host blending expects sRGB premultiplied output.
        return float4(srgb * over, over);
    }
    return float4(wave_srgb_to_linear(srgb) * over, over);
}

static inline float4 gather_page_level(
    texture2d<float> t0, texture2d<float> t1, texture2d<float> t2,
    texture2d<float> t3, texture2d<float> t4, texture2d<float> t5,
    float2 p, float2 res, float level
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = clamp(p / max(res, float2(1.0f)), float2(0.0f), float2(1.0f));
    if (level < 0.5f) return t0.sample(s, uv);
    if (level < 1.5f) return t1.sample(s, uv);
    if (level < 2.5f) return t2.sample(s, uv);
    if (level < 3.5f) return t3.sample(s, uv);
    if (level < 4.5f) return t4.sample(s, uv);
    return t5.sample(s, uv);
}

static inline float4 gather_page(
    texture2d<float> t0, texture2d<float> t1, texture2d<float> t2,
    texture2d<float> t3, texture2d<float> t4, texture2d<float> t5,
    float2 p, float2 res, float lod
) {
    float l = clamp(lod, 0.0f, 5.0f);
    float lo = floor(l);
    float f = l - lo;
    if (f < 0.02f) return gather_page_level(t0, t1, t2, t3, t4, t5, p, res, lo);
    float4 a = gather_page_level(t0, t1, t2, t3, t4, t5, p, res, lo);
    float4 b = gather_page_level(t0, t1, t2, t3, t4, t5, p, res, min(lo + 1.0f, 5.0f));
    return mix(a, b, f);
}

static inline float4 gather_soft_page(
    texture2d<float> t0, texture2d<float> t1, texture2d<float> t2,
    texture2d<float> t3, texture2d<float> t4, texture2d<float> t5,
    float2 p, float2 res, float r, float dpr
) {
    if (r < 0.4f) return gather_page(t0, t1, t2, t3, t4, t5, p, res, 0.0f);
    float lod = max(0.0f, log2(r * dpr / 5.0f));
    float4 acc = gather_page(t0, t1, t2, t3, t4, t5, p, res, lod);
    for (int i = 1; i < 16; i++) {
        float fi = float(i);
        float a = fi * 2.39996f;
        float2 off = float2(cos(a), sin(a)) * sqrt(fi / 16.0f) * r;
        acc += gather_page(t0, t1, t2, t3, t4, t5, p + off, res, lod);
    }
    return acc / 16.0f;
}

fragment float4 fs_gather(
    FullscreenVOut in            [[stage_in]],
    constant GatherUniforms &g   [[buffer(0)]],
    texture2d<float> page0       [[texture(0)]],
    texture2d<float> page1       [[texture(1)]],
    texture2d<float> page2       [[texture(2)]],
    texture2d<float> page3       [[texture(3)]],
    texture2d<float> page4       [[texture(4)]],
    texture2d<float> page5       [[texture(5)]]
) {
    float2 res = max(g.viewport.xy, float2(1.0f));
    float dpr = max(g.viewport.z, 1e-4f);
    float span = max(g.rect.z, 0.001f);
    float reach = g.rect.w;
    // Disabled/zeroed companion (e.g. before the timeline starts or a zeroed record) draws nothing.
    if (!(reach > 0.0f) || !(g.rect.z > 0.0f)) return float4(0.0f);

    float2 px = in.uv * res;               // logical point (uv v=0 at top)
    float2 d = px - g.rect.xy;
    float dist = length(d);
    float2 dir = dist > 0.001f ? d / dist : float2(0.0f);
    // The field ends where nothing is moved any more: past it the page shows.
    float within = 1.0f - smoothstep(0.6f * reach, reach, dist);

    // Gather: read further out near the point, so the page there is drawn in towards it,
    // softening in a ring around it.
    float near = exp(-dist / max(g.radii.w * span, 0.001f));
    float2 move = d * g.clip.y * g.radii.z * near;
    float blur = g.clip.z * g.wave.x * g.clip.x * near * near
               * smoothstep(48.0f, 48.0f + 0.22f * span, dist);

    // The crest pushes the page on, the trough behind pulls back, a wake blurs just behind it.
    float u = (dist - g.clip.w) / max(g.radii.x, 0.001f);
    float crest = exp(-u * u);
    float trough_arg = (u + 2.6f) / 1.4f;
    float trough = exp(-trough_arg * trough_arg);
    move -= dir * (crest * g.wave.y - trough * g.wave.z) * g.radii.y * g.clip.x;
    float wake_arg = (u * 0.5f + 0.2f) / 0.9f;
    blur += g.wave.w * g.clip.x * g.radii.y * exp(-wake_arg * wake_arg);

    move *= within;
    blur *= within;

    // The picture shows only where it differs from the page under it.
    float shown = smoothstep(0.2f, 1.2f, length(move) + blur);
    if (g.fill.w > 0.5f && g.keep.z > 0.0f) {
        float2 q = abs(px - g.keep.xy) - g.keep.zw + g.fill.y;
        shown *= smoothstep(-0.5f - g.fill.z, 0.5f,
            length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f) - g.fill.y);
    }
    if (shown <= 0.0f) return float4(0.0f);

    float2 sp = px + move;
    float4 col = gather_soft_page(page0, page1, page2, page3, page4, page5, sp, res, blur, dpr);

    // A hairline of colour either side of the crest, as soft as the page there.
    float split = crest * g.radii.y * g.fill.x * g.clip.x * within;
    if (split > 0.3f) {
        float lod = blur > 0.0f ? max(0.0f, log2(blur * dpr / 5.0f)) : 0.0f;
        col.r = gather_page(page0, page1, page2, page3, page4, page5, sp + dir * split, res, lod).r;
        col.b = gather_page(page0, page1, page2, page3, page4, page5, sp - dir * split, res, lod).b;
    }
    return float4(col.rgb * shown, shown);
}

struct FrostedVOut {
    float4 pos [[position]];
    float2 pt;
};

// Dual-source output: color(0) index(0) is the frosted color at coverage k, index(1) carries the
// blurred alpha so the alpha channel blends to mix(dst.a, blurred.a, k) instead of saturating to opaque.
struct FrostedFOut {
    float4 color  [[color(0), index(0)]];
    float4 source [[color(0), index(1)]];
};

vertex FrostedVOut vs_frosted(
    uint vid [[vertex_id]],
    constant FrostUniforms &f [[buffer(0)]]
) {
    float2 lo = f.rect.xy - 1.0f;
    float2 hi = f.rect.xy + f.rect.zw + 1.0f;
    float2 corners[6] = {
        float2(lo.x, lo.y), float2(hi.x, lo.y), float2(lo.x, hi.y),
        float2(hi.x, lo.y), float2(hi.x, hi.y), float2(lo.x, hi.y)
    };
    float2 pt = corners[vid];
    FrostedVOut out;
    out.pos = float4(to_ndc_pt(pt, f.viewport_pt), 0.0f, 1.0f);
    out.pt = pt;
    return out;
}

// The blur under the panel, bent toward its centre within a few points of the rim the way a thick
// pane refracts. It adds no light or desaturation of its own: the quad's fill and rim own
// brightness while the blurred backdrop keeps its chroma.
fragment FrostedFOut fs_frosted(
    FrostedVOut in               [[stage_in]],
    constant FrostUniforms &f    [[buffer(0)]],
    device const QuadInst *quads [[buffer(1)]],
    device const ClipRect *clips [[buffer(2)]],
    constant uint &quad_ix       [[buffer(3)]],
    constant float2 &target_px   [[buffer(4)]],
    texture2d<float> blurred     [[texture(0)]]
) {
    device const QuadInst &q = quads[quad_ix];
    float2 pt = frag_pt(in.pos, f.viewport_pt, target_px, f.scale);
    float aa = 0.5f / max(f.scale, 1.0f);
    float clip_cov = 1.0f;
    if ((q.flags & 32u) != 0u) {
        uint cslot = q.flags >> 16u;
        if (cslot >= 16384u) discard_fragment();
        clip_cov = clip_coverage(clips[cslot], pt, aa);
        if (clip_cov <= 0.0005f) discard_fragment();
    } else if (clip_reject(q.clip, pt)) {
        discard_fragment();
    }
    float2 half_sz = f.rect.zw * 0.5f;
    float2 p = pt - (f.rect.xy + half_sz);
    float rad = quad_corner_radius(p, q.radii);
    float max_rad = max(max(float(q.radii.x), float(q.radii.y)), max(float(q.radii.z), float(q.radii.w)));
    float d = sdf_rrect(p, half_sz, rad, f.squircle != 0u);
    float cov = (max_rad <= 0.01f)
        ? ((pt.x >= f.rect.x && pt.x < f.rect.x + f.rect.z &&
            pt.y >= f.rect.y && pt.y < f.rect.y + f.rect.w) ? 1.0f : 0.0f)
        : clamp(0.5f - d / (2.0f * aa), 0.0f, 1.0f);
    float k = cov * clip_cov * clamp(f.alpha, 0.0f, 1.0f);
    if (k <= 0.0005f) discard_fragment();
    float edge = exp(-max(-d, 0.0f) / 5.0f);
    float2 across = p / max(half_sz, float2(1.0f));
    float2 bent = pt - across * (edge * 3.0f);
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 b = blurred.sample(s, bent / max(f.viewport_pt, float2(1.0f)));
    FrostedFOut out;
    out.color = float4(b.rgb * k, k);
    out.source = float4(0.0f, 0.0f, 0.0f, b.a);
    return out;
}

// ---- Real GPU Liquid Glass material ----------------------------------------
// Ported from Foundation's liquid_glass_widgets lightweight_glass.frag (MIT, Tim Lehmann /
// whynotmake.it, Sebastian Degenaar) plus the reference crystal bevel shading. The host feeds
// blur_tex (texture 0: the band's blurred backdrop capture) and sharp_tex (texture 1: the
// unblurred capture); the companion QUAD_GLASS_OPTICS record provides the optics in GlassUniforms.
struct GlassUniforms {
    float4 rect;      // x, y, w, h in points
    float4 radii;     // tl, tr, br, bl in points
    float4 p0;        // blur, thickness, refractive_index, chromatic_aberration
    float4 p1;        // saturation, light_dir.x, light_dir.y, light_intensity
    float4 p2;        // ambient_strength, fresnel, glow, specular_sharpness
    float4 p3;        // rim_shade, rim_shade_ends, rim_light, body_shade
    float4 p4;        // crystal, edge_absorption, frost, frost_weight
    float4 p5;        // press_x, press_y, press, press_radius
    float4 p6;        // modes (bit0 clear, bit1 paraxial, bit2 merged shapes), body_luma, whiten, alpha_mul
    float4 ind;       // kind-8 indicator lanes: activity, rim_thickness, rim_smoothing, ambient_rim
    float4 ind_present; // x = 1 when a QUAD_GLASS_INDICATOR companion is present, 0 when absent
    float4 shape_info; // x = first kind-7 QUAD_GLASS_SHAPE companion index, y = shape count 0..4
    float4 tint;      // straight linear rgba tint (glassColor)
    float4 rim_ink;   // straight linear rim ink (reserved)
    float2 viewport_pt;
    float scale;
    float pad;
};

struct GlassVOut {
    float4 pos [[position]];
    float2 pt;
};

vertex GlassVOut vs_glass(uint vid [[vertex_id]], constant GlassUniforms &g [[buffer(0)]]) {
    float2 lo = g.rect.xy - 1.5f;
    float2 hi = g.rect.xy + g.rect.zw + 1.5f;
    float2 corners[6] = {
        float2(lo.x, lo.y), float2(hi.x, lo.y), float2(lo.x, hi.y),
        float2(hi.x, lo.y), float2(hi.x, hi.y), float2(lo.x, hi.y)
    };
    float2 pt = corners[vid];
    GlassVOut out;
    out.pos = float4(to_ndc_pt(pt, g.viewport_pt), 0.0f, 1.0f);
    out.pt = pt;
    return out;
}

struct GlassFOut {
    float4 color  [[color(0), index(0)]];
    float4 source [[color(0), index(1)]];
};

static inline float glass_luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

// iOS 26 luminosity-preserving tint (adaptive) or direct src-over tint (clear).
static inline float3 glass_tint_mix(float3 liquid, float4 glassColor, bool clearMode) {
    if (glassColor.a <= 0.001f) return liquid;
    float bl = glass_luma(liquid);
    float gl = glass_luma(glassColor.rgb);
    float3 tinted = clamp(glassColor.rgb + float3(bl - gl), float3(0.0f), float3(1.0f));
    float hi = max(max(glassColor.r, glassColor.g), glassColor.b);
    float lo = min(min(glassColor.r, glassColor.g), glassColor.b);
    float cw = clamp((hi - lo) * 8.0f, 0.0f, 1.0f);
    float3 direct = mix(liquid, glassColor.rgb, glassColor.a);
    float3 lumMix = mix(liquid, tinted, glassColor.a);
    float3 adaptive = mix(direct, lumMix, cw);
    return clearMode ? direct : adaptive;
}

static inline float glass_sdf(float2 p, float2 half_sz, half4 radii, bool squircle) {
    float rad = quad_corner_radius(p, radii);
    if (squircle) return sdf_rrect(p, half_sz, rad, true);
    float2 q = abs(p) - half_sz + rad;
    float2 mq = max(q, float2(0.0f));
    return length(mq) + min(max(q.x, q.y), 0.0f) - rad;
}

// Blended multi-shape glass bodies (QUAD_GLASS_SHAPE, kind 7), matching Foundation's sdf.glsl:
// a symmetric Lamé squircle, an asymmetric roundrect blended across the horizontal centreline, a
// branchless smooth union, and a symmetric forward+backward left fold for sceneSDF.
static inline float glass_fast_pow(float x, float n) {
    return exp2(n * log2(max(x, 1e-4f)));
}

static inline float glass_squircle_sdf(float2 p, float2 half_size, float r) {
    float box_short = min(half_size.x, half_size.y);
    r = min(max(r, 0.0f), box_short);
    float zone = min(r * 1.528f, box_short);
    float base = 1.0f - 0.29289322f * (r / max(zone, 1e-4f));
    float n = -1.0f / log2(clamp(base, 0.5f, 0.9999f));
    float2 q = abs(p) - half_size + float2(zone);
    float2 m = max(q, float2(0.0f));
    float M = max(m.x, m.y);
    float corner = 0.0f;
    if (M > 1e-4f) {
        float2 mn = m / M;
        corner = M * glass_fast_pow(glass_fast_pow(mn.x, n) + glass_fast_pow(mn.y, n), 1.0f / n);
    }
    return min(max(q.x, q.y), 0.0f) + corner - zone;
}

static inline float glass_rrect_simple(float2 p, float2 b, float r) {
    r = min(max(r, 0.0f), min(b.x, b.y));
    float2 q = abs(p) - b + float2(r);
    return min(max(q.x, q.y), 0.0f) + length(max(q, float2(0.0f))) - r;
}

static inline float glass_rrect_asym_sdf(float2 p, float2 b, float r_top, float r_bottom) {
    r_top = max(r_top, 0.0f);
    r_bottom = max(r_bottom, 0.0f);
    if (r_top == r_bottom) return glass_rrect_simple(p, b, r_top);
    float dT = glass_rrect_simple(p, b, r_top);
    float dB = glass_rrect_simple(p, b, r_bottom);
    float t = smoothstep(-2.0f, 2.0f, p.y);
    return mix(dT, dB, t);
}

static inline float glass_smooth_union(float d1, float d2, float k) {
    if (k <= 0.0f) return min(d1, d2);
    float e = max(k - abs(d1 - d2), 0.0f);
    return min(d1, d2) - e * e * 0.25f / k;
}

static inline float glass_shape_sdf(float2 pt, device const QuadInst &rec) {
    float2 center = float2(rec.rect.x, rec.rect.y);
    float2 hs = max(float2(rec.rect.z, rec.rect.w) * 0.5f, float2(1e-4f));
    float type = rec.clip.x;
    float rTop = max(rec.clip.y, 0.0f);
    float rBottom = max(rec.clip.z, 0.0f);
    float2 p = pt - center;
    if (type > 0.5f && type < 1.5f) {
        float r = min(rTop, min(hs.x, hs.y));
        if (r > 0.01f) return glass_squircle_sdf(p, hs, r);
        return glass_rrect_simple(p, hs, 0.0f);
    }
    return glass_rrect_asym_sdf(p, hs, rTop, rBottom);
}

static inline float glass_scene_sdf(float2 pt, device const QuadInst *quads, int first, int count, float k) {
    if (count <= 0) return 1e9f;
    int n = min(count, 4);
    float kk = max(k, 0.0f);
    float fwd = glass_shape_sdf(pt, quads[first]);
    for (int i = 1; i < n; i++) {
        fwd = glass_smooth_union(fwd, glass_shape_sdf(pt, quads[first + i]), kk);
    }
    if (n <= 1 || kk <= 0.0f) return fwd;
    float bwd = glass_shape_sdf(pt, quads[first + n - 1]);
    for (int i = n - 2; i >= 0; i--) {
        bwd = glass_smooth_union(bwd, glass_shape_sdf(pt, quads[first + i]), kk);
    }
    return 0.5f * (fwd + bwd);
}

fragment GlassFOut fs_glass(
    GlassVOut in                  [[stage_in]],
    constant GlassUniforms &g     [[buffer(0)]],
    device const QuadInst *quads  [[buffer(1)]],
    device const ClipRect *clips  [[buffer(2)]],
    constant uint &quad_ix        [[buffer(3)]],
    constant float2 &target_px    [[buffer(4)]],
    texture2d<float> blur_tex     [[texture(0)]],
    texture2d<float> sharp_tex    [[texture(1)]]
) {
    device const QuadInst &q = quads[quad_ix];
    float2 pt = frag_pt(in.pos, g.viewport_pt, target_px, g.scale);
    float scale = max(g.scale, 1.0f);
    float aa = 0.5f / scale;

    float clip_cov = 1.0f;
    if ((q.flags & 32u) != 0u) {
        uint cslot = q.flags >> 16u;
        if (cslot >= 16384u) discard_fragment();
        clip_cov = clip_coverage(clips[cslot], pt, aa);
        if (clip_cov <= 0.0005f) discard_fragment();
    } else if (clip_reject(q.clip, pt)) {
        discard_fragment();
    }

    float4 glassColor = g.tint;
    float thickness = max(g.p0.y, 0.5f);
    float ior = max(g.p0.z, 1.0001f);
    float chromAb = g.p0.w;
    float saturation = g.p1.x;
    float2 lightDir = g.p1.yz;
    float lightIntensity = g.p1.w;
    float ambientStrength = g.p2.x;
    float fresnelStrength = g.p2.y;
    float glowIntensity = g.p2.z;
    float specSharpF = g.p2.w;
    float rimShade = g.p3.x;
    float rimShadeEnds = g.p3.y;
    float rimLightAmt = g.p3.z;
    float bodyShade = g.p3.w;
    float crystal = clamp(g.p4.x, 0.0f, 1.5f);
    float edgeAbsorb = g.p4.y;
    float pressX = g.p5.x;
    float pressY = g.p5.y;
    float press = clamp(g.p5.z, 0.0f, 1.0f);
    float pressRadius = g.p5.w > 0.5f ? g.p5.w : 90.0f;
    int modes = int(round(g.p6.x));
    bool clearMode = (modes & 1) != 0;
    bool paraxial = (modes & 2) != 0;
    int shapeFirst = max(int(g.shape_info.x + 0.5f), 0);
    int shapeCount = clamp(int(g.shape_info.y + 0.5f), 0, 4);
    bool mergedField = (modes & 4) != 0 && shapeCount > 0;
    float backdropLuma = clamp(g.p6.y, 0.0f, 1.0f);
    float whiten = clamp(g.p6.z, 0.0f, 1.0f);
    float alphaMul = clamp(g.p6.w, 0.0f, 1.0f);

    // Lifted-lens indicator companion (QUAD_GLASS_INDICATOR, kind 8): when present, gate rim
    // light/shade and the classic rim contribution by activity and allow an optional ambient ring.
    // Absent leaves activity 1, no ring and pixel-identical output to the no-indicator material.
    bool hasIndicator = g.ind_present.x > 0.5f;
    float indActivity = hasIndicator ? clamp(g.ind.x, 0.0f, 1.0f) : 1.0f;
    float indRimThickness = hasIndicator ? max(g.ind.y, 0.0f) : 0.5f;
    float indRimSmoothing = hasIndicator ? max(g.ind.z, 0.0f) : 1.5f;
    float indAmbientRim = hasIndicator ? clamp(g.ind.w, 0.0f, 1.0f) : 0.0f;
    if (hasIndicator) {
        rimShade *= indActivity;
        rimLightAmt *= indActivity;
    }

    float2 rect_xy = g.rect.xy;
    float2 size = max(g.rect.zw, float2(0.001f));
    float2 local = pt - rect_xy;
    float2 half_sz = size * 0.5f;
    float2 p = local - half_sz;
    half4 radii = half4(g.radii);
    bool squircle = (q.flags & 1u) != 0u;
    float max_rad = max(max(g.radii.x, g.radii.y), max(g.radii.z, g.radii.w));
    float rad = quad_corner_radius(p, radii);
    float d;
    float mask;
    float2 mergedGrad = float2(0.0f);
    float mergedGradMag = 0.0f;
    float2 mergedGradUnit = float2(0.0f);
    float mergedSdN = 0.0f;
    if (mergedField) {
        // Merged shape field: ignore the quad SDF, build sceneSDF from up to four kind-7 shapes
        // and derive the Euclidean signed distance from the 4-tap gradient at +-1/3 pt.
        float blend = quads[shapeFirst].clip.w;
        if (!(blend > 0.0f)) blend = 0.0f;
        if (blend > 1e4f) blend = 1e4f;
        float sd = glass_scene_sdf(pt, quads, shapeFirst, shapeCount, blend);
        float eps = 1.0f / 3.0f;
        float sdxp = glass_scene_sdf(pt + float2(eps, 0.0f), quads, shapeFirst, shapeCount, blend);
        float sdxm = glass_scene_sdf(pt - float2(eps, 0.0f), quads, shapeFirst, shapeCount, blend);
        float sdyp = glass_scene_sdf(pt + float2(0.0f, eps), quads, shapeFirst, shapeCount, blend);
        float sdym = glass_scene_sdf(pt - float2(0.0f, eps), quads, shapeFirst, shapeCount, blend);
        mergedGrad = float2(sdxp - sdxm, sdyp - sdym) / (2.0f * eps);
        mergedGradMag = length(mergedGrad);
        mergedSdN = mergedGradMag > 0.1f ? sd / mergedGradMag : sd;
        mergedGradUnit = mergedGradMag > 1e-4f ? mergedGrad / mergedGradMag : float2(0.0f);
        d = mergedSdN;
        mask = clamp(0.5f - mergedSdN / (2.0f * aa), 0.0f, 1.0f);
    } else {
        if (max_rad <= 0.01f) {
            d = -min(min(local.x, size.x - local.x), min(local.y, size.y - local.y));
        } else if (squircle) {
            d = sdf_rrect(p, half_sz, rad, true);
        } else {
            float2 qq = abs(p) - half_sz + rad;
            float2 mq = max(qq, float2(0.0f));
            d = length(mq) + min(max(qq.x, qq.y), 0.0f) - rad;
        }
        mask = (max_rad <= 0.01f)
            ? ((pt.x >= rect_xy.x && pt.x < rect_xy.x + size.x && pt.y >= rect_xy.y && pt.y < rect_xy.y + size.y) ? 1.0f : 0.0f)
            : clamp(0.5f - d / (2.0f * aa), 0.0f, 1.0f);
    }
    float k_out = mask * clip_cov * alphaMul;
    if (k_out <= 0.0005f) discard_fragment();

    // Standard-tier corner-band normal (single shape) or shape-field gradient normal (merged)
    // for specular/rim.
    float2 specNormal;
    bool isEdge;
    float normalZspec;
    if (mergedField) {
        specNormal = mergedGradUnit;
        isEdge = mergedGradMag > 1e-4f;
        normalZspec = 0.0f; // recomputed from n_cos below
    } else {
        float2 qq = abs(p) - half_sz + rad;
        float2 maxQ = max(qq, float2(0.0f));
        float maxQLen = length(maxQ);
        isEdge = maxQLen > 0.01f;
        specNormal = isEdge ? (sign(p) * maxQ / maxQLen) : float2(0.0f);
        normalZspec = sqrt(max(0.0f, 1.0f - dot(specNormal, specNormal)));
    }

    // Hemisphere bevel normal from the SDF gradient, scaled by the rim height profile (premium).
    float2 rimDir;
    float distFromEdge;
    float rimProgress;
    float rimDist;
    float normalizedHeight;
    float2 normalXY;
    float normalLenXY;
    float normalZ;
    if (mergedField) {
        float n_cos = max(thickness + mergedSdN, 0.0f) / thickness;
        n_cos = clamp(n_cos, 0.0f, 1.0f);
        rimDir = mergedGradUnit;
        distFromEdge = abs(d);
        rimDist = clamp(-mergedSdN, 0.0f, thickness);
        rimProgress = clamp(rimDist / thickness, 0.0f, 1.0f);
        normalZ = sqrt(max(0.0f, 1.0f - n_cos * n_cos));
        normalizedHeight = normalZ;
        normalXY = mergedGradUnit * n_cos;
        normalLenXY = n_cos;
        specNormal = mergedGradUnit;
        normalZspec = normalZ;
        isEdge = n_cos > 1e-3f;
    } else {
        float h = 0.75f;
        float gx = glass_sdf(p + float2(h, 0.0f), half_sz, radii, squircle) - glass_sdf(p - float2(h, 0.0f), half_sz, radii, squircle);
        float gy = glass_sdf(p + float2(0.0f, h), half_sz, radii, squircle) - glass_sdf(p - float2(0.0f, h), half_sz, radii, squircle);
        float2 grad = float2(gx, gy);
        float glen = length(grad);
        rimDir = glen > 1e-5f ? grad / glen : float2(0.0f);
        distFromEdge = abs(d);
        rimProgress = clamp(max(-d, 0.0f) / thickness, 0.0f, 1.0f);
        rimDist = rimProgress * thickness;
        normalizedHeight = sqrt(max(0.0f, rimProgress * (2.0f - rimProgress)));
        normalXY = rimDir * normalizedHeight;
        normalLenXY = normalizedHeight;
        normalZ = sqrt(max(0.0f, 1.0f - normalLenXY * normalLenXY));
    }

    // ---- Backdrop sampling: refraction + edge chromatic aberration over the blurred capture ----
    float2 vp = max(g.viewport_pt, float2(1.0f));
    float2 uv = pt / vp;
    float edgeInfluence = 1.0f - smoothstep(0.0f, 10.0f, distFromEdge);
    edgeInfluence *= edgeInfluence;
    float2 disp = float2(0.0f);
    if (crystal > 0.001f) {
        float bendEdge = 1.0f - smoothstep(0.0f, thickness * 0.35f, rimDist);
        float bendPeak = (ior - 1.0f) * 8.0f * thickness;
        disp = -normalXY / max(normalLenXY, 1e-4f) * bendPeak * pow(max(bendEdge, 0.0f), 1.6f);
    } else if (paraxial) {
        disp = -normalXY * (ior - 1.0f) * normalLenXY * thickness * 8.0f;
    } else {
        disp = rimDir * edgeInfluence * thickness * 0.5f;
    }
    float dlen = length(disp);
    float maxReach = max(1.0f, min(size.x, size.y) * 0.5f);
    if (dlen > maxReach) disp *= maxReach / dlen;
    float2 refrUv = uv + disp / vp;

    constexpr sampler gsamp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float ab = chromAb * edgeInfluence;
    float3 bgRgb;
    if (ab < 0.001f) {
        bgRgb = blur_tex.sample(gsamp, refrUv).rgb;
    } else {
        float2 abShift = rimDir * (ab * 0.006f);
        float r = blur_tex.sample(gsamp, refrUv + abShift).r;
        float gg = blur_tex.sample(gsamp, refrUv).g;
        float b = blur_tex.sample(gsamp, refrUv - abShift).b;
        bgRgb = float3(r, gg, b);
    }

    // ---- Frost cloud: opacity over the blur, pulled between the blurred sample and white ----
    float frost = clamp(g.p4.z, 0.0f, 1.0f);
    if (frost > 0.001f) {
        float frostHairline = 0.0f;
        if (rimShade > 0.001f) {
            frostHairline = 1.0f - smoothstep(0.75f, 2.0f, rimDist);
            frostHairline *= 1.0f - step(0.999f, normalizedHeight);
        }
        if (frostHairline < 0.999f) {
            float3 sharpC = sharp_tex.sample(gsamp, uv).rgb;
            float cloudLuma = glass_luma(mix(bgRgb, sharpC, 0.35f));
            float3 cloud = float3(clamp(mix(cloudLuma, 1.0f, clamp(g.p4.w, 0.0f, 1.0f)), 0.0f, 1.0f));
            bgRgb = mix(bgRgb, cloud, frost * (1.0f - frostHairline));
        }
    }

    // ---- Crystal top dim, saturation, ambient darkening, tint ----
    float nxC = (local.x / size.x) * 2.0f - 1.0f;
    float nyC = (local.y / size.y) * 2.0f - 1.0f;
    float3 crystalTopDim = float3(1.0f);
    if (crystal > 0.001f) {
        float top = ((1.0f - smoothstep(-0.05f, 0.75f, nyC)) * (1.0f - nxC * 0.12f) * 0.18f + 0.02f) * crystal;
        crystalTopDim = pow(clamp(float3(1.0f) - float3(1.0f, 1.0f, 0.72f) * top, float3(0.0f), float3(1.0f)), float3(1.0f / 2.2f));
        if (glassColor.a < 0.99f || !clearMode) bgRgb *= crystalTopDim;
    }
    float bgLuma = glass_luma(bgRgb);
    float3 saturatedBg = mix(float3(bgLuma), bgRgb, saturation);
    float vertCoord = local.y / max(size.y, 1.0f);
    // The standard tier always applies 8% ambient darkening; the crystal material (premium path)
    // has no fixed darkening and relies on its bevel shading instead.
    float ambientBase = crystal > 0.001f ? 0.0f : 0.08f;
    float ambientDarken = clamp((ambientStrength * 0.25f + ambientBase) + vertCoord * 0.04f, 0.0f, 0.8f);
    float3 bodyColor = glass_tint_mix(saturatedBg * (1.0f - ambientDarken), glassColor, clearMode);
    if (whiten > 0.001f) {
        float gate = smoothstep(0.40f, 0.80f, glass_luma(bodyColor));
        bodyColor = mix(bodyColor, float3(1.0f), whiten * gate);
    }

    // ---- Standard-tier rim, specular, Fresnel, native rim light/shade ----
    float smoothing = 1.0f / scale;
    float borderMask = 1.0f - smoothstep(0.0f, smoothing, distFromEdge - 0.5f);
    float thicknessOffset = (thickness - 20.0f) / 20.0f;
    float totalSpecular = 0.0f;
    float rimFade = 1.0f - smoothstep(0.3f, 0.5f, backdropLuma) * 0.92f;
    float rimAlphaBase = 0.0f;
    int specLevel = int(round(specSharpF));
    float effLight = rimLightAmt > 0.001f ? max(0.0f, lightIntensity - 0.5f * rimLightAmt) : lightIntensity;
    if (isEdge || borderMask > 0.001f) {
        float2 anisoN = isEdge ? (specNormal + float2(-specNormal.y, specNormal.x) * 0.2f) * 0.9805806f : float2(0.0f);
        float lightCatch = max(dot(anisoN, lightDir), 0.0f);
        float kickCatch = max(dot(anisoN, -lightDir), 0.0f);
        float keySpec = 0.0f, kickSpec = 0.0f;
        if (specLevel == 0) {
            float lc2 = lightCatch * lightCatch; float lc4 = lc2 * lc2; keySpec = lc4 * lc4;
            float kc2 = kickCatch * kickCatch; float kc4 = kc2 * kc2; kickSpec = kc4 * kc4;
        } else if (specLevel == 1) {
            float lc2 = lightCatch * lightCatch; float lc4 = lc2 * lc2; float lc8 = lc4 * lc4; keySpec = lc8 * lc8;
            float kc2 = kickCatch * kickCatch; float kc4 = kc2 * kc2; float kc8 = kc4 * kc4; kickSpec = kc8 * kc8;
        } else {
            float lc2 = lightCatch * lightCatch; float lc4 = lc2 * lc2; float lc8 = lc4 * lc4; float lc16 = lc8 * lc8; keySpec = lc16 * lc16;
            float kc2 = kickCatch * kickCatch; float kc4 = kc2 * kc2; float kc8 = kc4 * kc4; float kc16 = kc8 * kc8; kickSpec = kc16 * kc16;
        }
        keySpec *= effLight;
        kickSpec *= effLight * 0.4f;
        totalSpecular = keySpec + kickSpec;
        float ndl = max(0.0f, dot(specNormal, lightDir));
        float ndo = max(0.0f, dot(specNormal, -lightDir));
        float directional = ndl + ndo * 0.8f;
        directional *= directional;
        rimAlphaBase = 0.65f * rimFade + 0.15f * directional * effLight;
        rimAlphaBase *= ior;
        rimAlphaBase += totalSpecular * 0.5f * rimFade;
        rimAlphaBase *= (1.0f + thicknessOffset * 0.15f);
        rimAlphaBase *= borderMask;
    }

    float adaptiveStrength = mix(1.2f, 0.8f, backdropLuma);
    bool hasNativeRim = rimShade > 0.001f || rimLightAmt > 0.001f;
    float effFresnel = hasNativeRim ? max(fresnelStrength, 0.25f) : fresnelStrength;
    float fresnel = (1.0f - normalZspec) * borderMask * 0.10f * adaptiveStrength * effFresnel;
    float nativeRimLight = 0.0f;
    float nativeRimShade = 0.0f;
    if (hasNativeRim) {
        if (distFromEdge < 10.0f) {
            float along = dot(specNormal, lightDir);
            float lit = max(along, 0.0f);
            float opp = max(-along, 0.0f);
            float lobe = lit * lit * lit + 0.85f * opp * opp * opp;
            float hairline = 1.0f - smoothstep(0.30f, 1.10f, distFromEdge);
            float hairlineGate = 1.0f - hairline * (rimShade > 0.001f ? 1.0f : 0.0f);
            float isLightC = backdropLuma > 0.5f ? 1.0f : 0.0f;
            float nativeRimFade = mix(0.32f, 0.08f, isLightC);
            float nativeRimAlpha = (0.42f + 0.20f * rimLightAmt * lobe + totalSpecular * 0.5f) * nativeRimFade * borderMask * hairlineGate;
            rimAlphaBase = clamp(nativeRimAlpha, 0.0f, 1.0f);
            if (rimLightAmt > 0.001f) {
                float inset = max(distFromEdge - 0.75f, 0.0f);
                float core = exp(-inset / 1.5f);
                float tail = exp(-inset / 5.5f);
                float ease = mix(0.92f, 0.58f, isLightC);
                nativeRimLight = clamp(rimLightAmt * lobe * ease * (0.165f * core + 0.038f * tail) * hairlineGate, 0.0f, 1.0f);
            }
            if (rimShade > 0.001f && distFromEdge < 2.0f) {
                float acrossBase = max(0.0f, 1.0f - along * along);
                float across = pow(acrossBase, 1.75f);
                float shadeWeight = mix(0.22f, 0.28f, isLightC);
                nativeRimShade = clamp(rimShade * shadeWeight * mix(rimShadeEnds, 1.0f, across) * hairline, 0.0f, 1.0f);
            }
        } else {
            rimAlphaBase = 0.0f;
        }
    } else {
        rimAlphaBase = clamp(rimAlphaBase, 0.0f, 1.0f);
    }
    if (hasIndicator) rimAlphaBase *= indActivity;

    // ---- Compose body + rim ----
    float3 adaptiveRimColor = mix(bgRgb, float3(1.0f), 0.7f);
    float3 finalColor = bodyColor * (1.0f - rimAlphaBase) + adaptiveRimColor * rimAlphaBase;
    if (bodyShade > 0.0f) {
        float shadeL = glass_luma(finalColor);
        finalColor *= 1.0f - bodyShade * shadeL * shadeL;
    }
    finalColor = clamp(finalColor + float3(fresnel), float3(0.0f), float3(1.0f));
    if (edgeAbsorb > 0.001f && normalizedHeight < 0.999f) {
        // Beer-Lambert meniscus: rim thickness from the hemisphere profile, weaker on the lit side.
        float rRim = clamp(1.0f - normalizedHeight, 0.0f, 1.0f);
        float lensThickness = sqrt(max(0.0f, 1.0f - rRim * rRim));
        float rimThickness = 1.0f - lensThickness;
        float litness = dot(rimDir, lightDir);
        float dirScale = mix(1.4f, 0.6f, litness * 0.5f + 0.5f);
        finalColor *= max(0.0f, 1.0f - sqrt(rimThickness) * edgeAbsorb * dirScale);
    }
    finalColor = clamp(finalColor + float3(nativeRimLight), float3(0.0f), float3(1.0f));
    finalColor = max(finalColor - float3(nativeRimShade), float3(0.0f));

    // Ambient rim ring (kind 8): ring = (1 - smoothstep(0, 1.5*rimSmoothing, |d| - rimThickness))
    // * clamp(ambientRim, 0, 1). Over-composite the adaptive rim colour as an extra rim alpha:
    // finalColor = mix(finalColor, adaptiveRimColor, ring), equivalent to scaling the body by
    // (1 - rimAlphaBase)(1 - ring) and giving the rim alpha `rimAlphaBase + ring*(1 - rimAlphaBase)`.
    if (hasIndicator && indAmbientRim > 0.0f) {
        float ringEdge = max(1.5f * indRimSmoothing, 1e-4f);
        float ring = (1.0f - smoothstep(0.0f, ringEdge, distFromEdge - indRimThickness)) * indAmbientRim;
        finalColor = mix(finalColor, adaptiveRimColor, ring);
    }

    // Active/interactive glow and press light.
    if (glowIntensity > 0.01f && press > 0.001f) {
        finalColor += float3(glowIntensity * 0.3f * press);
    }
    if (press > 0.0001f) {
        float2 pd = float2(local.x - pressX, local.y - pressY);
        float2 pg = pd / pressRadius;
        float pgValue = press * exp(-dot(pg, pg));
        if (pgValue > 0.0001f) {
            float pl = max(glass_luma(finalColor), 1e-4f);
            finalColor *= pow(pl, 1.0f / (1.0f + pgValue)) / pl;
        }
        float pr = pressRadius * 1.6f;
        float white = press * 0.18f * max(1.0f - length(pd) / max(pr, 1.0f), 0.0f);
        if (white > 0.0001f) finalColor = mix(finalColor, float3(1.0f), min(white, 1.0f));
    }

    // ---- Reference crystal bevel shading ----
    if (crystal > 0.001f) {
        if (glassColor.a >= 0.99f && clearMode) finalColor *= crystalTopDim;
        float up = clamp(-rimDir.y, 0.0f, 1.0f);
        float down = clamp(rimDir.y, 0.0f, 1.0f);
        float right = clamp(rimDir.x, 0.0f, 1.0f);
        float left = clamp(-rimDir.x, 0.0f, 1.0f);
        float inner = 0.1f * crystal;
        float innerBand = 1.0f - smoothstep(0.024f, 0.19f, rimProgress);
        float deepBand = 1.0f - smoothstep(0.13f, 0.73f, rimProgress);
        finalColor *= pow(clamp(1.0f - innerBand * (up + left * 0.6f + right * 0.3f + down * 0.15f) * inner * 2.2f, 0.0f, 1.0f), 1.0f / 2.2f);
        finalColor *= pow(clamp(1.0f - deepBand * left * inner * 2.0f, 0.0f, 1.0f), 1.0f / 2.2f);
        float fall = exp(-(nyC / 0.5f) * (nyC / 0.5f));
        float studio = right * right * fall * 0.9f + down * down * 0.2f + left * left * 0.55f;
        float rimW = 1.05f;
        float rimLine = 1.0f - smoothstep(0.0f, rimW * 1.6f, abs(-rimDist + rimW * 1.8f));
        finalColor = clamp(finalColor + float3(rimLine * studio * 0.55f * crystal), float3(0.0f), float3(1.0f));
        float crystalFresnel = pow(clamp(1.0f - normalZ, 0.0f, 1.0f), 6.0f);
        finalColor = clamp(finalColor + float3(crystalFresnel * right * 0.02f * crystal), float3(0.0f), float3(1.0f));
        float depthC = 1.0f - normalizedHeight;
        float caustic = smoothstep(0.72f, 0.98f, depthC) * down * 0.08f * crystal;
        finalColor = clamp(finalColor + float3(1.0f, 0.92f, 0.86f) * caustic, float3(0.0f), float3(1.0f));
    }

    finalColor = clamp(finalColor, float3(0.0f), float3(1.0f));
    GlassFOut out;
    out.color = float4(finalColor * k_out, k_out);
    out.source = float4(0.0f, 0.0f, 0.0f, 1.0f);
    return out;
}
