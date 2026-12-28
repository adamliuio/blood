#version 450

layout(push_constant) uniform Pc {
    vec2 viewport_dp;
    float scale;
    uint flags;
    vec4 opt[7];
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_capture;
layout(set = 0, binding = 1) uniform sampler2D u_blur;
// Kind-8 lifted-lens indicator companion (dynamic UBO at binding 2, 32 bytes):
// ind = activity, rim_thickness, rim_smoothing, ambient_rim; flags.x = presence (1 present, 0 absent).
layout(set = 0, binding = 2) uniform GlassIndicator {
    vec4 ind;
    vec4 flags;
} glass_ind;
// Kind-7 blended multi-shape glass body companions (dynamic UBO at binding 3, 128 bytes):
// up to four shape records; rect = [cx, cy, w, h], clip = [kind, r_top, r_bottom, blend].
// pc.flags bit 3 marks a shape list and bits 8..11 carry the shape count (1..4).
struct GlassShape {
    vec4 rect;
    vec4 clip;
};
layout(set = 0, binding = 3) uniform GlassShapeBuffer {
    GlassShape shapes[4];
} glass_shapes;

layout(location = 0) in vec2 v_pt;
layout(location = 1) flat in vec4 v_rect;
layout(location = 2) flat in vec4 v_clip;
layout(location = 3) flat in vec4 v_radii;
layout(location = 4) flat in vec4 v_fill;
layout(location = 5) flat in uvec2 v_meta;
layout(location = 6) flat in vec4 v_clip_radii;

layout(location = 0) out vec4 out_color;

const uint PC_ROT_MASK = 3u;
const uint PC_ENCODED = 4u;
const uint PC_SHAPE_LIST = 8u;
const uint PC_SHAPE_COUNT_SHIFT = 8u;
const uint PC_SHAPE_COUNT_MASK = 15u;
const uint QUAD_SQUIRCLE = 1u;
const vec3 LUMA_WEIGHTS = vec3(0.2126, 0.7152, 0.0722);

// Companion optic slots (QUAD_GLASS_OPTICS kind 6):
// opt[0] blur, thickness, refractive_index, chromatic_aberration
// opt[1] saturation, light_dir.x, light_dir.y, light_intensity
// opt[2] ambient_strength, fresnel, glow, specular_sharpness
// opt[3] rim_shade, rim_shade_ends, rim_light, body_shade
// opt[4] crystal, edge_absorption, frost, frost_weight
// opt[5] press_x, press_y, press, press_radius
// opt[6] modes (bit0 clear, bit1 paraxial), body_luma, whiten, alpha_mul

// Exact 4-corner CSG intersection clip coverage, matching quad.frag/text.frag.
float clip_coverage(vec4 c, vec4 cr, vec2 pt, float aa) {
    if (all(equal(c, vec4(0.0)))) {
        return 1.0;
    }
    float x0 = c.x;
    float y0 = c.y;
    float x1 = c.x + c.z;
    float y1 = c.y + c.w;
    if (!(c.z > 0.0 && c.w > 0.0 && c.z < 1e9 && c.w < 1e9) ||
        !(pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1)) {
        return 0.0;
    }
    float tl = (cr.x > 0.01 && cr.x < 1e9) ? cr.x : 0.0;
    float tr = (cr.y > 0.01 && cr.y < 1e9) ? cr.y : 0.0;
    float br = (cr.z > 0.01 && cr.z < 1e9) ? cr.z : 0.0;
    float bl = (cr.w > 0.01 && cr.w < 1e9) ? cr.w : 0.0;
    float max_r = max(max(tl, tr), max(br, bl));
    if (max_r <= 0.01) {
        return 1.0;
    }
    vec2 qbox = vec2(max(x0 - pt.x, pt.x - x1), max(y0 - pt.y, pt.y - y1));
    float d = length(max(qbox, vec2(0.0))) + min(max(qbox.x, qbox.y), 0.0);
    if (tl > 0.0 && pt.x < x0 + tl && pt.y < y0 + tl) {
        d = max(d, length(pt - vec2(x0 + tl, y0 + tl)) - tl);
    }
    if (tr > 0.0 && pt.x > x1 - tr && pt.y < y0 + tr) {
        d = max(d, length(pt - vec2(x1 - tr, y0 + tr)) - tr);
    }
    if (br > 0.0 && pt.x > x1 - br && pt.y > y1 - br) {
        d = max(d, length(pt - vec2(x1 - br, y1 - br)) - br);
    }
    if (bl > 0.0 && pt.x < x0 + bl && pt.y > y1 - bl) {
        d = max(d, length(pt - vec2(x0 + bl, y1 - bl)) - bl);
    }
    return clamp(0.5 - d / (2.0 * aa), 0.0, 1.0);
}

float corner_radius(vec2 p, vec4 r) {
    if (p.x < 0.0) {
        return max(p.y < 0.0 ? r.x : r.w, 0.0);
    }
    return max(p.y < 0.0 ? r.y : r.z, 0.0);
}

float rrect_sdf(vec2 p, vec2 half_size, float r) {
    vec2 q = abs(p) - half_size + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float fast_pow(float x, float n) {
    return exp2(n * log2(max(x, 1e-4)));
}

// Foundation sdfSquircle: Lamé corner with zone = min(r * 1.528, halfShort)
// and exponent chosen so the diagonal matches the rounded-rect radius r.
float squircle_sdf(vec2 p, vec2 half_size, float r) {
    float box_short = min(half_size.x, half_size.y);
    float zone = min(r * 1.528, box_short);
    float base = 1.0 - 0.29289322 * (r / max(zone, 1e-4));
    float n = -1.0 / log2(clamp(base, 0.5, 0.9999));
    vec2 q = abs(p) - half_size + vec2(zone);
    vec2 m = max(q, 0.0);
    float M = max(m.x, m.y);
    float corner = 0.0;
    if (M > 1e-4) {
        vec2 m_norm = m / M;
        corner = M * fast_pow(fast_pow(m_norm.x, n) + fast_pow(m_norm.y, n), 1.0 / n);
    }
    return min(max(q.x, q.y), 0.0) + corner - zone;
}

float glass_sdf(vec2 p, vec2 half_size, vec4 radii, bool squircle) {
    float r = corner_radius(p, radii);
    float min_half = min(half_size.x, half_size.y);
    r = min(r, min_half);
    if (squircle && r > 0.01) {
        return squircle_sdf(p, half_size, r);
    }
    return rrect_sdf(p, half_size, r);
}

// Foundation sdfRRectAsym: independent top/bottom corner radii, mixed across the horizontal
// centreline with a 2 pt half-width so the SDF and gradient stay continuous there.
float rrect_asym_sdf(vec2 p, vec2 half_size, float r_top, float r_bottom) {
    float shortest = min(half_size.x, half_size.y);
    r_top = clamp(r_top, 0.0, shortest);
    r_bottom = clamp(r_bottom, 0.0, shortest);
    if (r_top == r_bottom) {
        return rrect_sdf(p, half_size, r_top);
    }
    float dT = rrect_sdf(p, half_size, r_top);
    float dB = rrect_sdf(p, half_size, r_bottom);
    float t = smoothstep(-2.0, 2.0, p.y);
    return mix(dT, dB, t);
}

// Blended multi-shape body field (QUAD_GLASS_SHAPE, kind 7): one SDF per shape record.
// type 1 is a symmetric Foundation squircle, type 3 (and any other type in v1) a roundrect
// with independent r_top/r_bottom radii.
float shape_sdf(int i, vec2 pt) {
    vec4 r = glass_shapes.shapes[i].rect;
    vec4 c = glass_shapes.shapes[i].clip;
    vec2 half_size = max(r.zw * 0.5, vec2(1e-4));
    vec2 p = pt - r.xy;
    float r_top = max(c.y, 0.0);
    float r_bottom = max(c.z, 0.0);
    if (c.x > 0.5 && c.x < 1.5) {
        float r = min(r_top, min(half_size.x, half_size.y));
        if (r > 0.01) {
            return squircle_sdf(p, half_size, r);
        }
        return rrect_sdf(p, half_size, 0.0);
    }
    return rrect_asym_sdf(p, half_size, r_top, r_bottom);
}

float smooth_union_sdf(float d1, float d2, float k) {
    if (k <= 0.0) {
        return min(d1, d2);
    }
    float e = max(k - abs(d1 - d2), 0.0);
    return min(d1, d2) - e * e * 0.25 / k;
}

// Symmetric forward + backward left fold, averaged 0.5 like Foundation sceneSDF.
float scene_sdf(vec2 pt, int count, float k) {
    if (count <= 0) {
        return 1e9;
    }
    int n = count < 4 ? count : 4;
    float kk = max(k, 0.0);
    float fwd = shape_sdf(0, pt);
    for (int i = 1; i < n; i++) {
        fwd = smooth_union_sdf(fwd, shape_sdf(i, pt), kk);
    }
    if (n <= 1 || kk <= 0.0) {
        return fwd;
    }
    float bwd = shape_sdf(n - 1, pt);
    for (int i = n - 2; i >= 0; i--) {
        bwd = smooth_union_sdf(bwd, shape_sdf(i, pt), kk);
    }
    return 0.5 * (fwd + bwd);
}

vec3 linear_to_encoded(vec3 l) {
    l = max(l, vec3(0.0));
    return mix(l * 12.92, 1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055,
               greaterThan(l, vec3(0.0031308)));
}

vec3 apply_saturation(vec3 color, float saturation) {
    float l = dot(color, LUMA_WEIGHTS);
    return clamp(mix(vec3(l), color, saturation), 0.0, 1.0);
}

// §1.3 applyGlassColor: direct clear tint vs luminosity-preserving adaptive tint.
vec3 apply_glass_color(vec3 liquid, vec3 tint_rgb, float tint_a, bool is_clear) {
    if (tint_a <= 0.001) {
        return liquid;
    }
    vec3 direct_mix = mix(liquid, tint_rgb, tint_a);
    if (is_clear) {
        return direct_mix;
    }
    float backdrop_l = dot(liquid, LUMA_WEIGHTS);
    float glass_l = dot(tint_rgb, LUMA_WEIGHTS);
    vec3 tinted = clamp(tint_rgb + (backdrop_l - glass_l), 0.0, 1.0);
    float chroma = max(max(tint_rgb.r, tint_rgb.g), tint_rgb.b)
                 - min(min(tint_rgb.r, tint_rgb.g), tint_rgb.b);
    float chroma_w = clamp(chroma * 8.0, 0.0, 1.0);
    vec3 lumi_mix = mix(liquid, tinted, tint_a);
    return mix(direct_mix, lumi_mix, chroma_w);
}

// §1.3 getHighlightColor: rational luminance/saturation tinted white.
vec3 highlight_color(vec3 bg, float target) {
    float luminance = dot(bg, LUMA_WEIGHTS);
    float max_c = max(max(bg.r, bg.g), bg.b);
    float lum = luminance * 2.5;
    float lum_f = lum / (1.0 + lum);
    float sat = max_c * 2.5;
    float sat_f = sat / (1.0 + sat);
    float influence = lum_f * sat_f;
    vec3 tinted = (bg / max(luminance, 0.001)) * target;
    return mix(vec3(target), tinted, influence);
}

float spec_pow(float x, int level) {
    float x2 = x * x;
    float x4 = x2 * x2;
    if (level <= 0) {
        return x4 * x4;
    }
    float x8 = x4 * x4;
    if (level == 1) {
        return x8 * x8;
    }
    float x16 = x8 * x8;
    return x16 * x16;
}

// Maps a logical point to the offscreen capture/blur UV, applying the same
// swapchain preTransform rotation as the vertex shaders.
vec2 contiguous_uv(vec2 world_pt) {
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

vec4 sample_backdrop(vec2 uv, bool blurred) {
    if (blurred) {
        return texture(u_blur, uv);
    }
    return texture(u_capture, uv);
}

vec4 sample_refracted(vec2 pt, vec2 disp, float ca, bool blurred) {
    if (dot(disp, disp) < 1e-8) {
        return sample_backdrop(contiguous_uv(pt), blurred);
    }
    if (ca < 0.001) {
        return sample_backdrop(contiguous_uv(pt + disp), blurred);
    }
    float spread = ca * 0.5;
    vec4 green_s = sample_backdrop(contiguous_uv(pt + disp), blurred);
    vec4 red_s = sample_backdrop(contiguous_uv(pt + disp * (1.0 + spread)), blurred);
    vec4 blue_s = sample_backdrop(contiguous_uv(pt + disp * (1.0 - spread)), blurred);
    return vec4(red_s.r, green_s.g, blue_s.b, green_s.a);
}

vec3 unpremultiply(vec4 c) {
    if (c.a <= 0.001) {
        return vec3(0.0);
    }
    return c.rgb / c.a;
}

void main() {
    float aa = 0.5 / max(pc.scale, 1.0);
    float smoothing = 1.0 / max(pc.scale, 1.0);
    float clip_cov = clip_coverage(v_clip, v_clip_radii, v_pt, aa);
    if (clip_cov <= 0.0005) {
        discard;
    }

    bool encoded = (pc.flags & PC_ENCODED) != 0u;
    bool squircle = (v_meta.y & QUAD_SQUIRCLE) != 0u;
    vec2 local = v_pt - v_rect.xy;
    vec2 half_sz = max(v_rect.zw * 0.5, vec2(1e-4));
    vec2 p = local - half_sz;
    bool merged_field = (int(round(pc.opt[6].x)) & 4) != 0;
    uint shape_count_raw = (pc.flags >> PC_SHAPE_COUNT_SHIFT) & PC_SHAPE_COUNT_MASK;
    int shape_count = ((pc.flags & PC_SHAPE_LIST) != 0u)
        ? int(shape_count_raw < 4u ? shape_count_raw : 4u) : 0;
    bool use_merged = merged_field && shape_count > 0;
    float d = 0.0;
    float fill_mask = 0.0;
    vec2 merged_grad = vec2(0.0);
    float merged_grad_mag = 0.0;
    float merged_sd_n = 0.0;
    vec2 merged_grad_unit = vec2(0.0);
    if (use_merged) {
        float blend = glass_shapes.shapes[0].clip.w;
        if (!(blend > 0.0)) {
            blend = 0.0;
        }
        if (blend > 1e4) {
            blend = 1e4;
        }
        float sd = scene_sdf(v_pt, shape_count, blend);
        float geps = 1.0 / 3.0;
        float sdxp = scene_sdf(v_pt + vec2(geps, 0.0), shape_count, blend);
        float sdxm = scene_sdf(v_pt - vec2(geps, 0.0), shape_count, blend);
        float sdyp = scene_sdf(v_pt + vec2(0.0, geps), shape_count, blend);
        float sdym = scene_sdf(v_pt - vec2(0.0, geps), shape_count, blend);
        merged_grad = vec2(sdxp - sdxm, sdyp - sdym) / (2.0 * geps);
        merged_grad_mag = length(merged_grad);
        merged_sd_n = merged_grad_mag > 0.1 ? sd / merged_grad_mag : sd;
        merged_grad_unit = merged_grad_mag > 1e-4 ? merged_grad / merged_grad_mag : vec2(0.0);
        d = merged_sd_n;
        fill_mask = clamp(0.5 - merged_sd_n / (2.0 * aa), 0.0, 1.0);
    } else {
        d = glass_sdf(p, half_sz, v_radii, squircle);
        fill_mask = clamp(0.5 - d / (2.0 * aa), 0.0, 1.0);
    }
    float cov = fill_mask * clip_cov;
    if (cov <= 0.0005) {
        discard;
    }

    // Companion parameters.
    float blur_pt = max(pc.opt[0].x, 0.0);
    float thickness = max(pc.opt[0].y, 0.0);
    float ior = max(pc.opt[0].z, 0.001);
    float chroma_ab = max(pc.opt[0].w, 0.0);
    float saturation = max(pc.opt[1].x, 0.0);
    vec2 light_dir_raw = pc.opt[1].yz;
    float light_len = length(light_dir_raw);
    vec2 light_dir = light_len > 1e-4 ? light_dir_raw / light_len : vec2(0.0, -1.0);
    float light_intensity = max(pc.opt[1].w, 0.0);
    float ambient_strength = max(pc.opt[2].x, 0.0);
    float fresnel_strength = max(pc.opt[2].y, 0.0);
    float glow = max(pc.opt[2].z, 0.0);
    float spec_sharpness = pc.opt[2].w;
    float rim_shade = max(pc.opt[3].x, 0.0);
    float rim_shade_ends = clamp(pc.opt[3].y, 0.0, 1.0);
    float rim_light = max(pc.opt[3].z, 0.0);
    float body_shade = clamp(pc.opt[3].w, 0.0, 1.0);
    float crystal = clamp(pc.opt[4].x, 0.0, 1.5);
    float edge_absorption = clamp(pc.opt[4].y, 0.0, 1.0);
    float frost = clamp(pc.opt[4].z, 0.0, 1.0);
    float frost_weight = pc.opt[4].w;
    float press_x = pc.opt[5].x;
    float press_y = pc.opt[5].y;
    float press = clamp(pc.opt[5].z, 0.0, 1.0);
    float press_radius = pc.opt[5].w > 0.0 ? pc.opt[5].w : 90.0;
    float modes = pc.opt[6].x;
    bool is_clear = mod(modes, 2.0) >= 0.5;
    bool paraxial = mod(floor(modes * 0.5), 2.0) >= 0.5;
    float body_luma = clamp(pc.opt[6].y, 0.0, 1.0);
    float whiten = clamp(pc.opt[6].z, 0.0, 1.0);
    float alpha_mul = clamp(pc.opt[6].w, 0.0, 1.0);
    if (alpha_mul <= 0.0005) {
        discard;
    }

    // Lifted-lens indicator companion (QUAD_GLASS_INDICATOR, kind 8): when present, gate rim
    // light/shade and the classic rim contribution by activity and allow an optional ambient ring.
    // Absent leaves activity 1, no ring and output identical to the no-indicator material.
    bool has_indicator = glass_ind.flags.x > 0.5;
    float ind_activity = 1.0;
    float ind_rim_thickness = 0.5;
    float ind_rim_smoothing = 1.5;
    float ind_ambient_rim = 0.0;
    if (has_indicator) {
        ind_activity = clamp(glass_ind.ind.x, 0.0, 1.0);
        ind_rim_thickness = max(glass_ind.ind.y, 0.0);
        ind_rim_smoothing = max(glass_ind.ind.z, 0.0);
        ind_ambient_rim = clamp(glass_ind.ind.w, 0.0, 1.0);
        rim_shade *= ind_activity;
        rim_light *= ind_activity;
    }

    // ---- SDF gradient / bevel surface normal (Foundation geometry pass) ----
    vec2 grad;
    float grad_mag;
    float sd_n;
    vec2 grad_unit;
    if (use_merged) {
        grad = merged_grad;
        grad_mag = merged_grad_mag;
        sd_n = merged_sd_n;
        grad_unit = merged_grad_unit;
    } else {
        float eps = 1.0 / 3.0;
        float dx = glass_sdf(p + vec2(eps, 0.0), half_sz, v_radii, squircle)
                 - glass_sdf(p - vec2(eps, 0.0), half_sz, v_radii, squircle);
        float dy = glass_sdf(p + vec2(0.0, eps), half_sz, v_radii, squircle)
                 - glass_sdf(p - vec2(0.0, eps), half_sz, v_radii, squircle);
        grad = vec2(dx, dy) / (2.0 * eps);
        grad_mag = length(grad);
        sd_n = grad_mag > 0.1 ? d / grad_mag : d;
        grad_unit = grad_mag > 1e-4 ? grad / grad_mag : vec2(0.0);
    }

    bool has_bevel = thickness > 0.001;
    float n_cos = 0.0;
    if (has_bevel) {
        n_cos = clamp((thickness + sd_n) / thickness, 0.0, 1.0);
    }
    float normal_z = has_bevel ? sqrt(max(0.0, 1.0 - n_cos * n_cos)) : 1.0;
    vec2 normal_xy = grad_unit * n_cos;
    float normal_len = n_cos;
    // Like Foundation's geometry pass, the rim normal is zero on the flat
    // interior where normalXY vanishes and unit along the bevel.
    vec2 rim_n = normal_len > 1e-4 ? normal_xy / normal_len : vec2(0.0);

    float t_eff = max(thickness, 0.001);
    float rim_dist = has_bevel ? clamp(-sd_n, 0.0, t_eff) : max(-d, 0.0);
    float rim_progress = has_bevel ? rim_dist / t_eff : 1.0;
    float normalized_height = has_bevel ? normal_z : 1.0;
    float height = normalized_height * thickness;
    float base_height = thickness * 8.0;

    // ---- Refraction displacement (crystal / paraxial / exact Snell) ----
    vec2 displacement = vec2(0.0);
    if (has_bevel && normal_len >= 1e-2) {
        if (crystal > 0.001) {
            float bend_edge = 1.0 - smoothstep(0.0, thickness * 0.35, rim_dist);
            float bend_peak = (ior - 1.0) * 8.0 * thickness;
            displacement = -rim_n * bend_peak * pow(bend_edge, 1.6);
        } else if (paraxial) {
            displacement = -normal_xy * (ior - 1.0) * normal_len * base_height;
        } else {
            vec3 normal = vec3(normal_xy, normal_z);
            vec3 incident = vec3(0.0, 0.0, -1.0);
            float inv_n = 1.0 / max(ior, 0.001);
            vec3 base_refract = refract(incident, normal, inv_n);
            float refract_len = (height + base_height) / max(0.001, abs(base_refract.z));
            displacement = base_refract.xy * refract_len;
        }
    }
    vec2 lens_displacement = displacement;
    float max_reach = 0.5 * min(v_rect.z, v_rect.w);
    float reach_sq = dot(displacement, displacement);
    if (reach_sq > max_reach * max_reach) {
        displacement *= max_reach / sqrt(max(reach_sq, 1e-8));
    }

    // ---- Hairline (rimShade) ----
    float hairline = 0.0;
    if (rim_shade > 0.001) {
        hairline = 1.0 - smoothstep(0.75, 2.0, rim_dist);
        hairline *= 1.0 - step(0.999, normalized_height);
    }
    vec2 sample_disp = displacement;
    if (hairline > 0.0) {
        sample_disp = mix(displacement, rim_n * 2.5, hairline);
    }

    // ---- Backdrop samples (sharp capture + blurred half-res) ----
    bool use_blur = blur_pt > 0.001 && blur_pt * pc.scale * 0.5 > 0.001;
    vec2 center_uv = contiguous_uv(v_pt);
    vec4 sharp_center = texture(u_capture, center_uv);
    vec3 sharp_center_rgb = unpremultiply(sharp_center);
    vec4 bg_sample = sample_refracted(v_pt, sample_disp, chroma_ab, use_blur);
    if (hairline > 0.0) {
        vec4 sharp_edge = sample_refracted(v_pt, sample_disp, 0.0, false);
        bg_sample = mix(bg_sample, sharp_edge, hairline);
    }
    vec3 bg_rgb = unpremultiply(bg_sample);

    // Frost cloud: opacity over the blur, pulled between the blurred sample and
    // white by frost_weight ("how strongly white outweighs black").
    if (frost > 0.001 && hairline < 0.999) {
        float cloud_luma = dot(mix(bg_rgb, sharp_center_rgb, 0.35), LUMA_WEIGHTS);
        vec3 cloud = vec3(clamp(mix(cloud_luma, 1.0, clamp(frost_weight, 0.0, 1.0)), 0.0, 1.0));
        bg_rgb = mix(bg_rgb, cloud, frost * (1.0 - hairline));
    }

    // ---- Tint decode ----
    vec3 tint_rgb = vec3(0.0);
    float tint_alpha = 0.0;
    if (v_fill.a > 1e-4) {
        tint_rgb = v_fill.rgb / v_fill.a;
        if (encoded) {
            tint_rgb = linear_to_encoded(tint_rgb);
        }
        tint_alpha = clamp(v_fill.a / max(alpha_mul, 1e-4), 0.0, 1.0);
    } else {
        tint_rgb = vec3(body_luma >= 0.5 ? 1.0 : 0.0);
        tint_alpha = 0.0;
    }
    float tint_alpha_h = tint_alpha * (1.0 - hairline);

    // ---- Crystal top reflection/absorption ----
    bool crystal_on = crystal > 0.001 && hairline < 0.999;
    float cs = clamp(crystal, 0.0, 1.5);
    float nx_c = local.x / max(v_rect.z, 1e-3) * 2.0 - 1.0;
    float ny_c = local.y / max(v_rect.w, 1e-3) * 2.0 - 1.0;
    vec3 crystal_top_dim = vec3(1.0);
    if (crystal_on) {
        float top = ((1.0 - smoothstep(-0.05, 0.75, ny_c)) * (1.0 - nx_c * 0.12)
                    * 0.3 * 0.6 + 0.02) * cs;
        crystal_top_dim = pow(clamp(vec3(1.0) - vec3(1.0, 1.0, 0.72) * top, 0.0, 1.0),
                              vec3(1.0 / 2.2));
        if (tint_alpha_h < 0.99 || !is_clear) {
            bg_rgb *= crystal_top_dim;
        }
    }

    // ---- Body tint, saturation, adaptive tint modulation ----
    vec3 body = apply_glass_color(bg_rgb, tint_rgb, tint_alpha_h, is_clear);
    float backdrop_luma = dot(bg_rgb, LUMA_WEIGHTS);
    float adaptive_strength = mix(1.2, 0.8, clamp(backdrop_luma, 0.0, 1.0));
    body = apply_saturation(body, mix(saturation * adaptive_strength, 1.0, hairline));
    body = mix(body, tint_rgb,
               tint_alpha_h * 0.12 * (adaptive_strength - 1.0) * (is_clear ? 0.0 : 1.0)
               * (1.0 - hairline));

    // ---- Whitening veil ----
    if (whiten > 0.001 && hairline < 0.999) {
        float whiten_luma = dot(body, LUMA_WEIGHTS);
        float gate = smoothstep(0.40, 0.80, whiten_luma);
        body = mix(body, vec3(1.0), whiten * gate * (1.0 - hairline));
    }

    // ---- Body shade ----
    if (body_shade > 0.0) {
        float shade_luma = dot(body, LUMA_WEIGHTS);
        body *= 1.0 - body_shade * shade_luma * shade_luma;
    }

    // ---- Crystal bevel shading ----
    if (crystal_on) {
        if (tint_alpha_h >= 0.99 && is_clear) {
            body *= crystal_top_dim;
        }
        float up = clamp(-rim_n.y, 0.0, 1.0);
        float down = clamp(rim_n.y, 0.0, 1.0);
        float right = clamp(rim_n.x, 0.0, 1.0);
        float left = clamp(-rim_n.x, 0.0, 1.0);
        float inner = 0.1 * cs;
        float inner_band = 1.0 - smoothstep(0.024, 0.19, rim_progress);
        float deep_band = 1.0 - smoothstep(0.13, 0.73, rim_progress);
        body *= pow(clamp(1.0 - inner_band * (up + left * 0.6 + right * 0.3 + down * 0.15)
                                   * inner * 2.2, 0.0, 1.0), 1.0 / 2.2);
        body *= pow(clamp(1.0 - deep_band * left * inner * 2.0, 0.0, 1.0), 1.0 / 2.2);
        float fall = exp(-(ny_c / 0.5) * (ny_c / 0.5));
        float studio = right * right * fall * 0.9 + down * down * 0.2 + left * left * 0.55;
        float rim_w = 1.05;
        float rim_line = 1.0 - smoothstep(0.0, rim_w * 1.6, abs(-rim_dist + rim_w * 1.8));
        float studio_light = rim_line * studio * 0.55 * cs;
        body = clamp(body + vec3(studio_light), 0.0, 1.0);
        float crystal_fresnel = pow(clamp(1.0 - normal_z, 0.0, 1.0), 6.0);
        body = clamp(body + vec3(crystal_fresnel * right * 0.02 * cs), 0.0, 1.0);
        float depth_c = 1.0 - normalized_height;
        float caustic = smoothstep(0.72, 0.98, depth_c) * down * 0.08 * cs;
        body = clamp(body + vec3(1.0, 0.92, 0.86) * caustic, 0.0, 1.0);
    }

    // ---- Standard rim & specular layer (dual highlight, aniso normal) ----
    float dist_from_edge = abs(d);
    float border_mask = 1.0 - smoothstep(0.0, smoothing, dist_from_edge - 0.5);
    float thickness_norm = thickness / 10.0;
    float thickness_offset = thickness_norm - 1.0;
    float density_specular_boost = clamp(1.0 + (thickness_norm - 1.0) * 0.15, 0.5, 2.0);
    int spec_level = int(round(spec_sharpness));
    float rim_fade = 1.0 - smoothstep(0.3, 0.5, body_luma) * 0.92;
    bool is_edge = normal_len > 1e-3;
    vec2 aniso_n = is_edge ? (rim_n + vec2(-rim_n.y, rim_n.x) * 0.2) * 0.9805806 : vec2(0.0);
    float light_catch = max(dot(aniso_n, light_dir), 0.0);
    float kick_catch = max(dot(aniso_n, -light_dir), 0.0);
    float key_spec = spec_pow(light_catch, spec_level) * light_intensity * density_specular_boost;
    float kick_spec = spec_pow(kick_catch, spec_level) * light_intensity * 0.4 * density_specular_boost;
    float total_specular = key_spec + kick_spec;
    float rim_base_intensity = max(0.35, 0.4 * light_intensity * 0.6);
    float rim_brightness = rim_base_intensity + thickness_offset * 0.10;
    vec3 rim_color_base = vec3(rim_brightness + total_specular * 0.6);
    float ndl = max(0.0, dot(rim_n, light_dir));
    float ndopp = max(0.0, dot(rim_n, -light_dir));
    float directional_influence = ndl + ndopp * 0.8;
    directional_influence *= directional_influence;
    float rim_alpha_base = 0.65 * rim_fade + 0.15 * directional_influence * light_intensity;
    rim_alpha_base *= ior;
    rim_alpha_base += total_specular * 0.5 * rim_fade;
    rim_alpha_base *= (1.0 + thickness_offset * 0.15);
    rim_alpha_base = clamp(rim_alpha_base * border_mask, 0.0, 1.0);
    if (has_indicator) {
        rim_alpha_base *= ind_activity;
    }
    vec3 adaptive_rim_color = mix(bg_rgb, vec3(1.0), 0.7);
    vec3 rim_color = mix(adaptive_rim_color, clamp(rim_color_base, 0.0, 1.0), 0.5);
    body = body * (1.0 - rim_alpha_base) + rim_color * rim_alpha_base;

    // ---- Edge absorption (Beer-Lambert meniscus) ----
    float litness = dot(rim_n, light_dir);
    if (edge_absorption > 0.001 && normalized_height < 0.999 && thickness >= 0.01) {
        float r_rim = clamp(1.0 - normalized_height, 0.0, 1.0);
        float lens_thickness = sqrt(max(0.0, 1.0 - r_rim * r_rim));
        float rim_thickness = 1.0 - lens_thickness;
        float dir_scale = mix(1.4, 0.6, litness * 0.5 + 0.5);
        body *= max(0.0, 1.0 - sqrt(rim_thickness) * edge_absorption * dir_scale);
    }

    // ---- Classic directional + ambient edge lighting ----
    float base_scale = 40.0;
    float thickness_scale = clamp(base_scale / max(thickness, 1.0), 1.0, 4.0);
    float edge_threshold = mix(0.8, 0.5, 1.0 / thickness_scale);
    float edge_factor = thickness < 0.01 ? 0.0
                      : 1.0 - smoothstep(0.0, edge_threshold, normalized_height);
    if (edge_factor > 0.01 && (light_intensity > 0.0 || ambient_strength > 0.0)) {
        float main_light = max(0.0, litness);
        float opposite_light = max(0.0, -litness);
        float total_influence = main_light + opposite_light * 0.8;
        float directional = total_influence * sqrt(total_influence) * light_intensity * 3.0;
        float ambient = ambient_strength * 0.5;
        float brightness_raw = (directional + ambient) * edge_factor * thickness_scale * 0.8;
        float brightness = brightness_raw / (1.0 + brightness_raw);
        vec3 hl = highlight_color(bg_rgb, 1.0);
        body = mix(body, hl, brightness);
    }

    // ---- Fresnel rim ----
    float rim_base = (1.0 - normal_z) * edge_factor;
    float fresnel = rim_base * 0.12 * fresnel_strength;
    body = clamp(body + vec3(fresnel), 0.0, 1.0);

    // ---- iOS 27 rimLight (cos^3 lobes at the light axis ends) ----
    if (rim_light > 0.001 && rim_dist < 30.0) {
        float lit = max(litness, 0.0);
        float opp = max(-litness, 0.0);
        float lobe = lit * lit * lit + 0.85 * opp * opp * opp;
        float inset = max(0.0, rim_dist - 2.25);
        float core = exp(-inset / 1.5);
        float tail = exp(-inset / 8.0);
        float final_luma = clamp(dot(body, LUMA_WEIGHTS), 0.0, 1.0);
        float ease = pow(1.0 - final_luma, 0.3);
        float add = rim_light * lobe * ease * (0.175 * core + 0.035 * tail) * (1.0 - hairline);
        body = clamp(body + vec3(add), 0.0, 1.0);
    }

    // ---- Press GLOW (luminance-preserving) + LIGHT ----
    vec2 press_delta = local - vec2(press_x, press_y);
    if (press > 0.0001 && glow > 0.0001) {
        vec2 pg = press_delta / max(press_radius, 1e-3);
        float glow_here = glow * press * exp(-dot(pg, pg));
        float glass_l = max(dot(body, LUMA_WEIGHTS), 1e-4);
        body *= pow(glass_l, 1.0 / (1.0 + glow_here)) / glass_l;
    }
    if (press > 0.0001) {
        float press_white = press * max(1.0 - length(press_delta) / max(press_radius, 1e-3), 0.0);
        body = mix(body, vec3(1.0), clamp(press_white, 0.0, 1.0));
    }

    // ---- iOS 27 rimShade hairline burn ----
    if (rim_shade > 0.001 && hairline > 0.0) {
        float across_raw = max(1.0 - litness * litness, 0.0);
        float across = pow(across_raw, 1.75);
        float shade = rim_shade * 0.314 * mix(rim_shade_ends, 1.0, across) * hairline;
        body = max(body - vec3(shade), 0.0);
    }

    // ---- Ambient rim ring (kind 8) ----
    // ring = (1 - smoothstep(0, 1.5*rimSmoothing, |d| - rimThickness)) * clamp(ambientRim, 0, 1);
    // over-composite the adaptive rim colour as an extra rim alpha: body = mix(body, rimColor, ring).
    if (has_indicator && ind_ambient_rim > 0.0) {
        float ring_edge = max(1.5 * ind_rim_smoothing, 1e-4);
        float ring = (1.0 - smoothstep(0.0, ring_edge, dist_from_edge - ind_rim_thickness)) * ind_ambient_rim;
        body = mix(body, adaptive_rim_color, ring);
    }

    body = clamp(body, 0.0, 1.0);
    float out_alpha = clamp(cov * alpha_mul, 0.0, 1.0);
    vec3 out_rgb = body * out_alpha;
    if (out_alpha <= 0.0005) {
        discard;
    }
    out_color = vec4(out_rgb, out_alpha);
}
