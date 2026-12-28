#version 450

layout(push_constant) uniform Pc {
    vec2 viewport_dp;
    float dpr;
    uint flags;
} pc;

// 3x28 wave lanes from the preceding QUAD_PAGE_PARAMS companions (block*7 + lane/4).
layout(set = 0, binding = 0) uniform WaveUbo {
    vec4 p[21];
} u;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const uint PC_ROT_MASK = 3u;

// Physical fullscreen UV -> logical point (inverse of the rotation used by glass/pagefx).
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

// ---- Foundation Sweep live-page wave (QUAD_PAGE_WAVE) ----------------
// Port of Foundation's liquid_glass_widgets glass_wave.frag live-page path (content <= 0.5)
// plus glass_wave_model.dart's front geometry, palette expansion from four base colours,
// procedural rim lumps and procedural particles. The two kind-9 companion blocks follow
// ui.engine.page_wave_params; hosts accept up to three blocks. Geometry runs in Foundation's
// virtual units (screen point / k, k = clamp(sqrt(W*H/(393*852)), 0.6, 2.2)).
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
    vec3 c0, c1, c2, c3;
};

struct WaveField {
    float d;
    vec2 n;
    vec2 q;
    vec2 raw;
    float g;
};

struct WavePal {
    vec3 c[7];
    vec3 ahead;
    vec3 behind;
};

struct WaveSpot {
    vec2 pos;
    float a;
    float radius;
};

const float WAVE_PI = 3.14159265;

float wave_lane(int block, int lane) {
    return u.p[block * 7 + (lane >> 2)][lane & 3];
}

float wave_smooth(float a, float b, float x) {
    float t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

WaveData wave_unpack(float k) {
    WaveData d;
    float inv = 1.0 / max(k, 1e-4);
    d.ox = wave_lane(0, 0) * inv;
    d.oy = wave_lane(0, 1) * inv;
    d.bx = wave_lane(0, 2) * inv;
    d.by = wave_lane(0, 3) * inv;
    d.bw = wave_lane(0, 4) * inv;
    d.bh = wave_lane(0, 5) * inv;
    d.progress = wave_lane(0, 6);
    d.time = wave_lane(0, 7);
    d.kind = wave_lane(0, 8);
    d.radius = wave_lane(0, 9) * inv;
    d.spine = wave_lane(0, 10) * inv;
    d.squash = wave_lane(0, 11);
    d.tilt = wave_lane(0, 12);
    d.swell = wave_lane(0, 13) * inv;
    d.energy = wave_lane(0, 14);
    d.gravity = wave_lane(0, 15) * inv;
    d.glow = wave_lane(0, 16);
    d.clear = wave_lane(0, 17) * inv;
    d.rim = wave_lane(0, 18);
    d.hold = wave_lane(0, 19) * inv;
    d.launched = wave_lane(0, 20);
    d.hair_clear = wave_lane(0, 21) * inv;
    d.amplitude = wave_lane(0, 22) * inv;
    d.lens_width = wave_lane(0, 23) * inv;
    d.aberration = wave_lane(0, 24);
    d.blur = wave_lane(0, 25) * inv;
    d.blur_ahead = wave_lane(0, 26) * inv;
    d.blur_behind = wave_lane(0, 27) * inv;
    d.lead = wave_lane(1, 0) * inv;
    d.tail = wave_lane(1, 1) * inv;
    d.strength = wave_lane(1, 2);
    d.near_sigma = wave_lane(1, 3) * inv;
    d.seed = wave_lane(1, 4);
    d.ring = wave_lane(1, 5);
    d.light = wave_lane(1, 6);
    d.moved = wave_lane(1, 7);
    d.rim_width = wave_lane(1, 8) * inv;
    d.rim_softness = wave_lane(1, 9) * inv;
    d.rim_uneven = wave_lane(1, 10);
    d.rim_pulse = wave_lane(1, 11);
    d.hair_w = wave_lane(1, 12) * inv;
    d.hair_o = wave_lane(1, 13);
    d.hair_white = wave_lane(1, 14);
    float c0r = clamp(wave_lane(1, 16), 0.0, 1.0);
    float c0g = clamp(wave_lane(1, 17), 0.0, 1.0);
    float c0b = clamp(wave_lane(1, 18), 0.0, 1.0);
    float c1r = clamp(wave_lane(1, 19), 0.0, 1.0);
    float c1g = clamp(wave_lane(1, 20), 0.0, 1.0);
    float c1b = clamp(wave_lane(1, 21), 0.0, 1.0);
    float c2r = clamp(wave_lane(1, 22), 0.0, 1.0);
    float c2g = clamp(wave_lane(1, 23), 0.0, 1.0);
    float c2b = clamp(wave_lane(1, 24), 0.0, 1.0);
    float c3r = clamp(wave_lane(1, 25), 0.0, 1.0);
    float c3g = clamp(wave_lane(1, 26), 0.0, 1.0);
    float c3b = clamp(wave_lane(1, 27), 0.0, 1.0);
    d.c0 = vec3(c0r, c0g, c0b);
    d.c1 = vec3(c1r, c1g, c1b);
    d.c2 = vec3(c2r, c2g, c2b);
    d.c3 = vec3(c3r, c3g, c3b);
    return d;
}

float wave_dither(vec2 pixel_pos) {
    float n = fract(52.9829189 * fract(dot(pixel_pos, vec2(0.06711056, 0.00583715))));
    return n - 0.5;
}

vec3 wave_srgb_to_linear(vec3 c) {
    vec3 x = clamp(c, vec3(0.0), vec3(1.0));
    return mix(x / 12.92, pow((x + vec3(0.055)) / 1.055, vec3(2.4)),
               step(vec3(0.04045), x));
}

vec3 wave_oklab_from_srgb(vec3 rgb) {
    float r = rgb.x <= 0.04045 ? rgb.x / 12.92 : pow((rgb.x + 0.055) / 1.055, 2.4);
    float g = rgb.y <= 0.04045 ? rgb.y / 12.92 : pow((rgb.y + 0.055) / 1.055, 2.4);
    float b = rgb.z <= 0.04045 ? rgb.z / 12.92 : pow((rgb.z + 0.055) / 1.055, 2.4);
    float l = pow(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 1.0 / 3.0);
    float m = pow(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 1.0 / 3.0);
    float s = pow(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 1.0 / 3.0);
    return vec3(
        0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
    );
}

vec3 wave_oklab_to_srgb(vec3 c) {
    float l = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z;
    float m = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z;
    float s = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    vec3 lin = clamp(vec3(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    ), vec3(0.0), vec3(1.0));
    vec3 hi = 1.055 * pow(lin, vec3(1.0 / 2.4)) - 0.055;
    return mix(12.92 * lin, hi, step(vec3(0.0031308), lin));
}

WavePal wave_make_palette(WaveData d) {
    WavePal p;
    p.c[0] = wave_oklab_from_srgb(d.c1);
    p.c[1] = wave_oklab_from_srgb(d.c2);
    p.c[2] = wave_oklab_from_srgb(d.c0);
    p.c[3] = wave_oklab_from_srgb(d.c3);
    p.c[4] = p.c[0];
    p.c[5] = wave_oklab_from_srgb(mix(d.c2, d.c3, 0.5));
    p.c[6] = wave_oklab_from_srgb(mix(d.c1, d.c0, 0.5));
    p.ahead = wave_oklab_from_srgb(d.c3);
    p.behind = wave_oklab_from_srgb(d.c0);
    return p;
}

vec3 wave_palette_pick(int i, WavePal p) {
    if (i <= 0) return p.c[0];
    if (i == 1) return p.c[1];
    if (i == 2) return p.c[2];
    if (i == 3) return p.c[3];
    if (i == 4) return p.c[4];
    if (i == 5) return p.c[5];
    return p.c[6];
}

vec3 wave_palette_at(float u, WavePal p) {
    float x = fract(u) * 7.0;
    int i = min(int(x), 6);
    int j = i == 6 ? 0 : i + 1;
    float m = fract(x);
    m = m * m * (3.0 - 2.0 * m);
    return mix(wave_palette_pick(i, p), wave_palette_pick(j, p), m);
}

WaveField wave_field_at(WaveData d, vec2 p) {
    vec2 raw = p - vec2(d.ox, d.oy);
    float cs = cos(d.tilt);
    float sn = sin(d.tilt);
    vec2 q = vec2(cs * raw.x + sn * raw.y, -sn * raw.x + cs * raw.y);
    float mx = q.x * d.squash;
    vec2 v = vec2(max(abs(mx) - d.spine, 0.0), q.y);
    float l = max(length(v), 1e-3);
    vec2 grad = vec2(v.x * sign(q.x) * d.squash, v.y) / l;
    float g = max(length(grad), 1e-3);
    float bend;
    if (d.ring > 0.5) {
        float a = atan(q.y, q.x);
        bend = 0.62 * sin(2.0 * a + d.time * 1.1)
             + 0.38 * sin(3.0 * a - d.time * 1.5 + 1.7);
    } else {
        float s = mx * 0.0058;
        bend = 0.62 * sin(s + d.time * 1.1)
             + 0.38 * sin(s * 2.1 - d.time * 1.5 + 1.7);
    }
    vec2 n = grad / g;
    WaveField o;
    o.d = (l - d.radius) / g + d.swell * bend;
    o.n = vec2(cs * n.x - sn * n.y, sn * n.x + cs * n.y);
    o.q = q;
    o.raw = raw;
    o.g = g;
    return o;
}

float wave_held_at(WaveData d, vec2 p) {
    if (d.hold <= 0.0) return 1.0;
    return smoothstep(d.hold * 0.9, d.hold * 1.8, length(p - vec2(d.ox, d.oy)));
}

float wave_edge_sdf_box(vec2 p, vec2 half_size) {
    vec2 q = abs(p) - half_size;
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0);
}

vec2 wave_perimeter_at(vec2 p, vec2 half_size, float r) {
    float ex = max(half_size.x - r, 0.0);
    float ey = max(half_size.y - r, 0.0);
    float arc = 0.5 * WAVE_PI * r;
    float P = 4.0 * (ex + ey + arc);
    float ax = abs(p.x);
    float ay = abs(p.y);
    if (ax > ex && ay > ey) {
        vec2 v = p - vec2(sign(p.x) * ex, sign(p.y) * ey);
        float a;
        float base;
        if (p.x >= 0.0 && p.y < 0.0) {
            a = atan(v.x, -v.y);
            base = ex;
        } else if (p.x >= 0.0) {
            a = atan(v.y, v.x);
            base = ex + arc + 2.0 * ey;
        } else if (p.y >= 0.0) {
            a = atan(-v.x, v.y);
            base = 3.0 * ex + 2.0 * arc + 2.0 * ey;
        } else {
            a = atan(-v.y, -v.x);
            base = 3.0 * ex + 3.0 * arc + 4.0 * ey;
        }
        return vec2(base + r * clamp(a, 0.0, 0.5 * WAVE_PI), P);
    }
    bool side_hit = ax > ex ? true : (ay > ey ? false : (half_size.x - ax) < (half_size.y - ay));
    if (side_hit) {
        return vec2(
            p.x >= 0.0
                ? ex + arc + (p.y + ey)
                : 3.0 * ex + 3.0 * arc + 2.0 * ey + (ey - p.y),
            P
        );
    }
    return vec2(
        p.y < 0.0
            ? (p.x >= 0.0 ? p.x : P + p.x)
            : ex + 2.0 * arc + 2.0 * ey + (ex - p.x),
        P
    );
}

float wave_lump_hash(float i, float a, float b) {
    float v = sin(i * a + b) * 43758.5453;
    return v - floor(v);
}

float wave_lump_term(float s, float P, float lx, float ly, float lz) {
    float ds = s - lx;
    ds -= P * floor(ds / P + 0.5);
    float k = ds / max(ly, 1e-3);
    return lz * exp(-k * k);
}

float wave_rim_thickness(float s, float P, WaveData d) {
    float t = 0.08;
    for (int i = 0; i < 7; i++) {
        float fi = float(i) + d.seed;
        float a = wave_lump_hash(fi, 12.9898, 1.3);
        float b = wave_lump_hash(fi, 78.233, 4.1);
        float c = wave_lump_hash(fi, 39.425, 2.7);
        float centre = (P * (float(i) + 0.35 * a)) / 7.0
            + d.time * (-22.0 + 44.0 * b) * (1.0 + 2.0 * d.rim_pulse);
        float len = (P / 7.0) * (0.2 + 0.25 * c);
        float breath = (0.25 + 0.3 * d.rim_pulse)
            * sin(d.time * (1.1 + 1.2 * a) * (1.0 + d.rim_pulse) + float(i) * 2.4);
        float z = (0.2 + 2.6 * b) * (1.0 + breath);
        t += wave_lump_term(s, P, centre, len, z);
    }
    return t / 1.0498;
}

float wave_scatter(float i, float step) {
    float v = i * step;
    return v - floor(v);
}

float wave_particle_hash(float i, float n, float salt) {
    float v = sin(i * 12.9898 + n * 78.233 + salt * 37.719) * 43758.5453;
    return v - floor(v);
}

WaveSpot wave_particle_at(float index, WaveData d, vec4 source, float k) {
    float is_ring = d.ring > 0.5 ? 1.0 : 0.0;
    bool sideways = is_ring < 0.5 && d.kind > 2.5 && d.kind < 4.5;
    float anticipation = is_ring > 0.5 ? 0.25 : 0.5;
    float particle_gap = is_ring > 0.5 ? 11.0 : 24.0;
    float particle_reach = is_ring > 0.5 ? 90.0 : 150.0;
    float particle_flight = is_ring > 0.5 ? 18.0 : 30.0;
    float spread = is_ring > 0.5 ? 0.64 : 1.0;
    float life_base = is_ring > 0.5 ? 3.93 : 2.19;
    float small = wave_scatter(index, 0.5497004779);
    float v754 = wave_scatter(index, 0.7548776662);
    float column = (v754 * 2.0 - 1.0) * 0.92;
    float heading = v754 * 2.0 * WAVE_PI;
    float pace = 0.35 + 0.72 * sqrt(wave_scatter(index, 0.8191725134));
    float drift = 15.0 + 50.0 * wave_scatter(index, 0.6710436067);
    float sway = 3.0 + 11.0 * wave_scatter(index, 0.4142135624);
    float sway_rate = 2.5 + 3.5 * wave_scatter(index, 0.7320508076);
    float twinkle_rate = 8.0 + 12.0 * wave_scatter(index, 0.2360679775);
    float phase = wave_scatter(index, 0.6180339887) * 2.0 * WAVE_PI;
    float life = life_base * (0.4 + 0.6 * wave_scatter(index, 0.6457513111));
    float particle_size = 1.8 / sqrt(k);
    float size = particle_size * (0.55 + 0.45 * small * small);
    float brightness = 0.3 + 0.7 * wave_scatter(index, 0.6055512755);
    float hop = 0.16 + 0.14 * wave_scatter(index, 0.1231056256);
    float hop_offset = wave_scatter(index, 0.472135955);
    float twinkle = 0.5 + 0.5 * sin(d.time * twinkle_rate + phase);
    float glint = brightness * (0.7 + 0.3 * twinkle);
    float mid_x = source.x + source.z * 0.5;
    float mid_y = source.y + source.w * 0.5;
    WaveSpot spot;
    spot.pos = vec2(0.0);
    spot.a = 0.0;
    spot.radius = max(size * 0.5, 0.35 / max(k, 1e-4));
    if (d.launched <= 0.5) {
        if (is_ring > 0.5) return spot; // gatherDots = 0 around a centre ring
        float hops = d.time / hop + hop_offset;
        float count = floor(hops);
        float along = hops - count;
        float hopping = wave_smooth(0.0, 0.25, along) * (1.0 - wave_smooth(0.55, 1.0, along));
        float ending = 1.0 - wave_smooth(anticipation * 0.75, anticipation, d.time);
        float sparkle = wave_smooth(0.0, max(anticipation, 0.001) * 0.35, d.time);
        float a = sparkle * hopping * ending * glint;
        float half_w = sideways ? source.w * 0.5 : source.z * 0.5;
        float face = sideways ? source.z * 0.5 : source.w * 0.5;
        float x = (wave_particle_hash(index, count, 1.0) * 2.0 - 1.0) * (half_w + 24.0);
        float nearest = particle_gap + particle_flight;
        float away = nearest + max(particle_reach - nearest, 0.0)
            * wave_particle_hash(index, count, 2.0);
        float corner = min(source.z, source.w) * 0.5;
        float far = face + away;
        float landing = min(max(x, -half_w + corner), half_w - corner);
        float start_x = sideways ? mid_x + far : mid_x + x;
        float start_y = sideways ? mid_y + x : mid_y - far;
        float dx = (sideways ? mid_x + face : mid_x + landing) - start_x;
        float dy = (sideways ? mid_y + landing : mid_y - face) - start_y;
        float len = max(sqrt(dx * dx + dy * dy), 1.0);
        float travelled = particle_flight * along * along;
        spot.pos = vec2(start_x + (dx / len) * travelled, start_y + (dy / len) * travelled);
        spot.a = a;
        return spot;
    }
    float flying = max(d.time - anticipation, 0.0);
    float burning = 1.0 - wave_smooth(life * 0.55, life, flying);
    float a = burning * glint;
    float swaying = sway * sin(sway_rate * flying + phase) * min(flying / 0.25, 1.0);
    if (is_ring > 0.5) {
        float edge = min(source.z, source.w) * 0.5;
        float dist = edge + ((d.radius - edge) * pace + drift * flying) * spread;
        float dx = cos(heading);
        float dy = sin(heading);
        spot.pos = vec2(d.ox + dx * dist - dy * swaying, d.oy + dy * dist + dx * swaying);
        spot.a = a;
        return spot;
    }
    float start = min(source.z, source.w) * 0.5;
    float widening = 1.0 + 0.22 * d.moved * pace * spread;
    float xx = ((column * (sideways ? source.w : source.z)) * 0.5) * widening + swaying;
    float h = (start + (d.radius - start) * pace * spread)
        * (1.0 - 0.3 * column * column) + drift * flying * spread;
    float cs = cos(d.tilt);
    float sn = sin(d.tilt);
    spot.pos = vec2(d.ox + cs * xx + sn * h, d.oy + sn * xx - cs * h);
    spot.a = a;
    return spot;
}

void main() {
    vec2 vp = max(pc.viewport_dp, vec2(1.0));
    float dpr = max(pc.dpr, 1.0);
    float k = clamp(sqrt((vp.x * vp.y) / (393.0 * 852.0)), 0.6, 2.2);
    vec2 size = vp / k;
    WaveData d = wave_unpack(k);
    vec2 pt = logical_pt_from_uv(v_uv);
    vec2 p = pt / k;
    // Foundation's top/right sweeps flip the virtual page before evaluating the field.
    if (d.kind > 0.5 && d.kind < 1.5) p.y = size.y - p.y;
    else if (d.kind > 3.5 && d.kind < 4.5) p.x = size.x - p.x;
    vec4 source = vec4(d.bx, d.by, d.bw, d.bh);
    if (d.ring > 0.5 && !(d.bw > 0.0 && d.bh > 0.0)) {
        source = vec4(size.x * 0.5 - 29.0, size.y * 0.5 - 29.0, 58.0, 58.0);
    } else if (d.ring <= 0.5 && d.kind > 0.5 && d.kind < 2.5) {
        source = vec4(24.0, size.y - 20.0, size.x - 48.0, 40.0);
    } else if (d.ring <= 0.5 && d.kind > 2.5 && d.kind < 4.5) {
        source = vec4(-20.0, 24.0, 40.0, size.y - 48.0);
    }
    float anticipation = d.ring > 0.5 ? 0.25 : 0.5;
    bool launched = d.launched > 0.5;
    float particle_life_base = d.ring > 0.5 ? 3.93 : 2.19;
    bool dots_active = d.time > 0.0 &&
        (launched ? (d.time - anticipation) < particle_life_base : d.ring < 0.5);
    bool ring = d.ring > 0.5;
    float time = d.time;
    float glow = d.glow;
    float rim = d.rim;
    vec2 c = p - size * 0.5;
    float inset = max(-wave_edge_sdf_box(c, size * 0.5), 0.0);
    float rim_width = d.rim_width;
    float rim_uneven = d.rim_uneven;
    float hair_w = d.hair_w;
    bool near_edge = rim > 0.0 &&
        inset < max(rim_width * 2.2 * (1.0 + 1.9 * rim_uneven), hair_w * 0.5 + 0.75);

    vec3 rgb = vec3(0.0);
    float over = 0.0;
    if (glow > 0.0 || near_edge) {
        WaveField w = wave_field_at(d, p);
        float held = wave_held_at(d, p);
        float turn = atan(w.q.y, w.q.x);
        float along = w.q.x * 0.0068;
        float lobes = ring
            ? 0.5 + 0.5 * sin(2.0 * turn + time * 1.4) * cos(turn - time * 0.7 + 1.2)
            : 0.5 + 0.5 * sin(along * 1.3 + time * 1.4) * cos(along * 0.6 - time * 0.7 + 1.2);
        float bandA = 0.0;
        if (glow > 0.0 && w.d < d.lead) {
            if (w.d >= 0.0) {
                float kk = 1.0 - w.d / max(d.lead, 1e-3);
                bandA = kk * kk * kk * (kk * (kk * 6.0 - 15.0) + 10.0);
            } else {
                bandA = pow(1.0 - clamp(-w.d / max(d.tail * mix(0.6, 1.3, lobes), 1e-3), 0.0, 1.0), 2.3);
            }
            bandA *= glow * d.strength * mix(0.6, 1.0, exp(-inset / 140.0)) * held;
        }
        float rimA = 0.0;
        float hairA = 0.0;
        float shimmer = 0.5;
        if (near_edge) {
            vec2 edge = wave_perimeter_at(c, size * 0.5, 0.0);
            float thickness = 1.0;
            if (rim_uneven > 0.0) {
                thickness = max(1.0 + (wave_rim_thickness(edge.x, edge.y, d) - 1.0) * rim_uneven, 0.04);
            }
            float hk = inset / max(rim_width * thickness, 1e-3);
            float hug = exp(-hk * hk);
            float reached = 1.0 - smoothstep(-d.lead * 0.7, d.lead * 0.5, w.d);
            float kept = smoothstep(-d.rim_softness, d.rim_softness, w.d + (d.radius - d.clear) / w.g);
            shimmer = 0.5 + 0.5 * sin(time * 3.4 - edge.x / max(edge.y, 1e-3) * 4.0 * WAVE_PI);
            rimA = hug * reached * kept * rim * mix(1.0, 0.7 + 0.3 * shimmer, d.rim_pulse);
            if (hair_w > 0.0) {
                float line = 1.0 - smoothstep(hair_w * 0.5, hair_w * 0.5 + 0.75, inset);
                float hair_kept = smoothstep(-d.rim_softness, d.rim_softness,
                    w.d + (d.radius - d.hair_clear) / w.g);
                hairA = line * reached * hair_kept * rim * d.hair_o
                    * mix(0.5, 1.0, smoothstep(0.1, 1.5, thickness))
                    * mix(1.0, 0.55 + 0.45 * shimmer, d.rim_pulse);
            }
        }
        float a = 1.0 - (1.0 - bandA) * (1.0 - rimA);
        float total = 1.0 - (1.0 - a) * (1.0 - hairA);
        if (total > 0.0005) {
            float aroundA = atan(c.y / size.y, c.x / size.x);
            float flow = 0.62
                + (ring ? turn / (2.0 * WAVE_PI) : along * 0.2)
                + time * 0.13 + w.d * 0.0015
                + (ring ? 0.0 : 0.05 * sin(w.q.y * 0.009 + time));
            WavePal pal = wave_make_palette(d);
            vec3 lab = wave_palette_at(flow, pal);
            float da = (w.d - 30.0) / 50.0;
            float db = (w.d + 84.0) / 72.0;
            lab = mix(lab, pal.ahead, 0.5 * exp(-da * da));
            lab = mix(lab, pal.behind, 0.5 * exp(-db * db));
            lab.y *= 1.22;
            lab.z *= 1.22;
            float dr = (w.d + 8.0) / 26.0;
            lab = mix(lab, vec3(0.99, 0.0, 0.0), 0.7 * (1.0 - d.light) * exp(-dr * dr));
            vec3 rim_lab = wave_palette_at(
                aroundA / (2.0 * WAVE_PI) + time * (0.12 + 0.25 * d.rim_pulse) + inset * 0.0012,
                pal
            );
            rim_lab.y *= 1.1;
            rim_lab.z *= 1.1;
            lab = mix(lab, rim_lab, rimA / (rimA + bandA + 1e-4));
            rgb = wave_oklab_to_srgb(lab);
            if (hairA > 0.0) {
                vec3 hair = mix(
                    wave_oklab_to_srgb(rim_lab),
                    mix(vec3(1.0), vec3(0.05), d.light),
                    d.hair_white * (0.5 + 0.5 * shimmer)
                );
                rgb = (rgb * a * (1.0 - hairA) + hair * hairA) / max(total, 1e-4);
            }
            float noise = wave_dither(gl_FragCoord.xy) * 2.0 / 255.0;
            over = clamp(total + noise, 0.0, 1.0);
            rgb = clamp(rgb + noise, 0.0, 1.0);
        }
    }

    if (dots_active) {
        vec3 dot_color = d.light > 0.5 ? vec3(13.0 / 255.0) : vec3(1.0);
        float base_count = d.ring > 0.5 ? 89.0 : 64.0;
        float aa = 1.0 / (k * dpr);
        // Simplification: the shader draws the first 32 of the model's 64/89 dots
        // (glassWaveModel.makeGlassWaveParticles) instead of a separate per-frame dot pass.
        for (int j = 0; j < 32; j++) {
            float index = float(j) + 1.0;
            WaveSpot sp = wave_particle_at(index, d, source, k);
            float pa = clamp(sp.a, 0.0, 1.0);
            if (pa <= 0.002) continue;
            float dist = length(p - sp.pos);
            float cov = clamp((sp.radius - dist) / max(aa, 1e-4) + 0.5, 0.0, 1.0);
            float alpha = pa * cov;
            if (alpha > 0.0005) {
                float new_over = alpha + over * (1.0 - alpha);
                if (new_over > 1e-6) {
                    rgb = (dot_color * alpha + rgb * over * (1.0 - alpha)) / new_over;
                }
                over = new_over;
            }
        }
    }
    if (over <= 0.0005) { out_color = vec4(0.0); return; }
    vec3 srgb = clamp(rgb, vec3(0.0), vec3(1.0));
    if ((pc.flags & 4u) != 0u) {
        // Encoded (UNORM) target: host blending expects sRGB premultiplied output.
        out_color = vec4(srgb * over, over);
        return;
    }
    out_color = vec4(wave_srgb_to_linear(srgb) * over, over);
}

