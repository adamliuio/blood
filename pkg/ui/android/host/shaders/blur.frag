#version 450

layout(push_constant) uniform Pc {
    vec2 dir;
    float sigma;
    float step;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// One separable Gaussian pass. Nine taps per side with a CPU-chosen step widen the
// support for large sigma while preserving a normalized Gaussian kernel.
void main() {
    float sigma = max(pc.sigma, 1e-4);
    float step_px = max(pc.step, 1.0);
    vec4 sum = texture(u_src, v_uv);
    float wsum = 1.0;
    for (int i = 1; i <= 8; i++) {
        float x = float(i) * step_px;
        float w = exp(-0.5 * (x * x) / (sigma * sigma));
        vec2 off = pc.dir * x;
        sum += (texture(u_src, v_uv + off) + texture(u_src, v_uv - off)) * w;
        wsum += 2.0 * w;
    }
    out_color = sum / wsum;
}
