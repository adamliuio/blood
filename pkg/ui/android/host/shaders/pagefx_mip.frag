#version 450

layout(push_constant) uniform Pc {
    vec2 texel;
    vec2 pad;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// 2x box downsample of one page-gather mip level: four linear taps at the source texel
// centers of the 2x2 block (edges clamp in the sampler).
void main() {
    vec2 o = pc.texel * 0.5;
    vec4 c = texture(u_src, v_uv + vec2(-o.x, -o.y))
           + texture(u_src, v_uv + vec2( o.x, -o.y))
           + texture(u_src, v_uv + vec2(-o.x,  o.y))
           + texture(u_src, v_uv + vec2( o.x,  o.y));
    out_color = c * 0.25;
}
