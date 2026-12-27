#version 450

// Set to 1 by the pipeline when the swapchain format is not sRGB.
layout(constant_id = 0) const int MANUAL_SRGB = 0;

layout(set = 0, binding = 0) uniform sampler2D outTex;

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSRGB(vec3 c) {
    return mix(c * 12.92,
               1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055,
               step(vec3(0.0031308), c));
}

void main() {
    vec3 color = texture(outTex, vUv).rgb;
    color = acesToneMap(color * 1.1);
    if (MANUAL_SRGB != 0) {
        color = linearToSRGB(color);
    }
    outColor = vec4(color, 1.0);
}
