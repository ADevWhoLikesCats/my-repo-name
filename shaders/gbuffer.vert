#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in float inU;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in float inV;
layout(location = 4) in uint inMatIndex;

layout(std140, set = 0, binding = 0) uniform FrameBlock {
    mat4 view;
    mat4 proj;
    mat4 viewProj;
    mat4 invView;
    mat4 invProj;
    vec4 camPos;
    vec4 camRight;
    vec4 camUp;
    vec4 camForward;
    uvec4 params;
    uvec4 hzbParams;
} frame;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUv;
layout(location = 3) out float vViewDepth;
layout(location = 4) flat out uint vMatIndex;

void main() {
    vec4 worldPos = vec4(inPos, 1.0);
    vec4 viewPos = frame.view * worldPos;
    gl_Position = frame.proj * viewPos;

    vWorldPos = inPos;
    vNormal = inNormal;
    vUv = vec2(inU, inV);
    vViewDepth = -viewPos.z;
    vMatIndex = inMatIndex;
}
