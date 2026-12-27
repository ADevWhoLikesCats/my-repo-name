#version 450

struct Material {
    vec4 albedo;     // rgb linear baseColorFactor, a = alphaCutoff (0 = opaque)
    vec4 emission;   // rgb linear emissiveFactor
    vec4 params;     // x: metallic, y: roughness, z: doubleSided
    vec4 texIndices; // x: baseColor, y: emissive, z: metallicRoughness (-1 = none)
};

struct Tile {
    vec4 uvRect;      // (u0, v0, du, dv) in atlas UV space
    uvec4 flags;      // x: wrapS, y: wrapT, z: srgb, w: float bits of rotation
    vec4 uvTransform; // xy: offset, zw: scale (KHR_texture_transform)
};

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

layout(std430, set = 0, binding = 1) readonly buffer MaterialBuffer { Material materials[]; };
layout(set = 0, binding = 2) uniform sampler2D atlasTex;
layout(std430, set = 0, binding = 3) readonly buffer TileBuffer { Tile tiles[]; };

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUv;
layout(location = 3) in float vViewDepth;
layout(location = 4) flat in uint vMatIndex;

// Multiple render targets (deferred G-buffer).
layout(location = 0) out vec4 outAlbedoMetal;   // rgb = linear albedo, a = metallic
layout(location = 1) out vec4 outNormalRough;   // rgb = world normal, a = roughness
layout(location = 2) out vec4 outEmissive;      // rgb = linear emission, a = hit kind (1=surface, 2=emitter)
layout(location = 3) out vec4 outWorldPosDepth; // rgb = worldPos, a = linear view-space depth

float wrapCoord(float x, uint mode) {
    if (mode == 1u) return clamp(x, 0.0, 1.0); // CLAMP_TO_EDGE
    if (mode == 2u) {                          // MIRRORED_REPEAT
        x = fract(x * 0.5) * 2.0;
        return x > 1.0 ? 2.0 - x : x;
    }
    return fract(x);                           // REPEAT
}

vec3 srgbToLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)),
               step(vec3(0.04045), c));
}

vec4 sampleTile(int idx, vec2 uv) {
    if (idx < 0 || idx >= int(tiles.length())) return vec4(1.0);
    Tile tile = tiles[idx];
    vec2 t = vec2(wrapCoord(uv.x, tile.flags.x), wrapCoord(uv.y, tile.flags.y));
    vec2 scaled = t * tile.uvTransform.zw;
    float rot = uintBitsToFloat(tile.flags.w);
    float cr = cos(rot), sr = sin(rot);
    t = vec2(cr * scaled.x - sr * scaled.y, sr * scaled.x + cr * scaled.y) +
        tile.uvTransform.xy;
    t = vec2(wrapCoord(t.x, tile.flags.x), wrapCoord(t.y, tile.flags.y));
    vec2 inset = vec2(0.5) / vec2(textureSize(atlasTex, 0));
    t = clamp(t, inset, vec2(1.0) - inset);
    vec4 c = texture(atlasTex, tile.uvRect.xy + t * tile.uvRect.zw);
    return vec4(tile.flags.z != 0u ? srgbToLinear(c.rgb) : c.rgb, c.a);
}

void main() {
    Material mat = materials[vMatIndex];

    vec4 baseTex = vec4(1.0);
    if (mat.texIndices.x >= 0.0) {
        baseTex = sampleTile(int(mat.texIndices.x), vUv);
        if (mat.albedo.a > 0.0 && baseTex.a < mat.albedo.a) {
            discard;
        }
    }

    vec3 N = length(vNormal) > 1e-6 ? normalize(vNormal) : vec3(0.0, 1.0, 0.0);
    vec3 V = normalize(frame.camPos.xyz - vWorldPos);
    if (dot(N, V) < 0.0) N = -N; // consistent two-sided normal orientation

    vec3 emission = mat.emission.rgb;
    if (mat.texIndices.y >= 0.0) {
        emission *= sampleTile(int(mat.texIndices.y), vUv).rgb;
    }
    bool isEmitter = (emission.r + emission.g + emission.b) > 0.0;

    vec3 albedo = mat.albedo.rgb * baseTex.rgb;
    float metallic = mat.params.x;
    float roughness = mat.params.y;
    if (mat.texIndices.z >= 0.0) {
        vec3 mr = sampleTile(int(mat.texIndices.z), vUv).rgb;
        roughness *= mr.g;
        metallic *= mr.b;
    }
    roughness = clamp(roughness, 0.001, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);

    outAlbedoMetal = vec4(albedo, metallic);
    outNormalRough = vec4(N, roughness);
    outEmissive = vec4(emission, isEmitter ? 2.0 : 1.0);
    outWorldPosDepth = vec4(vWorldPos, max(vViewDepth, 1e-4));
}
