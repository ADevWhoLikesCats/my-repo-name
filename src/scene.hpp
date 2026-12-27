#pragma once

#include <glm/glm.hpp>
#include <cfloat>
#include <cstdint>
#include <string>
#include <vector>

namespace vkrt {

constexpr uint32_t kInvalidPrim = 0xFFFFFFFFu;

// --- GPU-side scene data (layouts mirror raytrace.comp / obb.comp) ----------

struct BvhNode {
    glm::vec4 bmin;
    glm::vec4 bmax;
    uint32_t left;   // internal: left child; leaf: primitive index
    uint32_t right;  // internal: right child; leaf: kInvalidPrim
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(BvhNode) == 48, "BvhNode must match std430 layout");

struct GpuPrimitive {
    glm::vec4 p0;      // triangle v0 (w = uv0.x) / sphere (center.xyz, radius)
    glm::vec4 p1;      // triangle v1 (w = uv0.y)
    glm::vec4 p2;      // triangle v2 (w = uv1.x)
    glm::vec4 normal;  // triangle geometric normal (w = uv1.y)
    glm::uvec4 meta;   // x: type (0 tri, 1 sphere), y: material index,
                       // z/w: float bits of uv2.x / uv2.y
};
static_assert(sizeof(GpuPrimitive) == 80, "GpuPrimitive must match std430 layout");

struct Material {
    glm::vec4 albedo;     // rgb linear base color; a = alphaCutoff (0 = opaque)
    glm::vec4 emission;   // rgb linear emitted radiance
    glm::vec4 params;     // x: metallic, y: roughness, z: doubleSided, w: unused
    glm::vec4 texIndices; // x: baseColor, y: emissive, z: metallicRoughness, w: unused
                          // (-1 = no texture; otherwise index into TileBuffer)
};
static_assert(sizeof(Material) == 64, "Material must match std430 layout");

struct GpuLight {
    glm::vec4 origin;
    glm::vec4 edgeU;
    glm::vec4 edgeV;
    glm::vec4 normal;
    glm::vec4 emission;
};
static_assert(sizeof(GpuLight) == 80, "GpuLight must match std430 layout");

// One tile in the packed material texture atlas (std430, 48 bytes).
struct AtlasTile {
    glm::vec4 uvRect;      // (u0, v0, du, dv) in atlas UV space
    glm::uvec4 flags;      // x: wrapS, y: wrapT, z: srgb, w: float bits of rotation
    glm::vec4 uvTransform; // xy: offset, zw: scale (KHR_texture_transform)
};
static_assert(sizeof(AtlasTile) == 48, "AtlasTile must match std430 layout");

// Output of obb.comp (std430, 80 bytes).
struct Obb {
    glm::vec4 center;
    glm::vec4 axisX;
    glm::vec4 axisY;
    glm::vec4 axisZ;
    glm::vec4 halfExtents; // xyz: half-lengths along the axes
};
static_assert(sizeof(Obb) == 80, "Obb must match std430 layout");

struct PushConstants {
    glm::vec4 camPos;     // xyz, w = tan(fov/2)
    glm::vec4 camRight;   // xyz, w = aspect
    glm::vec4 camUp;      // xyz
    glm::vec4 camForward; // xyz
    uint32_t sampleIndex;
    uint32_t width;
    uint32_t height;
    uint32_t maxBounces;
};
static_assert(sizeof(PushConstants) == 80, "PushConstants layout mismatch");

struct GbufferVertex {
    glm::vec3 pos;
    float u;
    glm::vec3 normal;
    float v;
    uint32_t matIndex;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(GbufferVertex) == 48, "GbufferVertex layout mismatch");

// Shared per-frame camera/projection uniform buffer (std140) used by G-buffer,
// HZB, GTAO, contact shadows, direct PBR, SSR, SSGI, and off-screen RT passes.
struct FrameUbo {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewProj;
    glm::mat4 invView;
    glm::mat4 invProj;
    glm::vec4 camPos;     // xyz = camera position, w = tan(fov/2)
    glm::vec4 camRight;   // xyz = camera right, w = aspect
    glm::vec4 camUp;      // xyz = camera up, w = zNear
    glm::vec4 camForward; // xyz = camera forward, w = zFar
    glm::uvec4 params;    // x = width, y = height, z = sampleIndex, w = maxBounces
    glm::uvec4 hzbParams; // x = hzbWidth, y = hzbHeight, z = hzbMipCount, w = frameIndex
};
static_assert(sizeof(FrameUbo) == 416, "FrameUbo layout mismatch");

struct HzbPushConstants {
    uint32_t srcWidth;
    uint32_t srcHeight;
    uint32_t dstWidth;
    uint32_t dstHeight;
    uint32_t pass; // 0 = copy G-buffer linear depth to mip 0, 1 = min-Z downsample
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(HzbPushConstants) == 32, "HzbPushConstants layout mismatch");

// Contiguous range of primitives belonging to one logical object/group;
// consumed by obb.comp to produce one oriented bounding box per object.
struct ObjectRange {
    uint32_t firstPrim = 0;
    uint32_t primCount = 0;
    std::string name;
};

struct AtlasImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba; // tightly packed RGBA8
};

struct Aabb {
    glm::vec3 bmin{FLT_MAX};
    glm::vec3 bmax{-FLT_MAX};
    void grow(const glm::vec3& p) {
        bmin = glm::min(bmin, p);
        bmax = glm::max(bmax, p);
    }
    void grow(const Aabb& o) {
        bmin = glm::min(bmin, o.bmin);
        bmax = glm::max(bmax, o.bmax);
    }
};

struct SceneData {
    glm::vec3 camPos{0.0f, 2.0f, 6.8f};
    glm::vec3 camTarget{0.0f, 1.7f, -1.0f};
    std::vector<BvhNode> nodes;
    std::vector<GpuPrimitive> primitives; // Morton-sorted, grouped by object
    std::vector<Material> materials;
    GpuLight light{};
    std::vector<ObjectRange> objects;
    std::vector<AtlasImage> atlasImages;
    std::vector<AtlasTile> atlasTiles; // indexed by Material::texIndices
};

struct GltfLoadResult {
    std::vector<GpuPrimitive> primitives;
    std::vector<Material> materials;
    std::vector<ObjectRange> objects;
    std::vector<AtlasImage> atlasImages;
    std::vector<AtlasTile> atlasTiles;
};

// Loads a glTF 2.0 (.gltf / .glb) file and converts its default scene into
// ray-traceable primitives, PBR materials, and a packed texture atlas.
// Throws std::runtime_error on malformed or unsupported assets.
GltfLoadResult loadGltf(const std::string& path);

} // namespace vkrt
