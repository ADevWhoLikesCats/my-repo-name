// Vulkan LBVH ray-traced Cornell-style box scene.
//
// - Compute-shader progressive path tracer (samples accumulated per frame).
// - PBR-ish materials: Lambertian diffuse, GGX rough metal, Fresnel mirror, and
//   an emissive rectangular ceiling area light sampled with next-event estimation.
// - Scene geometry (triangles + spheres) is accelerated by an LBVH built from
//   Morton codes and traversed on the GPU.
// - A fullscreen triangle pass tone-maps and presents the traced image.
//
// Usage:
//   vulkan_pbr_cube                                   # Cornell box + fitted car.glb
//   vulkan_pbr_cube --no-car                          # original 3-sphere Cornell box
//   vulkan_pbr_cube --model file.gltf                 # glTF 2.0 in studio lighting
//   vulkan_pbr_cube --capture <frames> <ppm>          # render frames, save PPM, exit

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <BulletCollision/BroadphaseCollision/btDbvtBroadphase.h>
#include <BulletCollision/CollisionDispatch/btCollisionConfiguration.h>
#include <BulletCollision/CollisionDispatch/btDefaultCollisionConfiguration.h>
#include <BulletCollision/CollisionDispatch/btCollisionWorld.h>
#include <BulletCollision/CollisionShapes/btBoxShape.h>
#include <BulletCollision/CollisionShapes/btCompoundShape.h>
#include <BulletCollision/CollisionShapes/btConvexHullShape.h>
#include <BulletDynamics/Dynamics/btDiscreteDynamicsWorld.h>
#include <BulletDynamics/Dynamics/btRigidBody.h>
#include <LinearMath/btDefaultMotionState.h>
#include <BulletDynamics/ConstraintSolver/btSequentialImpulseConstraintSolver.h>
#include <LinearMath/btTransform.h>

#include <dlfcn.h>

#include "platform/platform.hpp"
#include "render_graph.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace vkrt;

#define VK_CHECK(call)                                                            \
    do {                                                                          \
        VkResult result_ = (call);                                                \
        if (result_ != VK_SUCCESS) {                                              \
            throw std::runtime_error(std::string("Vulkan error in ") + #call +    \
                                     " (VkResult = " + std::to_string(result_) +  \
                                     ")");                                       \
        }                                                                         \
    } while (false)

enum class Quality : uint32_t {
    Low = 0,     // basic hardware: lower res, no RT fallbacks
    Medium = 1,  // balanced: modest res, limited RT fallbacks
    High = 2     // original quality: full RT hybrid
};

struct QualitySettings {
    uint32_t width = 854;
    uint32_t height = 480;
    uint32_t maxBounces = 1;
    bool rtFallbacks = false;
    bool preferMailbox = false;
};

inline QualitySettings qualitySettings(Quality q) {
    switch (q) {
        case Quality::Medium:
            return {960, 540, 2, true, false};
        case Quality::High:
            return {1280, 720, 8, true, true};
        case Quality::Low:
        default:
            return {854, 480, 1, false, false};
    }
}

namespace {

constexpr int kMaxFramesInFlight = 1; // progressive accumulation is sequential
constexpr uint32_t kMaxHzbMips = 16;
constexpr bool kGraphicsTest = true; // temporary graphics-test toggles (car materials/baseplate/ramps)
constexpr float kCameraFovDeg = kGraphicsTest ? 62.0f : 40.0f;
constexpr float kCameraNear = kGraphicsTest ? 0.2f : 0.05f;
constexpr float kCameraFar = kGraphicsTest ? 2000.0f : 100.0f;

// Shared ramp layout used by both the visual scene and Bullet colliders.
// Local ramp climbs from z=+run/2 (y=0) toward z=-run/2 (y=rise).
struct RampDesc {
    glm::vec2 center; // x,z
    float yaw = 0.0f; // rotation around +Y
    float width = 1.8f;
    float run = 1.6f;
    float rise = 0.7f;
};

// Map layout derived from the fitted car bounds, so the baseplate, flat floor
// lights, ramps, camera and key light all scale with the car size. Both the
// visual scene and the Bullet colliders build it from the same car AABB.
struct MapLayout {
    float carW = 2.6f;      // car width
    float carL = 5.5f;      // car length
    float carH = 1.3f;      // car height
    float halfWidth = 1.9f; // baseplate half width (x)
    float frontZ = -2.9f;   // baseplate near edge (z, smaller)
    float backZ = 7.4f;     // baseplate far edge (z, larger)
    std::vector<RampDesc> ramps;
};

inline MapLayout graphicsTestMap(const glm::vec3& carMin, const glm::vec3& carMax) {
    MapLayout m;
    m.carW = std::max(carMax.x - carMin.x, 0.1f);
    m.carL = std::max(carMax.z - carMin.z, 0.1f);
    m.carH = std::max(carMax.y - carMin.y, 0.1f);

    // Big open arena: a ~1 km x 1 km plate centred on the car's spawn point.
    constexpr float kMapHalfExtent = 500.0f;
    const float carCenterZ = 0.5f * (carMin.z + carMax.z);
    m.halfWidth = kMapHalfExtent;
    m.frontZ = carCenterZ - kMapHalfExtent;
    m.backZ = carCenterZ + kMapHalfExtent;

    const float rw = m.carW * 0.45f;    // standard ramp width
    const float run = m.carL * 0.24f;   // standard ramp run
    const float rise = m.carW * 0.21f;  // standard ramp rise
    const float sw = m.carW * 0.24f;    // narrow side-ramp width
    const float gap = m.carL * 0.06f;   // clearance between car and ramps

    const float zFront = carMin.z - gap - run * 0.5f;  // ramps just ahead of car
    const float xSide = m.carW * 0.78f;               // side ramps beside the spawn
    const float xRearSide = m.carW * 1.05f;            // rear flanking ramps (off the driving line)
    const float runRear = m.carW * 0.425f;             // rear side ramps (yaw 90deg)

    // Local cluster around the car (kept clear of the spawn).
    m.ramps = {
        // Pair flanking the path ahead of the car.
        {{-m.carW * 0.37f, zFront}, 0.0f, rw, run, rise},
        {{ m.carW * 0.37f, zFront}, 0.0f, rw, run, rise},
        // Small centre ramp near the front edge of the spawn area.
        {{0.0f, carCenterZ - m.carL * 1.1f}, 0.0f, rw * 1.1f, run * 0.75f, rise * 0.75f},
        // Diagonal corner jumps.
        {{-m.carW * 0.9f, carCenterZ - m.carL * 0.9f}, -0.7853982f,
         rw * 0.86f, run * 0.92f, rise * 0.9f},
        {{ m.carW * 0.9f, carCenterZ - m.carL * 0.9f},  0.7853982f,
         rw * 0.86f, run * 0.92f, rise * 0.9f},
        // Narrow edge ramps along the sides (clear of the car body).
        {{-xSide, carMin.z + m.carL * 0.282f}, 0.0f, sw, run, rise * 0.9f},
        {{ xSide, carMin.z + m.carL * 0.282f}, 0.0f, sw, run, rise * 0.9f},
        // Rear ramp and rear corner ramps.
        {{0.0f, carMax.z + m.carL * 0.19f}, 3.1415927f, m.carW * 0.62f, run * 1.06f, rise},
        {{-xRearSide, carMax.z + m.carL * 0.118f}, -1.5707963f,
         runRear, runRear, rise * 0.9f},
        {{ xRearSide, carMax.z + m.carL * 0.118f},  1.5707963f,
         runRear, runRear, rise * 0.9f},
    };

    // Ramps scattered across the rest of the 1 km plate (larger jumps, varied
    // headings) so there is something to drive at anywhere on the map.
    const float step = std::max(m.carL * 16.0f, 60.0f);
    const float keepOutX = m.carW * 2.5f;
    const float keepOutZ = m.carL * 2.5f;
    for (float x = -m.halfWidth + step * 0.5f; x < m.halfWidth; x += step) {
        for (float z = m.frontZ + step * 0.5f; z < m.backZ; z += step) {
            if (std::abs(x) < keepOutX && std::abs(z - carCenterZ) < keepOutZ) continue;
            const float h = std::sin(x * 12.9898f + z * 78.233f) * 43758.5453f;
            const float rnd = h - std::floor(h); // deterministic 0..1
            m.ramps.push_back({{x, z}, rnd * 6.2831853f, rw * 1.6f, run * 1.8f,
                               rise * 1.4f});
        }
    }
    return m;
}

inline glm::vec2 rotateXZ(glm::vec2 v, float yaw) {
    const float c = std::cos(yaw), s = std::sin(yaw);
    return glm::vec2(c * v.x + s * v.y, -s * v.x + c * v.y);
}

const std::vector<const char*> kValidationLayers = {"VK_LAYER_KHRONOS_validation"};
const std::vector<const char*> kDeviceExtensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

#ifdef VKENGINE_ENABLE_VALIDATION
constexpr bool kEnableValidationLayers = true;
#else
constexpr bool kEnableValidationLayers = false;
#endif

// --- LBVH construction (CPU build, GPU traversal) ---------------------------

uint32_t expandBits(uint32_t v) {
    v &= 0x000003ffu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8)) & 0x0300F00Fu;
    v = (v | (v << 4)) & 0x030C30C3u;
    v = (v | (v << 2)) & 0x09249249u;
    return v;
}

uint32_t morton3D(uint32_t x, uint32_t y, uint32_t z) {
    return expandBits(x) | (expandBits(y) << 1) | (expandBits(z) << 2);
}

Aabb primitiveAabb(const GpuPrimitive& p) {
    Aabb box;
    if (p.meta.x == 1u) {
        const glm::vec3 c(p.p0.x, p.p0.y, p.p0.z);
        const glm::vec3 r(p.p0.w);
        box.grow(c - r);
        box.grow(c + r);
    } else {
        box.grow(glm::vec3(p.p0));
        box.grow(glm::vec3(p.p1));
        box.grow(glm::vec3(p.p2));
    }
    return box;
}

// Builds a binary radix tree over Morton-sorted primitives: each internal node
// splits at the highest differing bit of the first/last Morton code in range.
struct LbvhBuilder {
    std::vector<BvhNode> nodes;
    std::vector<Aabb> aabbs;
    std::vector<uint32_t> codes; // sorted Morton codes, one per leaf

    uint32_t maxDepth = 0;
    uint32_t build(uint32_t l, uint32_t r, uint32_t depth = 0) {
        maxDepth = std::max(maxDepth, depth);
        const uint32_t idx = static_cast<uint32_t>(nodes.size());
        nodes.push_back(BvhNode{});
        Aabb box;
        for (uint32_t i = l; i < r; ++i) box.grow(aabbs[i]);
        nodes[idx].bmin = glm::vec4(box.bmin, 0.0f);
        nodes[idx].bmax = glm::vec4(box.bmax, 0.0f);

        if (r - l == 1) {
            nodes[idx].left = l; // leaf -> index of the Morton-sorted primitive
            nodes[idx].right = kInvalidPrim;
            return idx;
        }

        // Split at the midpoint of the (object-grouped, Morton-ordered) range.
        // This keeps the tree balanced (depth <= ceil(log2(n))) even when
        // object boundaries interrupt the global Morton-code ordering, which
        // guarantees the fixed-size traversal stack in raytrace.comp suffices.
        const uint32_t m = l + (r - l) / 2;

        const uint32_t leftChild = build(l, m, depth + 1);
        const uint32_t rightChild = build(m, r, depth + 1);
        nodes[idx].left = leftChild;
        nodes[idx].right = rightChild;
        return idx;
    }
};

// --- Scene ------------------------------------------------------------------

enum class SceneKind {
    Cornell,     // original Cornell box + three spheres
    CornellCar,  // Cornell box with assets/car.glb fitted inside (default)
    GltfStudio,  // --model <file.gltf|glb> in a studio light setup
    Script       // editor/Lua scene: floor + pool of script-driven cube slots
};

SceneData buildScene(SceneKind kind, const std::string& modelPath) {
    SceneData scene;
    std::vector<GpuPrimitive> prims;
    std::vector<uint32_t> primOwners; // object id per primitive
    std::vector<ObjectRange> objects; // object id -> name / original range
    std::vector<Material> mats;

    auto addObject = [&](std::string name, auto&& fn) {
        const uint32_t id = static_cast<uint32_t>(objects.size());
        const uint32_t first = static_cast<uint32_t>(prims.size());
        fn();
        const uint32_t count = static_cast<uint32_t>(prims.size()) - first;
        primOwners.resize(prims.size(), id);
        objects.push_back(ObjectRange{first, count, std::move(name)});
    };

    auto addMaterial = [&](glm::vec3 albedo, glm::vec3 emission, float metallic,
                           float roughness) -> uint32_t {
        Material m{};
        m.albedo = glm::vec4(albedo, 1.0f);
        m.emission = glm::vec4(emission, 0.0f);
        m.params = glm::vec4(metallic, roughness, 1.0f, 0.0f); // Cornell walls are two-sided
        m.texIndices = glm::vec4(-1.0f);
        mats.push_back(m);
        return static_cast<uint32_t>(mats.size() - 1);
    };

    auto addQuad = [&](glm::vec3 center, glm::vec3 u, glm::vec3 v, uint32_t mat) {
        const glm::vec3 n = glm::normalize(glm::cross(u, v));
        const glm::vec3 c0 = center - u - v;
        const glm::vec3 c1 = center + u - v;
        const glm::vec3 c2 = center + u + v;
        const glm::vec3 c3 = center - u + v;
        auto tri = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c) {
            GpuPrimitive p{};
            p.p0 = glm::vec4(a, 0.0f);
            p.p1 = glm::vec4(b, 0.0f);
            p.p2 = glm::vec4(c, 0.0f);
            p.normal = glm::vec4(n, 0.0f);
            p.meta = glm::uvec4(0u, mat, 0u, 0u);
            prims.push_back(p);
        };
        tri(c0, c1, c2);
        tri(c0, c2, c3);
    };

    auto addSphere = [&](glm::vec3 center, float radius, uint32_t mat) {
        GpuPrimitive p{};
        p.p0 = glm::vec4(center, radius);
        p.normal = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
        p.meta = glm::uvec4(1u, mat, 0u, 0u);
        prims.push_back(p);
    };

    const glm::vec3 lightRadiance = kind == SceneKind::Script ? glm::vec3(6.5f, 6.0f, 5.4f)
                                                             : glm::vec3(17.0f, 15.5f, 13.0f);
    glm::vec3 lightCenter(0.0f, 3.97f, kind == SceneKind::CornellCar ? 0.0f : -1.0f);
    glm::vec3 lightHalfU(kind == SceneKind::CornellCar ? 1.1f : 0.8f, 0.0f, 0.0f);
    glm::vec3 lightHalfV(0.0f, 0.0f, kind == SceneKind::CornellCar ? 2.2f : 1.2f);

    if (kind == SceneKind::Script) {
        // Default "new project" scene: floor + 16 cube slots driven by Lua /
        // the editor (transforms are rebuilt each frame in bridgeRebuild()).
        const uint32_t scriptFloor = addMaterial({0.30f, 0.31f, 0.34f}, {0, 0, 0}, 0.0f, 0.85f);
        addObject("floor", [&]() {
            addQuad({0.0f, 0.0f, 0.0f}, {12.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 12.0f}, scriptFloor);
        });
        const glm::vec3 palette[4] = {{0.90f, 0.48f, 0.08f}, {0.15f, 0.45f, 0.85f},
                                      {0.20f, 0.65f, 0.30f}, {0.70f, 0.25f, 0.60f}};
        for (int slot = 0; slot < 16; ++slot) {
            const uint32_t mat = addMaterial(palette[slot % 4], {0, 0, 0}, 0.25f, 0.35f);
            const std::string name = "box_" + std::to_string(slot);
            addObject(name, [&]() {
                const float h = 0.5f;
                const glm::vec3 X(h, 0, 0), Y(0, h, 0), Z(0, 0, h);
                addQuad( Y,  Z,  X, mat); // +Y
                addQuad(-Y,  X,  Z, mat); // -Y
                addQuad( X,  Y,  Z, mat); // +X
                addQuad(-X,  Z,  Y, mat); // -X
                addQuad( Z,  X,  Y, mat); // +Z
                addQuad(-Z,  Y,  X, mat); // -Z
            });
        }
        lightCenter = glm::vec3(-2.2f, 3.2f, 1.8f);
        lightHalfU = glm::vec3(1.5f, 0.0f, 0.0f);
        lightHalfV = glm::vec3(0.0f, 0.0f, 1.5f);
        scene.camPos = glm::vec3(3.4f, 2.7f, 4.8f);
        scene.camTarget = glm::vec3(0.0f, 0.75f, 0.0f);
    } else if (kind != SceneKind::GltfStudio) {
        const uint32_t matFloor = addMaterial({0.72f, 0.70f, 0.66f}, {0, 0, 0}, 0.0f, 1.0f);
        const uint32_t matCeil = addMaterial({0.78f, 0.78f, 0.78f}, {0, 0, 0}, 0.0f, 1.0f);
        const uint32_t matWhite = addMaterial({0.75f, 0.75f, 0.72f}, {0, 0, 0}, 0.0f, 1.0f);
        const uint32_t matRed = addMaterial({0.63f, 0.065f, 0.05f}, {0, 0, 0}, 0.0f, 1.0f);
        const uint32_t matGreen = addMaterial({0.10f, 0.55f, 0.12f}, {0, 0, 0}, 0.0f, 1.0f);
        const uint32_t matMirror = addMaterial({0.95f, 0.96f, 0.98f}, {0, 0, 0}, 1.0f, 0.02f);
        const uint32_t matGold = addMaterial({0.95f, 0.72f, 0.30f}, {0, 0, 0}, 1.0f, 0.20f);
        const uint32_t matBlue = addMaterial({0.15f, 0.35f, 0.85f}, {0, 0, 0}, 0.0f, 1.0f);

        // Closed room with the camera inside: x in [-2, 2], y in [0, 4],
        // z in [-3, 7.5]. Front wall sits behind the camera so mirror reflections
        // see the room instead of empty space.
        // Graphics test: no Cornell box -- the car drives on an open baseplate.
        if (!(kGraphicsTest && kind == SceneKind::CornellCar)) {
            addObject("cornell_room", [&]() {
                constexpr float kRoomCenterZ = 2.25f;
                constexpr float kRoomHalfZ = 5.25f;
                addQuad({0.0f, 0.0f, kRoomCenterZ}, {2.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -kRoomHalfZ}, matFloor);   // +Y
                addQuad({0.0f, 4.0f, kRoomCenterZ}, {2.0f, 0.0f, 0.0f}, {0.0f, 0.0f, kRoomHalfZ}, matCeil);     // -Y
                addQuad({0.0f, 2.0f, -3.0f}, {2.0f, 0.0f, 0.0f}, {0.0f, 2.0f, 0.0f}, matWhite);                // +Z
                addQuad({-2.0f, 2.0f, kRoomCenterZ}, {0.0f, 2.0f, 0.0f}, {0.0f, 0.0f, kRoomHalfZ}, matRed);    // +X
                addQuad({2.0f, 2.0f, kRoomCenterZ}, {0.0f, 2.0f, 0.0f}, {0.0f, 0.0f, -kRoomHalfZ}, matGreen);  // -X
                addQuad({0.0f, 2.0f, 7.5f}, {2.0f, 0.0f, 0.0f}, {0.0f, 2.0f, 0.0f}, matWhite);                 // +Z (behind camera)
            });
        }

        if (kind == SceneKind::Cornell) {
            // Spheres: chrome mirror (left), glossy gold (back right), matte blue (front).
            addObject("mirror_sphere", [&]() { addSphere({-1.05f, 0.80f, 0.30f}, 0.80f, matMirror); });
            addObject("gold_sphere", [&]() { addSphere({0.95f, 0.62f, -0.70f}, 0.62f, matGold); });
            addObject("blue_sphere", [&]() { addSphere({0.55f, 0.38f, 1.20f}, 0.38f, matBlue); });
        } else {
            auto appendGltf = [&](const GltfLoadResult& gltf, const glm::vec3& scale,
                                  const glm::vec3& offset) {
                const uint32_t matOffset = static_cast<uint32_t>(mats.size());
                const uint32_t tileOffset = static_cast<uint32_t>(scene.atlasTiles.size());
                for (Material mat : gltf.materials) {
                    for (int c = 0; c < 4; ++c) {
                        if (mat.texIndices[c] >= 0.0f) {
                            mat.texIndices[c] += static_cast<float>(tileOffset);
                        }
                    }
                    mats.push_back(mat);
                }
                const uint32_t primOffset = static_cast<uint32_t>(prims.size());
                prims.reserve(prims.size() + gltf.primitives.size());
                // p0.w/p1.w/p2.w/normal.w pack UV components for triangles (and the
                // sphere radius in p0.w), so only the xyz parts are transformed here.
                for (GpuPrimitive p : gltf.primitives) {
                    p.p0 = glm::vec4(glm::vec3(p.p0) * scale + offset, p.p0.w);
                    p.p1 = glm::vec4(glm::vec3(p.p1) * scale + offset, p.p1.w);
                    p.p2 = glm::vec4(glm::vec3(p.p2) * scale + offset, p.p2.w);
                    p.meta.y += matOffset;
                    prims.push_back(p);
                }
                primOwners.resize(prims.size(), kInvalidPrim);
                for (const ObjectRange& obj : gltf.objects) {
                    const uint32_t id = static_cast<uint32_t>(objects.size());
                    objects.push_back(ObjectRange{primOffset + obj.firstPrim, obj.primCount,
                                                  obj.name});
                    for (uint32_t i = 0; i < obj.primCount; ++i) {
                        primOwners[primOffset + obj.firstPrim + i] = id;
                    }
                }
                for (const AtlasImage& img : gltf.atlasImages) scene.atlasImages.push_back(img);
                for (const AtlasTile& tile : gltf.atlasTiles) scene.atlasTiles.push_back(tile);
            };

            const std::string carPath = std::string(ASSET_DIR) + "/car.glb";
            GltfLoadResult car = loadGltf(carPath);
            std::cout << "glTF: " << car.primitives.size() << " triangles, "
                      << car.materials.size() << " materials, "
                      << car.atlasTiles.size() << " texture tiles from " << carPath << '\n';

            // Graphics test: make car paint highly reflective and glass transparent-ish.
            if (kGraphicsTest) {
                for (size_t mi = 0; mi < car.materials.size(); ++mi) {
                    Material& m = car.materials[mi];
                    // Heuristic: glass/window materials are usually named accordingly.
                    // We don't have material names in GltfLoadResult, so use properties:
                    // low roughness / low alpha / translucent-looking materials become glass.
                    const bool looksLikeGlass =
                        (m.albedo.a > 0.0f && m.albedo.a < 0.95f) ||
                        (m.params.y < 0.15f && m.params.x < 0.2f &&
                         (m.albedo.r + m.albedo.g + m.albedo.b) > 2.2f);
                    if (looksLikeGlass) {
                        // Transparent glass: mark via params.w and make smooth.
                        m.albedo = glm::vec4(0.78f, 0.88f, 0.95f, 0.0f);
                        m.params.x = 0.0f;     // dielectric
                        m.params.y = 0.03f;    // very smooth
                        m.params.z = 1.0f;     // double-sided
                        m.params.w = 1.0f;     // glass flag (graphics test)
                        m.emission = glm::vec4(0.0f);
                    } else {
                        // Car body/other: very reflective, but not a perfect mirror
                        // (avoids black SSR-only reflections in low mode).
                        m.params.x = 0.95f;
                        m.params.y = 0.08f;
                        m.params.w = 0.0f;
                    }
                }
            }

            // Fetch the car's farthest sides (exact AABB extremes over all vertices).
            Aabb carBox;
            for (const auto& p : car.primitives) {
                const Aabb b = primitiveAabb(p);
                carBox.grow(b.bmin);
                carBox.grow(b.bmax);
            }
            const glm::vec3 carSize = carBox.bmax - carBox.bmin;
            std::cout << "Car farthest sides: min=(" << carBox.bmin.x << ", "
                      << carBox.bmin.y << ", " << carBox.bmin.z << ") max=("
                      << carBox.bmax.x << ", " << carBox.bmax.y << ", "
                      << carBox.bmax.z << ") size=(" << carSize.x << ", "
                      << carSize.y << ", " << carSize.z << ")\n";

            // Uniformly scale to fit inside the Cornell room (x [-2,2], y [0,4],
            // z [-3,7.5]) with margins, rest on the floor, and bias toward the
            // front so there is room to reverse as well as drive forward.
            constexpr glm::vec3 kMaxFitSize(3.3f, 1.45f, 5.5f);
            const float scale = std::min({kMaxFitSize.x / carSize.x,
                                          kMaxFitSize.y / carSize.y,
                                          kMaxFitSize.z / carSize.z});
            const glm::vec3 scaledMin = carBox.bmin * scale;
            const glm::vec3 scaledMax = carBox.bmax * scale;
            const glm::vec3 offset(-0.5f * (scaledMin.x + scaledMax.x),
                                   -scaledMin.y + 0.005f,
                                   2.2f - 0.5f * (scaledMin.z + scaledMax.z));
            const glm::vec3 carMin = scaledMin + offset;
            const glm::vec3 carMax = scaledMax + offset;
            std::cout << "Car fit: scale=" << scale << " offset=(" << offset.x << ", "
                      << offset.y << ", " << offset.z << ") fitted min=("
                      << carMin.x << ", " << carMin.y << ", " << carMin.z
                      << ") max=(" << carMax.x << ", " << carMax.y << ", "
                      << carMax.z << ")\n";

            // Everything else in the arena scales with the car's fitted size.
            const MapLayout map = graphicsTestMap(carMin, carMax);
            std::cout << "Map: car=" << map.carW << "x" << map.carL << " plate halfW="
                      << map.halfWidth << " z=[" << map.frontZ << ", " << map.backZ
                      << "] ramps=" << map.ramps.size() << "\n";

            appendGltf(car, glm::vec3(scale), offset);

            if (kGraphicsTest) {
                auto emitTri = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c, uint32_t mat) {
                    GpuPrimitive p{};
                    p.p0 = glm::vec4(a, 0.0f);
                    p.p1 = glm::vec4(b, 0.0f);
                    p.p2 = glm::vec4(c, 0.0f);
                    p.normal = glm::vec4(glm::normalize(glm::cross(b - a, c - a)), 0.0f);
                    p.meta = glm::uvec4(0u, mat, 0u, 0u);
                    prims.push_back(p);
                };
                auto emitQuad = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d,
                                    uint32_t mat) {
                    emitTri(a, b, c, mat);
                    emitTri(a, c, d, mat);
                };

                // Grey metallic baseplate flush with the floor, with flat light panels
                // embedded in it. Both sit just above y=0 to avoid z-fighting.
                const uint32_t matPlate =
                    addMaterial({0.24f, 0.25f, 0.27f}, {0, 0, 0}, 0.05f, 0.65f);
                const uint32_t matStrip =
                    addMaterial({0.0f, 0.0f, 0.0f}, {2.6f, 3.0f, 3.4f}, 0.0f, 1.0f);
                const float hw = map.halfWidth;
                const float z0 = map.frontZ;
                const float z1 = map.backZ;
                addObject("baseplate", [&]() {
                    constexpr float y = 0.003f;
                    emitQuad({-hw, y, z1}, {hw, y, z1}, {hw, y, z0}, {-hw, y, z0}, matPlate);
                });

                // Flat glowing floor light grid across the whole plate.
                addObject("floor_lights", [&]() {
                    const float y = 0.02f; // clear of the plate at depth (1 km map)
                    const float carCenterZ = (z0 + z1) * 0.5f;
                    // Longitudinal rails.
                    const float railHalfW = map.carW * 0.09f;
                    const float railStep = map.carW * 8.0f;
                    const float railZ0 = z0 + map.carL * 0.5f;
                    const float railZ1 = z1 - map.carL * 0.5f;
                    for (float x = -hw + railHalfW; x <= hw - railHalfW; x += railStep) {
                        if (std::abs(x) < map.carW * 0.6f) continue; // keep spawn clear
                        emitQuad({x - railHalfW, y, railZ1}, {x + railHalfW, y, railZ1},
                                 {x + railHalfW, y, railZ0}, {x - railHalfW, y, railZ0},
                                 matStrip);
                    }
                    // Crossbars.
                    const float barHalfW = map.carW * 0.05f;
                    const float barStep = map.carL * 3.0f;
                    const float barHalfX = hw - map.carW * 0.4f;
                    for (float z = z0 + barStep * 0.5f; z < z1; z += barStep) {
                        if (std::abs(z - carCenterZ) < map.carL * 0.7f) continue;
                        emitQuad({-barHalfX, y, z + barHalfW}, {barHalfX, y, z + barHalfW},
                                 {barHalfX, y, z - barHalfW}, {-barHalfX, y, z - barHalfW},
                                 matStrip);
                    }
                });

                // Key light scaled to the 1 km plate: high and wide enough to light
                // the whole map with roughly the same brightness as before.
                const float lightDist = (z1 - z0) * 0.15f;
                const float lightSize = lightDist * 0.22f;
                lightCenter = glm::vec3(0.0f, lightDist, (z0 + z1) * 0.5f);
                lightHalfU = glm::vec3(lightSize, 0.0f, 0.0f);
                lightHalfV = glm::vec3(0.0f, 0.0f, lightSize);

                // Visual ramps matching the Bullet colliders from graphicsTestMap().
                const uint32_t matRamp = addMaterial({0.15f, 0.16f, 0.18f}, {0, 0, 0}, 0.2f, 0.55f);
                const auto& ramps = map.ramps;
                for (size_t ri = 0; ri < ramps.size(); ++ri) {
                    const RampDesc& r = ramps[ri];
                    addObject("ramp_" + std::to_string(ri), [&]() {
                        const float hw = r.width * 0.5f;
                        const float hl = r.run * 0.5f;
                        auto world = [&](float lx, float ly, float lz) {
                            const glm::vec2 xz = rotateXZ(glm::vec2(lx, lz), r.yaw);
                            return glm::vec3(r.center.x + xz.x, ly, r.center.y + xz.y);
                        };
                        // Foot at lz=+hl (y=0), top at lz=-hl (y=rise).
                        const glm::vec3 a = world(-hw, 0.0f, hl);
                        const glm::vec3 b = world( hw, 0.0f, hl);
                        const glm::vec3 c = world( hw, r.rise, -hl);
                        const glm::vec3 d = world(-hw, r.rise, -hl);
                        const glm::vec3 e = world(-hw, 0.0f, -hl);
                        const glm::vec3 f = world( hw, 0.0f, -hl);
                        // Sloped top.
                        emitQuad(a, b, c, d, matRamp);
                        // Bottom (y=0).
                        emitQuad(a, e, f, b, matRamp);
                        // Triangular side faces and vertical high-end wall.
                        emitTri(a, e, d, matRamp);
                        emitTri(b, c, f, matRamp);
                        emitQuad(e, d, c, f, matRamp);
                    });
                }
            }

            if (kGraphicsTest) {
                // Camera framing scales with the car (the plate itself is 1 km).
                scene.camPos = glm::vec3(map.carW * 1.2f, map.carL * 0.78f,
                                         carMax.z + map.carL * 0.705f);
                scene.camTarget = glm::vec3(0.0f, map.carH * 0.19f,
                                            carMin.z + map.carL * 0.445f);
            } else {
                scene.camPos = glm::vec3(0.0f, 1.60f, 5.60f);
                scene.camTarget = glm::vec3(0.0f, 0.75f, 0.0f);
            }
        }
    } else {
        // glTF mode: replace the Cornell room with the loaded model and place
        // a studio area light above its bounding box.
        const GltfLoadResult gltf = loadGltf(modelPath);
        std::cout << "glTF: " << gltf.primitives.size() << " triangles, "
                  << gltf.materials.size() << " materials, "
                  << gltf.atlasTiles.size() << " texture tiles from " << modelPath << '\n';
        mats = gltf.materials;
        prims = gltf.primitives;
        primOwners.resize(prims.size(), kInvalidPrim);
        for (const ObjectRange& obj : gltf.objects) {
            const uint32_t id = static_cast<uint32_t>(objects.size());
            objects.push_back(obj);
            for (uint32_t i = 0; i < obj.primCount; ++i) {
                primOwners[obj.firstPrim + i] = id;
            }
        }
        scene.atlasImages = std::move(gltf.atlasImages);
        scene.atlasTiles = std::move(gltf.atlasTiles);

        Aabb modelBox;
        for (const auto& p : prims) {
            const Aabb b = primitiveAabb(p);
            modelBox.grow(b.bmin);
            modelBox.grow(b.bmax);
        }
        if (modelBox.bmin.x > modelBox.bmax.x) {
            throw std::runtime_error("glTF scene contains no renderable triangles");
        }
        const glm::vec3 center = 0.5f * (modelBox.bmin + modelBox.bmax);
        const float radius = std::max(0.5f * glm::length(modelBox.bmax - modelBox.bmin), 0.1f);
        lightCenter = center + glm::vec3(0.0f, 1.8f * radius, 0.0f);
        lightHalfU = glm::vec3(0.9f * radius, 0.0f, 0.0f);
        lightHalfV = glm::vec3(0.0f, 0.0f, 0.9f * radius);

        const glm::vec3 forward = glm::normalize(glm::vec3(0.35f, -0.14f, -1.0f));
        const float tanHalfFov = std::tan(glm::radians(40.0f) * 0.5f);
        scene.camTarget = center;
        scene.camPos = center - forward * (radius / tanHalfFov * 1.45f);
    }

    const uint32_t matLight = addMaterial({0, 0, 0}, lightRadiance, 0.0f, 1.0f);
    addObject(kind == SceneKind::GltfStudio ? "studio_light" : "ceiling_light",
              [&]() { addQuad(lightCenter, lightHalfU, lightHalfV, matLight); });
    {
        const glm::vec3 u = 2.0f * lightHalfU;
        const glm::vec3 v = 2.0f * lightHalfV;
        scene.light.origin = glm::vec4(lightCenter - lightHalfU - lightHalfV, 1.0f);
        scene.light.edgeU = glm::vec4(u, 0.0f);
        scene.light.edgeV = glm::vec4(v, 0.0f);
        scene.light.normal = glm::vec4(glm::normalize(glm::cross(u, v)), 0.0f);
        scene.light.emission = glm::vec4(lightRadiance, 1.0f);
    }

    // --- LBVH build: sort by object then Morton code, then binary radix tree --
    // Grouping by object keeps obb.comp's per-object primitive ranges contiguous.
    const uint32_t n = static_cast<uint32_t>(prims.size());
    std::vector<Aabb> aabbs(n);
    Aabb centroidBox;
    for (uint32_t i = 0; i < n; ++i) {
        aabbs[i] = primitiveAabb(prims[i]);
        centroidBox.grow((aabbs[i].bmin + aabbs[i].bmax) * 0.5f);
    }
    const glm::vec3 extent = glm::max(centroidBox.bmax - centroidBox.bmin, glm::vec3(1e-5f));

    struct SortEntry {
        uint32_t objectId;
        uint32_t morton;
        uint32_t primIndex;
    };
    std::vector<SortEntry> entries;
    entries.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const glm::vec3 c = (aabbs[i].bmin + aabbs[i].bmax) * 0.5f;
        const glm::vec3 q = glm::clamp((c - centroidBox.bmin) / extent, 0.0f, 1.0f);
        const uint32_t ix = std::min<uint32_t>(static_cast<uint32_t>(q.x * 1023.0f), 1023u);
        const uint32_t iy = std::min<uint32_t>(static_cast<uint32_t>(q.y * 1023.0f), 1023u);
        const uint32_t iz = std::min<uint32_t>(static_cast<uint32_t>(q.z * 1023.0f), 1023u);
        entries.push_back(SortEntry{primOwners[i], morton3D(ix, iy, iz), i});
    }
    std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        if (a.objectId != b.objectId) return a.objectId < b.objectId;
        if (a.morton != b.morton) return a.morton < b.morton;
        return a.primIndex < b.primIndex;
    });

    LbvhBuilder builder;
    builder.nodes.reserve(2 * n - 1);
    builder.aabbs.reserve(n);
    builder.codes.reserve(n);
    scene.primitives.reserve(n);
    std::vector<uint32_t> sortedOwners;
    sortedOwners.reserve(n);
    for (const auto& e : entries) {
        builder.codes.push_back(e.morton);
        builder.aabbs.push_back(aabbs[e.primIndex]);
        scene.primitives.push_back(prims[e.primIndex]);
        sortedOwners.push_back(e.objectId);
    }
    builder.build(0, n);
    std::cout << "LBVH depth: " << builder.maxDepth << "\n";
    scene.nodes = std::move(builder.nodes);
    scene.materials = std::move(mats);

    // Recompute contiguous object ranges in the sorted primitive array.
    for (uint32_t i = 0; i < n;) {
        const uint32_t owner = sortedOwners[i];
        uint32_t j = i + 1;
        while (j < n && sortedOwners[j] == owner) ++j;
        if (owner < objects.size()) {
            scene.objects.push_back(ObjectRange{i, j - i, objects[owner].name});
        }
        i = j;
    }
    if (scene.atlasImages.empty()) {
        scene.atlasImages.push_back(AtlasImage{1, 1, {255, 255, 255, 255}});
        scene.atlasTiles.push_back(AtlasTile{glm::vec4(0.0f, 0.0f, 1.0f, 1.0f),
                                             glm::uvec4(1u, 1u, 0u, 0u),
                                             glm::vec4(0.0f, 0.0f, 1.0f, 1.0f)});
    }
    return scene;
}

// --- Bullet physics ---------------------------------------------------------

// Owns the car rigid body and the static room collision boxes. The rendered
// car primitives are kept in the fitted local space; Bullet's motion state
// supplies the world transform that is applied to them each frame.
class CarPhysics {
public:
    CarPhysics() = default;
    ~CarPhysics() { shutdown(); }
    CarPhysics(const CarPhysics&) = delete;
    CarPhysics& operator=(const CarPhysics&) = delete;

    bool init(const std::vector<GpuPrimitive>& localPrims,
              const std::vector<ObjectRange>& objects,
              const std::vector<uint32_t>& carObjectIds) {
        try {
            m_config = new btDefaultCollisionConfiguration();
            m_dispatcher = new btCollisionDispatcher(m_config);
            m_broadphase = new btDbvtBroadphase();
            m_solver = new btSequentialImpulseConstraintSolver();
            m_world = new btDiscreteDynamicsWorld(m_dispatcher, m_broadphase, m_solver, m_config);
            // Penetration recovery must not feed into real velocity, otherwise
            // deep contacts (car nose in a ramp) turn into catapult launches.
            m_world->getSolverInfo().m_splitImpulse = true;
            m_world->getSolverInfo().m_splitImpulsePenetrationThreshold = -0.03f;
            m_world->getSolverInfo().m_numIterations = 12;

            // Map scaled to the car: the floor under the baseplate and the ramp
            // colliders come from the same fitted car bounds as the visuals.
            Aabb carBox;
            for (uint32_t id : carObjectIds) {
                const ObjectRange& obj = objects[id];
                for (uint32_t i = 0; i < obj.primCount; ++i) {
                    const Aabb b = primitiveAabb(localPrims[obj.firstPrim + i]);
                    carBox.grow(b.bmin);
                    carBox.grow(b.bmax);
                }
            }
            const MapLayout map = graphicsTestMap(carBox.bmin, carBox.bmax);
            const float plateCenterZ = (map.frontZ + map.backZ) * 0.5f;
            addStaticBox(btVector3(0.0f, -0.15f, plateCenterZ),
                         btVector3(map.halfWidth + 0.06f, 0.15f,
                                   (map.backZ - map.frontZ) * 0.5f + 0.06f),
                         0.9f);
            if (!kGraphicsTest) {
                // Room interior: ceiling and four walls (inner faces at the
                // rendered room bounds x [-2,2], y [0,4], z [-3,7,5]).
                addStaticBox(btVector3(0.0f, 4.05f, 2.25f), btVector3(2.0f, 0.05f, 5.25f), 0.8f);
                addStaticBox(btVector3(-2.05f, 2.0f, 2.25f), btVector3(0.05f, 4.0f, 5.25f), 0.8f);
                addStaticBox(btVector3(2.05f, 2.0f, 2.25f), btVector3(0.05f, 4.0f, 5.25f), 0.8f);
                addStaticBox(btVector3(0.0f, 2.0f, -3.05f), btVector3(2.0f, 4.0f, 0.05f), 0.8f);
                addStaticBox(btVector3(0.0f, 2.0f, 7.55f), btVector3(2.0f, 4.0f, 0.05f), 0.8f);
            }

            if (kGraphicsTest) {
                // Static ramp colliders matching the graphicsTestMap() visuals.
                for (const RampDesc& r : map.ramps) {
                    const float slopeLen = std::sqrt(r.run * r.run + r.rise * r.rise);
                    const float angle = std::atan2(r.rise, r.run);
                    const float halfThick = 0.12f; // thick enough not to tunnel at speed
                    // Slab top face lies on the slope; offset center along -normal.
                    const float ny = r.run / slopeLen;
                    const float nz = r.rise / slopeLen;
                    auto* shape = new btBoxShape(
                        btVector3(r.width * 0.5f, halfThick, slopeLen * 0.5f));
                    const glm::vec2 off = rotateXZ(glm::vec2(0.0f, -nz * halfThick), r.yaw);
                    btTransform xf;
                    xf.setIdentity();
                    xf.setOrigin(btVector3(r.center.x + off.x,
                                           r.rise * 0.5f - ny * halfThick,
                                           r.center.y + off.y));
                    const btQuaternion qSlope(btVector3(1.0f, 0.0f, 0.0f), angle);
                    const btQuaternion qYaw(btVector3(0.0f, 1.0f, 0.0f), r.yaw);
                    xf.setRotation(qYaw * qSlope);
                    auto* motion = new btDefaultMotionState(xf);
                    btRigidBody::btRigidBodyConstructionInfo info(0, motion, shape,
                                                                  btVector3(0, 0, 0));
                    auto* body = new btRigidBody(info);
                    body->setFriction(0.95f);
                    body->setRestitution(0.02f);
                    m_world->addRigidBody(body);
                    m_statics.push_back({body, motion, shape});
                }
            }

            // One box per car object (body, glass, wheels), positioned relative
            // to the car's centre of mass so the body origin (and Bullet's CoM)
            // sits inside the car instead of at the world origin -- otherwise the
            // car pivots around a point on the ground and tumbles.
            //
            // Boxes rather than a convex hull of the render mesh: the hull had
            // ~20k points, which is slow and occasionally produced a bad
            // penetration solve that launched the car into the air.
            const btVector3 com(
                0.5f * (carBox.bmin.x + carBox.bmax.x),
                carBox.bmin.y + map.carH * 0.35f,
                0.5f * (carBox.bmin.z + carBox.bmax.z));
            m_wheelbase = std::max(map.carL * 0.5f, 0.5f);

            m_carShape = new btCompoundShape();
            for (uint32_t id : carObjectIds) {
                const ObjectRange& obj = objects[id];
                Aabb box;
                for (uint32_t i = 0; i < obj.primCount; ++i) {
                    box.grow(primitiveAabb(localPrims[obj.firstPrim + i]));
                }
                if (box.bmin.x > box.bmax.x) continue; // empty object
                const btVector3 center(
                    0.5f * (box.bmin.x + box.bmax.x) - com.x(),
                    0.5f * (box.bmin.y + box.bmax.y) - com.y(),
                    0.5f * (box.bmin.z + box.bmax.z) - com.z());
                const btVector3 half(
                    0.5f * (box.bmax.x - box.bmin.x),
                    0.5f * (box.bmax.y - box.bmin.y),
                    0.5f * (box.bmax.z - box.bmin.z));
                auto* shape = new btBoxShape(half);
                shape->setMargin(0.01f); // default 0.04 would float the car visibly
                m_carShape->addChildShape(btTransform(btQuaternion::getIdentity(), center),
                                          shape);
            }

            constexpr float kMass = 1200.0f;
            btVector3 inertia(0, 0, 0);
            m_carShape->calculateLocalInertia(kMass, inertia);
            m_initialTransform = btTransform(btQuaternion::getIdentity(), com);
            m_motion = new btDefaultMotionState(m_initialTransform);
            btRigidBody::btRigidBodyConstructionInfo info(kMass, m_motion, m_carShape, inertia);
            m_body = new btRigidBody(info);
            m_body->setFriction(0.9f);
            m_body->setRestitution(0.05f);
            m_body->setDamping(0.05f, 0.1f);
            m_world->addRigidBody(m_body);

            m_lastTransform = m_initialTransform;
            m_steerAngle = 0.0f;
            m_speed = 0.0f;
            {
                btVector3 mn, mx;
                m_body->getAabb(mn, mx);
                std::cout << "Bullet objects=" << m_world->getNumCollisionObjects()
                          << " car aabb min=(" << mn.x() << ", " << mn.y() << ", "
                          << mn.z() << ") max=(" << mx.x() << ", " << mx.y() << ", "
                          << mx.z() << ")\n";
            }
            m_initialized = true;
            return true;
        } catch (const std::exception& e) {
            std::cerr << "Failed to initialize car physics: " << e.what() << '\n';
            shutdown();
            return false;
        }
    }

    void step(float dt, float throttle, float steer) {
        if (!m_initialized) return;
        m_body->activate(true);

        const btTransform xf = m_body->getWorldTransform();
        const btMatrix3x3 basis = xf.getBasis();
        const btVector3 carForward = basis * btVector3(0, 0, 1);
        const btVector3 up = basis * btVector3(0, 1, 0);
        const btVector3 worldUp(0.0f, 1.0f, 0.0f);

        // Split the velocity in WORLD space, not in the car's frame:
        //   - world-vertical: gravity, jumps, landing impulses (never touched),
        //   - horizontal: engine thrust + sideways slip.
        // Thrust points along the car's heading projected onto the ground, so a
        // car that is pitched, rolled or mid-barrel-roll is never pushed along
        // its own roof/floor axis (that used to catapult it or smack it down).
        btVector3 vel = m_body->getLinearVelocity();
        const float cosTilt = std::clamp(up.dot(worldUp), -1.0f, 1.0f);
        // Engine thrust fades out as the car tips. A corner hit that lifts the
        // rear pitches the car up; continuing to drive at that moment feeds the
        // contact and the solver converts it into a launch. Upright driving is
        // untouched (cosTilt ~= 1 on the flat and on ramps).
        const float traction = std::clamp(cosTilt, 0.0f, 1.0f);
        // Hard guard on upward launch velocity: normal ramp jumps reach ~5 m/s,
        // so this only clips solver spikes.
        const float verticalSpeed = std::min(vel.dot(worldUp), 8.0f);
        btVector3 horiz = vel - worldUp * vel.dot(worldUp);

        btVector3 fwd = carForward - worldUp * carForward.dot(worldUp);
        const float fwdLen = fwd.length();
        if (fwdLen > 1e-3f) {
            fwd /= fwdLen;
        } else {
            // Nose pointing straight up/down: keep the current horizontal course.
            const float horizLen = horiz.length();
            fwd = horizLen > 1e-3f ? horiz / horizLen : btVector3(0.0f, 0.0f, 1.0f);
        }

        float hSpeed = horiz.dot(fwd);
        btVector3 lateral = horiz - fwd * hSpeed;

        // Engine speed state: integrated from throttle (not from the measured
        // velocity) so contact impulses that zero the velocity -- e.g. wedged
        // against a ramp foot -- cannot stall the engine.
        const float accel = 10.0f;
        const float maxForward = 14.0f;
        const float maxReverse = 6.0f;
        m_speed += throttle * accel * dt;
        if (std::abs(throttle) < 0.01f) {
            // gentle rolling resistance
            const float drag = std::min(std::abs(m_speed), 2.0f * dt);
            m_speed += (m_speed > 0.0f ? -drag : drag);
        }
        if (hSpeed < m_speed - 1.0f) {
            // Blocked (wall, hill): the engine bogs down instead of revving at
            // full speed against it forever.
            m_speed -= (m_speed - hSpeed) * 2.0f * dt;
        }
        m_speed = std::clamp(m_speed, -maxReverse, maxForward);

        // Tire grip: damp sideways slip only. It is world-horizontal, so it
        // never fights gravity while the car is tumbling.
        lateral *= std::max(0.0f, 1.0f - 4.5f * dt);

        // Impose the engine speed along the ground heading. m_speed itself only
        // changes smoothly (<= accel), so velocity is added/subtracted rather
        // than snapped, and imposing it directly keeps the car pushing into
        // contacts (ramp feet, walls) instead of stalling against them.
        m_body->setLinearVelocity(fwd * (m_speed * traction) + lateral +
                                  worldUp * verticalSpeed);

        // Bicycle-model steering: the steer input picks a road-wheel angle, and
        // the yaw rate follows from speed / wheelbase (so reversing flips the
        // turn and the car cannot pivot while stationary).
        const float speedAbs = std::abs(m_speed);
        const float maxSteer = 0.60f / (1.0f + speedAbs * 0.05f); // rad, tightens with speed
        m_steerAngle += (steer * maxSteer - m_steerAngle) * std::min(1.0f, dt * 12.0f);
        const float yawRate = -m_speed * std::tan(m_steerAngle) / m_wheelbase;

        btVector3 angVel = m_body->getAngularVelocity();
        angVel.setY(angVel.getY() + (yawRate - angVel.getY()) * std::min(1.0f, dt * 8.0f));
        // Mild roll/pitch damping: keeps the car stable but still lets it pitch
        // onto ramps and land nose- or tail-first after a jump.
        angVel.setX(angVel.getX() * std::max(0.0f, 1.0f - 1.5f * dt));
        angVel.setZ(angVel.getZ() * std::max(0.0f, 1.0f - 1.5f * dt));

        // Crash recovery: past ~50 deg of tilt (on its side or roof) apply a
        // righting torque so the car always lands back on its wheels. Only the
        // roll/pitch axis component is touched, so steering is unaffected.
        //
        // It only runs when the car is airborne, or when it has almost stopped:
        // firing it while the car is in contact at speed feeds rotation into the
        // solver, which the ramp converts into a launch.
        const bool nearlyStopped = vel.length2() < 2.25f; // < 1.5 m/s
        if (cosTilt < 0.64f && (!hasContact() || nearlyStopped)) {
            btVector3 axis = up.cross(worldUp);
            float axisLen = axis.length();
            if (axisLen < 1e-4f) {
                axis = btVector3(1.0f, 0.0f, 0.0f);
                axisLen = 1.0f;
            }
            axis /= axisLen;
            const float tilt = std::acos(cosTilt);
            const btVector3 desired = axis * std::min(tilt * 2.5f, 5.0f);
            angVel += (desired - axis * angVel.dot(axis)) * std::min(1.0f, dt * 5.0f);
        }
        m_body->setAngularVelocity(angVel);

        m_world->stepSimulation(dt, 8, 1.0f / 120.0f);
        m_motion->getWorldTransform(m_lastTransform);
    }

    const btTransform& transform() const { return m_lastTransform; }

    // Delta from the spawn pose: applied to the (already world-placed) visual
    // car primitives, so it is identity until the car actually moves.
    btTransform renderTransform() const { return m_lastTransform * m_initialTransform.inverse(); }

    bool initialized() const { return m_initialized; }
    btVector3 velocity() const {
        return m_body ? m_body->getLinearVelocity() : btVector3(0.0f, 0.0f, 0.0f);
    }
    btVector3 up() const {
        return m_body ? m_body->getWorldTransform().getBasis() * btVector3(0.0f, 1.0f, 0.0f)
                      : btVector3(0.0f, 1.0f, 0.0f);
    }
    void bodyAabb(btVector3& mn, btVector3& mx) const {
        if (m_body) m_body->getAabb(mn, mx);
    }

    // True when the car is touching something (from the last simulated step).
    bool hasContact() const {
        if (!m_world || !m_body) return false;
        btDispatcher* dispatcher = m_world->getDispatcher();
        for (int i = 0; i < dispatcher->getNumManifolds(); ++i) {
            const btPersistentManifold* m = dispatcher->getManifoldByIndexInternal(i);
            if (m->getBody0() != m_body && m->getBody1() != m_body) continue;
            for (int p = 0; p < m->getNumContacts(); ++p) {
                if (m->getContactPoint(p).getDistance() < 0.02f) return true;
            }
        }
        return false;
    }

private:
    static constexpr float kMass = 1200.0f;

    struct StaticBody {
        btRigidBody* body = nullptr;
        btDefaultMotionState* motion = nullptr;
        btBoxShape* shape = nullptr;
    };

    void addStaticBox(const btVector3& center, const btVector3& halfExtents,
                      float friction) {
        auto* shape = new btBoxShape(halfExtents);
        auto* motion = new btDefaultMotionState(
            btTransform(btQuaternion::getIdentity(), center));
        btRigidBody::btRigidBodyConstructionInfo info(0, motion, shape, btVector3(0, 0, 0));
        auto* body = new btRigidBody(info);
        body->setFriction(friction);
        body->setRestitution(0.1f);
        m_world->addRigidBody(body);
        m_statics.push_back({body, motion, shape});
    }

    void shutdown() {
        if (m_world) {
            delete m_world;
            m_world = nullptr;
        }
        delete m_solver;
        delete m_dispatcher;
        delete m_config;
        delete m_body;
        delete m_motion;
        delete m_carShape;
        for (const StaticBody& s : m_statics) {
            delete s.body;
            delete s.motion;
            delete s.shape;
        }
        m_statics.clear();
        m_initialized = false;
    }

    btCollisionConfiguration* m_config = nullptr;
    btCollisionDispatcher* m_dispatcher = nullptr;
    btBroadphaseInterface* m_broadphase = nullptr;
    btSequentialImpulseConstraintSolver* m_solver = nullptr;
    btDiscreteDynamicsWorld* m_world = nullptr;
    btRigidBody* m_body = nullptr;
    btDefaultMotionState* m_motion = nullptr;
    btCompoundShape* m_carShape = nullptr;
    std::vector<StaticBody> m_statics;
    btTransform m_initialTransform; // spawn pose (body origin = car CoM)
    btTransform m_lastTransform;
    float m_wheelbase = 2.0f;
    float m_steerAngle = 0.0f;
    float m_speed = 0.0f; // engine speed state (m/s along the car's forward)
    bool m_initialized = false;
};

// --- Vulkan helpers ---------------------------------------------------------

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;
    bool isComplete() const { return graphicsFamily.has_value() && presentFamily.has_value(); }
};

struct SwapChainSupportDetails {
    VkSurfaceCapabilitiesKHR capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> presentModes;
};

float halfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bitsToFloat(uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint32_t calcMipCount(uint32_t w, uint32_t h) {
    uint32_t m = std::max(w, h);
    uint32_t count = 1;
    while (m > 1u && count < kMaxHzbMips) {
        m >>= 1u;
        ++count;
    }
    return count;
}

// Expands GpuPrimitive array (triangles + analytical spheres) into a flat
// triangle vertex list for the rasterized G-buffer pass.
std::vector<GbufferVertex> buildGbufferVertices(const std::vector<GpuPrimitive>& prims) {
    std::vector<GbufferVertex> verts;
    verts.reserve(prims.size() * 3);
    // Lower tessellation keeps the G-buffer vertex count modest on basic hardware.
    constexpr int kStacks = 24;
    constexpr int kSlices = 32;
    constexpr float kPi = 3.14159265359f;
    // Circumscribe the tessellated sphere slightly beyond the analytical radius
    // so G-buffer positions never sit inside the sphere during off-screen LBVH rays.
    const float dTheta = kPi / static_cast<float>(kStacks);
    const float dPhi = 2.0f * kPi / static_cast<float>(kSlices);
    const float circumScale = 1.0f / std::cos(0.5f * std::hypot(dTheta, dPhi));

    for (const GpuPrimitive& p : prims) {
        const uint32_t matIdx = p.meta.y;
        if (p.meta.x == 0u) {
            const glm::vec3 n(p.normal.x, p.normal.y, p.normal.z);
            const float u0 = p.p0.w, v0 = p.p1.w;
            const float u1 = p.p2.w, v1 = p.normal.w;
            const float u2 = bitsToFloat(p.meta.z), v2 = bitsToFloat(p.meta.w);
            verts.push_back(GbufferVertex{glm::vec3(p.p0), u0, n, v0, matIdx, 0, 0, 0});
            verts.push_back(GbufferVertex{glm::vec3(p.p1), u1, n, v1, matIdx, 0, 0, 0});
            verts.push_back(GbufferVertex{glm::vec3(p.p2), u2, n, v2, matIdx, 0, 0, 0});
        } else {
            const glm::vec3 c(p.p0.x, p.p0.y, p.p0.z);
            const float r = p.p0.w * circumScale;
            for (int i = 0; i < kStacks; ++i) {
                const float t0 = kPi * static_cast<float>(i) / kStacks;
                const float t1 = kPi * static_cast<float>(i + 1) / kStacks;
                for (int j = 0; j < kSlices; ++j) {
                    const float p0 = 2.0f * kPi * static_cast<float>(j) / kSlices;
                    const float p1 = 2.0f * kPi * static_cast<float>(j + 1) / kSlices;
                    auto vtx = [&](float theta, float phi) {
                        const glm::vec3 n(std::sin(theta) * std::cos(phi),
                                          std::cos(theta),
                                          std::sin(theta) * std::sin(phi));
                        return GbufferVertex{c + n * r, phi / (2.0f * kPi),
                                             n, theta / kPi, matIdx, 0, 0, 0};
                    };
                    const GbufferVertex a = vtx(t0, p0);
                    const GbufferVertex b = vtx(t1, p0);
                    const GbufferVertex d = vtx(t1, p1);
                    const GbufferVertex e = vtx(t0, p1);
                    verts.push_back(a); verts.push_back(b); verts.push_back(d);
                    verts.push_back(a); verts.push_back(d); verts.push_back(e);
                }
            }
        }
    }
    return verts;
}

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open shader file: " + filename);
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("Failed to read shader file: " + filename);
    }
    return buffer;
}

} // namespace

// --- Embedded Lua (loaded at runtime with dlopen; no dev headers needed) ----
struct lua_State;
typedef int (*lua_CFunction)(lua_State*);

struct BridgeLuaApi {
    lua_State* (*newstate)();
    void (*openlibs)(lua_State*);
    int (*loadbufferx)(lua_State*, const char*, size_t, const char*, const char*);
    int (*pcallk)(lua_State*, int, int, int, long long, void*);
    void (*setglobal)(lua_State*, const char*);
    int (*getglobal)(lua_State*, const char*);
    void (*createtable)(lua_State*, int, int);
    void (*setfield)(lua_State*, int, const char*);
    void (*pushcclosure)(lua_State*, lua_CFunction, int);
    void (*pushnumber)(lua_State*, double);
    void (*pushstring)(lua_State*, const char*);
    double (*tonumberx)(lua_State*, int, int*);
    int (*type)(lua_State*, int);
    const char* (*tolstring)(lua_State*, int, size_t*);
    void (*settop)(lua_State*, int);
    void (*close)(lua_State*);
};
static BridgeLuaApi g_lua{};
static bool g_luaTried = false;
static constexpr int kLuaRegistryIndex = -1001000;
static inline int luaUpvalue(int i) { return kLuaRegistryIndex - i; }
static constexpr int kLuaTFunction = 6;

static bool ensureLua() {
    if (g_luaTried) return g_lua.newstate != nullptr;
    g_luaTried = true;
    void* lib = dlopen("liblua5.4.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) lib = dlopen("liblua5.3.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return false;
    auto sym = [&](const char* name) { return dlsym(lib, name); };
    g_lua.newstate = reinterpret_cast<decltype(g_lua.newstate)>(sym("luaL_newstate"));
    g_lua.openlibs = reinterpret_cast<decltype(g_lua.openlibs)>(sym("luaL_openlibs"));
    g_lua.loadbufferx = reinterpret_cast<decltype(g_lua.loadbufferx)>(sym("luaL_loadbufferx"));
    g_lua.pcallk = reinterpret_cast<decltype(g_lua.pcallk)>(sym("lua_pcallk"));
    g_lua.setglobal = reinterpret_cast<decltype(g_lua.setglobal)>(sym("lua_setglobal"));
    g_lua.getglobal = reinterpret_cast<decltype(g_lua.getglobal)>(sym("lua_getglobal"));
    g_lua.createtable = reinterpret_cast<decltype(g_lua.createtable)>(sym("lua_createtable"));
    g_lua.setfield = reinterpret_cast<decltype(g_lua.setfield)>(sym("lua_setfield"));
    g_lua.pushcclosure = reinterpret_cast<decltype(g_lua.pushcclosure)>(sym("lua_pushcclosure"));
    g_lua.pushnumber = reinterpret_cast<decltype(g_lua.pushnumber)>(sym("lua_pushnumber"));
    g_lua.pushstring = reinterpret_cast<decltype(g_lua.pushstring)>(sym("lua_pushstring"));
    g_lua.tonumberx = reinterpret_cast<decltype(g_lua.tonumberx)>(sym("lua_tonumberx"));
    g_lua.type = reinterpret_cast<decltype(g_lua.type)>(sym("lua_type"));
    g_lua.tolstring = reinterpret_cast<decltype(g_lua.tolstring)>(sym("lua_tolstring"));
    g_lua.settop = reinterpret_cast<decltype(g_lua.settop)>(sym("lua_settop"));
    g_lua.close = reinterpret_cast<decltype(g_lua.close)>(sym("lua_close"));
    if (!g_lua.newstate || !g_lua.openlibs || !g_lua.loadbufferx || !g_lua.pcallk ||
        !g_lua.setglobal || !g_lua.getglobal || !g_lua.createtable || !g_lua.setfield ||
        !g_lua.pushcclosure || !g_lua.pushnumber || !g_lua.pushstring || !g_lua.tonumberx ||
        !g_lua.type || !g_lua.tolstring || !g_lua.settop || !g_lua.close) {
        g_lua = BridgeLuaApi{};
        return false;
    }
    return true;
}

class VulkanRayTracer;
static VulkanRayTracer* g_bridgeApp = nullptr;
static int bridge_lua_rotate(lua_State* L);
static int bridge_lua_set_rotation(lua_State* L);
static int bridge_lua_get_rotation(lua_State* L);
static int bridge_lua_set_position(lua_State* L);
static int bridge_lua_get_position(lua_State* L);
static int bridge_lua_create_cube(lua_State* L);

class VulkanRayTracer {
public:
    VulkanRayTracer() = default;
    ~VulkanRayTracer() { cleanup(); }

    VulkanRayTracer(const VulkanRayTracer&) = delete;
    VulkanRayTracer& operator=(const VulkanRayTracer&) = delete;

    void run(int captureFrames, const std::string& capturePath, SceneKind kind,
             const std::string& modelPath, Quality quality) {
        sceneKind_ = kind;
        modelPath_ = modelPath;
        quality_ = quality;
        settings_ = qualitySettings(quality);
        captureMode_ = captureFrames > 0;
        initWindow();
        initVulkan();
        if (captureFrames > 0) {
            for (int i = 0; i < captureFrames; ++i) {
                platform::pollEvents();
                drawFrame();
            }
            vkDeviceWaitIdle(device_);
            captureToPpm(capturePath);
        } else {
            mainLoop();
        }
    }

    // ---- Editor bridge -----------------------------------------------------
    // Used by the C ABI at the bottom of this file (compiled into
    // libvkengine_bridge.so). Renders in-process and reads frames back as BGRA.
    void bridgeInit(Quality quality) {
        sceneKind_ = SceneKind::Script;
        quality_ = quality;
        settings_ = qualitySettings(quality);
        captureMode_ = false;
        bridgeActive_ = true;
        initWindow();
        window_->hide(); // engine renders off-screen; the editor shows the frames
        initVulkan();
        bridgeFinalizeScene();
    }

    // ---- Mesh creation + Lua scripting (Unity-style lifecycle) -------------
    // Objects are slots of the script scene. Each attached script is a Lua
    // state whose globals are the usual Unity callbacks:
    //   function Start()  ... end        -- once, on attach
    //   function Update(dt) ... end      -- every frame, dt in seconds
    // `this` exposes the object's transform (rotate/set_rotation/set_position),
    // `scene.create_cube(x, y, z, size)` spawns another mesh.
    int bridgeAddMesh(const char* name, float sx, float sy, float sz, float x, float y,
                      float z) {
        for (int slot = 0; slot < kBridgeSlots; ++slot) {
            if (bridgeSlotObject_[slot] < 0 || bridgeSlotActive_[slot]) continue;
            bridgeSlotActive_[slot] = true;
            bridgeNames_[slot] = (name && *name) ? name : "Cube";
            bridgePos_[slot] = glm::vec3(x, y, z);
            bridgeRot_[slot] = glm::vec3(0.0f);
            bridgeScale_[slot] = glm::vec3(sx, sy, sz);
            bridgeRebuild();
            return slot;
        }
        bridgeError_ = "no free mesh slots";
        return -1;
    }

    void bridgeResetScene() {
        for (int slot = 0; slot < kBridgeSlots; ++slot) {
            bridgeDestroyScript(slot);
            bridgeSlotActive_[slot] = false;
            bridgeScale_[slot] = glm::vec3(0.0f);
        }
        bridgeRebuild();
    }

    bool bridgeAttachScript(int slot, const char* src) {
        if (slot < 0 || slot >= kBridgeSlots || !bridgeSlotActive_[slot]) {
            bridgeError_ = "invalid object id";
            return false;
        }
        if (!ensureLua()) {
            bridgeError_ = "Lua runtime not found (liblua5.4.so.0)";
            return false;
        }
        bridgeDestroyScript(slot);
        lua_State* L = g_lua.newstate();
        g_lua.openlibs(L);
        g_lua.createtable(L, 0, 8);
        auto setfn = [&](const char* fname, lua_CFunction fn) {
            g_lua.pushnumber(L, static_cast<double>(slot));
            g_lua.pushcclosure(L, fn, 1);
            g_lua.setfield(L, -2, fname);
        };
        setfn("rotate", bridge_lua_rotate);
        setfn("set_rotation", bridge_lua_set_rotation);
        setfn("get_rotation", bridge_lua_get_rotation);
        setfn("set_position", bridge_lua_set_position);
        setfn("get_position", bridge_lua_get_position);
        g_lua.pushstring(L, bridgeNames_[slot].c_str());
        g_lua.setfield(L, -2, "name");
        g_lua.setglobal(L, "this");
        g_lua.createtable(L, 0, 4);
        setfn("create_cube", bridge_lua_create_cube);
        g_lua.setglobal(L, "scene");
        if (g_lua.loadbufferx(L, src, std::strlen(src), "script.lua", "t") != 0) {
            const char* msg = g_lua.tolstring(L, -1, nullptr);
            bridgeError_ = msg ? msg : "Lua syntax error";
            g_lua.close(L);
            return false;
        }
        auto fail = [&](const char* fallback) {
            const char* msg = g_lua.tolstring(L, -1, nullptr);
            bridgeError_ = msg ? msg : fallback;
            g_lua.close(L);
            return false;
        };
        if (g_lua.pcallk(L, 0, 0, 0, 0, nullptr) != 0) return fail("Lua runtime error");
        g_lua.getglobal(L, "Start");
        if (g_lua.type(L, -1) == kLuaTFunction &&
            g_lua.pcallk(L, 0, 0, 0, 0, nullptr) != 0) {
            return fail("Start() error");
        }
        g_lua.settop(L, 0);
        bridgeLua_[slot] = L;
        bridgeError_.clear();
        return true;
    }

    const char* bridgeLastError() const { return bridgeError_.c_str(); }

    // ---- Material / scene / render-lab API ---------------------------------
    void bridgeSetMaterial(int slot, float r, float g, float b, float metallic,
                           float roughness, float er, float eg, float eb) {
        if (slot < 0 || slot >= kBridgeSlots || bridgeSlotMaterial_[slot] < 0) return;
        Material& m = scene_.materials[bridgeSlotMaterial_[slot]];
        m.albedo = glm::vec4(r, g, b, 1.0f);
        m.params = glm::vec4(metallic, roughness, 1.0f, 0.0f);
        m.emission = glm::vec4(er, eg, eb, 0.0f);
        updateHostBuffer(materialBufferMemory_, scene_.materials);
        sampleIndex_ = 0;
    }

    void bridgeRemoveMesh(int slot) {
        if (slot < 0 || slot >= kBridgeSlots || bridgeSlotObject_[slot] < 0) return;
        bridgeDestroyScript(slot);
        bridgeSlotActive_[slot] = false;
        bridgeScale_[slot] = glm::vec3(0.0f);
        bridgeRebuild();
    }

    void bridgeDetachScript(int slot) {
        if (slot < 0 || slot >= kBridgeSlots) return;
        bridgeDestroyScript(slot);
    }

    void bridgeSetRenderParams(int maxBounces, int rtFallbacks, float exposure,
                               float lightScale) {
        if (maxBounces > 0) bridgeMaxBounces_ = maxBounces;
        bridgeRtFallbacks_ = rtFallbacks != 0;
        bridgeExposure_ = std::clamp(exposure, 0.1f, 8.0f);
        bridgeLightScale_ = std::clamp(lightScale, 0.05f, 8.0f);
        // Light buffer + visible light quad material.
        const glm::vec3 base(6.5f, 6.0f, 5.4f);
        scene_.light.emission = glm::vec4(base * bridgeLightScale_, 1.0f);
        updateHostBuffer(lightBufferMemory_, std::vector<GpuLight>{scene_.light});
        if (bridgeLightMaterial_ >= 0) {
            scene_.materials[bridgeLightMaterial_].emission =
                glm::vec4(base * bridgeLightScale_, 0.0f);
            updateHostBuffer(materialBufferMemory_, scene_.materials);
        }
        sampleIndex_ = 0;
    }

    void bridgeResetAccumulation() { sampleIndex_ = 0; }

    // Move the key area light (editor light gizmo). Updates both the shading
    // light (NEE buffer) and the visible light quad mesh.
    void bridgeSetLight(float x, float y, float z) {
        const glm::vec3 newPos(x, y, z);
        const glm::vec3 half(1.5f, 0.0f, 0.0f);
        const glm::vec3 halfV(0.0f, 0.0f, 1.5f);
        scene_.light.origin = glm::vec4(newPos - half - halfV, 1.0f);
        scene_.light.edgeU = glm::vec4(2.0f * half, 0.0f);
        scene_.light.edgeV = glm::vec4(2.0f * halfV, 0.0f);
        scene_.light.normal =
            glm::vec4(glm::normalize(glm::cross(2.0f * half, 2.0f * halfV)), 0.0f);
        scene_.light.emission = glm::vec4(glm::vec3(6.5f, 6.0f, 5.4f) * bridgeLightScale_, 1.0f);
        updateHostBuffer(lightBufferMemory_, std::vector<GpuLight>{scene_.light});
        bridgeLightOffset_ += newPos - bridgeLightPos_;
        bridgeLightPos_ = newPos;
        bridgeDirty_ = true;
    }

    void bridgeRotateSlot(int slot, float rx, float ry, float rz) {
        if (slot < 0 || slot >= kBridgeSlots || !bridgeSlotActive_[slot]) return;
        bridgeRot_[slot] += glm::vec3(rx, ry, rz);
        bridgeDirty_ = true;
    }
    void bridgeSetRotationSlot(int slot, float rx, float ry, float rz) {
        if (slot < 0 || slot >= kBridgeSlots || !bridgeSlotActive_[slot]) return;
        bridgeRot_[slot] = glm::vec3(rx, ry, rz);
        bridgeDirty_ = true;
    }
    glm::vec3 bridgeGetRotationSlot(int slot) const {
        if (slot < 0 || slot >= kBridgeSlots) return glm::vec3(0.0f);
        return bridgeRot_[slot];
    }
    void bridgeSetPositionSlot(int slot, float x, float y, float z) {
        if (slot < 0 || slot >= kBridgeSlots || !bridgeSlotActive_[slot]) return;
        bridgePos_[slot] = glm::vec3(x, y, z);
        bridgeDirty_ = true;
    }
    glm::vec3 bridgeGetPositionSlot(int slot) const {
        if (slot < 0 || slot >= kBridgeSlots) return glm::vec3(0.0f);
        return bridgePos_[slot];
    }

    const uint8_t* bridgeStep(float dt, float throttleTarget, float steerTarget,
                              float orbitYawDelta, float orbitPitchDelta,
                              float orbitDistScale, int* outW, int* outH) {
        dt = std::clamp(dt, 1.0f / 240.0f, 0.1f);
        g_bridgeApp = this;
        bridgeRunScripts(dt);
        if (bridgeDirty_) {
            bridgeRebuild();
            bridgeDirty_ = false;
        }
        if (physicsEnabled_) {
            const float throttleSmoothing = 1.0f - std::exp(-dt / 0.20f);
            const float steerSmoothing = 1.0f - std::exp(-dt / 0.12f);
            throttle_ += (std::clamp(throttleTarget, -1.0f, 1.0f) - throttle_) * throttleSmoothing;
            steer_ += (std::clamp(steerTarget, -1.0f, 1.0f) - steer_) * steerSmoothing;
            constexpr float kDt = 1.0f / 120.0f;
            physicsAccumulator_ += dt;
            int steps = 0;
            while (physicsAccumulator_ >= kDt && steps < 8) {
                physics_.step(kDt, throttle_, steer_);
                physicsAccumulator_ -= kDt;
                ++steps;
            }
            if (steps == 8) physicsAccumulator_ = 0.0f;
        }
        orbitYaw_ -= orbitYawDelta * 0.005f;
        orbitPitch_ = std::clamp(orbitPitch_ - orbitPitchDelta * 0.005f, -0.15f, 1.45f);
        orbitDist_ = std::clamp(orbitDist_ * orbitDistScale, 1.5f, 400.0f);
        updateCamera();
        platform::pollEvents();
        drawFrame();
        captureFrameBgra(outW, outH);
        return frameBgra_.data();
    }

private:
    static constexpr int kBridgeSlots = 16;

    void bridgeFinalizeScene() {
        g_bridgeApp = this;
        bridgeSlotObject_.fill(-1);
        bridgeSlotActive_.fill(false);
        bridgePos_.fill(glm::vec3(0.0f));
        bridgeRot_.fill(glm::vec3(0.0f));
        bridgeScale_.fill(glm::vec3(0.0f));
        bridgeLua_.fill(nullptr);
        for (int slot = 0; slot < kBridgeSlots; ++slot) {
            const std::string want = "box_" + std::to_string(slot);
            for (size_t i = 0; i < scene_.objects.size(); ++i) {
                if (scene_.objects[i].name == want) {
                    bridgeSlotObject_[slot] = static_cast<int>(i);
                    break;
                }
            }
            bridgeNames_[slot] = "Cube";
        }
        bridgeLightObj_ = -1;
        bridgeLightOffset_ = glm::vec3(0.0f);
        bridgeLightPos_ = glm::vec3(-2.2f, 3.2f, 1.8f);
        for (size_t i = 0; i < scene_.objects.size(); ++i) {
            if (scene_.objects[i].name == "ceiling_light") {
                bridgeLightObj_ = static_cast<int>(i);
                break;
            }
        }
        bridgeSlotMaterial_.fill(-1);
        for (int slot = 0; slot < kBridgeSlots; ++slot) {
            const int objIdx = bridgeSlotObject_[slot];
            if (objIdx < 0) continue;
            const ObjectRange& range = scene_.objects[objIdx];
            if (range.primCount > 0) {
                bridgeSlotMaterial_[slot] = static_cast<int>(
                    scene_.primitives[range.firstPrim].meta.y);
            }
        }
        bridgeLightMaterial_ = -1;
        if (bridgeLightObj_ >= 0) {
            const ObjectRange& range = scene_.objects[bridgeLightObj_];
            if (range.primCount > 0) {
                bridgeLightMaterial_ = static_cast<int>(
                    scene_.primitives[range.firstPrim].meta.y);
            }
        }
        bridgeRebuild();
    }

    void bridgeDestroyScript(int slot) {
        if (bridgeLua_[slot]) {
            g_lua.close(bridgeLua_[slot]);
            bridgeLua_[slot] = nullptr;
        }
    }

    void bridgeRunScripts(float dt) {
        if (!g_lua.newstate) return;
        for (int slot = 0; slot < kBridgeSlots; ++slot) {
            lua_State* L = bridgeLua_[slot];
            if (!L) continue;
            g_lua.getglobal(L, "Update");
            if (g_lua.type(L, -1) != kLuaTFunction) {
                g_lua.settop(L, 0);
                continue;
            }
            g_lua.pushnumber(L, static_cast<double>(dt));
            if (g_lua.pcallk(L, 1, 0, 0, 0, nullptr) != 0) {
                const char* msg = g_lua.tolstring(L, -1, nullptr);
                bridgeError_ = msg ? msg : "Update() error";
                g_lua.settop(L, 0);
            }
        }
    }

    // Rebuild the script scene from the current slot transforms.
    void bridgeRebuild() {
        auto rendered = sceneLocalPrims_;
        for (int slot = 0; slot < kBridgeSlots; ++slot) {
            const int objIdx = bridgeSlotObject_[slot];
            if (objIdx < 0) continue;
            const ObjectRange& range = scene_.objects[objIdx];
            glm::mat4 m(1.0f);
            if (bridgeSlotActive_[slot]) {
                const glm::vec3& p = bridgePos_[slot];
                const glm::vec3& r = bridgeRot_[slot];
                const glm::vec3& sc = bridgeScale_[slot];
                glm::mat4 R = glm::rotate(glm::mat4(1.0f), r.y, glm::vec3(0.0f, 1.0f, 0.0f));
                R = glm::rotate(R, r.x, glm::vec3(1.0f, 0.0f, 0.0f));
                R = glm::rotate(R, r.z, glm::vec3(0.0f, 0.0f, 1.0f));
                m = glm::translate(glm::mat4(1.0f), p) * R * glm::scale(glm::mat4(1.0f), sc);
            } else {
                m = glm::scale(glm::mat4(1.0f), glm::vec3(0.0f));
            }
            for (uint32_t i = 0; i < range.primCount; ++i) {
                const uint32_t idx = range.firstPrim + i;
                rendered[idx] = transformPrimitive(sceneLocalPrims_[idx], m);
            }
        }
        if (bridgeLightObj_ >= 0 && glm::length(bridgeLightOffset_) > 1e-6f) {
            const ObjectRange& range = scene_.objects[bridgeLightObj_];
            const glm::mat4 lm = glm::translate(glm::mat4(1.0f), bridgeLightOffset_);
            for (uint32_t i = 0; i < range.primCount; ++i) {
                const uint32_t idx = range.firstPrim + i;
                rendered[idx] = transformPrimitive(sceneLocalPrims_[idx], lm);
            }
        }
        std::vector<BvhNode> nodes;
        rebuildPrimitivesAndLbvh(rendered, scene_.objects, nodes);
        scene_.primitives = std::move(rendered);
        scene_.nodes = std::move(nodes);
        updateHostBuffer(nodeBufferMemory_, scene_.nodes);
        updateHostBuffer(primBufferMemory_, scene_.primitives);
        const std::vector<GbufferVertex> gbufVerts = buildGbufferVertices(scene_.primitives);
        gbufferVertexCount_ = static_cast<uint32_t>(gbufVerts.size());
        updateHostBuffer(gbufferVertexMemory_, gbufVerts);
        sampleIndex_ = 0;
    }

    std::array<int, kBridgeSlots> bridgeSlotMaterial_{};
    int bridgeLightMaterial_ = -1;
    bool bridgeActive_ = false;
    bool bridgeRtFallbacks_ = false;
    int bridgeMaxBounces_ = 0;
    float bridgeExposure_ = 1.1f;
    float bridgeLightScale_ = 1.0f;
    int bridgeLightObj_ = -1;
    glm::vec3 bridgeLightPos_{-2.2f, 3.2f, 1.8f};
    glm::vec3 bridgeLightOffset_{0.0f};
    std::array<int, kBridgeSlots> bridgeSlotObject_{};
    std::array<bool, kBridgeSlots> bridgeSlotActive_{};
    std::array<glm::vec3, kBridgeSlots> bridgePos_{};
    std::array<glm::vec3, kBridgeSlots> bridgeRot_{};
    std::array<glm::vec3, kBridgeSlots> bridgeScale_{};
    std::array<std::string, kBridgeSlots> bridgeNames_{};
    std::array<lua_State*, kBridgeSlots> bridgeLua_{};
    bool bridgeDirty_ = false;
    std::string bridgeError_;

    // Read outImage_ back to CPU and tone-map to BGRA8 for the editor viewport.
    void captureFrameBgra(int* outW, int* outH) {
        const uint32_t w = swapChainExtent_.width;
        const uint32_t h = swapChainExtent_.height;
        const VkDeviceSize size = static_cast<VkDeviceSize>(w) * h * 4 * sizeof(uint16_t);
        vkDeviceWaitIdle(device_);

        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     staging, stagingMemory);

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool_;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device_, &allocInfo, &cmd));
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

        VkImageMemoryBarrier toTransfer{};
        toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.image = outImage_;
        toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        toTransfer.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &toTransfer);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, outImage_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging,
                               1, &region);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(graphicsQueue_));
        vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);

        void* data = nullptr;
        VK_CHECK(vkMapMemory(device_, stagingMemory, 0, size, 0, &data));
        const uint16_t* src = static_cast<const uint16_t*>(data);
        frameBgra_.resize(static_cast<size_t>(w) * h * 4);
        auto toSrgb = [](float v) {
            return v <= 0.0031308f ? v * 12.92f
                                   : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
        };
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            glm::vec3 c(halfToFloat(src[i * 4 + 0]), halfToFloat(src[i * 4 + 1]),
                        halfToFloat(src[i * 4 + 2]));
            c *= bridgeExposure_;
            const float a = 2.51f, b = 0.03f, cc = 2.43f, d = 0.59f, e = 0.14f;
            c = glm::clamp((c * (a * c + b)) / (c * (cc * c + d) + e), 0.0f, 1.0f);
            const uint8_t r = static_cast<uint8_t>(glm::clamp(toSrgb(c[0]), 0.0f, 1.0f) * 255.0f + 0.5f);
            const uint8_t g = static_cast<uint8_t>(glm::clamp(toSrgb(c[1]), 0.0f, 1.0f) * 255.0f + 0.5f);
            const uint8_t bch = static_cast<uint8_t>(glm::clamp(toSrgb(c[2]), 0.0f, 1.0f) * 255.0f + 0.5f);
            // RenderImage expects BGRA.
            frameBgra_[i * 4 + 0] = bch;
            frameBgra_[i * 4 + 1] = g;
            frameBgra_[i * 4 + 2] = r;
            frameBgra_[i * 4 + 3] = 255;
        }
        vkUnmapMemory(device_, stagingMemory);
        vkDestroyBuffer(device_, staging, nullptr);
        vkFreeMemory(device_, stagingMemory, nullptr);
        if (outW) *outW = static_cast<int>(w);
        if (outH) *outH = static_cast<int>(h);
    }

    std::vector<uint8_t> frameBgra_;

private:
    SceneKind sceneKind_ = SceneKind::CornellCar;
    Quality quality_ = Quality::Low;
    QualitySettings settings_{};
    std::string modelPath_;
    SceneData scene_;

    // Car physics. The rendered primitives live in the fitted local space;
    // Bullet supplies the world transform that is applied to them each frame.
    bool captureMode_ = false;
    bool physicsEnabled_ = false;
    CarPhysics physics_;
    std::vector<GpuPrimitive> sceneLocalPrims_;
    std::vector<uint32_t> carObjectIds_;
    float throttle_ = 0.0f;
    float throttleTarget_ = 0.0f;
    float steer_ = 0.0f;
    float steerTarget_ = 0.0f;
    double lastFrameTime_ = 0.0;
    double physicsAccumulator_ = 0.0;
    glm::vec3 camPos_{0.0f, 2.0f, 6.8f};
    glm::vec3 camTarget_{0.0f, 1.7f, -1.0f};
    // Orbit camera: the pivot follows the car's X/Z, right-drag rotates around
    // it, the scroll wheel zooms in and out.
    float orbitYaw_ = 0.0f;     // azimuth around the pivot (rad)
    float orbitPitch_ = 0.45f;  // elevation above the pivot (rad)
    float orbitDist_ = 9.0f;    // distance from the pivot
    glm::vec3 orbitPivot_{0.0f, 1.0f, 0.0f}; // static pivot when physics is off
    float orbitPivotHeight_ = 1.0f;          // look-at height (car contributes X/Z only)
    bool orbitDragging_ = false;
    double orbitLastX_ = 0.0;
    double orbitLastY_ = 0.0;

    std::unique_ptr<platform::Window> window_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    VkQueue presentQueue_ = VK_NULL_HANDLE;

    // Swapchain / presentation.
    VkSwapchainKHR swapChain_ = VK_NULL_HANDLE;
    std::vector<VkImage> swapChainImages_;
    VkFormat swapChainImageFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D swapChainExtent_{};
    std::vector<VkImageView> swapChainImageViews_;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> swapChainFramebuffers_;

    // Compute path tracer (final off-screen RT & hybrid composite).
    VkDescriptorSetLayout computeSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout computePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline computePipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet computeDescriptorSet_ = VK_NULL_HANDLE;

    // G-buffer raster pass.
    VkFormat gDepthFormat_ = VK_FORMAT_D32_SFLOAT;
    VkRenderPass gbufferRenderPass_ = VK_NULL_HANDLE;
    VkFramebuffer gbufferFramebuffer_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gbufferSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout gbufferPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline gbufferPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet gbufferDescriptorSet_ = VK_NULL_HANDLE;
    VkBuffer gbufferVertexBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory gbufferVertexMemory_ = VK_NULL_HANDLE;
    uint32_t gbufferVertexCount_ = 0;

    // HZB build pass.
    VkDescriptorSetLayout hzbSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout hzbPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline hzbPipeline_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxHzbMips> hzbDescriptorSets_{};

    // GTAO pass.
    VkDescriptorSetLayout gtaoSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout gtaoPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline gtaoPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet gtaoDescriptorSet_ = VK_NULL_HANDLE;

    // Screen-space contact shadows pass.
    VkDescriptorSetLayout contactShadowSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout contactShadowPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline contactShadowPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet contactShadowDescriptorSet_ = VK_NULL_HANDLE;

    // Direct PBR pass.
    VkDescriptorSetLayout pbrDirectSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pbrDirectPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pbrDirectPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet pbrDirectDescriptorSet_ = VK_NULL_HANDLE;

    // SSR pass.
    VkDescriptorSetLayout ssrSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout ssrPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline ssrPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet ssrDescriptorSet_ = VK_NULL_HANDLE;

    // SSGI pass.
    VkDescriptorSetLayout ssgiSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout ssgiPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline ssgiPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet ssgiDescriptorSet_ = VK_NULL_HANDLE;

    // Per-frame camera/projection UBO.
    VkBuffer frameUboBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory frameUboMemory_ = VK_NULL_HANDLE;
    glm::mat4 lastCarTransform_{1.0f};
    uint32_t frameIndex_ = 0;
    bool graphDumped_ = false;

    // Present pass.
    VkDescriptorSetLayout displaySetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout displayPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline displayPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet displayDescriptorSet_ = VK_NULL_HANDLE;
    int32_t manualSrgb_ = 0;

    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;

    // Scene storage buffers (host-visible, uploaded once).
    VkBuffer nodeBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory nodeBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer primBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory primBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer materialBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory materialBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer lightBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory lightBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer atlasTileBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory atlasTileMemory_ = VK_NULL_HANDLE;
    VkImage atlasImage_ = VK_NULL_HANDLE;
    VkDeviceMemory atlasMemory_ = VK_NULL_HANDLE;
    VkImageView atlasImageView_ = VK_NULL_HANDLE;
    VkSampler atlasSampler_ = VK_NULL_HANDLE;

    // OBB compute pass.
    VkDescriptorSetLayout obbSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout obbPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline obbPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet obbDescriptorSet_ = VK_NULL_HANDLE;
    VkBuffer objRangeBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory objRangeMemory_ = VK_NULL_HANDLE;
    VkBuffer obbBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory obbMemory_ = VK_NULL_HANDLE;

    // Screen-sized G-buffer / HZB / screen-space / accumulation resources.
    VkBuffer accumBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory accumBufferMemory_ = VK_NULL_HANDLE;
    VkImage gAlbedoMetalImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gAlbedoMetalMemory_ = VK_NULL_HANDLE;
    VkImageView gAlbedoMetalView_ = VK_NULL_HANDLE;
    VkImage gNormalRoughImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gNormalRoughMemory_ = VK_NULL_HANDLE;
    VkImageView gNormalRoughView_ = VK_NULL_HANDLE;
    VkImage gEmissiveImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gEmissiveMemory_ = VK_NULL_HANDLE;
    VkImageView gEmissiveView_ = VK_NULL_HANDLE;
    VkImage gWorldPosDepthImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gWorldPosDepthMemory_ = VK_NULL_HANDLE;
    VkImageView gWorldPosDepthView_ = VK_NULL_HANDLE;
    VkImage gDepthImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gDepthMemory_ = VK_NULL_HANDLE;
    VkImageView gDepthView_ = VK_NULL_HANDLE;

    VkImage hzbImage_ = VK_NULL_HANDLE;
    VkDeviceMemory hzbMemory_ = VK_NULL_HANDLE;
    VkImageView hzbFullView_ = VK_NULL_HANDLE;
    std::vector<VkImageView> hzbMipViews_;
    uint32_t hzbMipCount_ = 1;

    VkImage gtaoImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gtaoMemory_ = VK_NULL_HANDLE;
    VkImageView gtaoView_ = VK_NULL_HANDLE;
    VkImage contactShadowImage_ = VK_NULL_HANDLE;
    VkDeviceMemory contactShadowMemory_ = VK_NULL_HANDLE;
    VkImageView contactShadowView_ = VK_NULL_HANDLE;
    VkImage directLightImage_ = VK_NULL_HANDLE;
    VkDeviceMemory directLightMemory_ = VK_NULL_HANDLE;
    VkImageView directLightView_ = VK_NULL_HANDLE;
    VkImage ssrImage_ = VK_NULL_HANDLE;
    VkDeviceMemory ssrMemory_ = VK_NULL_HANDLE;
    VkImageView ssrView_ = VK_NULL_HANDLE;
    VkImage ssgiImage_ = VK_NULL_HANDLE;
    VkDeviceMemory ssgiMemory_ = VK_NULL_HANDLE;
    VkImageView ssgiView_ = VK_NULL_HANDLE;

    VkImage outImage_ = VK_NULL_HANDLE;
    VkDeviceMemory outImageMemory_ = VK_NULL_HANDLE;
    VkImageView outImageView_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkSampler pointSampler_ = VK_NULL_HANDLE;

    // Commands and sync.
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> commandBuffers_;
    std::vector<VkSemaphore> imageAvailableSemaphores_;
    std::vector<VkSemaphore> renderFinishedSemaphores_;
    std::vector<VkFence> inFlightFences_;
    std::vector<VkFence> imagesInFlight_;
    uint32_t currentFrame_ = 0;
    uint32_t sampleIndex_ = 0;
    bool framebufferResized_ = false;

    // -------------------------------------------------------------------------
    // Window / instance / device
    // -------------------------------------------------------------------------
    void initWindow() {
        if (!platform::init()) throw std::runtime_error("Failed to initialize platform");
        platform::WindowDesc desc;
        desc.width = static_cast<int>(settings_.width);
        desc.height = static_cast<int>(settings_.height);
        desc.title = "Vulkan LBVH Raytraced Box";
        window_ = platform::createWindow(desc);
        if (!window_) throw std::runtime_error("Failed to create window");

        platform::WindowCallbacks callbacks;
        callbacks.onFramebufferResize = [this](int, int) { framebufferResized_ = true; };
        callbacks.onScroll = [this](double yOffset) {
            orbitDist_ = std::clamp(
                orbitDist_ * std::pow(0.9f, static_cast<float>(yOffset)), 1.5f, 400.0f);
        };
        window_->setCallbacks(std::move(callbacks));
    }

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
        const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
        const char* sev = "INFO";
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) sev = "ERROR";
        else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) sev = "WARNING";
        std::cerr << "[Vulkan " << sev << "] " << data->pMessage << '\n';
        return VK_FALSE;
    }

    bool checkValidationLayerSupport() const {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> available(count);
        vkEnumerateInstanceLayerProperties(&count, available.data());
        for (const char* layer : kValidationLayers) {
            const bool found = std::any_of(available.begin(), available.end(),
                [layer](const VkLayerProperties& p) { return std::strcmp(p.layerName, layer) == 0; });
            if (!found) return false;
        }
        return true;
    }

    void createInstance() {
        if (kEnableValidationLayers && !checkValidationLayerSupport()) {
            throw std::runtime_error("VK_LAYER_KHRONOS_validation requested but not available");
        }
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Vulkan LBVH Raytraced Box";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "vkengine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_0;

        std::vector<const char*> extensions = window_->requiredInstanceExtensions();
        if (kEnableValidationLayers) extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &appInfo;
        info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
        if (kEnableValidationLayers) {
            info.enabledLayerCount = static_cast<uint32_t>(kValidationLayers.size());
            info.ppEnabledLayerNames = kValidationLayers.data();
        }
        VK_CHECK(vkCreateInstance(&info, nullptr, &instance_));
        if (kEnableValidationLayers) {
            std::cout << "Validation layer: VK_LAYER_KHRONOS_validation enabled\n";
        }
    }

    static VkResult createDebugUtilsMessengerEXT(
        VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* info,
        const VkAllocationCallbacks* allocator, VkDebugUtilsMessengerEXT* messenger) {
        auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        return fn ? fn(instance, info, allocator, messenger) : VK_ERROR_EXTENSION_NOT_PRESENT;
    }

    static void destroyDebugUtilsMessengerEXT(
        VkInstance instance, VkDebugUtilsMessengerEXT messenger,
        const VkAllocationCallbacks* allocator) {
        auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (fn) fn(instance, messenger, allocator);
    }

    void setupDebugMessenger() {
        if (!kEnableValidationLayers) return;
        VkDebugUtilsMessengerCreateInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        info.pfnUserCallback = debugCallback;
        VK_CHECK(createDebugUtilsMessengerEXT(instance_, &info, nullptr, &debugMessenger_));
    }

    void createSurface() {
        VK_CHECK(window_->createVulkanSurface(instance_, &surface_));
    }

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device) const {
        QueueFamilyIndices indices;
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
        for (uint32_t i = 0; i < count; ++i) {
            if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) indices.graphicsFamily = i;
            VkBool32 presentSupport = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_, &presentSupport);
            if (presentSupport == VK_TRUE) indices.presentFamily = i;
        }
        return indices;
    }

    bool checkDeviceExtensionSupport(VkPhysicalDevice device) const {
        uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> available(count);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, available.data());
        for (const char* ext : kDeviceExtensions) {
            const bool found = std::any_of(available.begin(), available.end(),
                [ext](const VkExtensionProperties& p) { return std::strcmp(p.extensionName, ext) == 0; });
            if (!found) return false;
        }
        return true;
    }

    SwapChainSupportDetails querySwapChainSupport(VkPhysicalDevice device) const {
        SwapChainSupportDetails details;
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface_, &details.capabilities);
        uint32_t formatCount = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface_, &formatCount, nullptr);
        details.formats.resize(formatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface_, &formatCount, details.formats.data());
        uint32_t modeCount = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface_, &modeCount, nullptr);
        details.presentModes.resize(modeCount);
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface_, &modeCount, details.presentModes.data());
        return details;
    }

    bool isDeviceSuitable(VkPhysicalDevice device) const {
        if (!findQueueFamilies(device).isComplete() || !checkDeviceExtensionSupport(device)) return false;
        const auto support = querySwapChainSupport(device);
        return !support.formats.empty() && !support.presentModes.empty();
    }

    void pickPhysicalDevice() {
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance_, &count, nullptr);
        if (count == 0) throw std::runtime_error("No Vulkan-capable GPU found");
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(instance_, &count, devices.data());

        int bestScore = -1;
        for (VkPhysicalDevice device : devices) {
            if (!isDeviceSuitable(device)) continue;
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(device, &props);
            const int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1000 : 100;
            if (score > bestScore) {
                bestScore = score;
                physicalDevice_ = device;
            }
        }
        if (physicalDevice_ == VK_NULL_HANDLE) {
            throw std::runtime_error("No suitable Vulkan physical device found");
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physicalDevice_, &props);
        std::cout << "Physical device: " << props.deviceName << '\n';
    }

    void createLogicalDevice() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        std::set<uint32_t> uniqueFamilies{indices.graphicsFamily.value(),
                                          indices.presentFamily.value()};
        std::vector<VkDeviceQueueCreateInfo> queueInfos;
        const float priority = 1.0f;
        for (uint32_t family : uniqueFamilies) {
            VkDeviceQueueCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            info.queueFamilyIndex = family;
            info.queueCount = 1;
            info.pQueuePriorities = &priority;
            queueInfos.push_back(info);
        }
        VkPhysicalDeviceFeatures features{};
        VkDeviceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        info.queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size());
        info.pQueueCreateInfos = queueInfos.data();
        info.pEnabledFeatures = &features;
        info.enabledExtensionCount = static_cast<uint32_t>(kDeviceExtensions.size());
        info.ppEnabledExtensionNames = kDeviceExtensions.data();
        if (kEnableValidationLayers) {
            info.enabledLayerCount = static_cast<uint32_t>(kValidationLayers.size());
            info.ppEnabledLayerNames = kValidationLayers.data();
        }
        VK_CHECK(vkCreateDevice(physicalDevice_, &info, nullptr, &device_));
        vkGetDeviceQueue(device_, indices.graphicsFamily.value(), 0, &graphicsQueue_);
        vkGetDeviceQueue(device_, indices.presentFamily.value(), 0, &presentQueue_);
    }

    // -------------------------------------------------------------------------
    // Swapchain / render pass / framebuffers
    // -------------------------------------------------------------------------
    VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) const {
        for (const auto& f : formats) {
            if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
                f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return f;
        }
        for (const auto& f : formats) {
            const bool isSrgb = (f.format == VK_FORMAT_R8G8B8A8_SRGB ||
                                 f.format == VK_FORMAT_A8B8G8R8_SRGB_PACK32);
            if (isSrgb && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return f;
        }
        return formats[0];
    }

    VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& modes) const {
        if (settings_.preferMailbox) {
            for (VkPresentModeKHR mode : modes) {
                if (mode == VK_PRESENT_MODE_MAILBOX_KHR) return mode;
            }
        }
        for (VkPresentModeKHR mode : modes) {
            if (mode == VK_PRESENT_MODE_FIFO_KHR) return mode;
        }
        return modes.empty() ? VK_PRESENT_MODE_FIFO_KHR : modes[0];
    }

    VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }
        const platform::FramebufferSize fb = window_->framebufferSize();
        VkExtent2D extent{static_cast<uint32_t>(fb.width), static_cast<uint32_t>(fb.height)};
        extent.width = std::clamp(extent.width, capabilities.minImageExtent.width,
                                  capabilities.maxImageExtent.width);
        extent.height = std::clamp(extent.height, capabilities.minImageExtent.height,
                                   capabilities.maxImageExtent.height);
        return extent;
    }

    void createSwapChain() {
        const auto support = querySwapChainSupport(physicalDevice_);
        const VkSurfaceFormatKHR format = chooseSwapSurfaceFormat(support.formats);
        const VkPresentModeKHR presentMode = chooseSwapPresentMode(support.presentModes);
        swapChainExtent_ = chooseSwapExtent(support.capabilities);
        swapChainImageFormat_ = format.format;
        manualSrgb_ = (format.format == VK_FORMAT_B8G8R8A8_SRGB ||
                       format.format == VK_FORMAT_R8G8B8A8_SRGB ||
                       format.format == VK_FORMAT_A8B8G8R8_SRGB_PACK32) ? 0 : 1;

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0 &&
            imageCount > support.capabilities.maxImageCount) {
            imageCount = support.capabilities.maxImageCount;
        }

        VkSwapchainCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        info.surface = surface_;
        info.minImageCount = imageCount;
        info.imageFormat = format.format;
        info.imageColorSpace = format.colorSpace;
        info.imageExtent = swapChainExtent_;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        const uint32_t queueFamilies[] = {indices.graphicsFamily.value(),
                                          indices.presentFamily.value()};
        if (indices.graphicsFamily != indices.presentFamily) {
            info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = 2;
            info.pQueueFamilyIndices = queueFamilies;
        } else {
            info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }
        info.preTransform = support.capabilities.currentTransform;
        info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        info.presentMode = presentMode;
        info.clipped = VK_TRUE;
        info.oldSwapchain = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSwapchainKHR(device_, &info, nullptr, &swapChain_));

        vkGetSwapchainImagesKHR(device_, swapChain_, &imageCount, nullptr);
        swapChainImages_.resize(imageCount);
        vkGetSwapchainImagesKHR(device_, swapChain_, &imageCount, swapChainImages_.data());
    }

    void createImageViews() {
        swapChainImageViews_.resize(swapChainImages_.size());
        for (size_t i = 0; i < swapChainImages_.size(); ++i) {
            VkImageViewCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            info.image = swapChainImages_[i];
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = swapChainImageFormat_;
            info.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(device_, &info, nullptr, &swapChainImageViews_[i]));
        }
    }

    void createRenderPass() {
        VkAttachmentDescription colorAttachment{};
        colorAttachment.format = swapChainImageFormat_;
        colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.srcAccessMask = 0;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        info.attachmentCount = 1;
        info.pAttachments = &colorAttachment;
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        info.dependencyCount = 1;
        info.pDependencies = &dependency;
        VK_CHECK(vkCreateRenderPass(device_, &info, nullptr, &renderPass_));
    }

    void createFramebuffers() {
        swapChainFramebuffers_.resize(swapChainImageViews_.size());
        for (size_t i = 0; i < swapChainImageViews_.size(); ++i) {
            VkFramebufferCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            info.renderPass = renderPass_;
            info.attachmentCount = 1;
            info.pAttachments = &swapChainImageViews_[i];
            info.width = swapChainExtent_.width;
            info.height = swapChainExtent_.height;
            info.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device_, &info, nullptr, &swapChainFramebuffers_[i]));
        }
    }

    // -------------------------------------------------------------------------
    // Buffers / images helpers
    // -------------------------------------------------------------------------
    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const {
        VkPhysicalDeviceMemoryProperties memProps{};
        vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps);
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeFilter & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }
        throw std::runtime_error("No suitable Vulkan memory type found");
    }

    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags properties, VkBuffer& buffer,
                      VkDeviceMemory& memory) const {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device_, &info, nullptr, &buffer));

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device_, buffer, &requirements);
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits, properties);
        VK_CHECK(vkAllocateMemory(device_, &allocInfo, nullptr, &memory));
        VK_CHECK(vkBindBufferMemory(device_, buffer, memory, 0));
    }

    template <typename T>
    void createHostStorageBuffer(const std::vector<T>& data, VkBuffer& buffer,
                                 VkDeviceMemory& memory) const {
        const VkDeviceSize size = std::max<VkDeviceSize>(sizeof(T) * data.size(), 16);
        createBuffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     buffer, memory);
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(device_, memory, 0, size, 0, &mapped));
        std::memcpy(mapped, data.data(), sizeof(T) * data.size());
        vkUnmapMemory(device_, memory);
    }

    void createImage(uint32_t width, uint32_t height, VkFormat format,
                     VkImageUsageFlags usage, VkImage& image, VkDeviceMemory& memory,
                     uint32_t mipLevels = 1) const {
        VkImageCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent = {width, height, 1};
        info.mipLevels = mipLevels;
        info.arrayLayers = 1;
        info.format = format;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        info.usage = usage;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateImage(device_, &info, nullptr, &image));

        VkMemoryRequirements requirements{};
        vkGetImageMemoryRequirements(device_, image, &requirements);
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits,
                                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device_, &allocInfo, nullptr, &memory));
        VK_CHECK(vkBindImageMemory(device_, image, memory, 0));
    }

    VkFormat findDepthFormat() const {
        for (VkFormat fmt : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT,
                             VK_FORMAT_D24_UNORM_S8_UINT}) {
            VkFormatProperties props{};
            vkGetPhysicalDeviceFormatProperties(physicalDevice_, fmt, &props);
            if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
                return fmt;
            }
        }
        throw std::runtime_error("No supported depth attachment format found");
    }

    void createGbufferRenderPass() {
        gDepthFormat_ = findDepthFormat();

        std::array<VkAttachmentDescription, 5> attachments{};
        const std::array<VkFormat, 4> colorFormats{
            VK_FORMAT_R16G16B16A16_SFLOAT, // gAlbedoMetal
            VK_FORMAT_R16G16B16A16_SFLOAT, // gNormalRough
            VK_FORMAT_R16G16B16A16_SFLOAT, // gEmissive
            VK_FORMAT_R32G32B32A32_SFLOAT, // gWorldPosDepth
        };
        for (size_t i = 0; i < 4; ++i) {
            attachments[i].format = colorFormats[i];
            attachments[i].samples = VK_SAMPLE_COUNT_1_BIT;
            attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachments[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            attachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            attachments[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            attachments[i].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        attachments[4].format = gDepthFormat_;
        attachments[4].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[4].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[4].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[4].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[4].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[4].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[4].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        std::array<VkAttachmentReference, 4> colorRefs{};
        for (uint32_t i = 0; i < 4; ++i) {
            colorRefs[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        }
        VkAttachmentReference depthRef{4, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = static_cast<uint32_t>(colorRefs.size());
        subpass.pColorAttachments = colorRefs.data();
        subpass.pDepthStencilAttachment = &depthRef;

        std::array<VkSubpassDependency, 2> deps{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass = 0;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        info.attachmentCount = static_cast<uint32_t>(attachments.size());
        info.pAttachments = attachments.data();
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        info.dependencyCount = static_cast<uint32_t>(deps.size());
        info.pDependencies = deps.data();
        VK_CHECK(vkCreateRenderPass(device_, &info, nullptr, &gbufferRenderPass_));
    }

    // -------------------------------------------------------------------------
    // Descriptor layouts and pipelines
    // -------------------------------------------------------------------------
    void createGbufferDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &gbufferSetLayout_));
    }

    void createHzbDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &hzbSetLayout_));
    }

    void createGtaoDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 6> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &gtaoSetLayout_));
    }

    void createContactShadowDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &contactShadowSetLayout_));
    }

    void createPbrDirectDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &pbrDirectSetLayout_));
    }

    void createSsrDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &ssrSetLayout_));
    }

    void createSsgiDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &ssgiSetLayout_));
    }

    void createComputeDescriptorSetLayout() {
        std::array<VkDescriptorSetLayoutBinding, 18> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        // Binding 4 is the output storage image.
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        // Binding 6 is the packed material texture atlas sampler.
        bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        // Binding 8 is the shared FrameUbo.
        bindings[8].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        // Bindings 9..17 are G-buffer + screen-space pass outputs.
        for (uint32_t i = 9; i <= 17; ++i) {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        }

        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &computeSetLayout_));
    }

    void createObbDescriptorSetLayout() {
        // binding 0: prims, 1: object ranges, 2: output OBBs
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &obbSetLayout_));
    }

    void createDisplayDescriptorSetLayout() {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = 1;
        info.pBindings = &binding;
        VK_CHECK(vkCreateDescriptorSetLayout(device_, &info, nullptr, &displaySetLayout_));
    }

    VkShaderModule createShaderModule(const std::vector<char>& code) const {
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size();
        info.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule module = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(device_, &info, nullptr, &module));
        return module;
    }

    void createSimpleComputePipeline(const std::string& spvName,
                                     VkDescriptorSetLayout setLayout,
                                     uint32_t pushSize,
                                     VkPipelineLayout& outLayout,
                                     VkPipeline& outPipeline) {
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &setLayout;
        VkPushConstantRange range{};
        if (pushSize > 0) {
            range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            range.offset = 0;
            range.size = pushSize;
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &range;
        }
        VK_CHECK(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &outLayout));

        const auto code = readFile(std::string(SHADER_BINARY_DIR) + "/" + spvName);
        VkShaderModule module = createShaderModule(code);

        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = outLayout;
        VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                          &outPipeline));
        vkDestroyShaderModule(device_, module, nullptr);
    }

    void createGbufferPipeline() {
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &gbufferSetLayout_;
        VK_CHECK(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &gbufferPipelineLayout_));

        const auto vertCode = readFile(std::string(SHADER_BINARY_DIR) + "/gbuffer.vert.spv");
        const auto fragCode = readFile(std::string(SHADER_BINARY_DIR) + "/gbuffer.frag.spv");
        VkShaderModule vertModule = createShaderModule(vertCode);
        VkShaderModule fragModule = createShaderModule(fragCode);

        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertModule;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragModule;
        stages[1].pName = "main";

        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(GbufferVertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        std::array<VkVertexInputAttributeDescription, 5> attrs{};
        attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GbufferVertex, pos)};
        attrs[1] = {1, 0, VK_FORMAT_R32_SFLOAT, offsetof(GbufferVertex, u)};
        attrs[2] = {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GbufferVertex, normal)};
        attrs[3] = {3, 0, VK_FORMAT_R32_SFLOAT, offsetof(GbufferVertex, v)};
        attrs[4] = {4, 0, VK_FORMAT_R32_UINT, offsetof(GbufferVertex, matIndex)};

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size());
        vertexInput.pVertexAttributeDescriptions = attrs.data();

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        const std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT,
                                                           VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
        dynamicState.pDynamicStates = dynamicStates.data();

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE; // matches two-sided raytrace.comp
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depthStencil{};
        depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depthStencil.depthTestEnable = VK_TRUE;
        depthStencil.depthWriteEnable = VK_TRUE;
        depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

        std::array<VkPipelineColorBlendAttachmentState, 4> blendAttachments{};
        for (auto& ba : blendAttachments) {
            ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            ba.blendEnable = VK_FALSE;
        }
        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.attachmentCount = static_cast<uint32_t>(blendAttachments.size());
        colorBlending.pAttachments = blendAttachments.data();

        VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.stageCount = static_cast<uint32_t>(stages.size());
        info.pStages = stages.data();
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewportState;
        info.pRasterizationState = &rasterizer;
        info.pMultisampleState = &multisampling;
        info.pDepthStencilState = &depthStencil;
        info.pColorBlendState = &colorBlending;
        info.pDynamicState = &dynamicState;
        info.layout = gbufferPipelineLayout_;
        info.renderPass = gbufferRenderPass_;
        info.subpass = 0;
        VK_CHECK(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                           &gbufferPipeline_));

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, vertModule, nullptr);
    }

    void createScreenSpacePipelines() {
        createSimpleComputePipeline("hzb.comp.spv", hzbSetLayout_,
                                    sizeof(HzbPushConstants),
                                    hzbPipelineLayout_, hzbPipeline_);
        createSimpleComputePipeline("gtao.comp.spv", gtaoSetLayout_, 0,
                                    gtaoPipelineLayout_, gtaoPipeline_);
        createSimpleComputePipeline("contact_shadows.comp.spv", contactShadowSetLayout_, 0,
                                    contactShadowPipelineLayout_, contactShadowPipeline_);
        createSimpleComputePipeline("pbr_direct.comp.spv", pbrDirectSetLayout_, 0,
                                    pbrDirectPipelineLayout_, pbrDirectPipeline_);
        createSimpleComputePipeline("ssr.comp.spv", ssrSetLayout_, 0,
                                    ssrPipelineLayout_, ssrPipeline_);
        createSimpleComputePipeline("ssgi.comp.spv", ssgiSetLayout_, 0,
                                    ssgiPipelineLayout_, ssgiPipeline_);
    }

    void createComputePipeline() {
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &computeSetLayout_;
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(PushConstants);
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &computePipelineLayout_));

        const auto code = readFile(std::string(SHADER_BINARY_DIR) + "/raytrace.comp.spv");
        VkShaderModule module = createShaderModule(code);

        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = computePipelineLayout_;
        VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                          &computePipeline_));
        vkDestroyShaderModule(device_, module, nullptr);
    }

    void createObbPipeline() {
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &obbSetLayout_;
        VK_CHECK(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &obbPipelineLayout_));

        const auto code = readFile(std::string(SHADER_BINARY_DIR) + "/obb.comp.spv");
        VkShaderModule module = createShaderModule(code);

        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = obbPipelineLayout_;
        VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                          &obbPipeline_));
        vkDestroyShaderModule(device_, module, nullptr);
    }

    void createDisplayPipeline() {
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        if (displayPipelineLayout_ == VK_NULL_HANDLE) {
            layoutInfo.setLayoutCount = 1;
            layoutInfo.pSetLayouts = &displaySetLayout_;
            VK_CHECK(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &displayPipelineLayout_));
        }

        const auto vertCode = readFile(std::string(SHADER_BINARY_DIR) + "/fullscreen.vert.spv");
        const auto fragCode = readFile(std::string(SHADER_BINARY_DIR) + "/display.frag.spv");
        VkShaderModule vertModule = createShaderModule(vertCode);
        VkShaderModule fragModule = createShaderModule(fragCode);

        VkPipelineShaderStageCreateInfo vertStage{};
        vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        vertStage.module = vertModule;
        vertStage.pName = "main";

        VkPipelineShaderStageCreateInfo fragStage{};
        fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragStage.module = fragModule;
        fragStage.pName = "main";

        VkSpecializationMapEntry entry{};
        entry.constantID = 0;
        entry.offset = 0;
        entry.size = sizeof(manualSrgb_);
        VkSpecializationInfo specInfo{};
        specInfo.mapEntryCount = 1;
        specInfo.pMapEntries = &entry;
        specInfo.dataSize = sizeof(manualSrgb_);
        specInfo.pData = &manualSrgb_;
        fragStage.pSpecializationInfo = &specInfo;

        const std::array<VkPipelineShaderStageCreateInfo, 2> stages{vertStage, fragStage};

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        inputAssembly.primitiveRestartEnable = VK_FALSE;

        const std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT,
                                                           VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
        dynamicState.pDynamicStates = dynamicStates.data();

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState blendAttachment{};
        blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        blendAttachment.blendEnable = VK_FALSE;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &blendAttachment;

        VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.stageCount = static_cast<uint32_t>(stages.size());
        info.pStages = stages.data();
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewportState;
        info.pRasterizationState = &rasterizer;
        info.pMultisampleState = &multisampling;
        info.pColorBlendState = &colorBlending;
        info.pDynamicState = &dynamicState;
        info.layout = displayPipelineLayout_;
        info.renderPass = renderPass_;
        info.subpass = 0;
        VK_CHECK(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                           &displayPipeline_));

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, vertModule, nullptr);
    }

    // -------------------------------------------------------------------------
    // Scene buffers, screen-sized resources, descriptors
    // -------------------------------------------------------------------------
    void createSceneBuffers() {
        scene_ = buildScene(sceneKind_, modelPath_);
        sceneLocalPrims_ = scene_.primitives;
        if (sceneKind_ == SceneKind::CornellCar) {
            // Object index matches the object id used while building the scene.
            for (uint32_t i = 0; i < scene_.objects.size(); ++i) {
                if (scene_.objects[i].name.rfind("Lamborghini", 0) == 0) {
                    carObjectIds_.push_back(i);
                }
            }
            if (!carObjectIds_.empty()) {
                physicsEnabled_ =
                    physics_.init(sceneLocalPrims_, scene_.objects, carObjectIds_);
                if (!physicsEnabled_) std::cerr << "Car physics disabled\n";
            }
        }
        camPos_ = scene_.camPos;
        camTarget_ = scene_.camTarget;
        initOrbitFromCamera();
        std::cout << "LBVH: " << scene_.primitives.size() << " primitives, "
                  << scene_.nodes.size() << " nodes, "
                  << scene_.objects.size() << " objects\n";
        createHostStorageBuffer(scene_.nodes, nodeBuffer_, nodeBufferMemory_);
        createHostStorageBuffer(scene_.primitives, primBuffer_, primBufferMemory_);
        createHostStorageBuffer(scene_.materials, materialBuffer_, materialBufferMemory_);
        std::vector<GpuLight> lights{scene_.light};
        createHostStorageBuffer(lights, lightBuffer_, lightBufferMemory_);
        createHostStorageBuffer(scene_.atlasTiles, atlasTileBuffer_, atlasTileMemory_);

        // Build raster G-buffer vertex buffer from scene primitives (triangles + tessellated spheres).
        const std::vector<GbufferVertex> gbufVerts = buildGbufferVertices(scene_.primitives);
        gbufferVertexCount_ = static_cast<uint32_t>(gbufVerts.size());
        {
            const VkDeviceSize vbSize =
                std::max<VkDeviceSize>(sizeof(GbufferVertex) * gbufVerts.size(), 16);
            createBuffer(vbSize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         gbufferVertexBuffer_, gbufferVertexMemory_);
            void* mapped = nullptr;
            VK_CHECK(vkMapMemory(device_, gbufferVertexMemory_, 0, vbSize, 0, &mapped));
            std::memcpy(mapped, gbufVerts.data(), sizeof(GbufferVertex) * gbufVerts.size());
            vkUnmapMemory(device_, gbufferVertexMemory_);
        }

        // Per-frame uniform buffer (camera/projection/HZB parameters).
        createBuffer(sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     frameUboBuffer_, frameUboMemory_);

        uploadAtlas();

        // Per-object primitive ranges and OBB output buffer for obb.comp.
        std::vector<glm::uvec4> ranges;
        ranges.reserve(scene_.objects.size());
        for (const auto& obj : scene_.objects) {
            ranges.push_back(glm::uvec4(obj.firstPrim, obj.primCount, 0u, 0u));
        }
        createHostStorageBuffer(ranges, objRangeBuffer_, objRangeMemory_);
        createBuffer(std::max<VkDeviceSize>(sizeof(Obb) * scene_.objects.size(), 16),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     obbBuffer_, obbMemory_);

        // Allocate and bind the OBB descriptor set.
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPool_;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &obbSetLayout_;
        VK_CHECK(vkAllocateDescriptorSets(device_, &allocInfo, &obbDescriptorSet_));

        const VkDescriptorBufferInfo primInfo{primBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo rangeInfo{objRangeBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo obbInfo{obbBuffer_, 0, VK_WHOLE_SIZE};
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = obbDescriptorSet_;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        writes[0].pBufferInfo = &primInfo;
        writes[1].pBufferInfo = &rangeInfo;
        writes[2].pBufferInfo = &obbInfo;
        vkUpdateDescriptorSets(device_, 3, writes.data(), 0, nullptr);

        computeObbs();
    }

    void uploadAtlas() {
        const AtlasImage& img = scene_.atlasImages[0];
        const VkDeviceSize size = std::max<VkDeviceSize>(img.rgba.size(), 4);

        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     staging, stagingMemory);
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(device_, stagingMemory, 0, size, 0, &mapped));
        std::memcpy(mapped, img.rgba.data(), img.rgba.size());
        vkUnmapMemory(device_, stagingMemory);

        createImage(img.width, img.height, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    atlasImage_, atlasMemory_);
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = atlasImage_;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device_, &viewInfo, nullptr, &atlasImageView_));

        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(device_, &samplerInfo, nullptr, &atlasSampler_));

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool_;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device_, &allocInfo, &cmd));
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

        VkImageMemoryBarrier toTransfer{};
        toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransfer.image = atlasImage_;
        toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        toTransfer.srcAccessMask = 0;
        toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &toTransfer);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {static_cast<uint32_t>(img.width),
                              static_cast<uint32_t>(img.height), 1};
        vkCmdCopyBufferToImage(cmd, staging, atlasImage_,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier toShader{};
        toShader.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toShader.image = atlasImage_;
        toShader.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &toShader);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(graphicsQueue_));
        vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);
        vkDestroyBuffer(device_, staging, nullptr);
        vkFreeMemory(device_, stagingMemory, nullptr);
    }

    void computeObbs() {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool_;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device_, &allocInfo, &cmd));
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

        VkBufferMemoryBarrier preBarrier{};
        preBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        preBarrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        preBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        preBarrier.buffer = obbBuffer_;
        preBarrier.offset = 0;
        preBarrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                             1, &preBarrier, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, obbPipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, obbPipelineLayout_,
                                0, 1, &obbDescriptorSet_, 0, nullptr);
        vkCmdDispatch(cmd, static_cast<uint32_t>(scene_.objects.size()), 1, 1);

        VkBufferMemoryBarrier postBarrier = preBarrier;
        postBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        postBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr,
                             1, &postBarrier, 0, nullptr);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(graphicsQueue_));
        vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);

        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(device_, obbMemory_, 0, VK_WHOLE_SIZE, 0, &mapped));
        const Obb* obbs = static_cast<const Obb*>(mapped);
        std::cout << "OBBs (computed by obb.comp):\n";
        for (size_t i = 0; i < scene_.objects.size(); ++i) {
            const Obb& o = obbs[i];
            std::cout << "  " << scene_.objects[i].name
                      << " (" << scene_.objects[i].primCount << " prims)"
                      << " center=(" << o.center.x << ", " << o.center.y << ", " << o.center.z << ")"
                      << " extents=(" << o.halfExtents.x << ", " << o.halfExtents.y << ", "
                      << o.halfExtents.z << ")\n";
        }
        vkUnmapMemory(device_, obbMemory_);
    }

    void createStorageColorImage(uint32_t w, uint32_t h, VkImage& image,
                                 VkDeviceMemory& memory, VkImageView& view) const {
        createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    image, memory);
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device_, &viewInfo, nullptr, &view));
    }

    void createAttachmentImage(uint32_t w, uint32_t h, VkFormat format,
                               VkImageUsageFlags usage, VkImageAspectFlags aspect,
                               VkImage& image, VkDeviceMemory& memory,
                               VkImageView& view) const {
        createImage(w, h, format, usage, image, memory);
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = {aspect, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device_, &viewInfo, nullptr, &view));
    }

    void createSwapchainResources() {
        const uint32_t w = swapChainExtent_.width;
        const uint32_t h = swapChainExtent_.height;

        VkFormatProperties formatProps{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice_, VK_FORMAT_R16G16B16A16_SFLOAT,
                                            &formatProps);
        const VkFormatFeatureFlags needed =
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((formatProps.optimalTilingFeatures & needed) != needed) {
            throw std::runtime_error(
                "VK_FORMAT_R16G16B16A16_SFLOAT storage/sampled image not supported");
        }

        VkFormatProperties hzbProps{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice_, VK_FORMAT_R32_SFLOAT, &hzbProps);
        if ((hzbProps.optimalTilingFeatures & needed) != needed) {
            throw std::runtime_error("VK_FORMAT_R32_SFLOAT storage/sampled image not supported");
        }

        // G-buffer render targets + depth attachment.
        const VkImageUsageFlags colorAttUsage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        createAttachmentImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, colorAttUsage,
                              VK_IMAGE_ASPECT_COLOR_BIT, gAlbedoMetalImage_,
                              gAlbedoMetalMemory_, gAlbedoMetalView_);
        createAttachmentImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, colorAttUsage,
                              VK_IMAGE_ASPECT_COLOR_BIT, gNormalRoughImage_,
                              gNormalRoughMemory_, gNormalRoughView_);
        createAttachmentImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, colorAttUsage,
                              VK_IMAGE_ASPECT_COLOR_BIT, gEmissiveImage_,
                              gEmissiveMemory_, gEmissiveView_);
        createAttachmentImage(w, h, VK_FORMAT_R32G32B32A32_SFLOAT, colorAttUsage,
                              VK_IMAGE_ASPECT_COLOR_BIT, gWorldPosDepthImage_,
                              gWorldPosDepthMemory_, gWorldPosDepthView_);
        createAttachmentImage(w, h, gDepthFormat_,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                              VK_IMAGE_ASPECT_DEPTH_BIT, gDepthImage_,
                              gDepthMemory_, gDepthView_);

        // G-buffer framebuffer.
        const std::array<VkImageView, 5> gbufAttachments{
            gAlbedoMetalView_, gNormalRoughView_, gEmissiveView_,
            gWorldPosDepthView_, gDepthView_};
        VkFramebufferCreateInfo fbInfo{};
        fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbInfo.renderPass = gbufferRenderPass_;
        fbInfo.attachmentCount = static_cast<uint32_t>(gbufAttachments.size());
        fbInfo.pAttachments = gbufAttachments.data();
        fbInfo.width = w;
        fbInfo.height = h;
        fbInfo.layers = 1;
        VK_CHECK(vkCreateFramebuffer(device_, &fbInfo, nullptr, &gbufferFramebuffer_));

        // Linear min-Z HZB pyramid (R32_SFLOAT).
        hzbMipCount_ = calcMipCount(w, h);
        createImage(w, h, VK_FORMAT_R32_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    hzbImage_, hzbMemory_, hzbMipCount_);
        VkImageViewCreateInfo fullViewInfo{};
        fullViewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        fullViewInfo.image = hzbImage_;
        fullViewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        fullViewInfo.format = VK_FORMAT_R32_SFLOAT;
        fullViewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, hzbMipCount_, 0, 1};
        VK_CHECK(vkCreateImageView(device_, &fullViewInfo, nullptr, &hzbFullView_));

        hzbMipViews_.resize(hzbMipCount_);
        for (uint32_t mip = 0; mip < hzbMipCount_; ++mip) {
            VkImageViewCreateInfo mv{};
            mv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            mv.image = hzbImage_;
            mv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            mv.format = VK_FORMAT_R32_SFLOAT;
            mv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1};
            VK_CHECK(vkCreateImageView(device_, &mv, nullptr, &hzbMipViews_[mip]));
        }

        // Screen-space pass images (GTAO, contact shadows, direct PBR, SSR, SSGI).
        createStorageColorImage(w, h, gtaoImage_, gtaoMemory_, gtaoView_);
        createStorageColorImage(w, h, contactShadowImage_, contactShadowMemory_,
                                contactShadowView_);
        createStorageColorImage(w, h, directLightImage_, directLightMemory_,
                                directLightView_);
        createStorageColorImage(w, h, ssrImage_, ssrMemory_, ssrView_);
        createStorageColorImage(w, h, ssgiImage_, ssgiMemory_, ssgiView_);

        // outImage_: raw accumulated average color (shown directly without blurring).
        createStorageColorImage(w, h, outImage_, outImageMemory_, outImageView_);

        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.maxAnisotropy = 1.0f;
        VK_CHECK(vkCreateSampler(device_, &samplerInfo, nullptr, &sampler_));

        VkSamplerCreateInfo pointInfo{};
        pointInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        pointInfo.magFilter = VK_FILTER_NEAREST;
        pointInfo.minFilter = VK_FILTER_NEAREST;
        pointInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        pointInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        pointInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        pointInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        pointInfo.maxLod = VK_LOD_CLAMP_NONE;
        VK_CHECK(vkCreateSampler(device_, &pointInfo, nullptr, &pointSampler_));

        // Progressive accumulation buffer (linear RGB sums).
        createBuffer(static_cast<VkDeviceSize>(w) * h * sizeof(float) * 4,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, accumBuffer_, accumBufferMemory_);

        createDisplayPipeline();

        if (computeDescriptorSet_ == VK_NULL_HANDLE) {
            std::vector<VkDescriptorSetLayout> layouts;
            layouts.push_back(gbufferSetLayout_);
            for (uint32_t i = 0; i < kMaxHzbMips; ++i) layouts.push_back(hzbSetLayout_);
            layouts.push_back(gtaoSetLayout_);
            layouts.push_back(contactShadowSetLayout_);
            layouts.push_back(pbrDirectSetLayout_);
            layouts.push_back(ssrSetLayout_);
            layouts.push_back(ssgiSetLayout_);
            layouts.push_back(computeSetLayout_);
            layouts.push_back(displaySetLayout_);

            VkDescriptorSetAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocInfo.descriptorPool = descriptorPool_;
            allocInfo.descriptorSetCount = static_cast<uint32_t>(layouts.size());
            allocInfo.pSetLayouts = layouts.data();
            std::vector<VkDescriptorSet> sets(layouts.size(), VK_NULL_HANDLE);
            VK_CHECK(vkAllocateDescriptorSets(device_, &allocInfo, sets.data()));
            size_t cursor = 0;
            gbufferDescriptorSet_ = sets[cursor++];
            for (uint32_t i = 0; i < kMaxHzbMips; ++i) hzbDescriptorSets_[i] = sets[cursor++];
            gtaoDescriptorSet_ = sets[cursor++];
            contactShadowDescriptorSet_ = sets[cursor++];
            pbrDirectDescriptorSet_ = sets[cursor++];
            ssrDescriptorSet_ = sets[cursor++];
            ssgiDescriptorSet_ = sets[cursor++];
            computeDescriptorSet_ = sets[cursor++];
            displayDescriptorSet_ = sets[cursor++];
        }

        updateDescriptors();
    }

    void createDescriptorPool() {
        const std::array<VkDescriptorPoolSize, 4> poolSizes{{
            // G-buffer, GTAO, contact, pbrDirect, SSR, SSGI, raytrace.
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8},
            // 6 raytrace + 3 OBB + 2 G-buffer + 1 contact + 1 pbrDirect.
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
            // 1 raytrace + 5 screen-space + 2*kMaxHzbMips.
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16 + 2 * kMaxHzbMips},
            // atlas + G-buffer/HZB/SS reads across all passes + display.
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 48 + kMaxHzbMips},
        }};
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 12 + kMaxHzbMips;
        poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();
        VK_CHECK(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_));
    }

    void updateDescriptors() {
        const VkDescriptorBufferInfo uboInfo{frameUboBuffer_, 0, sizeof(FrameUbo)};
        const VkDescriptorBufferInfo nodeInfo{nodeBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo primInfo{primBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo materialInfo{materialBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo accumInfo{accumBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo lightInfo{lightBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo tileInfo{atlasTileBuffer_, 0, VK_WHOLE_SIZE};
        const VkDescriptorImageInfo atlasInfo{atlasSampler_, atlasImageView_,
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        const VkDescriptorImageInfo gAlbedoMetalInfo{pointSampler_, gAlbedoMetalView_,
                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo gNormalRoughInfo{pointSampler_, gNormalRoughView_,
                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo gEmissiveInfo{pointSampler_, gEmissiveView_,
                                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo gWorldDepthInfo{pointSampler_, gWorldPosDepthView_,
                                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo hzbReadInfo{pointSampler_, hzbFullView_,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo gtaoReadInfo{pointSampler_, gtaoView_,
                                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo contactReadInfo{pointSampler_, contactShadowView_,
                                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo directPointInfo{pointSampler_, directLightView_,
                                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo directLinearInfo{sampler_, directLightView_,
                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo ssrReadInfo{pointSampler_, ssrView_,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo ssgiReadInfo{pointSampler_, ssgiView_,
                                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        const VkDescriptorImageInfo gtaoWriteInfo{VK_NULL_HANDLE, gtaoView_,
                                                  VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo contactWriteInfo{VK_NULL_HANDLE, contactShadowView_,
                                                     VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo directWriteInfo{VK_NULL_HANDLE, directLightView_,
                                                    VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo ssrWriteInfo{VK_NULL_HANDLE, ssrView_,
                                                 VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo ssgiWriteInfo{VK_NULL_HANDLE, ssgiView_,
                                                  VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo rawStorageInfo{VK_NULL_HANDLE, outImageView_,
                                                   VK_IMAGE_LAYOUT_GENERAL};

        auto makeWrite = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type) {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = type;
            return w;
        };

        // G-buffer descriptor set.
        {
            std::array<VkWriteDescriptorSet, 4> gw{};
            gw[0] = makeWrite(gbufferDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            gw[0].pBufferInfo = &uboInfo;
            gw[1] = makeWrite(gbufferDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            gw[1].pBufferInfo = &materialInfo;
            gw[2] = makeWrite(gbufferDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            gw[2].pImageInfo = &atlasInfo;
            gw[3] = makeWrite(gbufferDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            gw[3].pBufferInfo = &tileInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(gw.size()), gw.data(), 0,
                                   nullptr);
        }

        // HZB mip build sets (avoid binding the same mip as both read and write).
        for (uint32_t mip = 0; mip < hzbMipCount_; ++mip) {
            const uint32_t srcMip = (mip == 0u) ? (hzbMipCount_ > 1u ? 1u : 0u) : (mip - 1u);
            const VkDescriptorImageInfo inMipInfo{VK_NULL_HANDLE, hzbMipViews_[srcMip],
                                                  VK_IMAGE_LAYOUT_GENERAL};
            const VkDescriptorImageInfo outMipInfo{VK_NULL_HANDLE, hzbMipViews_[mip],
                                                   VK_IMAGE_LAYOUT_GENERAL};
            std::array<VkWriteDescriptorSet, 3> hw{};
            hw[0] = makeWrite(hzbDescriptorSets_[mip], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            hw[0].pImageInfo = &gWorldDepthInfo;
            hw[1] = makeWrite(hzbDescriptorSets_[mip], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            hw[1].pImageInfo = &inMipInfo;
            hw[2] = makeWrite(hzbDescriptorSets_[mip], 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            hw[2].pImageInfo = &outMipInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(hw.size()), hw.data(), 0,
                                   nullptr);
        }

        // GTAO descriptor set.
        {
            std::array<VkWriteDescriptorSet, 6> w{};
            w[0] = makeWrite(gtaoDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            w[0].pBufferInfo = &uboInfo;
            w[1] = makeWrite(gtaoDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[1].pImageInfo = &gNormalRoughInfo;
            w[2] = makeWrite(gtaoDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[2].pImageInfo = &gWorldDepthInfo;
            w[3] = makeWrite(gtaoDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[3].pImageInfo = &gEmissiveInfo;
            w[4] = makeWrite(gtaoDescriptorSet_, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[4].pImageInfo = &hzbReadInfo;
            w[5] = makeWrite(gtaoDescriptorSet_, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            w[5].pImageInfo = &gtaoWriteInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        // Contact shadows descriptor set.
        {
            std::array<VkWriteDescriptorSet, 7> w{};
            w[0] = makeWrite(contactShadowDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            w[0].pBufferInfo = &uboInfo;
            w[1] = makeWrite(contactShadowDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            w[1].pBufferInfo = &lightInfo;
            w[2] = makeWrite(contactShadowDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[2].pImageInfo = &gNormalRoughInfo;
            w[3] = makeWrite(contactShadowDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[3].pImageInfo = &gWorldDepthInfo;
            w[4] = makeWrite(contactShadowDescriptorSet_, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[4].pImageInfo = &gEmissiveInfo;
            w[5] = makeWrite(contactShadowDescriptorSet_, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[5].pImageInfo = &hzbReadInfo;
            w[6] = makeWrite(contactShadowDescriptorSet_, 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            w[6].pImageInfo = &contactWriteInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        // Direct PBR descriptor set.
        {
            std::array<VkWriteDescriptorSet, 8> w{};
            w[0] = makeWrite(pbrDirectDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            w[0].pBufferInfo = &uboInfo;
            w[1] = makeWrite(pbrDirectDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            w[1].pBufferInfo = &lightInfo;
            w[2] = makeWrite(pbrDirectDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[2].pImageInfo = &gAlbedoMetalInfo;
            w[3] = makeWrite(pbrDirectDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[3].pImageInfo = &gNormalRoughInfo;
            w[4] = makeWrite(pbrDirectDescriptorSet_, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[4].pImageInfo = &gEmissiveInfo;
            w[5] = makeWrite(pbrDirectDescriptorSet_, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[5].pImageInfo = &gWorldDepthInfo;
            w[6] = makeWrite(pbrDirectDescriptorSet_, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[6].pImageInfo = &contactReadInfo;
            w[7] = makeWrite(pbrDirectDescriptorSet_, 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            w[7].pImageInfo = &directWriteInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        // SSR descriptor set (samples directLightTex linearly for smooth reflections).
        {
            std::array<VkWriteDescriptorSet, 8> w{};
            w[0] = makeWrite(ssrDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            w[0].pBufferInfo = &uboInfo;
            w[1] = makeWrite(ssrDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[1].pImageInfo = &gAlbedoMetalInfo;
            w[2] = makeWrite(ssrDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[2].pImageInfo = &gNormalRoughInfo;
            w[3] = makeWrite(ssrDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[3].pImageInfo = &gEmissiveInfo;
            w[4] = makeWrite(ssrDescriptorSet_, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[4].pImageInfo = &gWorldDepthInfo;
            w[5] = makeWrite(ssrDescriptorSet_, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[5].pImageInfo = &directLinearInfo;
            w[6] = makeWrite(ssrDescriptorSet_, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[6].pImageInfo = &hzbReadInfo;
            w[7] = makeWrite(ssrDescriptorSet_, 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            w[7].pImageInfo = &ssrWriteInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        // SSGI descriptor set.
        {
            std::array<VkWriteDescriptorSet, 7> w{};
            w[0] = makeWrite(ssgiDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            w[0].pBufferInfo = &uboInfo;
            w[1] = makeWrite(ssgiDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[1].pImageInfo = &gNormalRoughInfo;
            w[2] = makeWrite(ssgiDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[2].pImageInfo = &gEmissiveInfo;
            w[3] = makeWrite(ssgiDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[3].pImageInfo = &gWorldDepthInfo;
            w[4] = makeWrite(ssgiDescriptorSet_, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[4].pImageInfo = &directLinearInfo;
            w[5] = makeWrite(ssgiDescriptorSet_, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            w[5].pImageInfo = &hzbReadInfo;
            w[6] = makeWrite(ssgiDescriptorSet_, 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            w[6].pImageInfo = &ssgiWriteInfo;
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        // Final off-screen ray-trace & hybrid composite set.
        std::array<VkWriteDescriptorSet, 18> writes{};
        writes[0] = makeWrite(computeDescriptorSet_, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        writes[0].pBufferInfo = &nodeInfo;
        writes[1] = makeWrite(computeDescriptorSet_, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        writes[1].pBufferInfo = &primInfo;
        writes[2] = makeWrite(computeDescriptorSet_, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        writes[2].pBufferInfo = &materialInfo;
        writes[3] = makeWrite(computeDescriptorSet_, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        writes[3].pBufferInfo = &accumInfo;
        writes[4] = makeWrite(computeDescriptorSet_, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        writes[4].pImageInfo = &rawStorageInfo;
        writes[5] = makeWrite(computeDescriptorSet_, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        writes[5].pBufferInfo = &lightInfo;
        writes[6] = makeWrite(computeDescriptorSet_, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[6].pImageInfo = &atlasInfo;
        writes[7] = makeWrite(computeDescriptorSet_, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        writes[7].pBufferInfo = &tileInfo;
        writes[8] = makeWrite(computeDescriptorSet_, 8, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        writes[8].pBufferInfo = &uboInfo;
        writes[9] = makeWrite(computeDescriptorSet_, 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[9].pImageInfo = &gAlbedoMetalInfo;
        writes[10] = makeWrite(computeDescriptorSet_, 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[10].pImageInfo = &gNormalRoughInfo;
        writes[11] = makeWrite(computeDescriptorSet_, 11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[11].pImageInfo = &gEmissiveInfo;
        writes[12] = makeWrite(computeDescriptorSet_, 12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[12].pImageInfo = &gWorldDepthInfo;
        writes[13] = makeWrite(computeDescriptorSet_, 13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[13].pImageInfo = &gtaoReadInfo;
        writes[14] = makeWrite(computeDescriptorSet_, 14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[14].pImageInfo = &contactReadInfo;
        writes[15] = makeWrite(computeDescriptorSet_, 15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[15].pImageInfo = &directPointInfo;
        writes[16] = makeWrite(computeDescriptorSet_, 16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[16].pImageInfo = &ssrReadInfo;
        writes[17] = makeWrite(computeDescriptorSet_, 17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writes[17].pImageInfo = &ssgiReadInfo;
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0,
                               nullptr);

        // Display set samples the raw ray-traced/hybrid output directly.
        const VkDescriptorImageInfo sampledInfo{sampler_, outImageView_,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet displayWrite{};
        displayWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        displayWrite.dstSet = displayDescriptorSet_;
        displayWrite.dstBinding = 0;
        displayWrite.descriptorCount = 1;
        displayWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        displayWrite.pImageInfo = &sampledInfo;
        vkUpdateDescriptorSets(device_, 1, &displayWrite, 0, nullptr);
    }

    // -------------------------------------------------------------------------
    // Command buffers and synchronization
    // -------------------------------------------------------------------------
    void createCommandPool() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        VkCommandPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        info.queueFamilyIndex = indices.graphicsFamily.value();
        VK_CHECK(vkCreateCommandPool(device_, &info, nullptr, &commandPool_));
    }

    void createCommandBuffers() {
        commandBuffers_.resize(swapChainFramebuffers_.size());
        VkCommandBufferAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        info.commandPool = commandPool_;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = static_cast<uint32_t>(commandBuffers_.size());
        VK_CHECK(vkAllocateCommandBuffers(device_, &info, commandBuffers_.data()));
    }

    void createRenderFinishedSemaphores() {
        for (VkSemaphore sem : renderFinishedSemaphores_) {
            vkDestroySemaphore(device_, sem, nullptr);
        }
        renderFinishedSemaphores_.resize(swapChainImages_.size());
        VkSemaphoreCreateInfo semInfo{};
        semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (size_t i = 0; i < renderFinishedSemaphores_.size(); ++i) {
            VK_CHECK(vkCreateSemaphore(device_, &semInfo, nullptr, &renderFinishedSemaphores_[i]));
        }
    }

    void createSyncObjects() {
        imageAvailableSemaphores_.resize(kMaxFramesInFlight);
        inFlightFences_.resize(kMaxFramesInFlight);
        createRenderFinishedSemaphores();
        imagesInFlight_.assign(swapChainImages_.size(), VK_NULL_HANDLE);

        VkSemaphoreCreateInfo semInfo{};
        semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            VK_CHECK(vkCreateSemaphore(device_, &semInfo, nullptr, &imageAvailableSemaphores_[i]));
            VkFenceCreateInfo fenceInfo{};
            fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            VK_CHECK(vkCreateFence(device_, &fenceInfo, nullptr, &inFlightFences_[i]));
        }
    }

    // Derive the orbit parameters from the scene's authored camera so the first
    // frame (and capture mode) matches the original framing exactly.
    void initOrbitFromCamera() {
        orbitPivot_ = camTarget_;
        orbitPivotHeight_ = camTarget_.y;
        const glm::vec3 off = camPos_ - camTarget_;
        orbitDist_ = std::max(glm::length(off), 0.5f);
        orbitPitch_ = std::asin(std::clamp(off.y / orbitDist_, -1.0f, 1.0f));
        orbitYaw_ = std::atan2(off.x, off.z);
    }

    // Per-frame camera: the pivot tracks the car's X/Z (height stays fixed),
    // right-drag orbits around it, the wheel zooms.
    void updateCamera() {
        glm::vec3 pivot = orbitPivot_;
        if (physicsEnabled_ && physics_.initialized()) {
            const btTransform& t = physics_.transform();
            pivot.x = t.getOrigin().x();
            pivot.z = t.getOrigin().z();
        }
        pivot.y = orbitPivotHeight_;

        if (window_->mouseButtonDown(platform::MouseButton::Right)) {
            const platform::CursorPosition cursor = window_->cursorPosition();
            const double x = cursor.x, y = cursor.y;
            if (!orbitDragging_) {
                orbitDragging_ = true;
                orbitLastX_ = x;
                orbitLastY_ = y;
            } else {
                const float dx = static_cast<float>(x - orbitLastX_);
                const float dy = static_cast<float>(y - orbitLastY_);
                orbitLastX_ = x;
                orbitLastY_ = y;
                orbitYaw_ -= dx * 0.005f;
                orbitPitch_ = std::clamp(orbitPitch_ + dy * 0.005f, -0.15f, 1.45f);
            }
        } else {
            orbitDragging_ = false;
        }

        const float cp = std::cos(orbitPitch_);
        const float sp = std::sin(orbitPitch_);
        const glm::vec3 pos =
            pivot + orbitDist_ * glm::vec3(cp * std::sin(orbitYaw_), sp,
                                           cp * std::cos(orbitYaw_));
        if (pos != camPos_ || pivot != camTarget_) {
            camPos_ = pos;
            camTarget_ = pivot;
            sampleIndex_ = 0; // restart progressive accumulation on camera move
        }
    }

    void updateFrameUbo() {
        const uint32_t w = swapChainExtent_.width;
        const uint32_t h = swapChainExtent_.height;
        const float aspect = static_cast<float>(w) / static_cast<float>(std::max(h, 1u));
        const glm::vec3 forward = glm::normalize(camTarget_ - camPos_);
        const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
        const glm::vec3 up = glm::cross(right, forward);

        FrameUbo ubo{};
        ubo.view = glm::lookAt(camPos_, camTarget_, glm::vec3(0.0f, 1.0f, 0.0f));
        ubo.proj = glm::perspectiveRH_ZO(glm::radians(kCameraFovDeg), aspect,
                                         kCameraNear, kCameraFar);
        ubo.proj[1][1] *= -1.0f; // Vulkan clip-space Y flip (matches raytrace.comp)
        ubo.viewProj = ubo.proj * ubo.view;
        ubo.invView = glm::inverse(ubo.view);
        ubo.invProj = glm::inverse(ubo.proj);
        ubo.camPos = glm::vec4(camPos_, std::tan(glm::radians(kCameraFovDeg) * 0.5f));
        ubo.camRight = glm::vec4(right, aspect);
        ubo.camUp = glm::vec4(up, kCameraNear);
        ubo.camForward = glm::vec4(forward, kCameraFar);
        ubo.params = glm::uvec4(w, h, sampleIndex_, settings_.maxBounces);
        ubo.hzbParams = glm::uvec4(w, h, hzbMipCount_, frameIndex_);

        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(device_, frameUboMemory_, 0, sizeof(ubo), 0, &mapped));
        std::memcpy(mapped, &ubo, sizeof(ubo));
        vkUnmapMemory(device_, frameUboMemory_);
    }

    void recordCommandBuffer(VkCommandBuffer cmd, uint32_t imageIndex) {
        updateFrameUbo();

        const uint32_t w = swapChainExtent_.width;
        const uint32_t h = swapChainExtent_.height;
        const uint32_t groupCountX = (w + 7u) / 8u;
        const uint32_t groupCountY = (h + 7u) / 8u;

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

        RenderGraph rg;

        // Import frame resources (initial states match start-of-frame Vulkan state).
        const RgImageHandle rgAlbedoMetal = rg.importImage(
            "gAlbedoMetal", gAlbedoMetalImage_, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        const RgImageHandle rgNormalRough = rg.importImage(
            "gNormalRough", gNormalRoughImage_, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        const RgImageHandle rgEmissive = rg.importImage(
            "gEmissive", gEmissiveImage_, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        const RgImageHandle rgWorldPosDepth = rg.importImage(
            "gWorldPosDepth", gWorldPosDepthImage_, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        const RgImageHandle rgDepth = rg.importImage(
            "gDepth", gDepthImage_, VK_IMAGE_ASPECT_DEPTH_BIT, 1);

        const RgImageHandle rgHzb = rg.importImage(
            "hzb", hzbImage_, VK_IMAGE_ASPECT_COLOR_BIT, hzbMipCount_);

        const RgImageHandle rgGtao = rg.importImage("gtao", gtaoImage_);
        const RgImageHandle rgContactShadow = rg.importImage("contactShadow", contactShadowImage_);
        const RgImageHandle rgDirectLight = rg.importImage("directLight", directLightImage_);
        const RgImageHandle rgSsr = rg.importImage("ssr", ssrImage_);
        const RgImageHandle rgSsgi = rg.importImage("ssgi", ssgiImage_);

        const RgImageHandle rgOutColor = rg.importImage("outColor", outImage_);

        const RgBufferHandle rgAccum = rg.importBuffer(
            "accumBuffer", accumBuffer_, 0, VK_WHOLE_SIZE,
            {VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT});

        // 1. Rasterized G-buffer pass (render pass owns finalLayout -> SHADER_READ_ONLY_OPTIMAL).
        const RgState gbufPostState{VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_ACCESS_SHADER_READ_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        rg.addPass(
            "gbuffer",
            [&](RenderGraph::PassBuilder& b) {
                b.writeImage(rgAlbedoMetal, RgImageUsage::ColorAttachmentWrite, 0, 1,
                             true, true, gbufPostState);
                b.writeImage(rgNormalRough, RgImageUsage::ColorAttachmentWrite, 0, 1,
                             true, true, gbufPostState);
                b.writeImage(rgEmissive, RgImageUsage::ColorAttachmentWrite, 0, 1,
                             true, true, gbufPostState);
                b.writeImage(rgWorldPosDepth, RgImageUsage::ColorAttachmentWrite, 0, 1,
                             true, true, gbufPostState);
                b.writeImage(rgDepth, RgImageUsage::DepthAttachmentWrite, 0, 1, true);
            },
            [this, w, h](VkCommandBuffer c) {
                std::array<VkClearValue, 5> clears{};
                clears[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                clears[1].color = {{0.0f, 0.0f, 1.0f, 1.0f}};
                clears[2].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                clears[3].color = {{0.0f, 0.0f, 0.0f, 1e6f}};
                clears[4].depthStencil = {1.0f, 0};

                VkRenderPassBeginInfo rpInfo{};
                rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpInfo.renderPass = gbufferRenderPass_;
                rpInfo.framebuffer = gbufferFramebuffer_;
                rpInfo.renderArea = {{0, 0}, swapChainExtent_};
                rpInfo.clearValueCount = static_cast<uint32_t>(clears.size());
                rpInfo.pClearValues = clears.data();
                vkCmdBeginRenderPass(c, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

                VkViewport viewport{0.0f, 0.0f, static_cast<float>(w),
                                    static_cast<float>(h), 0.0f, 1.0f};
                VkRect2D scissor{{0, 0}, swapChainExtent_};
                vkCmdSetViewport(c, 0, 1, &viewport);
                vkCmdSetScissor(c, 0, 1, &scissor);

                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, gbufferPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        gbufferPipelineLayout_, 0, 1,
                                        &gbufferDescriptorSet_, 0, nullptr);
                const VkBuffer vbs[] = {gbufferVertexBuffer_};
                const VkDeviceSize offsets[] = {0};
                vkCmdBindVertexBuffers(c, 0, 1, vbs, offsets);
                vkCmdDraw(c, gbufferVertexCount_, 1, 0, 0);
                vkCmdEndRenderPass(c);
            });

        // 2. Hierarchical Z-buffer (per-mip min linear depth reduction).
        uint32_t srcW = w, srcH = h;
        for (uint32_t mip = 0; mip < hzbMipCount_; ++mip) {
            const uint32_t dstW = (mip == 0u) ? w : std::max(srcW >> 1u, 1u);
            const uint32_t dstH = (mip == 0u) ? h : std::max(srcH >> 1u, 1u);
            const uint32_t curSrcW = srcW;
            const uint32_t curSrcH = srcH;
            rg.addPass(
                "hzb_mip_" + std::to_string(mip),
                [&, mip](RenderGraph::PassBuilder& b) {
                    if (mip == 0u) {
                        b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                        // Transition all mips from UNDEFINED -> GENERAL once.
                        b.writeImage(rgHzb, RgImageUsage::ComputeStorageWrite,
                                     0, hzbMipCount_);
                    } else {
                        b.readImage(rgHzb, RgImageUsage::ComputeStorageRead, mip - 1u, 1u);
                        b.writeImage(rgHzb, RgImageUsage::ComputeStorageWrite, mip, 1u);
                    }
                },
                [this, mip, curSrcW, curSrcH, dstW, dstH](VkCommandBuffer c) {
                    HzbPushConstants hpc{curSrcW, curSrcH, dstW, dstH,
                                         mip == 0u ? 0u : 1u, 0, 0, 0};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, hzbPipeline_);
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            hzbPipelineLayout_, 0, 1,
                                            &hzbDescriptorSets_[mip], 0, nullptr);
                    vkCmdPushConstants(c, hzbPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(hpc), &hpc);
                    vkCmdDispatch(c, (dstW + 7u) / 8u, (dstH + 7u) / 8u, 1);
                });
            srcW = dstW;
            srcH = dstH;
        }

        // 3. GTAO (uses HZB).
        rg.addPass(
            "gtao",
            [&](RenderGraph::PassBuilder& b) {
                b.readImage(rgNormalRough, RgImageUsage::ComputeSampledRead);
                b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                b.readImage(rgEmissive, RgImageUsage::ComputeSampledRead);
                b.readImage(rgHzb, RgImageUsage::ComputeSampledRead);
                b.writeImage(rgGtao, RgImageUsage::ComputeStorageWrite);
            },
            [this, groupCountX, groupCountY](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, gtaoPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        gtaoPipelineLayout_, 0, 1,
                                        &gtaoDescriptorSet_, 0, nullptr);
                vkCmdDispatch(c, groupCountX, groupCountY, 1);
            });

        // 4. Screen-space contact shadows (uses HZB).
        rg.addPass(
            "contact_shadows",
            [&](RenderGraph::PassBuilder& b) {
                b.readImage(rgNormalRough, RgImageUsage::ComputeSampledRead);
                b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                b.readImage(rgEmissive, RgImageUsage::ComputeSampledRead);
                b.readImage(rgHzb, RgImageUsage::ComputeSampledRead);
                b.writeImage(rgContactShadow, RgImageUsage::ComputeStorageWrite);
            },
            [this, groupCountX, groupCountY](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, contactShadowPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        contactShadowPipelineLayout_, 0, 1,
                                        &contactShadowDescriptorSet_, 0, nullptr);
                vkCmdDispatch(c, groupCountX, groupCountY, 1);
            });

        // 5. Cook-Torrance direct PBR pass.
        rg.addPass(
            "pbr_direct",
            [&](RenderGraph::PassBuilder& b) {
                b.readImage(rgAlbedoMetal, RgImageUsage::ComputeSampledRead);
                b.readImage(rgNormalRough, RgImageUsage::ComputeSampledRead);
                b.readImage(rgEmissive, RgImageUsage::ComputeSampledRead);
                b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                b.readImage(rgContactShadow, RgImageUsage::ComputeSampledRead);
                b.writeImage(rgDirectLight, RgImageUsage::ComputeStorageWrite);
            },
            [this, groupCountX, groupCountY](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pbrDirectPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pbrDirectPipelineLayout_, 0, 1,
                                        &pbrDirectDescriptorSet_, 0, nullptr);
                vkCmdDispatch(c, groupCountX, groupCountY, 1);
            });

        // 6. SSR (uses HZB + directLight).
        rg.addPass(
            "ssr",
            [&](RenderGraph::PassBuilder& b) {
                b.readImage(rgAlbedoMetal, RgImageUsage::ComputeSampledRead);
                b.readImage(rgNormalRough, RgImageUsage::ComputeSampledRead);
                b.readImage(rgEmissive, RgImageUsage::ComputeSampledRead);
                b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                b.readImage(rgDirectLight, RgImageUsage::ComputeSampledRead);
                b.readImage(rgHzb, RgImageUsage::ComputeSampledRead);
                b.writeImage(rgSsr, RgImageUsage::ComputeStorageWrite);
            },
            [this, groupCountX, groupCountY](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, ssrPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        ssrPipelineLayout_, 0, 1,
                                        &ssrDescriptorSet_, 0, nullptr);
                vkCmdDispatch(c, groupCountX, groupCountY, 1);
            });

        // 7. SSGI (uses HZB + directLight).
        rg.addPass(
            "ssgi",
            [&](RenderGraph::PassBuilder& b) {
                b.readImage(rgNormalRough, RgImageUsage::ComputeSampledRead);
                b.readImage(rgEmissive, RgImageUsage::ComputeSampledRead);
                b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                b.readImage(rgDirectLight, RgImageUsage::ComputeSampledRead);
                b.readImage(rgHzb, RgImageUsage::ComputeSampledRead);
                b.writeImage(rgSsgi, RgImageUsage::ComputeStorageWrite);
            },
            [this, groupCountX, groupCountY](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, ssgiPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        ssgiPipelineLayout_, 0, 1,
                                        &ssgiDescriptorSet_, 0, nullptr);
                vkCmdDispatch(c, groupCountX, groupCountY, 1);
            });

        // 8. Final off-screen LBVH ray tracing & hybrid composite pass.
        rg.addPass(
            "offscreen_rt",
            [&](RenderGraph::PassBuilder& b) {
                b.readWriteBuffer(rgAccum);
                b.readImage(rgAlbedoMetal, RgImageUsage::ComputeSampledRead);
                b.readImage(rgNormalRough, RgImageUsage::ComputeSampledRead);
                b.readImage(rgEmissive, RgImageUsage::ComputeSampledRead);
                b.readImage(rgWorldPosDepth, RgImageUsage::ComputeSampledRead);
                b.readImage(rgGtao, RgImageUsage::ComputeSampledRead);
                b.readImage(rgContactShadow, RgImageUsage::ComputeSampledRead);
                b.readImage(rgDirectLight, RgImageUsage::ComputeSampledRead);
                b.readImage(rgSsr, RgImageUsage::ComputeSampledRead);
                b.readImage(rgSsgi, RgImageUsage::ComputeSampledRead);
                b.writeImage(rgOutColor, RgImageUsage::ComputeStorageWrite);
                b.setSideEffect(true);
            },
            [this, w, h, groupCountX, groupCountY](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        computePipelineLayout_, 0, 1,
                                        &computeDescriptorSet_, 0, nullptr);

                PushConstants pc{};
                const glm::vec3 forward = glm::normalize(camTarget_ - camPos_);
                const glm::vec3 right =
                    glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
                const glm::vec3 up = glm::cross(right, forward);
                pc.camPos = glm::vec4(camPos_, std::tan(glm::radians(kCameraFovDeg) * 0.5f));
                pc.camRight = glm::vec4(right, static_cast<float>(w) / static_cast<float>(h));
                // camUp.w carries quality flags (bit 0 = enable expensive RT fallbacks).
                const bool rtFallbacks =
                    bridgeActive_ ? bridgeRtFallbacks_ : settings_.rtFallbacks;
                pc.camUp = glm::vec4(up, rtFallbacks ? 1.0f : 0.0f);
                pc.camForward = glm::vec4(forward, 0.0f);
                pc.sampleIndex = sampleIndex_;
                pc.width = w;
                pc.height = h;
                pc.maxBounces = (bridgeActive_ && bridgeMaxBounces_ > 0)
                                    ? static_cast<uint32_t>(bridgeMaxBounces_)
                                    : settings_.maxBounces;
                vkCmdPushConstants(c, computePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
                vkCmdDispatch(c, groupCountX, groupCountY, 1);
            });

        // 9. Fullscreen tone-map & present pass (reads raw output directly).
        rg.addPass(
            "display",
            [&](RenderGraph::PassBuilder& b) {
                b.readImage(rgOutColor, RgImageUsage::FragmentSampledRead);
                b.setSideEffect(true);
            },
            [this, imageIndex](VkCommandBuffer c) {
                VkRenderPassBeginInfo renderPassInfo{};
                renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                renderPassInfo.renderPass = renderPass_;
                renderPassInfo.framebuffer = swapChainFramebuffers_[imageIndex];
                renderPassInfo.renderArea.offset = {0, 0};
                renderPassInfo.renderArea.extent = swapChainExtent_;
                const VkClearValue clearValue{{{0.0f, 0.0f, 0.0f, 1.0f}}};
                renderPassInfo.clearValueCount = 1;
                renderPassInfo.pClearValues = &clearValue;
                vkCmdBeginRenderPass(c, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

                VkViewport viewport{};
                viewport.width = static_cast<float>(swapChainExtent_.width);
                viewport.height = static_cast<float>(swapChainExtent_.height);
                viewport.maxDepth = 1.0f;
                vkCmdSetViewport(c, 0, 1, &viewport);
                VkRect2D scissor{{0, 0}, swapChainExtent_};
                vkCmdSetScissor(c, 0, 1, &scissor);

                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, displayPipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        displayPipelineLayout_, 0, 1,
                                        &displayDescriptorSet_, 0, nullptr);
                vkCmdDraw(c, 3, 1, 0, 0);
                vkCmdEndRenderPass(c);
            });

        rg.compile();
        if (!graphDumped_) {
            rg.dumpSummary(std::cout);
            graphDumped_ = true;
        }
        rg.execute(cmd);

        VK_CHECK(vkEndCommandBuffer(cmd));
    }

    void drawFrame() {
        VK_CHECK(vkWaitForFences(device_, 1, &inFlightFences_[currentFrame_], VK_TRUE, UINT64_MAX));
        if (!captureMode_) updateSceneForPhysics();

        uint32_t imageIndex = 0;
        VkResult result = vkAcquireNextImageKHR(device_, swapChain_, UINT64_MAX,
                                                imageAvailableSemaphores_[currentFrame_],
                                                VK_NULL_HANDLE, &imageIndex);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            recreateSwapChain();
            return;
        }
        if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            throw std::runtime_error("Failed to acquire swapchain image");
        }

        if (imagesInFlight_[imageIndex] != VK_NULL_HANDLE) {
            VK_CHECK(vkWaitForFences(device_, 1, &imagesInFlight_[imageIndex], VK_TRUE,
                                     UINT64_MAX));
        }
        imagesInFlight_[imageIndex] = inFlightFences_[currentFrame_];

        VK_CHECK(vkResetFences(device_, 1, &inFlightFences_[currentFrame_]));
        VK_CHECK(vkResetCommandBuffer(commandBuffers_[imageIndex], 0));
        recordCommandBuffer(commandBuffers_[imageIndex], imageIndex);

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        const VkSemaphore waitSemaphores[] = {imageAvailableSemaphores_[currentFrame_]};
        const VkPipelineStageFlags waitStages[] = {
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
        const VkCommandBuffer cmds[] = {commandBuffers_[imageIndex]};
        const VkSemaphore signalSemaphores[] = {renderFinishedSemaphores_[imageIndex]};
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = waitSemaphores;
        submitInfo.pWaitDstStageMask = waitStages;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = cmds;
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = signalSemaphores;
        VK_CHECK(vkQueueSubmit(graphicsQueue_, 1, &submitInfo, inFlightFences_[currentFrame_]));

        VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = signalSemaphores;
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = &swapChain_;
        presentInfo.pImageIndices = &imageIndex;
        result = vkQueuePresentKHR(presentQueue_, &presentInfo);

        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR ||
            framebufferResized_) {
            framebufferResized_ = false;
            recreateSwapChain();
            return;
        }
        if (result != VK_SUCCESS) throw std::runtime_error("Failed to present swapchain image");

        ++sampleIndex_;
        ++frameIndex_;
        currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
    }

    // -------------------------------------------------------------------------
    // Swapchain recreation / cleanup
    // -------------------------------------------------------------------------
    void cleanupSwapChain() {
        if (gbufferFramebuffer_ != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(device_, gbufferFramebuffer_, nullptr);
            gbufferFramebuffer_ = VK_NULL_HANDLE;
        }
        for (VkFramebuffer fb : swapChainFramebuffers_) {
            vkDestroyFramebuffer(device_, fb, nullptr);
        }
        swapChainFramebuffers_.clear();

        vkFreeCommandBuffers(device_, commandPool_,
                             static_cast<uint32_t>(commandBuffers_.size()),
                             commandBuffers_.data());
        commandBuffers_.clear();

        vkDestroyPipeline(device_, displayPipeline_, nullptr);
        displayPipeline_ = VK_NULL_HANDLE;
        vkDestroyRenderPass(device_, renderPass_, nullptr);
        renderPass_ = VK_NULL_HANDLE;

        auto destroyColorImage = [this](VkImage& image, VkDeviceMemory& memory,
                                        VkImageView& view) {
            if (view != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, view, nullptr);
                view = VK_NULL_HANDLE;
            }
            if (image != VK_NULL_HANDLE) {
                vkDestroyImage(device_, image, nullptr);
                image = VK_NULL_HANDLE;
            }
            if (memory != VK_NULL_HANDLE) {
                vkFreeMemory(device_, memory, nullptr);
                memory = VK_NULL_HANDLE;
            }
        };
        destroyColorImage(gAlbedoMetalImage_, gAlbedoMetalMemory_, gAlbedoMetalView_);
        destroyColorImage(gNormalRoughImage_, gNormalRoughMemory_, gNormalRoughView_);
        destroyColorImage(gEmissiveImage_, gEmissiveMemory_, gEmissiveView_);
        destroyColorImage(gWorldPosDepthImage_, gWorldPosDepthMemory_, gWorldPosDepthView_);
        destroyColorImage(gDepthImage_, gDepthMemory_, gDepthView_);

        for (VkImageView mv : hzbMipViews_) {
            vkDestroyImageView(device_, mv, nullptr);
        }
        hzbMipViews_.clear();
        destroyColorImage(hzbImage_, hzbMemory_, hzbFullView_);

        destroyColorImage(gtaoImage_, gtaoMemory_, gtaoView_);
        destroyColorImage(contactShadowImage_, contactShadowMemory_, contactShadowView_);
        destroyColorImage(directLightImage_, directLightMemory_, directLightView_);
        destroyColorImage(ssrImage_, ssrMemory_, ssrView_);
        destroyColorImage(ssgiImage_, ssgiMemory_, ssgiView_);

        destroyColorImage(outImage_, outImageMemory_, outImageView_);
        vkDestroySampler(device_, sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
        vkDestroySampler(device_, pointSampler_, nullptr);
        pointSampler_ = VK_NULL_HANDLE;

        vkDestroyBuffer(device_, accumBuffer_, nullptr);
        accumBuffer_ = VK_NULL_HANDLE;
        vkFreeMemory(device_, accumBufferMemory_, nullptr);
        accumBufferMemory_ = VK_NULL_HANDLE;

        for (VkImageView view : swapChainImageViews_) {
            vkDestroyImageView(device_, view, nullptr);
        }
        swapChainImageViews_.clear();
        vkDestroySwapchainKHR(device_, swapChain_, nullptr);
        swapChain_ = VK_NULL_HANDLE;
    }

    void recreateSwapChain() {
        platform::FramebufferSize fb = window_->framebufferSize();
        while (fb.width == 0 || fb.height == 0) {
            platform::waitEvents();
            fb = window_->framebufferSize();
        }
        vkDeviceWaitIdle(device_);
        cleanupSwapChain();
        sampleIndex_ = 0;

        createSwapChain();
        createImageViews();
        createRenderPass();
        createFramebuffers();
        createCommandBuffers();
        createSwapchainResources();
        createRenderFinishedSemaphores();
        imagesInFlight_.assign(swapChainImages_.size(), VK_NULL_HANDLE);
    }

    void mainLoop() {
        std::cout << "mainLoop start physics=" << physicsEnabled_ << std::endl;
        lastFrameTime_ = platform::timeSeconds();
        double lastPrint_ = 0.0;
        while (!window_->shouldClose()) {
            platform::pollEvents();
            const double now = platform::timeSeconds();
            double frameTime = now - lastFrameTime_;
            lastFrameTime_ = now;
            frameTime = std::min(frameTime, 0.25);

            if (physicsEnabled_) {
                // Driving controls: W/S throttle, A/D steering (smooth inputs).
                // The PHYSICS_TEST_* env vars override individual axes for testing.
                throttleTarget_ = 0.0f;
                steerTarget_ = 0.0f;
                const char* testThrottle = std::getenv("PHYSICS_TEST_THROTTLE");
                const char* testSteer = std::getenv("PHYSICS_TEST_STEER");
                if (testThrottle) throttleTarget_ = std::stof(testThrottle);
                if (testSteer) steerTarget_ = std::stof(testSteer);
                if (!testThrottle) {
                    if (window_->keyDown(platform::Key::W) ||
                        window_->keyDown(platform::Key::Up)) {
                        throttleTarget_ += 1.0f;
                    }
                    if (window_->keyDown(platform::Key::S) ||
                        window_->keyDown(platform::Key::Down)) {
                        throttleTarget_ -= 1.0f;
                    }
                }
                if (!testSteer) {
                    if (window_->keyDown(platform::Key::A) ||
                        window_->keyDown(platform::Key::Left)) {
                        steerTarget_ -= 1.0f;
                    }
                    if (window_->keyDown(platform::Key::D) ||
                        window_->keyDown(platform::Key::Right)) {
                        steerTarget_ += 1.0f;
                    }
                }
                throttleTarget_ = glm::clamp(throttleTarget_, -1.0f, 1.0f);
                steerTarget_ = glm::clamp(steerTarget_, -1.0f, 1.0f);

                // Smooth inputs so velocity/steering changes are continuous.
                const float throttleSmoothing =
                    1.0f - std::exp(-static_cast<float>(frameTime) / 0.20f);
                const float steerSmoothing =
                    1.0f - std::exp(-static_cast<float>(frameTime) / 0.12f);
                throttle_ += (throttleTarget_ - throttle_) * throttleSmoothing;
                steer_ += (steerTarget_ - steer_) * steerSmoothing;

                // Fixed-step physics with an accumulator (frame-rate independent).
                constexpr float kDt = 1.0f / 120.0f;
                physicsAccumulator_ += frameTime;
                int steps = 0;
                while (physicsAccumulator_ >= kDt && steps < 8) {
                    physics_.step(kDt, throttle_, steer_);
                    physicsAccumulator_ -= kDt;
                    ++steps;
                }
                if (steps == 8) physicsAccumulator_ = 0.0f;
            } else {
                throttle_ = 0.0f;
                steer_ = 0.0f;
            }
            if (physicsEnabled_ && now - lastPrint_ > 0.5) {
                lastPrint_ = now;
                const btTransform& t = physics_.transform();
                const btVector3 v = physics_.velocity();
                const btVector3 u = physics_.up();
                btVector3 amin, amax;
                physics_.bodyAabb(amin, amax);
                std::cout << "car pos=(" << t.getOrigin().x() << ", "
                          << t.getOrigin().y() << ", " << t.getOrigin().z()
                          << ") vel=(" << v.x() << ", " << v.y() << ", " << v.z()
                          << ") speed=" << v.length() << " up.y=" << u.y()
                          << " aabb=(" << amin.x() << "," << amin.y() << "," << amin.z()
                          << ")-(" << amax.x() << "," << amax.y() << "," << amax.z() << ")"
                          << " throttle=" << throttle_ << " steer=" << steer_
                          << " cam=(" << camPos_.x << ", " << camPos_.y << ", "
                          << camPos_.z << ")"
                          << std::endl;
            }
            updateCamera();
            drawFrame();
        }
        vkDeviceWaitIdle(device_);
    }

    // -------------------------------------------------------------------------
    // Capture: copy raw R16G16B16A16_SFLOAT output image to host, tone-map, write PPM
    // -------------------------------------------------------------------------
    void captureToPpm(const std::string& path) {
        const uint32_t w = swapChainExtent_.width;
        const uint32_t h = swapChainExtent_.height;
        const VkDeviceSize size = static_cast<VkDeviceSize>(w) * h * 4 * sizeof(uint16_t);

        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     staging, stagingMemory);

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool_;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device_, &allocInfo, &cmd));
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

        VkImageMemoryBarrier toTransfer{};
        toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.image = outImage_;
        toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        toTransfer.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &toTransfer);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, outImage_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging,
                               1, &region);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(graphicsQueue_));
        vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);

        void* data = nullptr;
        VK_CHECK(vkMapMemory(device_, stagingMemory, 0, size, 0, &data));
        const uint16_t* src = static_cast<const uint16_t*>(data);
        const uint32_t samples = std::max(sampleIndex_, 1u);

        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Failed to open capture file: " + path);
        out << "P6\n" << w << " " << h << "\n255\n";
        std::vector<unsigned char> bytes(static_cast<size_t>(w) * h * 3);
        auto toSrgb = [](float v) {
            return v <= 0.0031308f ? v * 12.92f
                                   : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
        };
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            glm::vec3 c(halfToFloat(src[i * 4 + 0]), halfToFloat(src[i * 4 + 1]),
                        halfToFloat(src[i * 4 + 2]));
            c *= 1.1f;
            const float a = 2.51f, b = 0.03f, cc = 2.43f, d = 0.59f, e = 0.14f;
            c = glm::clamp((c * (a * c + b)) / (c * (cc * c + d) + e), 0.0f, 1.0f);
            for (int k = 0; k < 3; ++k) {
                const float v = glm::clamp(toSrgb(c[k]), 0.0f, 1.0f);
                bytes[i * 3 + k] = static_cast<unsigned char>(v * 255.0f + 0.5f);
            }
        }
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        vkUnmapMemory(device_, stagingMemory);
        vkDestroyBuffer(device_, staging, nullptr);
        vkFreeMemory(device_, stagingMemory, nullptr);
        std::cout << "Captured " << w << "x" << h << " after " << samples
                  << " samples to " << path << '\n';
    }

    template <typename T>
    void updateHostBuffer(VkDeviceMemory memory, const std::vector<T>& data) {
        const VkDeviceSize size = std::max<VkDeviceSize>(sizeof(T) * data.size(), 16);
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(device_, memory, 0, size, 0, &mapped));
        std::memcpy(mapped, data.data(), sizeof(T) * data.size());
        vkUnmapMemory(device_, memory);
    }

    static glm::mat4 btToGlm(const btTransform& t) {
        float data[16];
        t.getOpenGLMatrix(data);
        glm::mat4 m;
        std::memcpy(&m, data, sizeof(m));
        return m;
    }

    static GpuPrimitive transformPrimitive(const GpuPrimitive& p, const glm::mat4& m) {
        GpuPrimitive q = p;
        auto transformPoint = [&](const glm::vec4& v) {
            const glm::vec4 t = m * glm::vec4(glm::vec3(v), 1.0f);
            return glm::vec4(glm::vec3(t), v.w);
        };
        if (p.meta.x == 1u) {
            q.p0 = transformPoint(p.p0);
        } else {
            q.p0 = transformPoint(p.p0);
            q.p1 = transformPoint(p.p1);
            q.p2 = transformPoint(p.p2);
            q.normal = glm::vec4(glm::mat3(m) * glm::vec3(p.normal), p.normal.w);
        }
        return q;
    }

    // Re-sort each object group by Morton code and rebuild the LBVH. The car
    // groups change order as it moves, so the tree cannot be reused.
    void rebuildPrimitivesAndLbvh(std::vector<GpuPrimitive>& prims,
                                 const std::vector<ObjectRange>& objects,
                                 std::vector<BvhNode>& nodes) {
        const uint32_t n = static_cast<uint32_t>(prims.size());
        std::vector<Aabb> aabbs(n);
        std::vector<uint32_t> codes(n);
        Aabb centroidBox;
        for (uint32_t i = 0; i < n; ++i) {
            aabbs[i] = primitiveAabb(prims[i]);
            centroidBox.grow((aabbs[i].bmin + aabbs[i].bmax) * 0.5f);
        }
        const glm::vec3 extent =
            glm::max(centroidBox.bmax - centroidBox.bmin, glm::vec3(1e-5f));
        auto codeFor = [&](uint32_t i) {
            const glm::vec3 c = (aabbs[i].bmin + aabbs[i].bmax) * 0.5f;
            const glm::vec3 q = glm::clamp((c - centroidBox.bmin) / extent, 0.0f, 1.0f);
            return morton3D(static_cast<uint32_t>(q.x * 1023.0f),
                            static_cast<uint32_t>(q.y * 1023.0f),
                            static_cast<uint32_t>(q.z * 1023.0f));
        };
        for (uint32_t i = 0; i < n; ++i) codes[i] = codeFor(i);

        for (const ObjectRange& obj : objects) {
            const uint32_t begin = obj.firstPrim;
            const uint32_t end = begin + obj.primCount;
            std::vector<uint32_t> order(end - begin);
            std::iota(order.begin(), order.end(), begin);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return codes[a] != codes[b] ? codes[a] < codes[b] : a < b;
            });
            std::vector<GpuPrimitive> tp(order.size());
            std::vector<Aabb> ta(order.size());
            std::vector<uint32_t> tc(order.size());
            for (size_t j = 0; j < order.size(); ++j) {
                tp[j] = prims[order[j]];
                ta[j] = aabbs[order[j]];
                tc[j] = codes[order[j]];
            }
            for (size_t j = 0; j < order.size(); ++j) {
                prims[begin + j] = tp[j];
                aabbs[begin + j] = ta[j];
                codes[begin + j] = tc[j];
            }
        }

        LbvhBuilder builder;
        builder.nodes.reserve(2 * n - 1);
        builder.aabbs = std::move(aabbs);
        builder.codes = std::move(codes);
        builder.build(0, n);
        nodes = std::move(builder.nodes);
    }

    void updateSceneForPhysics() {
        if (!physicsEnabled_) return;
        const glm::mat4 carToWorld = btToGlm(physics_.renderTransform());
        bool moved = false;
        for (int c = 0; c < 4 && !moved; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (std::abs(carToWorld[c][r] - lastCarTransform_[c][r]) > 1e-5f) {
                    moved = true;
                    break;
                }
            }
        }
        if (!moved) return;
        lastCarTransform_ = carToWorld;

        auto rendered = sceneLocalPrims_;
        for (uint32_t id : carObjectIds_) {
            const ObjectRange& obj = scene_.objects[id];
            for (uint32_t i = 0; i < obj.primCount; ++i) {
                rendered[obj.firstPrim + i] =
                    transformPrimitive(sceneLocalPrims_[obj.firstPrim + i], carToWorld);
            }
        }
        std::vector<BvhNode> nodes;
        rebuildPrimitivesAndLbvh(rendered, scene_.objects, nodes);
        scene_.primitives = std::move(rendered);
        scene_.nodes = std::move(nodes);
        updateHostBuffer(nodeBufferMemory_, scene_.nodes);
        updateHostBuffer(primBufferMemory_, scene_.primitives);

        const std::vector<GbufferVertex> gbufVerts = buildGbufferVertices(scene_.primitives);
        gbufferVertexCount_ = static_cast<uint32_t>(gbufVerts.size());
        updateHostBuffer(gbufferVertexMemory_, gbufVerts);
        sampleIndex_ = 0; // reset accumulation when geometry moves
    }

    void cleanup() {
        for (int slot = 0; slot < kBridgeSlots; ++slot) bridgeDestroyScript(slot);
        if (g_bridgeApp == this) g_bridgeApp = nullptr;
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);

            for (VkSemaphore sem : imageAvailableSemaphores_) {
                vkDestroySemaphore(device_, sem, nullptr);
            }
            for (VkSemaphore sem : renderFinishedSemaphores_) {
                vkDestroySemaphore(device_, sem, nullptr);
            }
            renderFinishedSemaphores_.clear();
            for (VkFence fence : inFlightFences_) {
                vkDestroyFence(device_, fence, nullptr);
            }
            imageAvailableSemaphores_.clear();
            inFlightFences_.clear();

            cleanupSwapChain();

            vkDestroyPipeline(device_, gbufferPipeline_, nullptr);
            vkDestroyPipeline(device_, hzbPipeline_, nullptr);
            vkDestroyPipeline(device_, gtaoPipeline_, nullptr);
            vkDestroyPipeline(device_, contactShadowPipeline_, nullptr);
            vkDestroyPipeline(device_, pbrDirectPipeline_, nullptr);
            vkDestroyPipeline(device_, ssrPipeline_, nullptr);
            vkDestroyPipeline(device_, ssgiPipeline_, nullptr);
            vkDestroyPipeline(device_, computePipeline_, nullptr);
            vkDestroyPipeline(device_, obbPipeline_, nullptr);
            vkDestroyRenderPass(device_, gbufferRenderPass_, nullptr);
            vkDestroyPipelineLayout(device_, gbufferPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, hzbPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, gtaoPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, contactShadowPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, pbrDirectPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, ssrPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, ssgiPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, computePipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, obbPipelineLayout_, nullptr);
            vkDestroyPipelineLayout(device_, displayPipelineLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, gbufferSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, hzbSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, gtaoSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, contactShadowSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, pbrDirectSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, ssrSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, ssgiSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, computeSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, obbSetLayout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, displaySetLayout_, nullptr);
            vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
            vkDestroyCommandPool(device_, commandPool_, nullptr);
            gbufferPipeline_ = hzbPipeline_ = gtaoPipeline_ = contactShadowPipeline_ =
                VK_NULL_HANDLE;
            pbrDirectPipeline_ = ssrPipeline_ = ssgiPipeline_ = VK_NULL_HANDLE;
            computePipeline_ = VK_NULL_HANDLE;
            obbPipeline_ = VK_NULL_HANDLE;
            gbufferRenderPass_ = VK_NULL_HANDLE;
            gbufferPipelineLayout_ = hzbPipelineLayout_ = gtaoPipelineLayout_ =
                contactShadowPipelineLayout_ = VK_NULL_HANDLE;
            pbrDirectPipelineLayout_ = ssrPipelineLayout_ = ssgiPipelineLayout_ =
                VK_NULL_HANDLE;
            computePipelineLayout_ = VK_NULL_HANDLE;
            obbPipelineLayout_ = VK_NULL_HANDLE;
            displayPipelineLayout_ = VK_NULL_HANDLE;
            gbufferSetLayout_ = hzbSetLayout_ = gtaoSetLayout_ =
                contactShadowSetLayout_ = VK_NULL_HANDLE;
            pbrDirectSetLayout_ = ssrSetLayout_ = ssgiSetLayout_ = VK_NULL_HANDLE;
            computeSetLayout_ = VK_NULL_HANDLE;
            obbSetLayout_ = VK_NULL_HANDLE;
            displaySetLayout_ = VK_NULL_HANDLE;
            descriptorPool_ = VK_NULL_HANDLE;
            commandPool_ = VK_NULL_HANDLE;

            vkDestroyBuffer(device_, gbufferVertexBuffer_, nullptr);
            vkFreeMemory(device_, gbufferVertexMemory_, nullptr);
            vkDestroyBuffer(device_, frameUboBuffer_, nullptr);
            vkFreeMemory(device_, frameUboMemory_, nullptr);
            gbufferVertexBuffer_ = frameUboBuffer_ = VK_NULL_HANDLE;
            gbufferVertexMemory_ = frameUboMemory_ = VK_NULL_HANDLE;

            vkDestroyBuffer(device_, nodeBuffer_, nullptr);
            vkFreeMemory(device_, nodeBufferMemory_, nullptr);
            vkDestroyBuffer(device_, primBuffer_, nullptr);
            vkFreeMemory(device_, primBufferMemory_, nullptr);
            vkDestroyBuffer(device_, materialBuffer_, nullptr);
            vkFreeMemory(device_, materialBufferMemory_, nullptr);
            vkDestroyBuffer(device_, lightBuffer_, nullptr);
            vkFreeMemory(device_, lightBufferMemory_, nullptr);
            vkDestroyBuffer(device_, atlasTileBuffer_, nullptr);
            vkFreeMemory(device_, atlasTileMemory_, nullptr);
            vkDestroyBuffer(device_, objRangeBuffer_, nullptr);
            vkFreeMemory(device_, objRangeMemory_, nullptr);
            vkDestroyBuffer(device_, obbBuffer_, nullptr);
            vkFreeMemory(device_, obbMemory_, nullptr);
            if (atlasImageView_ != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, atlasImageView_, nullptr);
                vkDestroyImage(device_, atlasImage_, nullptr);
                vkFreeMemory(device_, atlasMemory_, nullptr);
                vkDestroySampler(device_, atlasSampler_, nullptr);
            }
            nodeBuffer_ = primBuffer_ = materialBuffer_ = lightBuffer_ = VK_NULL_HANDLE;
            atlasTileBuffer_ = objRangeBuffer_ = obbBuffer_ = VK_NULL_HANDLE;
            nodeBufferMemory_ = primBufferMemory_ = materialBufferMemory_ = lightBufferMemory_ =
                VK_NULL_HANDLE;
            atlasTileMemory_ = objRangeMemory_ = obbMemory_ = VK_NULL_HANDLE;
            atlasImage_ = VK_NULL_HANDLE;
            atlasImageView_ = VK_NULL_HANDLE;
            atlasSampler_ = VK_NULL_HANDLE;

            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (surface_ != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(instance_, surface_, nullptr);
            surface_ = VK_NULL_HANDLE;
        }
        if (debugMessenger_ != VK_NULL_HANDLE) {
            destroyDebugUtilsMessengerEXT(instance_, debugMessenger_, nullptr);
            debugMessenger_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        if (window_) {
            window_.reset();
        }
        platform::shutdown();
    }

    void initVulkan() {
        createInstance();
        setupDebugMessenger();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapChain();
        createImageViews();
        createRenderPass();
        createGbufferRenderPass();
        createGbufferDescriptorSetLayout();
        createHzbDescriptorSetLayout();
        createGtaoDescriptorSetLayout();
        createContactShadowDescriptorSetLayout();
        createPbrDirectDescriptorSetLayout();
        createSsrDescriptorSetLayout();
        createSsgiDescriptorSetLayout();
        createComputeDescriptorSetLayout();
        createObbDescriptorSetLayout();
        createDisplayDescriptorSetLayout();
        createGbufferPipeline();
        createScreenSpacePipelines();
        createComputePipeline();
        createObbPipeline();
        createCommandPool();
        createDescriptorPool();
        createSceneBuffers();
        createFramebuffers();
        createSyncObjects();
        createSwapchainResources();
        createCommandBuffers();
    }
};

// --- Lua closure implementations (this.* and scene.*) ------------------------
static int bridge_lua_rotate(lua_State* L) {
    if (!g_bridgeApp) return 0;
    const int slot = static_cast<int>(g_lua.tonumberx(L, luaUpvalue(1), nullptr));
    g_bridgeApp->bridgeRotateSlot(slot,
                                  static_cast<float>(g_lua.tonumberx(L, 1, nullptr)),
                                  static_cast<float>(g_lua.tonumberx(L, 2, nullptr)),
                                  static_cast<float>(g_lua.tonumberx(L, 3, nullptr)));
    return 0;
}
static int bridge_lua_set_rotation(lua_State* L) {
    if (!g_bridgeApp) return 0;
    const int slot = static_cast<int>(g_lua.tonumberx(L, luaUpvalue(1), nullptr));
    g_bridgeApp->bridgeSetRotationSlot(slot,
                                       static_cast<float>(g_lua.tonumberx(L, 1, nullptr)),
                                       static_cast<float>(g_lua.tonumberx(L, 2, nullptr)),
                                       static_cast<float>(g_lua.tonumberx(L, 3, nullptr)));
    return 0;
}
static int bridge_lua_get_rotation(lua_State* L) {
    const int slot = static_cast<int>(g_lua.tonumberx(L, luaUpvalue(1), nullptr));
    const glm::vec3 r = g_bridgeApp ? g_bridgeApp->bridgeGetRotationSlot(slot) : glm::vec3(0.0f);
    g_lua.pushnumber(L, r.x);
    g_lua.pushnumber(L, r.y);
    g_lua.pushnumber(L, r.z);
    return 3;
}
static int bridge_lua_set_position(lua_State* L) {
    if (!g_bridgeApp) return 0;
    const int slot = static_cast<int>(g_lua.tonumberx(L, luaUpvalue(1), nullptr));
    g_bridgeApp->bridgeSetPositionSlot(slot,
                                       static_cast<float>(g_lua.tonumberx(L, 1, nullptr)),
                                       static_cast<float>(g_lua.tonumberx(L, 2, nullptr)),
                                       static_cast<float>(g_lua.tonumberx(L, 3, nullptr)));
    return 0;
}
static int bridge_lua_get_position(lua_State* L) {
    const int slot = static_cast<int>(g_lua.tonumberx(L, luaUpvalue(1), nullptr));
    const glm::vec3 p = g_bridgeApp ? g_bridgeApp->bridgeGetPositionSlot(slot) : glm::vec3(0.0f);
    g_lua.pushnumber(L, p.x);
    g_lua.pushnumber(L, p.y);
    g_lua.pushnumber(L, p.z);
    return 3;
}
static int bridge_lua_create_cube(lua_State* L) {
    if (!g_bridgeApp) return 0;
    const float x = static_cast<float>(g_lua.tonumberx(L, 1, nullptr));
    const float y = static_cast<float>(g_lua.tonumberx(L, 2, nullptr));
    const float z = static_cast<float>(g_lua.tonumberx(L, 3, nullptr));
    float size = static_cast<float>(g_lua.tonumberx(L, 4, nullptr));
    if (size <= 0.0f) size = 1.0f;
    const int slot = g_bridgeApp->bridgeAddMesh("Cube", size, size, size, x, y, z);
    g_lua.pushnumber(L, static_cast<double>(slot));
    return 1;
}

// ---- C ABI for the editor bridge (libvkengine_bridge.so) -------------------
extern "C" {

void* vkengine_create(int quality) {
    try {
        auto* app = new VulkanRayTracer();
        app->bridgeInit(static_cast<Quality>(quality));
        return app;
    } catch (const std::exception& e) {
        std::cerr << "vkengine_create failed: " << e.what() << '\n';
        return nullptr;
    }
}

void vkengine_destroy(void* handle) {
    delete static_cast<VulkanRayTracer*>(handle);
}

int vkengine_add_mesh(void* handle, const char* name, float sx, float sy, float sz,
                      float x, float y, float z) {
    if (!handle) return -1;
    return static_cast<VulkanRayTracer*>(handle)->bridgeAddMesh(name, sx, sy, sz, x, y, z);
}

void vkengine_scene_reset(void* handle) {
    if (handle) static_cast<VulkanRayTracer*>(handle)->bridgeResetScene();
}

int vkengine_attach_script(void* handle, int slot, const char* src) {
    if (!handle || !src) return 0;
    return static_cast<VulkanRayTracer*>(handle)->bridgeAttachScript(slot, src) ? 1 : 0;
}

void vkengine_set_light(void* handle, float x, float y, float z) {
    if (handle) static_cast<VulkanRayTracer*>(handle)->bridgeSetLight(x, y, z);
}

void vkengine_set_material(void* handle, int slot, float r, float g, float b, float metallic,
                           float roughness, float er, float eg, float eb) {
    if (handle)
        static_cast<VulkanRayTracer*>(handle)->bridgeSetMaterial(slot, r, g, b, metallic,
                                                                 roughness, er, eg, eb);
}

void vkengine_remove_mesh(void* handle, int slot) {
    if (handle) static_cast<VulkanRayTracer*>(handle)->bridgeRemoveMesh(slot);
}

void vkengine_detach_script(void* handle, int slot) {
    if (handle) static_cast<VulkanRayTracer*>(handle)->bridgeDetachScript(slot);
}

void vkengine_set_render_params(void* handle, int max_bounces, int rt_fallbacks, float exposure,
                                float light_scale) {
    if (handle)
        static_cast<VulkanRayTracer*>(handle)->bridgeSetRenderParams(max_bounces, rt_fallbacks,
                                                                     exposure, light_scale);
}

void vkengine_reset_accumulation(void* handle) {
    if (handle) static_cast<VulkanRayTracer*>(handle)->bridgeResetAccumulation();
}

const char* vkengine_last_error(void* handle) {
    if (!handle) return "no engine handle";
    return static_cast<VulkanRayTracer*>(handle)->bridgeLastError();
}

const uint8_t* vkengine_step(void* handle, float dt, float throttle, float steer,
                             float orbitYawDelta, float orbitPitchDelta, float orbitDistScale,
                             int* outW, int* outH) {
    if (!handle) return nullptr;
    return static_cast<VulkanRayTracer*>(handle)->bridgeStep(
        dt, throttle, steer, orbitYawDelta, orbitPitchDelta, orbitDistScale, outW, outH);
}

} // extern "C"

#ifndef VKENGINE_NO_MAIN
int main(int argc, char** argv) {
    int captureFrames = 0;
    std::string capturePath, modelPath;
    SceneKind kind = SceneKind::CornellCar;
    Quality quality = Quality::Low;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--capture" && i + 2 < argc) {
            captureFrames = std::stoi(argv[++i]);
            capturePath = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            modelPath = argv[++i];
            kind = SceneKind::GltfStudio;
        } else if (arg == "--no-car") {
            kind = SceneKind::Cornell;
        } else if (arg == "--quality" && i + 1 < argc) {
            const std::string q = argv[++i];
            if (q == "low") quality = Quality::Low;
            else if (q == "medium") quality = Quality::Medium;
            else if (q == "high") quality = Quality::High;
            else {
                std::cerr << "Unknown quality: " << q << " (expected low|medium|high)\n";
                return 1;
            }
        } else {
            std::cerr << "Usage: vulkan_pbr_cube [--no-car | --model file.gltf] "
                         "[--quality low|medium|high] [--capture <frames> <ppm>]\n"
                      << "  Default quality is 'low' for basic hardware.\n";
            return 1;
        }
    }
    try {
        VulkanRayTracer app;
        app.run(captureFrames, capturePath, kind, modelPath, quality);
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
#endif // VKENGINE_NO_MAIN
