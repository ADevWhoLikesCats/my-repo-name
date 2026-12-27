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

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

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

namespace {

constexpr int kWidth = 1280;
constexpr int kHeight = 720;
constexpr int kMaxFramesInFlight = 1; // progressive accumulation is sequential
constexpr uint32_t kMaxBounces = 8;
constexpr uint32_t kMaxHzbMips = 16;
constexpr float kCameraFovDeg = 40.0f;
constexpr float kCameraNear = 0.05f;
constexpr float kCameraFar = 100.0f;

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
    GltfStudio   // --model <file.gltf|glb> in a studio light setup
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

    const glm::vec3 lightRadiance(17.0f, 15.5f, 13.0f);
    glm::vec3 lightCenter(0.0f, 3.97f, kind == SceneKind::CornellCar ? 0.0f : -1.0f);
    glm::vec3 lightHalfU(kind == SceneKind::CornellCar ? 1.1f : 0.8f, 0.0f, 0.0f);
    glm::vec3 lightHalfV(0.0f, 0.0f, kind == SceneKind::CornellCar ? 2.2f : 1.2f);

    if (kind != SceneKind::GltfStudio) {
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
            const GltfLoadResult car = loadGltf(carPath);
            std::cout << "glTF: " << car.primitives.size() << " triangles, "
                      << car.materials.size() << " materials, "
                      << car.atlasTiles.size() << " texture tiles from " << carPath << '\n';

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
                                   0.8f - 0.5f * (scaledMin.z + scaledMax.z));
            std::cout << "Car fit: scale=" << scale << " offset=(" << offset.x << ", "
                      << offset.y << ", " << offset.z << ") fitted min=("
                      << (scaledMin + offset).x << ", " << (scaledMin + offset).y << ", "
                      << (scaledMin + offset).z << ") max=(" << (scaledMax + offset).x
                      << ", " << (scaledMax + offset).y << ", "
                      << (scaledMax + offset).z << ")\n";

            appendGltf(car, glm::vec3(scale), offset);
            scene.camPos = glm::vec3(0.0f, 1.60f, 5.60f);
            scene.camTarget = glm::vec3(0.0f, 0.75f, 0.0f);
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

            // Room interior: floor, ceiling and four walls (inner faces at the
            // rendered room bounds x [-2,2], y [0,4], z [-3,7.5]).
            addStaticBox(btVector3(0.0f, -0.05f, 2.25f), btVector3(2.0f, 0.05f, 5.25f), 0.2f);
            addStaticBox(btVector3(0.0f, 4.05f, 2.25f), btVector3(2.0f, 0.05f, 5.25f), 0.8f);
            addStaticBox(btVector3(-2.05f, 2.0f, 2.25f), btVector3(0.05f, 4.0f, 5.25f), 0.8f);
            addStaticBox(btVector3(2.05f, 2.0f, 2.25f), btVector3(0.05f, 4.0f, 5.25f), 0.8f);
            addStaticBox(btVector3(0.0f, 2.0f, -3.05f), btVector3(2.0f, 4.0f, 0.05f), 0.8f);
            addStaticBox(btVector3(0.0f, 2.0f, 7.55f), btVector3(2.0f, 4.0f, 0.05f), 0.8f);

            // Compound of one convex hull per car object (body, glass, wheels).
            m_carShape = new btCompoundShape();
            for (uint32_t id : carObjectIds) {
                const ObjectRange& obj = objects[id];
                std::vector<btVector3> points;
                for (uint32_t i = 0; i < obj.primCount; ++i) {
                    const GpuPrimitive& p = localPrims[obj.firstPrim + i];
                    if (p.meta.x == 1u) {
                        const btVector3 c(p.p0.x, p.p0.y, p.p0.z);
                        const btScalar r = p.p0.w;
                        points.push_back(c + btVector3(r, 0, 0));
                        points.push_back(c - btVector3(r, 0, 0));
                        points.push_back(c + btVector3(0, r, 0));
                        points.push_back(c - btVector3(0, r, 0));
                        points.push_back(c + btVector3(0, 0, r));
                        points.push_back(c - btVector3(0, 0, r));
                    } else {
                        points.push_back(btVector3(p.p0.x, p.p0.y, p.p0.z));
                        points.push_back(btVector3(p.p1.x, p.p1.y, p.p1.z));
                        points.push_back(btVector3(p.p2.x, p.p2.y, p.p2.z));
                    }
                }
                if (points.size() < 4) continue;
                btConvexHullShape* hull = new btConvexHullShape();
                for (const btVector3& p : points) hull->addPoint(p, false);
                m_carShape->addChildShape(btTransform(btQuaternion::getIdentity(), btVector3(0, 0, 0)),
                                          hull);
            }

            constexpr float kMass = 1200.0f;
            btVector3 inertia(0, 0, 0);
            m_carShape->calculateLocalInertia(kMass, inertia);
            m_motion = new btDefaultMotionState(
                btTransform(btQuaternion::getIdentity(), btVector3(0, 0, 0)));
            btRigidBody::btRigidBodyConstructionInfo info(kMass, m_motion, m_carShape, inertia);
            m_body = new btRigidBody(info);
            m_body->setFriction(0.8f);
            m_body->setRestitution(0.15f);
            m_body->setDamping(0.02f, 0.05f);
            m_world->addRigidBody(m_body);

            m_lastTransform.setIdentity();
            m_initialized = true;
            return true;
        } catch (const std::exception& e) {
            std::cerr << "Failed to initialize car physics: " << e.what() << '\n';
            shutdown();
            return false;
        }
    }

    void step(float dt, float throttle) {
        if (!m_initialized) return;
        m_body->activate();
        btVector3 force(0, 0, 0);
        if (throttle != 0.0f) {
            const btVector3 forward =
                btMatrix3x3(m_body->getWorldTransform().getRotation()) * btVector3(0, 0, 1);
            force = forward * (throttle * kMass * 5.0f);
        }
        m_body->applyCentralForce(force);
        m_world->stepSimulation(dt, 4, dt);
        m_motion->getWorldTransform(m_lastTransform);
    }

    const btTransform& transform() const { return m_lastTransform; }
    bool initialized() const { return m_initialized; }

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
    btTransform m_lastTransform;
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
    constexpr int kStacks = 48;
    constexpr int kSlices = 64;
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

class VulkanRayTracer {
public:
    VulkanRayTracer() = default;
    ~VulkanRayTracer() { cleanup(); }

    VulkanRayTracer(const VulkanRayTracer&) = delete;
    VulkanRayTracer& operator=(const VulkanRayTracer&) = delete;

    void run(int captureFrames, const std::string& capturePath, SceneKind kind,
             const std::string& modelPath) {
        sceneKind_ = kind;
        modelPath_ = modelPath;
        captureMode_ = captureFrames > 0;
        initWindow();
        initVulkan();
        if (captureFrames > 0) {
            for (int i = 0; i < captureFrames; ++i) {
                glfwPollEvents();
                drawFrame();
            }
            vkDeviceWaitIdle(device_);
            captureToPpm(capturePath);
        } else {
            mainLoop();
        }
    }

private:
    SceneKind sceneKind_ = SceneKind::CornellCar;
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
    double lastFrameTime_ = 0.0;
    double physicsAccumulator_ = 0.0;
    glm::vec3 camPos_{0.0f, 2.0f, 6.8f};
    glm::vec3 camTarget_{0.0f, 1.7f, -1.0f};

    GLFWwindow* window_ = nullptr;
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
        glfwInit();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        window_ = glfwCreateWindow(kWidth, kHeight, "Vulkan LBVH Raytraced Box", nullptr, nullptr);
        if (!window_) throw std::runtime_error("Failed to create GLFW window");
        glfwSetWindowUserPointer(window_, this);
        glfwSetFramebufferSizeCallback(window_, framebufferResizeCallback);
    }

    static void framebufferResizeCallback(GLFWwindow* window, int, int) {
        auto* app = static_cast<VulkanRayTracer*>(glfwGetWindowUserPointer(window));
        app->framebufferResized_ = true;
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

        uint32_t glfwExtensionCount = 0;
        const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);
        std::vector<const char*> extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);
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
        VK_CHECK(glfwCreateWindowSurface(instance_, window_, nullptr, &surface_));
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
        for (VkPresentModeKHR mode : modes) {
            if (mode == VK_PRESENT_MODE_MAILBOX_KHR) return mode;
        }
        return VK_PRESENT_MODE_FIFO_KHR;
    }

    VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }
        int width = 0, height = 0;
        glfwGetFramebufferSize(window_, &width, &height);
        VkExtent2D extent{static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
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
        ubo.params = glm::uvec4(w, h, sampleIndex_, kMaxBounces);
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
                pc.camUp = glm::vec4(up, 0.0f);
                pc.camForward = glm::vec4(forward, 0.0f);
                pc.sampleIndex = sampleIndex_;
                pc.width = w;
                pc.height = h;
                pc.maxBounces = kMaxBounces;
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
        int width = 0, height = 0;
        glfwGetFramebufferSize(window_, &width, &height);
        while (width == 0 || height == 0) {
            glfwGetFramebufferSize(window_, &width, &height);
            glfwWaitEvents();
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
        lastFrameTime_ = glfwGetTime();
        double lastPrint_ = 0.0;
        while (!glfwWindowShouldClose(window_)) {
            glfwPollEvents();
            const double now = glfwGetTime();
            double frameTime = now - lastFrameTime_;
            lastFrameTime_ = now;
            frameTime = std::min(frameTime, 0.25);

            if (physicsEnabled_) {
                // Only throttle: W/Up adds forward throttle, S/Down subtracts.
                throttleTarget_ = 0.0f;
                if (const char* test = std::getenv("PHYSICS_TEST_THROTTLE")) {
                    throttleTarget_ = std::stof(test);
                } else {
                    if (glfwGetKey(window_, GLFW_KEY_W) == GLFW_PRESS ||
                        glfwGetKey(window_, GLFW_KEY_UP) == GLFW_PRESS) {
                        throttleTarget_ += 1.0f;
                    }
                    if (glfwGetKey(window_, GLFW_KEY_S) == GLFW_PRESS ||
                        glfwGetKey(window_, GLFW_KEY_DOWN) == GLFW_PRESS) {
                        throttleTarget_ -= 1.0f;
                    }
                }
                throttleTarget_ = glm::clamp(throttleTarget_, -1.0f, 1.0f);

                // Smooth throttle so acceleration is continuous.
                const float smoothing =
                    1.0f - std::exp(-static_cast<float>(frameTime) / 0.35f);
                throttle_ += (throttleTarget_ - throttle_) * smoothing;

                // Fixed-step physics with an accumulator (frame-rate independent).
                constexpr float kDt = 1.0f / 120.0f;
                physicsAccumulator_ += frameTime;
                int steps = 0;
                while (physicsAccumulator_ >= kDt && steps < 8) {
                    physics_.step(kDt, throttle_);
                    physicsAccumulator_ -= kDt;
                    ++steps;
                }
                if (steps == 8) physicsAccumulator_ = 0.0f;
            } else {
                throttle_ = 0.0f;
            }
            if (physicsEnabled_ && now - lastPrint_ > 0.5) {
                lastPrint_ = now;
                const btTransform& t = physics_.transform();
                std::cout << "car pos=(" << t.getOrigin().x() << ", "
                          << t.getOrigin().y() << ", " << t.getOrigin().z()
                          << ") throttle=" << throttle_ << std::endl;
            }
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
        const glm::mat4 carToWorld = btToGlm(physics_.transform());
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
            glfwDestroyWindow(window_);
            window_ = nullptr;
        }
        glfwTerminate();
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

int main(int argc, char** argv) {
    int captureFrames = 0;
    std::string capturePath, modelPath;
    SceneKind kind = SceneKind::CornellCar;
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
        } else {
            std::cerr << "Usage: vulkan_pbr_cube [--no-car | --model file.gltf] "
                         "[--capture <frames> <ppm>]\n";
            return 1;
        }
    }
    try {
        VulkanRayTracer app;
        app.run(captureFrames, capturePath, kind, modelPath);
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
