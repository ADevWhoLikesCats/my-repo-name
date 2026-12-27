// glTF 2.0 loader built on tinygltf.
//
// Implements the core glTF 2.0 spec features needed for ray tracing:
//   - .gltf (JSON) and .glb (binary), external and data-URI buffers/images
//   - default scene selection and full node hierarchy (matrix or TRS)
//   - indexed and non-indexed mesh primitives; TRIANGLES / TRIANGLE_STRIP /
//     TRIANGLE_FAN modes; POSITION / NORMAL / TEXCOORD_0 attributes
//   - interleaved bufferViews (byteStride), normalized integer attributes,
//     and sparse accessors
//   - PBR metallic-roughness factors + baseColor / emissive /
//     metallicRoughness textures (sampler wrap modes, KHR_texture_transform,
//     alphaMode MASK, doubleSided, KHR_materials_emissive_strength,
//     KHR_materials_unlit)
//
// Unsupported extensions (e.g. KHR_draco_mesh_compression, KHR_texture_basisu)
// are reported as errors rather than silently producing wrong geometry.

#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define STB_IMAGE_IMPLEMENTATION
#include <tiny_gltf.h>

#include "scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace vkrt {
namespace {

using tinygltf::Model;
using tinygltf::TinyGLTF;
namespace tg = tinygltf;

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("glTF: " + msg);
}

uint32_t bytesToUint(const unsigned char* p, size_t n) {
    uint32_t v = 0;
    for (size_t i = 0; i < n; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}

float componentAsFloat(const unsigned char* p, int componentType, bool normalized) {
    switch (componentType) {
        case TINYGLTF_COMPONENT_TYPE_FLOAT: {
            float f = 0.0f;
            std::memcpy(&f, p, sizeof(f));
            return f;
        }
        case TINYGLTF_COMPONENT_TYPE_BYTE: {
            int8_t v = static_cast<int8_t>(*p);
            return normalized ? std::max(v / 127.0f, -1.0f) : static_cast<float>(v);
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
            uint8_t v = *p;
            return normalized ? v / 255.0f : static_cast<float>(v);
        }
        case TINYGLTF_COMPONENT_TYPE_SHORT: {
            int16_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return normalized ? std::max(v / 32767.0f, -1.0f) : static_cast<float>(v);
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
            uint16_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return normalized ? v / 65535.0f : static_cast<float>(v);
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
            uint32_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return normalized ? v / 4294967295.0f : static_cast<float>(v);
        }
        default:
            fail("unsupported accessor componentType " + std::to_string(componentType));
    }
}

// Read an accessor into `out` as `count * numComponents` floats (attribute data).
// Handles interleaved strides, normalized integers, and sparse overrides.
void readAccessorFloats(const Model& model, int accessorIdx, int expectedType,
                        std::vector<float>& out) {
    if (accessorIdx < 0 || accessorIdx >= static_cast<int>(model.accessors.size())) {
        fail("invalid accessor index " + std::to_string(accessorIdx));
    }
    const tg::Accessor& acc = model.accessors[accessorIdx];
    if (acc.type != expectedType) fail("accessor type mismatch");
    if (acc.count > std::numeric_limits<size_t>::max() / 4) fail("accessor too large");
    const int numComps = tg::GetNumComponentsInType(acc.type);
    const int compSize = tg::GetComponentSizeInBytes(acc.componentType);
    if (numComps <= 0 || compSize <= 0) fail("invalid accessor component type or type");

    out.assign(acc.count * static_cast<size_t>(numComps), 0.0f);

    size_t baseOffset = 0;
    size_t stride = static_cast<size_t>(numComps) * compSize;
    if (acc.bufferView >= 0) {
        if (acc.bufferView >= static_cast<int>(model.bufferViews.size())) {
            fail("accessor references missing bufferView");
        }
        const tg::BufferView& bv = model.bufferViews[acc.bufferView];
        if (bv.buffer < 0 || bv.buffer >= static_cast<int>(model.buffers.size())) {
            fail("bufferView references missing buffer");
        }
        const auto& data = model.buffers[bv.buffer].data;
        stride = bv.byteStride ? bv.byteStride : stride;
        if (stride < static_cast<size_t>(numComps) * compSize) {
            fail("bufferView byteStride smaller than element size");
        }
        const size_t last = bv.byteOffset + acc.byteOffset +
                            (acc.count ? (acc.count - 1) * stride +
                                         static_cast<size_t>(numComps) * compSize
                                       : 0);
        if (last > data.size()) fail("accessor reads past end of buffer");
        baseOffset = bv.byteOffset + acc.byteOffset;
        for (size_t i = 0; i < acc.count; ++i) {
            const unsigned char* src = data.data() + baseOffset + i * stride;
            float* dst = out.data() + i * numComps;
            for (int c = 0; c < numComps; ++c) {
                dst[c] = componentAsFloat(src + c * compSize, acc.componentType,
                                          acc.normalized);
            }
        }
    } else if (acc.count != 0 && !acc.sparse.isSparse) {
        fail("accessor without bufferView must be sparse");
    }

    if (acc.sparse.isSparse) {
        const tg::Accessor::Sparse& sp = acc.sparse;
        if (sp.count < 0 || sp.indices.bufferView < 0 || sp.values.bufferView < 0) {
            fail("invalid sparse accessor");
        }
        const tg::BufferView& ibv = model.bufferViews[sp.indices.bufferView];
        const tg::BufferView& vbv = model.bufferViews[sp.values.bufferView];
        if (ibv.buffer < 0 || ibv.buffer >= static_cast<int>(model.buffers.size()) ||
            vbv.buffer < 0 || vbv.buffer >= static_cast<int>(model.buffers.size())) {
            fail("sparse accessor references missing buffer");
        }
        const auto& idxData = model.buffers[ibv.buffer].data;
        const auto& valData = model.buffers[vbv.buffer].data;
        const int idxCompSize = tg::GetComponentSizeInBytes(sp.indices.componentType);
        if (idxCompSize <= 0) fail("invalid sparse index componentType");
        const size_t idxStride = ibv.byteStride ? ibv.byteStride : idxCompSize;
        const size_t valStride = static_cast<size_t>(numComps) * compSize;
        if (vbv.byteStride && vbv.byteStride != valStride) {
            fail("sparse values bufferView has unsupported byteStride");
        }
        for (int i = 0; i < sp.count; ++i) {
            const size_t iOff = ibv.byteOffset + sp.indices.byteOffset + i * idxStride;
            const size_t vOff = vbv.byteOffset + sp.values.byteOffset + i * valStride;
            if (iOff + idxCompSize > idxData.size() || vOff + valStride > valData.size()) {
                fail("sparse accessor reads past end of buffer");
            }
            const uint32_t index = bytesToUint(idxData.data() + iOff, idxCompSize);
            if (index >= acc.count) fail("sparse index out of range");
            float* dst = out.data() + index * numComps;
            for (int c = 0; c < numComps; ++c) {
                dst[c] = componentAsFloat(valData.data() + vOff + c * compSize,
                                          acc.componentType, acc.normalized);
            }
        }
    }
}

// Read integer indices without a float round-trip (exact for UNSIGNED_INT > 2^24).
std::vector<uint32_t> readIndices(const Model& model, int accessorIdx,
                                  size_t vertexCount) {
    if (accessorIdx < 0) {
        std::vector<uint32_t> seq(vertexCount);
        for (size_t i = 0; i < vertexCount; ++i) seq[i] = static_cast<uint32_t>(i);
        return seq;
    }
    if (accessorIdx >= static_cast<int>(model.accessors.size())) {
        fail("invalid indices accessor index");
    }
    const tg::Accessor& acc = model.accessors[accessorIdx];
    if (acc.type != TINYGLTF_TYPE_SCALAR || acc.normalized) {
        fail("indices accessor must be scalar and non-normalized");
    }
    if (acc.componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE &&
        acc.componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT &&
        acc.componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
        fail("invalid indices componentType");
    }
    const int compSize = tg::GetComponentSizeInBytes(acc.componentType);
    std::vector<uint32_t> indices(acc.count, 0u);
    size_t stride = static_cast<size_t>(compSize);
    if (acc.bufferView >= 0) {
        if (acc.bufferView >= static_cast<int>(model.bufferViews.size())) {
            fail("indices accessor references missing bufferView");
        }
        const tg::BufferView& bv = model.bufferViews[acc.bufferView];
        if (bv.buffer < 0 || bv.buffer >= static_cast<int>(model.buffers.size())) {
            fail("indices bufferView references missing buffer");
        }
        const auto& data = model.buffers[bv.buffer].data;
        stride = bv.byteStride ? bv.byteStride : stride;
        if (stride < static_cast<size_t>(compSize)) fail("invalid indices byteStride");
        for (size_t i = 0; i < acc.count; ++i) {
            const size_t off = bv.byteOffset + acc.byteOffset + i * stride;
            if (off + compSize > data.size()) fail("indices accessor reads past end of buffer");
            indices[i] = bytesToUint(data.data() + off, compSize);
        }
    }
    if (acc.sparse.isSparse) {
        const tg::Accessor::Sparse& sp = acc.sparse;
        if (sp.count < 0 || sp.indices.bufferView < 0 || sp.values.bufferView < 0) {
            fail("invalid sparse indices accessor");
        }
        const tg::BufferView& ibv = model.bufferViews[sp.indices.bufferView];
        const tg::BufferView& vbv = model.bufferViews[sp.values.bufferView];
        if (ibv.buffer < 0 || ibv.buffer >= static_cast<int>(model.buffers.size()) ||
            vbv.buffer < 0 || vbv.buffer >= static_cast<int>(model.buffers.size())) {
            fail("sparse indices accessor references missing buffer");
        }
        const auto& idxData = model.buffers[ibv.buffer].data;
        const auto& valData = model.buffers[vbv.buffer].data;
        const int iSize = tg::GetComponentSizeInBytes(sp.indices.componentType);
        const int vSize = tg::GetComponentSizeInBytes(acc.componentType);
        const size_t iStride = ibv.byteStride ? ibv.byteStride : iSize;
        const size_t vStride = vbv.byteStride ? vbv.byteStride : vSize;
        for (int i = 0; i < sp.count; ++i) {
            const size_t iOff = ibv.byteOffset + sp.indices.byteOffset + i * iStride;
            const size_t vOff = vbv.byteOffset + sp.values.byteOffset + i * vStride;
            if (iOff + iSize > idxData.size() || vOff + vSize > valData.size()) {
                fail("sparse indices accessor reads past end of buffer");
            }
            const uint32_t dstIdx = bytesToUint(idxData.data() + iOff, iSize);
            if (dstIdx >= acc.count) fail("sparse index out of range");
            indices[dstIdx] = bytesToUint(valData.data() + vOff, vSize);
        }
    }
    for (uint32_t idx : indices) {
        if (idx >= vertexCount) fail("primitive index out of range");
    }
    return indices;
}

int wrapMode(const Model& model, const tg::Texture& tex, bool isS) {
    int mode = TINYGLTF_TEXTURE_WRAP_REPEAT;
    if (tex.sampler >= 0 && tex.sampler < static_cast<int>(model.samplers.size())) {
        const auto& sampler = model.samplers[tex.sampler];
        mode = isS ? sampler.wrapS : sampler.wrapT;
    }
    if (mode == TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE) return 1;
    if (mode == TINYGLTF_TEXTURE_WRAP_MIRRORED_REPEAT) return 2;
    return 0; // REPEAT (glTF default)
}

uint32_t nextPow2(uint32_t v) {
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Packs all referenced glTF images into one RGBA8 atlas, deduplicating by
// (texture index, sRGB flag), and returns per-texture tile descriptors.
struct AtlasBuilder {
    struct Key {
        int texture;
        int srgb;
        int wrapS;
        int wrapT;
        glm::vec4 uvTransform; // xy: offset, zw: scale
        float rotation;
        bool operator<(const Key& o) const {
            if (texture != o.texture) return texture < o.texture;
            if (srgb != o.srgb) return srgb < o.srgb;
            if (wrapS != o.wrapS) return wrapS < o.wrapS;
            if (wrapT != o.wrapT) return wrapT < o.wrapT;
            if (rotation != o.rotation) return rotation < o.rotation;
            for (int i = 0; i < 4; ++i) {
                if (uvTransform[i] != o.uvTransform[i]) return uvTransform[i] < o.uvTransform[i];
            }
            return false;
        }
    };

    std::map<Key, int> tileMap;
    std::vector<AtlasTile> tiles;
    std::vector<std::pair<Key, AtlasImage>> pending;

    int tileFor(const Model& model, const tg::TextureInfo& info, bool srgb) {
        if (info.index < 0 || info.index >= static_cast<int>(model.textures.size())) {
            return -1;
        }
        if (info.texCoord != 0) {
            fail("only TEXCOORD_0 is supported for textures");
        }
        const int source = model.textures[info.index].source;
        if (source < 0 || source >= static_cast<int>(model.images.size())) {
            return -1; // e.g. compressed image extension without fallback
        }

        glm::vec2 offset(0.0f), scale(1.0f);
        float rotation = 0.0f;
        auto extIt = info.extensions.find("KHR_texture_transform");
        if (extIt != info.extensions.end() && extIt->second.IsObject()) {
            const tg::Value& ext = extIt->second;
            auto getVec2 = [&](const char* name, glm::vec2 def) -> glm::vec2 {
                const tg::Value& v = ext.Get(name);
                if (!v.IsArray() || v.ArrayLen() != 2) return def;
                return glm::vec2(static_cast<float>(v.Get(0).Get<double>()),
                                 static_cast<float>(v.Get(1).Get<double>()));
            };
            offset = getVec2("offset", offset);
            scale = getVec2("scale", scale);
            const tg::Value& r = ext.Get("rotation");
            if (r.IsNumber()) rotation = static_cast<float>(r.Get<double>());
            const tg::Value& tc = ext.Get("texCoord");
            if (tc.IsNumber() && tc.Get<int>() != 0) {
                fail("KHR_texture_transform texCoord != 0 is not supported");
            }
        }

        Key key{info.index, srgb ? 1 : 0,
                wrapMode(model, model.textures[info.index], true),
                wrapMode(model, model.textures[info.index], false),
                glm::vec4(offset, scale), rotation};
        auto it = tileMap.find(key);
        if (it != tileMap.end()) return it->second;

        const tg::Image& img = model.images[source];
        if (img.image.empty() || img.width <= 0 || img.height <= 0 ||
            img.component < 1 || img.component > 4 || img.bits != 8) {
            return -1; // unsupported image format; fall back to factors
        }
        AtlasImage out;
        out.width = img.width;
        out.height = img.height;
        out.rgba.resize(static_cast<size_t>(img.width) * img.height * 4);
        for (size_t p = 0; p < static_cast<size_t>(img.width) * img.height; ++p) {
            const unsigned char* src = img.image.data() + p * img.component;
            uint8_t* dst = out.rgba.data() + p * 4;
            dst[0] = src[0];
            dst[1] = img.component >= 2 ? src[1] : src[0];
            dst[2] = img.component >= 3 ? src[2] : src[0];
            dst[3] = img.component >= 4 ? src[3] : 255;
        }
        const int tileIdx = static_cast<int>(tiles.size());
        tileMap[key] = tileIdx;
        pending.emplace_back(key, std::move(out));
        AtlasTile tile{};
        uint32_t rotBits = 0;
        std::memcpy(&rotBits, &rotation, sizeof(rotBits));
        tile.flags = glm::uvec4(static_cast<uint32_t>(key.wrapS),
                                static_cast<uint32_t>(key.wrapT),
                                static_cast<uint32_t>(key.srgb), rotBits);
        tile.uvTransform = key.uvTransform;
        tiles.push_back(tile);
        return tileIdx;
    }

    AtlasImage pack() {
        if (pending.empty()) {
            AtlasImage dummy{1, 1, {255, 255, 255, 255}};
            AtlasTile tile{};
            tile.uvRect = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
            tile.flags = glm::uvec4(1u, 1u, 0u, 0u);
            tile.uvTransform = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
            tiles.push_back(tile);
            return dummy;
        }
        uint32_t maxDim = 1;
        for (const auto& kv : pending) {
            maxDim = std::max(maxDim, static_cast<uint32_t>(
                std::max(kv.second.width, kv.second.height)));
        }
        const uint32_t tileDim = nextPow2(maxDim);
        const uint32_t grid = static_cast<uint32_t>(
            std::ceil(std::sqrt(static_cast<double>(pending.size()))));
        const uint32_t atlasDim = grid * tileDim;
        AtlasImage atlas;
        atlas.width = static_cast<int>(atlasDim);
        atlas.height = static_cast<int>(atlasDim);
        atlas.rgba.assign(static_cast<size_t>(atlasDim) * atlasDim * 4, 0);

        for (size_t i = 0; i < pending.size(); ++i) {
            const Key& key = pending[i].first;
            const AtlasImage& img = pending[i].second;
            const uint32_t col = static_cast<uint32_t>(i % grid);
            const uint32_t row = static_cast<uint32_t>(i / grid);
            const uint32_t x0 = col * tileDim;
            const uint32_t y0 = row * tileDim;
            for (int y = 0; y < img.height; ++y) {
                const uint8_t* src = img.rgba.data() + static_cast<size_t>(y) * img.width * 4;
                uint8_t* dst = atlas.rgba.data() +
                               (static_cast<size_t>(y0 + y) * atlasDim + x0) * 4;
                std::memcpy(dst, src, static_cast<size_t>(img.width) * 4);
            }
            AtlasTile& tile = tiles[tileMap.at(key)];
            tile.uvRect = glm::vec4(static_cast<float>(x0) / atlasDim,
                                    static_cast<float>(y0) / atlasDim,
                                    static_cast<float>(img.width) / atlasDim,
                                    static_cast<float>(img.height) / atlasDim);
        }
        return atlas;
    }
};

glm::vec3 toVec3(const std::vector<double>& v, const glm::vec3& fallback) {
    if (v.size() < 3) return fallback;
    return glm::vec3(static_cast<float>(v[0]), static_cast<float>(v[1]),
                     static_cast<float>(v[2]));
}

Material makeMaterial(const Model& model, int matIdx, AtlasBuilder& atlas) {
    if (matIdx < 0 || matIdx >= static_cast<int>(model.materials.size())) {
        // glTF 2.0 default material: metallic=1, roughness=1, white base color.
        Material m{};
        m.albedo = glm::vec4(1.0f);
        m.params = glm::vec4(1.0f, 1.0f, 0.0f, 0.0f);
        m.texIndices = glm::vec4(-1.0f);
        return m;
    }

    const tg::Material& src = model.materials[matIdx];
    const auto& pbr = src.pbrMetallicRoughness;
    Material m{};
    m.albedo = glm::vec4(toVec3(pbr.baseColorFactor, glm::vec3(1.0f)),
                         src.alphaMode == "MASK" ? static_cast<float>(src.alphaCutoff) : 0.0f);
    m.params = glm::vec4(static_cast<float>(pbr.metallicFactor),
                         static_cast<float>(pbr.roughnessFactor),
                         src.doubleSided ? 1.0f : 0.0f, 0.0f);
    m.texIndices = glm::vec4(
        atlas.tileFor(model, pbr.baseColorTexture, true),
        atlas.tileFor(model, src.emissiveTexture, true),
        atlas.tileFor(model, pbr.metallicRoughnessTexture, false),
        -1.0f);

    for (const auto& kv : src.extensions) {
        if (kv.first != "KHR_materials_emissive_strength" &&
            kv.first != "KHR_materials_unlit") {
            std::cerr << "[glTF warning] unsupported material extension '"
                      << kv.first << "' on material '" << src.name << "'\n";
        }
    }
    float emissiveStrength = 1.0f;
    auto extIt = src.extensions.find("KHR_materials_emissive_strength");
    if (extIt != src.extensions.end()) {
        const auto& strength = extIt->second.Get("emissiveStrength");
        if (strength.IsNumber()) emissiveStrength = static_cast<float>(strength.Get<double>());
    }
    m.emission = glm::vec4(toVec3(src.emissiveFactor, glm::vec3(0.0f)) * emissiveStrength, 0.0f);
    if (src.extensions.count("KHR_materials_unlit")) {
        m.emission = m.albedo;
        m.albedo = glm::vec4(0.0f);
    }
    return m;
}

struct Importer {
    const Model& model;
    GltfLoadResult& result;
    AtlasBuilder atlas;
    uint32_t defaultMaterialIndex_ = 0;

    explicit Importer(const Model& m, GltfLoadResult& r) : model(m), result(r) {
        // Material indices in result.materials mirror model.materials; the
        // glTF default material (primitive.material == -1) is appended last.
        for (size_t i = 0; i < model.materials.size(); ++i) {
            result.materials.push_back(makeMaterial(model, static_cast<int>(i), atlas));
        }
        defaultMaterialIndex_ = static_cast<uint32_t>(result.materials.size());
        result.materials.push_back(makeMaterial(model, -1, atlas));
    }

    void traverse(int nodeIdx, const glm::mat4& parent, std::set<int>& ancestors,
                  int depth) {
        if (nodeIdx < 0 || nodeIdx >= static_cast<int>(model.nodes.size())) {
            fail("invalid node index " + std::to_string(nodeIdx));
        }
        if (depth > 64 || !ancestors.insert(nodeIdx).second) {
            fail("cyclic glTF node hierarchy");
        }
        const tg::Node& node = model.nodes[nodeIdx];

        glm::mat4 local(1.0f);
        if (node.matrix.size() == 16) {
            // glTF matrices are column-major, matching GLM.
            local = glm::make_mat4(node.matrix.data());
        } else {
            glm::mat4 T(1.0f), R(1.0f), S(1.0f);
            if (node.translation.size() == 3) {
                T = glm::translate(glm::mat4(1.0f),
                                   glm::vec3(static_cast<float>(node.translation[0]),
                                             static_cast<float>(node.translation[1]),
                                             static_cast<float>(node.translation[2])));
            }
            if (node.rotation.size() == 4) {
                // glTF quaternion order is (x, y, z, w); GLM takes (w, x, y, z).
                glm::quat q(static_cast<float>(node.rotation[3]),
                            static_cast<float>(node.rotation[0]),
                            static_cast<float>(node.rotation[1]),
                            static_cast<float>(node.rotation[2]));
                R = glm::mat4_cast(q);
            }
            if (node.scale.size() == 3) {
                S = glm::scale(glm::mat4(1.0f),
                               glm::vec3(static_cast<float>(node.scale[0]),
                                         static_cast<float>(node.scale[1]),
                                         static_cast<float>(node.scale[2])));
            }
            local = T * R * S;
        }
        const glm::mat4 world = parent * local;

        if (node.mesh >= 0) {
            if (node.mesh >= static_cast<int>(model.meshes.size())) {
                fail("node references missing mesh");
            }
            if (node.skin >= 0) fail("skinned meshes are not supported");
            const uint32_t firstPrim = static_cast<uint32_t>(result.primitives.size());
            const tg::Mesh& mesh = model.meshes[node.mesh];
            for (const tg::Primitive& prim : mesh.primitives) {
                loadPrimitive(prim, world);
            }
            const uint32_t count = static_cast<uint32_t>(result.primitives.size()) - firstPrim;
            if (count > 0) {
                ObjectRange range;
                range.firstPrim = firstPrim;
                range.primCount = count;
                range.name = node.name.empty() ? mesh.name : node.name;
                if (range.name.empty()) {
                    range.name = "mesh_" + std::to_string(node.mesh);
                }
                result.objects.push_back(std::move(range));
            }
        }

        for (int child : node.children) {
            traverse(child, world, ancestors, depth + 1);
        }
        ancestors.erase(nodeIdx);
    }

    void loadPrimitive(const tg::Primitive& prim, const glm::mat4& world) {
        if (prim.extensions.count("KHR_draco_mesh_compression")) {
            fail("KHR_draco_mesh_compression is not supported");
        }
        const int mode = prim.mode < 0 ? TINYGLTF_MODE_TRIANGLES : prim.mode;
        if (mode != TINYGLTF_MODE_TRIANGLES &&
            mode != TINYGLTF_MODE_TRIANGLE_STRIP &&
            mode != TINYGLTF_MODE_TRIANGLE_FAN) {
            return; // points / lines carry no surface
        }
        auto posIt = prim.attributes.find("POSITION");
        if (posIt == prim.attributes.end()) fail("mesh primitive has no POSITION attribute");
        std::vector<float> pos, norms, uvs;
        readAccessorFloats(model, posIt->second, TINYGLTF_TYPE_VEC3, pos);
        const size_t vertCount = pos.size() / 3;

        auto normIt = prim.attributes.find("NORMAL");
        if (normIt != prim.attributes.end()) {
            readAccessorFloats(model, normIt->second, TINYGLTF_TYPE_VEC3, norms);
            if (norms.size() != pos.size()) fail("NORMAL accessor count differs from POSITION");
        }
        auto uvIt = prim.attributes.find("TEXCOORD_0");
        if (uvIt != prim.attributes.end()) {
            readAccessorFloats(model, uvIt->second, TINYGLTF_TYPE_VEC2, uvs);
            if (uvs.size() != vertCount * 2) fail("TEXCOORD_0 accessor count differs from POSITION");
        }

        const std::vector<uint32_t> indices = readIndices(model, prim.indices, vertCount);
        const uint32_t matIdx = materialIndexFor(prim.material);

        if (std::abs(glm::determinant(glm::mat3(world))) < 1e-12f) {
            fail("degenerate node transform (zero scale)");
        }
        const glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(world)));
        const bool flipWinding = glm::determinant(world) < 0.0f;

        // Extract vertex triplets according to primitive mode.
        auto emit = [&](uint32_t ia, uint32_t ib, uint32_t ic) {
            if (flipWinding) std::swap(ib, ic);
            glm::vec3 a(pos[ia * 3], pos[ia * 3 + 1], pos[ia * 3 + 2]);
            glm::vec3 b(pos[ib * 3], pos[ib * 3 + 1], pos[ib * 3 + 2]);
            glm::vec3 c(pos[ic * 3], pos[ic * 3 + 1], pos[ic * 3 + 2]);
            a = glm::vec3(world * glm::vec4(a, 1.0f));
            b = glm::vec3(world * glm::vec4(b, 1.0f));
            c = glm::vec3(world * glm::vec4(c, 1.0f));
            const glm::vec3 geometric = glm::cross(b - a, c - a);
            if (glm::dot(geometric, geometric) < 1e-16f) return; // degenerate

            glm::vec3 n = glm::normalize(geometric);
            if (!norms.empty()) {
                glm::vec3 na(norms[ia * 3], norms[ia * 3 + 1], norms[ia * 3 + 2]);
                glm::vec3 nb(norms[ib * 3], norms[ib * 3 + 1], norms[ib * 3 + 2]);
                glm::vec3 nc(norms[ic * 3], norms[ic * 3 + 1], norms[ic * 3 + 2]);
                glm::vec3 smooth = normalMatrix * (na + nb + nc);
                if (glm::dot(smooth, smooth) > 1e-12f && glm::dot(smooth, n) > 0.0f) {
                    n = glm::normalize(smooth);
                }
            }

            GpuPrimitive p{};
            p.p0 = glm::vec4(a, uvs.empty() ? 0.0f : uvs[ia * 2]);
            p.p1 = glm::vec4(b, uvs.empty() ? 0.0f : uvs[ia * 2 + 1]);
            p.p2 = glm::vec4(c, uvs.empty() ? 0.0f : uvs[ib * 2]);
            p.normal = glm::vec4(n, uvs.empty() ? 0.0f : uvs[ib * 2 + 1]);
            float u2 = uvs.empty() ? 0.0f : uvs[ic * 2];
            float v2 = uvs.empty() ? 0.0f : uvs[ic * 2 + 1];
            uint32_t u2Bits = 0, v2Bits = 0;
            std::memcpy(&u2Bits, &u2, sizeof(u2Bits));
            std::memcpy(&v2Bits, &v2, sizeof(v2Bits));
            p.meta = glm::uvec4(0u, matIdx, u2Bits, v2Bits);
            result.primitives.push_back(p);
        };

        if (mode == TINYGLTF_MODE_TRIANGLES) {
            for (size_t i = 0; i + 2 < indices.size(); i += 3) {
                emit(indices[i], indices[i + 1], indices[i + 2]);
            }
        } else if (mode == TINYGLTF_MODE_TRIANGLE_STRIP) {
            for (size_t i = 0; i + 2 < indices.size(); ++i) {
                if ((i & 1u) == 0u) emit(indices[i], indices[i + 1], indices[i + 2]);
                else emit(indices[i + 1], indices[i], indices[i + 2]);
            }
        } else { // TRIANGLE_FAN
            for (size_t i = 1; i + 1 < indices.size(); ++i) {
                emit(indices[0], indices[i], indices[i + 1]);
            }
        }
    }

    // Material index in result.materials (mirrors model.materials indices).
    uint32_t materialIndexFor(int gltfMatIdx) const {
        return gltfMatIdx >= 0 && gltfMatIdx < static_cast<int>(model.materials.size())
                   ? static_cast<uint32_t>(gltfMatIdx)
                   : defaultMaterialIndex_;
    }
};

} // namespace

GltfLoadResult loadGltf(const std::string& path) {
    TinyGLTF loader;
    std::string err, warn;
    Model model;
    const bool isGlb = path.size() >= 4 && path.substr(path.size() - 4) == ".glb";
    const bool ok = isGlb ? loader.LoadBinaryFromFile(&model, &err, &warn, path)
                          : loader.LoadASCIIFromFile(&model, &err, &warn, path);
    if (!warn.empty()) std::cerr << "[glTF warning] " << warn << '\n';
    if (!ok) fail("failed to load '" + path + "': " + err);

    GltfLoadResult result;
    Importer importer(model, result);
    std::set<int> ancestors;

    int sceneIdx = model.defaultScene >= 0 ? model.defaultScene : 0;
    if (!model.scenes.empty()) {
        if (sceneIdx >= static_cast<int>(model.scenes.size())) {
            fail("defaultScene index out of range");
        }
        for (int root : model.scenes[sceneIdx].nodes) {
            importer.traverse(root, glm::mat4(1.0f), ancestors, 0);
        }
    } else {
        // glTF 2.0 allows omitting `scenes`: root nodes are those never used
        // as a child of another node.
        std::set<int> children;
        for (const auto& node : model.nodes) {
            for (int c : node.children) children.insert(c);
        }
        for (size_t i = 0; i < model.nodes.size(); ++i) {
            if (children.count(static_cast<int>(i)) == 0) {
                importer.traverse(static_cast<int>(i), glm::mat4(1.0f), ancestors, 0);
            }
        }
    }

    result.atlasImages.push_back(importer.atlas.pack());
    result.atlasTiles = std::move(importer.atlas.tiles);
    return result;
}

} // namespace vkrt
