#pragma once

// Lightweight Vulkan render graph (frame graph).
//
// Features:
//   - Virtual resource handles for imported VkImages (with per-mip subresource
//     state tracking) and VkBuffers.
//   - Declarative pass definitions with typed read/write/read-write usages
//     mapped automatically to Vulkan layouts, access masks, and pipeline stages.
//   - Automatic dependency graph construction (RAW, WAR, WAW edges), dead-pass
//     culling from side-effect/output passes, and deterministic topological sort.
//   - Automatic minimal barrier batching and contiguous mip-range merging.
//   - Support for VkRenderPass-owned finalLayout transitions (no redundant
//     barriers) and optional graph summary printing.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace vkrt {

struct RgImageHandle {
    uint32_t index = UINT32_MAX;
    bool valid() const { return index != UINT32_MAX; }
};

struct RgBufferHandle {
    uint32_t index = UINT32_MAX;
    bool valid() const { return index != UINT32_MAX; }
};

enum class RgImageUsage {
    None,
    ColorAttachmentWrite,
    DepthAttachmentWrite,
    ComputeStorageWrite,
    ComputeStorageRead,
    ComputeStorageReadWrite,
    ComputeSampledRead,
    FragmentSampledRead,
    TransferSrc,
    TransferDst,
};

enum class RgBufferUsage {
    ComputeRead,
    ComputeWrite,
    ComputeReadWrite,
};

struct RgState {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkAccessFlags access = 0;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
};

struct RgBufferState {
    VkAccessFlags access = 0;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
};

inline RgState imageUsageToState(RgImageUsage usage) {
    switch (usage) {
        case RgImageUsage::ColorAttachmentWrite:
            return {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
        case RgImageUsage::DepthAttachmentWrite:
            return {VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT};
        case RgImageUsage::ComputeStorageWrite:
            return {VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        case RgImageUsage::ComputeStorageRead:
            return {VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        case RgImageUsage::ComputeStorageReadWrite:
            return {VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        case RgImageUsage::ComputeSampledRead:
            return {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        case RgImageUsage::FragmentSampledRead:
            return {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT};
        case RgImageUsage::TransferSrc:
            return {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT};
        case RgImageUsage::TransferDst:
            return {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT};
        case RgImageUsage::None:
        default:
            return {};
    }
}

inline RgBufferState bufferUsageToState(RgBufferUsage usage) {
    switch (usage) {
        case RgBufferUsage::ComputeRead:
            return {VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        case RgBufferUsage::ComputeWrite:
            return {VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        case RgBufferUsage::ComputeReadWrite:
            return {VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
        default:
            return {};
    }
}

inline bool isImageWrite(RgImageUsage u) {
    return u == RgImageUsage::ColorAttachmentWrite ||
           u == RgImageUsage::DepthAttachmentWrite ||
           u == RgImageUsage::ComputeStorageWrite ||
           u == RgImageUsage::ComputeStorageReadWrite ||
           u == RgImageUsage::TransferDst;
}

inline bool isBufferWrite(RgBufferUsage u) {
    return u == RgBufferUsage::ComputeWrite ||
           u == RgBufferUsage::ComputeReadWrite;
}

class RenderGraph {
public:
    class PassBuilder {
    public:
        PassBuilder(RenderGraph& rg, uint32_t passIndex) : rg_(rg), passIndex_(passIndex) {}

        PassBuilder& readImage(RgImageHandle img, RgImageUsage usage,
                               uint32_t baseMip = 0, uint32_t levelCount = 0) {
            addImageAccess(img, usage, false, baseMip, levelCount, false, {});
            return *this;
        }

        // Declares a write (with optional render-pass-owned layout override:
        // if skipPreBarrier is true, the VkRenderPass handles initialLayout;
        // if hasPostState is true, the graph records postState as the state
        // left behind by the VkRenderPass finalLayout / subpass dependency).
        PassBuilder& writeImage(RgImageHandle img, RgImageUsage usage,
                                uint32_t baseMip = 0, uint32_t levelCount = 0,
                                bool skipPreBarrier = false,
                                bool hasPostState = false,
                                RgState postState = {}) {
            addImageAccess(img, usage, true, baseMip, levelCount,
                           skipPreBarrier, hasPostState, postState);
            return *this;
        }

        PassBuilder& readBuffer(RgBufferHandle buf,
                                RgBufferUsage usage = RgBufferUsage::ComputeRead) {
            addBufferAccess(buf, usage, false);
            return *this;
        }

        PassBuilder& writeBuffer(RgBufferHandle buf,
                                 RgBufferUsage usage = RgBufferUsage::ComputeWrite) {
            addBufferAccess(buf, usage, true);
            return *this;
        }

        PassBuilder& readWriteBuffer(RgBufferHandle buf) {
            addBufferAccess(buf, RgBufferUsage::ComputeReadWrite, true);
            return *this;
        }

        PassBuilder& setSideEffect(bool value = true) {
            rg_.passes_[passIndex_].sideEffect = value;
            return *this;
        }

    private:
        void addImageAccess(RgImageHandle img, RgImageUsage usage, bool isWrite,
                            uint32_t baseMip, uint32_t levelCount,
                            bool skipPreBarrier, bool hasPostState = false,
                            RgState postState = {}) {
            const ImageResource& res = rg_.images_.at(img.index);
            const uint32_t count = (levelCount == 0u) ? (res.mipLevels - baseMip) : levelCount;
            if (baseMip >= res.mipLevels || baseMip + count > res.mipLevels) {
                throw std::runtime_error("RenderGraph: mip range out of bounds for " + res.name);
            }
            ImageAccess acc{};
            acc.handle = img;
            acc.usage = usage;
            acc.isWrite = isWrite || isImageWrite(usage);
            acc.baseMip = baseMip;
            acc.levelCount = count;
            acc.skipPreBarrier = skipPreBarrier;
            acc.hasPostState = hasPostState;
            acc.postState = postState;
            rg_.passes_[passIndex_].imageAccesses.push_back(acc);
        }

        void addBufferAccess(RgBufferHandle buf, RgBufferUsage usage, bool isWrite) {
            BufferAccess acc{};
            acc.handle = buf;
            acc.usage = usage;
            acc.isWrite = isWrite || isBufferWrite(usage);
            rg_.passes_[passIndex_].bufferAccesses.push_back(acc);
        }

        RenderGraph& rg_;
        uint32_t passIndex_;
    };

    RgImageHandle importImage(std::string name, VkImage image,
                              VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                              uint32_t mipLevels = 1,
                              RgState initialState = {}) {
        ImageResource res{};
        res.name = std::move(name);
        res.image = image;
        res.aspect = aspect;
        res.mipLevels = mipLevels;
        res.substates.assign(mipLevels, initialState);
        const uint32_t idx = static_cast<uint32_t>(images_.size());
        images_.push_back(std::move(res));
        return RgImageHandle{idx};
    }

    RgBufferHandle importBuffer(std::string name, VkBuffer buffer,
                                VkDeviceSize offset = 0,
                                VkDeviceSize size = VK_WHOLE_SIZE,
                                RgBufferState initialState = {}) {
        BufferResource res{};
        res.name = std::move(name);
        res.buffer = buffer;
        res.offset = offset;
        res.size = size;
        res.state = initialState;
        const uint32_t idx = static_cast<uint32_t>(buffers_.size());
        buffers_.push_back(std::move(res));
        return RgBufferHandle{idx};
    }

    void addPass(std::string name,
                 const std::function<void(PassBuilder&)>& setup,
                 std::function<void(VkCommandBuffer)> execute) {
        Pass pass{};
        pass.name = std::move(name);
        pass.execute = std::move(execute);
        const uint32_t idx = static_cast<uint32_t>(passes_.size());
        passes_.push_back(std::move(pass));
        PassBuilder builder(*this, idx);
        setup(builder);
    }

    // Builds the dependency DAG (RAW / WAR / WAW), culls unreachable passes
    // from side-effect passes, and computes a deterministic topological order.
    void compile() {
        const uint32_t passCount = static_cast<uint32_t>(passes_.size());
        std::vector<std::vector<uint32_t>> adj(passCount);
        std::vector<std::vector<uint32_t>> revAdj(passCount);

        auto addEdge = [&](uint32_t from, uint32_t to) {
            if (from == to) return;
            auto& out = adj[from];
            if (std::find(out.begin(), out.end(), to) == out.end()) {
                out.push_back(to);
                revAdj[to].push_back(from);
            }
        };

        // Per-subresource last writer & readers since last write.
        struct HazardState {
            uint32_t lastWriter = UINT32_MAX;
            std::vector<uint32_t> readersSinceWrite;
        };
        std::vector<std::vector<HazardState>> imgHazards(images_.size());
        for (size_t i = 0; i < images_.size(); ++i) {
            imgHazards[i].resize(images_[i].mipLevels);
        }
        std::vector<HazardState> bufHazards(buffers_.size());

        for (uint32_t p = 0; p < passCount; ++p) {
            const Pass& pass = passes_[p];
            for (const ImageAccess& acc : pass.imageAccesses) {
                for (uint32_t m = acc.baseMip; m < acc.baseMip + acc.levelCount; ++m) {
                    HazardState& hz = imgHazards[acc.handle.index][m];
                    if (hz.lastWriter != UINT32_MAX) {
                        addEdge(hz.lastWriter, p); // RAW or WAW
                    }
                    if (acc.isWrite) {
                        for (uint32_t reader : hz.readersSinceWrite) {
                            addEdge(reader, p); // WAR
                        }
                        hz.readersSinceWrite.clear();
                        hz.lastWriter = p;
                    } else {
                        hz.readersSinceWrite.push_back(p);
                    }
                }
            }
            for (const BufferAccess& acc : pass.bufferAccesses) {
                HazardState& hz = bufHazards[acc.handle.index];
                if (hz.lastWriter != UINT32_MAX) {
                    addEdge(hz.lastWriter, p); // RAW or WAW
                }
                if (acc.isWrite) {
                    for (uint32_t reader : hz.readersSinceWrite) {
                        addEdge(reader, p); // WAR
                    }
                    hz.readersSinceWrite.clear();
                    hz.lastWriter = p;
                } else {
                    hz.readersSinceWrite.push_back(p);
                }
            }
        }

        // Backward reachability from side-effect passes (dead-pass culling).
        std::vector<bool> alive(passCount, false);
        std::queue<uint32_t> q;
        for (uint32_t p = 0; p < passCount; ++p) {
            if (passes_[p].sideEffect) {
                alive[p] = true;
                q.push(p);
            }
        }
        while (!q.empty()) {
            const uint32_t cur = q.front();
            q.pop();
            for (uint32_t dep : revAdj[cur]) {
                if (!alive[dep]) {
                    alive[dep] = true;
                    q.push(dep);
                }
            }
        }

        // Kahn's topological sort over live passes, breaking ties by declaration index.
        std::vector<uint32_t> indegree(passCount, 0);
        uint32_t aliveCount = 0;
        for (uint32_t p = 0; p < passCount; ++p) {
            if (!alive[p]) continue;
            ++aliveCount;
            for (uint32_t nxt : adj[p]) {
                if (alive[nxt]) ++indegree[nxt];
            }
        }

        using MinHeap = std::priority_queue<uint32_t, std::vector<uint32_t>,
                                            std::greater<uint32_t>>;
        MinHeap ready;
        for (uint32_t p = 0; p < passCount; ++p) {
            if (alive[p] && indegree[p] == 0) ready.push(p);
        }

        executionOrder_.clear();
        executionOrder_.reserve(aliveCount);
        while (!ready.empty()) {
            const uint32_t cur = ready.top();
            ready.pop();
            executionOrder_.push_back(cur);
            for (uint32_t nxt : adj[cur]) {
                if (!alive[nxt]) continue;
                if (--indegree[nxt] == 0) ready.push(nxt);
            }
        }
        if (executionOrder_.size() != aliveCount) {
            throw std::runtime_error("RenderGraph: cycle detected in pass dependency graph");
        }
        compiledDeps_ = std::move(revAdj);
        culledCount_ = passCount - aliveCount;
        compiled_ = true;
    }

    // Emits minimal batched barriers before each pass and executes the pass.
    void execute(VkCommandBuffer cmd) {
        if (!compiled_) compile();

        for (uint32_t p : executionOrder_) {
            const Pass& pass = passes_[p];
            std::vector<VkImageMemoryBarrier> imgBarriers;
            std::vector<VkBufferMemoryBarrier> bufBarriers;
            VkPipelineStageFlags srcStages = 0;
            VkPipelineStageFlags dstStages = 0;

            for (const ImageAccess& acc : pass.imageAccesses) {
                ImageResource& res = images_[acc.handle.index];
                const RgState needed = imageUsageToState(acc.usage);

                if (!acc.skipPreBarrier) {
                    uint32_t runStart = acc.baseMip;
                    const uint32_t endMip = acc.baseMip + acc.levelCount;
                    while (runStart < endMip) {
                        const RgState cur = res.substates[runStart];
                        uint32_t runEnd = runStart + 1;
                        while (runEnd < endMip &&
                               res.substates[runEnd].layout == cur.layout &&
                               res.substates[runEnd].access == cur.access &&
                               res.substates[runEnd].stage == cur.stage) {
                            ++runEnd;
                        }

                        const bool needsBarrier =
                            cur.layout != needed.layout ||
                            acc.isWrite ||
                            (cur.access & VK_ACCESS_SHADER_WRITE_BIT) != 0 ||
                            (cur.access & VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) != 0 ||
                            (cur.access & VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) != 0 ||
                            (cur.access & VK_ACCESS_TRANSFER_WRITE_BIT) != 0;

                        if (needsBarrier) {
                            VkImageMemoryBarrier b{};
                            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            b.oldLayout = cur.layout;
                            b.newLayout = needed.layout;
                            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            b.image = res.image;
                            b.subresourceRange = {res.aspect, runStart, runEnd - runStart, 0, 1};
                            b.srcAccessMask = cur.access;
                            b.dstAccessMask = needed.access;
                            imgBarriers.push_back(b);
                            srcStages |= cur.stage;
                            dstStages |= needed.stage;
                        }
                        runStart = runEnd;
                    }
                }
            }

            for (const BufferAccess& acc : pass.bufferAccesses) {
                BufferResource& res = buffers_[acc.handle.index];
                const RgBufferState needed = bufferUsageToState(acc.usage);
                const bool needsBarrier =
                    acc.isWrite ||
                    (res.state.access & VK_ACCESS_SHADER_WRITE_BIT) != 0;
                if (needsBarrier) {
                    VkBufferMemoryBarrier b{};
                    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    b.srcAccessMask = res.state.access;
                    b.dstAccessMask = needed.access;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.buffer = res.buffer;
                    b.offset = res.offset;
                    b.size = res.size;
                    bufBarriers.push_back(b);
                    srcStages |= res.state.stage;
                    dstStages |= needed.stage;
                }
            }

            if (!imgBarriers.empty() || !bufBarriers.empty()) {
                if (srcStages == 0) srcStages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                if (dstStages == 0) dstStages = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
                vkCmdPipelineBarrier(cmd, srcStages, dstStages, 0, 0, nullptr,
                                     static_cast<uint32_t>(bufBarriers.size()),
                                     bufBarriers.empty() ? nullptr : bufBarriers.data(),
                                     static_cast<uint32_t>(imgBarriers.size()),
                                     imgBarriers.empty() ? nullptr : imgBarriers.data());
            }

            pass.execute(cmd);

            // Commit post-pass states.
            for (const ImageAccess& acc : pass.imageAccesses) {
                ImageResource& res = images_[acc.handle.index];
                const RgState after = acc.hasPostState ? acc.postState
                                                       : imageUsageToState(acc.usage);
                for (uint32_t m = acc.baseMip; m < acc.baseMip + acc.levelCount; ++m) {
                    res.substates[m] = after;
                }
            }
            for (const BufferAccess& acc : pass.bufferAccesses) {
                buffers_[acc.handle.index].state = bufferUsageToState(acc.usage);
            }
        }
    }

    void dumpSummary(std::ostream& os) const {
        os << "RenderGraph: " << executionOrder_.size() << " active passes, "
           << culledCount_ << " culled\n";
        for (size_t i = 0; i < executionOrder_.size(); ++i) {
            const uint32_t p = executionOrder_[i];
            os << "  [" << i << "] " << passes_[p].name;
            if (!compiledDeps_[p].empty()) {
                os << "  <- ";
                for (size_t d = 0; d < compiledDeps_[p].size(); ++d) {
                    if (d > 0) os << ", ";
                    os << passes_[compiledDeps_[p][d]].name;
                }
            }
            os << '\n';
        }
    }

private:
    struct ImageResource {
        std::string name;
        VkImage image = VK_NULL_HANDLE;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t mipLevels = 1;
        std::vector<RgState> substates;
    };

    struct BufferResource {
        std::string name;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize size = VK_WHOLE_SIZE;
        RgBufferState state;
    };

    struct ImageAccess {
        RgImageHandle handle;
        RgImageUsage usage = RgImageUsage::None;
        bool isWrite = false;
        uint32_t baseMip = 0;
        uint32_t levelCount = 1;
        bool skipPreBarrier = false;
        bool hasPostState = false;
        RgState postState{};
    };

    struct BufferAccess {
        RgBufferHandle handle;
        RgBufferUsage usage = RgBufferUsage::ComputeRead;
        bool isWrite = false;
    };

    struct Pass {
        std::string name;
        std::vector<ImageAccess> imageAccesses;
        std::vector<BufferAccess> bufferAccesses;
        std::function<void(VkCommandBuffer)> execute;
        bool sideEffect = false;
    };

    std::vector<ImageResource> images_;
    std::vector<BufferResource> buffers_;
    std::vector<Pass> passes_;
    std::vector<uint32_t> executionOrder_;
    std::vector<std::vector<uint32_t>> compiledDeps_;
    uint32_t culledCount_ = 0;
    bool compiled_ = false;
};

} // namespace vkrt
