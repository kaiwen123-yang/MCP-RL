// Encode independent 64 KiB raw RFC1951 streams from one real material array.
#include <cuda_runtime_api.h>
#include <nvcomp/deflate.h>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t chunk_size = 65536;
constexpr std::size_t max_batch = 128;
constexpr nvcompBatchedDeflateCompressOpts_t options{2, {}};

void check(cudaError_t rc, const char* op) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}

void check(nvcompStatus_t rc, const char* op) {
    if (rc != nvcompSuccess) throw std::runtime_error(std::string(op) + ": nvCOMP " + std::to_string(rc));
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::size_t output_stride() {
    nvcompAlignmentRequirements_t alignment{};
    std::size_t bytes = 0;
    check(nvcompBatchedDeflateCompressGetRequiredAlignments(options, &alignment), "Deflate alignment");
    check(nvcompBatchedDeflateCompressGetMaxOutputChunkSize(chunk_size, options, &bytes), "Deflate bound");
    return align_up(bytes, std::max<std::size_t>(256, alignment.output));
}

struct Workspace {
    cudaStream_t stream{};
    unsigned char* base{};
    std::size_t extent{};
    Workspace() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream"); }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace() {
        if (base) cudaFree(base);
        if (stream) cudaStreamDestroy(stream);
    }
    std::size_t reserve(std::size_t bytes) {
        std::size_t offset = align_up(extent, 256);
        extent = offset + bytes;
        return offset;
    }
};

void compress(const unsigned char* input, std::size_t size, unsigned char* output,
              std::size_t stride, std::size_t* sizes) {
    if (size == 0) return;
    const std::size_t packed_stride = output_stride();
    if (stride < packed_stride) throw std::invalid_argument("output stride below nvCOMP bound");
    const std::size_t chunks = 1 + (size - 1) / chunk_size;
    const std::size_t capacity = std::min(chunks, max_batch);
    Workspace w;
    std::size_t scratch_size = 0;
    check(nvcompBatchedDeflateCompressGetTempSize(capacity, chunk_size, options, &scratch_size,
                                                  capacity * chunk_size, w.stream), "Deflate scratch");
    const auto src = w.reserve(capacity * chunk_size);
    const auto dst = w.reserve(capacity * packed_stride);
    const auto src_list = w.reserve(capacity * sizeof(void*));
    const auto dst_list = w.reserve(capacity * sizeof(void*));
    const auto in_size = w.reserve(capacity * sizeof(std::size_t));
    const auto out_size = w.reserve(capacity * sizeof(std::size_t));
    const auto status = w.reserve(capacity * sizeof(nvcompStatus_t));
    const auto scratch = w.reserve(scratch_size);
    check(cudaMalloc(reinterpret_cast<void**>(&w.base), w.extent), "allocate Deflate batch");
    std::vector<const void*> inputs(capacity);
    std::vector<void*> outputs(capacity);
    std::vector<std::size_t> lengths(capacity, chunk_size);
    std::vector<nvcompStatus_t> statuses(capacity);
    for (std::size_t i = 0; i < capacity; ++i) {
        inputs[i] = w.base + src + i * chunk_size;
        outputs[i] = w.base + dst + i * packed_stride;
    }
    auto upload = [&](std::size_t offset, const void* host, std::size_t bytes) {
        check(cudaMemcpyAsync(w.base + offset, host, bytes, cudaMemcpyHostToDevice, w.stream), "upload Deflate input");
    };
    upload(src_list, inputs.data(), capacity * sizeof(void*));
    upload(dst_list, outputs.data(), capacity * sizeof(void*));
    check(cudaMemsetAsync(w.base + dst, 0, capacity * packed_stride, w.stream), "initialize output padding");
    for (std::size_t start = 0; start < chunks; start += capacity) {
        const std::size_t count = std::min(capacity, chunks - start);
        const std::size_t bytes = std::min(size - start * chunk_size, count * chunk_size);
        lengths[count - 1] = bytes - (count - 1) * chunk_size;
        upload(src, input + start * chunk_size, bytes);
        upload(in_size, lengths.data(), count * sizeof(std::size_t));
        check(nvcompBatchedDeflateCompressAsync(
                  reinterpret_cast<const void* const*>(w.base + src_list),
                  reinterpret_cast<const std::size_t*>(w.base + in_size), chunk_size, count,
                  w.base + scratch, scratch_size, reinterpret_cast<void* const*>(w.base + dst_list),
                  reinterpret_cast<std::size_t*>(w.base + out_size), options,
                  reinterpret_cast<nvcompStatus_t*>(w.base + status), w.stream), "Deflate batch");
        check(cudaMemcpyAsync(sizes + start, w.base + out_size, count * sizeof(std::size_t),
                              cudaMemcpyDeviceToHost, w.stream), "read compressed sizes");
        check(cudaMemcpyAsync(statuses.data(), w.base + status, count * sizeof(nvcompStatus_t),
                              cudaMemcpyDeviceToHost, w.stream), "read chunk statuses");
        check(cudaMemcpy2DAsync(output + start * stride, stride, w.base + dst, packed_stride, packed_stride,
                                count, cudaMemcpyDeviceToHost, w.stream), "read Deflate streams");
        check(cudaStreamSynchronize(w.stream), "finish Deflate batch");
        for (std::size_t i = 0; i < count; ++i) {
            check(statuses[i], "Deflate chunk");
            if (!sizes[start + i] || sizes[start + i] > packed_stride)
                throw std::runtime_error("nvCOMP returned an invalid compressed size");
        }
    }
}
}  // namespace

extern "C" std::size_t w62_deflate_stride() {
    try { return output_stride(); }
    catch (const std::exception&) { return 0; }
}

extern "C" int w62_deflate_chunks(const unsigned char* input, std::size_t size, unsigned char* output,
                                  std::size_t stride, std::size_t* compressed_sizes,
                                  char* error, std::size_t error_len) {
    try {
        compress(input, size, output, stride, compressed_sizes);
        return 0;
    } catch (const std::exception& e) {
        if (error_len) std::snprintf(error, error_len, "%s", e.what());
        return 1;
    }
}
