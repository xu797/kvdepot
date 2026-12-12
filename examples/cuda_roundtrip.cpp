#include <cuda_runtime_api.h>

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "kvdepot/cuda_transfer.hpp"

namespace {

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw kvdepot::CudaError(result, operation);
    }
}

struct DeviceDeleter {
    void operator()(void* pointer) const noexcept { (void)cudaFree(pointer); }
};

std::unique_ptr<void, DeviceDeleter> allocate_device(std::size_t bytes) {
    void* pointer = nullptr;
    check(cudaMalloc(&pointer, bytes), "cudaMalloc");
    return std::unique_ptr<void, DeviceDeleter>(pointer);
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    try {
        constexpr std::size_t block_bytes = 16384;
        check(cudaSetDevice(0), "cudaSetDevice");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        auto source = allocate_device(block_bytes);
        auto destination = allocate_device(block_bytes);
        kvdepot::HostStore store(4 * block_bytes);
        // Declared after the device buffers so outstanding work drains first.
        kvdepot::CudaTransfer transfer(block_bytes);
        const kvdepot::BlockKey key{"demo-model/layout-v1",
                                    kvdepot::DataType::float16,
                                    4,
                                    64,
                                    16,
                                    0,
                                    0,
                                    std::vector<std::int32_t>(16, 42),
                                    {}};
        kvdepot::ByteBuffer original(block_bytes);
        for (std::size_t i = 0; i < original.size(); ++i) {
            original[i] = static_cast<std::byte>(i % 251);
        }
        check(cudaMemcpy(source.get(), original.data(), block_bytes, cudaMemcpyHostToDevice),
              "Initialize source");
        check(cudaStreamSynchronize(nullptr), "Wait for source initialization");

        require(
            transfer.begin_save(key, source.get(), block_bytes) == kvdepot::TransferStatus::started,
            "Save did not start");
        require(transfer.finish_save(store) == kvdepot::PutStatus::inserted, "Host commit failed");
        require(transfer.begin_restore(store, key, destination.get(), block_bytes) ==
                    kvdepot::TransferStatus::started,
                "Restore did not start");
        transfer.finish_restore();
        kvdepot::ByteBuffer restored(block_bytes);
        check(cudaMemcpy(restored.data(), destination.get(), block_bytes, cudaMemcpyDeviceToHost),
              "Read back restored bytes");
        require(restored == original, "Roundtrip bytes mismatch");
        std::cout << "device=" << properties.name << " restored_bytes=" << restored.size()
                  << " pinned_capacity=" << transfer.staging_capacity_bytes()
                  << " host_bytes=" << store.bytes_used() << " validation=passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "CUDA example failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
