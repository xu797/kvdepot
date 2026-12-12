#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <stdexcept>

#include "kvdepot/host_store.hpp"

namespace kvdepot {

class CudaError : public std::runtime_error {
   public:
    CudaError(cudaError_t code, const char* operation);
    [[nodiscard]] cudaError_t code() const noexcept { return code_; }

   private:
    cudaError_t code_;
};

enum class TransferStatus {
    started,
    busy,
    invalid_key,
    invalid_buffer,
    too_large,
    cache_miss,
};

enum class TransferState { idle, saving, restoring, failed };

// A bounded, reusable one-slot pinned staging pool for one CUDA device.
// Single-threaded, including const methods. The caller owns all device buffers.
// CUDA failures throw CudaError; invalid operation ordering throws logic_error.
class CudaTransfer {
   public:
    // Captures the current CUDA device. Allocates one pinned buffer, stream and
    // event. Zero capacity throws invalid_argument; allocation failures throw.
    explicit CudaTransfer(std::size_t staging_capacity_bytes);
    // Waits for queued work, discards an uncommitted save, and releases resources.
    // Destruction cannot report CUDA errors; use finish/cancel to observe errors.
    ~CudaTransfer();

    CudaTransfer(const CudaTransfer&) = delete;
    CudaTransfer& operator=(const CudaTransfer&) = delete;
    CudaTransfer(CudaTransfer&&) = delete;
    CudaTransfer& operator=(CudaTransfer&&) = delete;

    // Copies device bytes to staging; does not touch HostStore yet.
    // The source must contain at least bytes and remain alive/unchanged until
    // completion. producer_ready optionally orders work from another stream.
    [[nodiscard]] TransferStatus begin_save(BlockKey key, const void* device_source,
                                            std::size_t bytes,
                                            cudaEvent_t producer_ready = nullptr);
    // Waits, copies staging into owned bytes and commits to store. A returned
    // PutStatus releases the slot, including rejection. CPU allocation failures
    // keep the completed transfer available for retry or cancel.
    [[nodiscard]] PutStatus finish_save(HostStore& store);

    // Takes a store snapshot via get(), then copies it through pinned staging.
    // Destination must actually contain at least destination_capacity bytes and
    // stay alive until completion. An optional event orders previous GPU users.
    // A hit updates host LRU/read counters even if size validation later rejects.
    [[nodiscard]] TransferStatus begin_restore(HostStore& store, const BlockKey& key,
                                               void* device_destination,
                                               std::size_t destination_capacity,
                                               cudaEvent_t destination_ready = nullptr);
    void finish_restore();

    // Waits and releases the slot without committing a save; not GPU cancellation.
    void cancel();
    // Idle is ready. Submission/completion errors poison the transfer;
    // failed objects cannot restart.
    [[nodiscard]] bool ready();
    [[nodiscard]] TransferState state() const noexcept;
    [[nodiscard]] std::size_t staging_capacity_bytes() const noexcept;
    [[nodiscard]] int device() const noexcept;

    // Borrowed, non-timing event for an active transfer. Do not destroy/record it.
    // Queue consumer waits before finish/cancel and before starting another transfer.
    // GPU completion alone does not commit a save to HostStore.
    [[nodiscard]] cudaEvent_t completion_event() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kvdepot
