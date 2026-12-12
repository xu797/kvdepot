#include "kvdepot/cuda_transfer.hpp"

#include <cstring>
#include <string>
#include <utility>

namespace kvdepot {
namespace {

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw CudaError(result, operation);
    }
}

// Operations use the captured device without changing the caller's device state.
class DeviceGuard {
   public:
    explicit DeviceGuard(int device) {
        check(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device) {
            check(cudaSetDevice(device), "cudaSetDevice");
            changed_ = true;
        }
    }
    ~DeviceGuard() {
        if (changed_) {
            (void)cudaSetDevice(previous_);
        }
    }

   private:
    int previous_ = 0;
    bool changed_ = false;
};

bool valid_device_pointer(const void* pointer, int device) {
    if (pointer == nullptr) {
        return false;
    }
    cudaPointerAttributes attributes{};
    const auto result = cudaPointerGetAttributes(&attributes, pointer);
    if (result == cudaErrorInvalidValue) {
        (void)cudaGetLastError();
        return false;
    }
    check(result, "cudaPointerGetAttributes");
    return attributes.type == cudaMemoryTypeDevice && attributes.device == device;
}

}  // namespace

CudaError::CudaError(cudaError_t code, const char* operation)
    : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code)), code_(code) {}

struct CudaTransfer::Impl {
    ~Impl() {
        // Also handles partial initialization when construction throws.
        int previous = 0;
        const bool restore_device = cudaGetDevice(&previous) == cudaSuccess && previous != device;
        if (restore_device) {
            (void)cudaSetDevice(device);
        }
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        if (event != nullptr) {
            (void)cudaEventDestroy(event);
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
        if (staging != nullptr) {
            (void)cudaFreeHost(staging);
        }
        if (restore_device) {
            (void)cudaSetDevice(previous);
        }
    }

    void require_usable() const {
        if (state == TransferState::failed) {
            throw std::logic_error("CUDA transfer failed; destroy it before continuing");
        }
    }

    void require_state(TransferState expected) const {
        require_usable();
        if (state != expected) {
            throw std::logic_error("CUDA transfer operation does not match its current state");
        }
    }

    void enqueue(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind,
                 cudaEvent_t dependency) {
        // A CUDA submission failure is terminal. Drain anything already queued
        // before reporting failure; never make the staging slot reusable early.
        try {
            if (dependency != nullptr) {
                check(cudaStreamWaitEvent(stream, dependency, 0), "cudaStreamWaitEvent");
            }
            check(cudaMemcpyAsync(destination, source, bytes, kind, stream), "cudaMemcpyAsync");
            check(cudaEventRecord(event, stream), "cudaEventRecord");
        } catch (...) {
            state = TransferState::failed;
            (void)cudaStreamSynchronize(stream);
            throw;
        }
    }

    void wait() {
        const auto result = cudaEventSynchronize(event);
        if (result != cudaSuccess) {
            state = TransferState::failed;
            check(result, "cudaEventSynchronize");
        }
    }

    void release() noexcept {
        key = {};
        transfer_bytes = 0;
        state = TransferState::idle;
    }

    int device = 0;
    std::size_t capacity = 0;
    void* staging = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t event = nullptr;
    TransferState state = TransferState::idle;
    BlockKey key;
    std::size_t transfer_bytes = 0;
};

CudaTransfer::CudaTransfer(std::size_t staging_capacity_bytes) {
    if (staging_capacity_bytes == 0) {
        throw std::invalid_argument("Staging capacity must be positive");
    }
    auto impl = std::make_unique<Impl>();
    check(cudaGetDevice(&impl->device), "cudaGetDevice");
    impl->capacity = staging_capacity_bytes;
    check(cudaHostAlloc(&impl->staging, impl->capacity, cudaHostAllocDefault), "cudaHostAlloc");
    check(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
    check(cudaEventCreateWithFlags(&impl->event, cudaEventDisableTiming),
          "cudaEventCreateWithFlags");
    impl_ = std::move(impl);
}

CudaTransfer::~CudaTransfer() = default;

TransferStatus CudaTransfer::begin_save(BlockKey key, const void* device_source, std::size_t bytes,
                                        cudaEvent_t producer_ready) {
    auto& impl = *impl_;
    impl.require_usable();
    if (impl.state != TransferState::idle) {
        return TransferStatus::busy;
    }
    if (!key.is_valid()) {
        return TransferStatus::invalid_key;
    }
    if (bytes == 0 || device_source == nullptr) {
        return TransferStatus::invalid_buffer;
    }
    if (bytes > impl.capacity) {
        return TransferStatus::too_large;
    }
    const DeviceGuard device(impl.device);
    if (!valid_device_pointer(device_source, impl.device)) {
        return TransferStatus::invalid_buffer;
    }
    impl.key = std::move(key);
    impl.transfer_bytes = bytes;
    impl.state = TransferState::saving;
    impl.enqueue(impl.staging, device_source, bytes, cudaMemcpyDeviceToHost, producer_ready);
    return TransferStatus::started;
}

PutStatus CudaTransfer::finish_save(HostStore& store) {
    auto& impl = *impl_;
    impl.require_state(TransferState::saving);
    const DeviceGuard device(impl.device);
    impl.wait();
    ByteBuffer payload(impl.transfer_bytes);
    std::memcpy(payload.data(), impl.staging, payload.size());
    // Keep the key until put returns so CPU allocation failures can be retried.
    const auto result = store.put(impl.key, std::move(payload));
    impl.release();
    return result;
}

TransferStatus CudaTransfer::begin_restore(HostStore& store, const BlockKey& key,
                                           void* device_destination,
                                           std::size_t destination_capacity,
                                           cudaEvent_t destination_ready) {
    auto& impl = *impl_;
    impl.require_usable();
    if (impl.state != TransferState::idle) {
        return TransferStatus::busy;
    }
    if (!key.is_valid()) {
        return TransferStatus::invalid_key;
    }
    if (destination_capacity == 0 || device_destination == nullptr) {
        return TransferStatus::invalid_buffer;
    }
    const DeviceGuard device(impl.device);
    if (!valid_device_pointer(device_destination, impl.device)) {
        return TransferStatus::invalid_buffer;
    }
    const auto payload = store.get(key);
    if (!payload) {
        return TransferStatus::cache_miss;
    }
    if (payload->size() > impl.capacity || payload->size() > destination_capacity) {
        return TransferStatus::too_large;
    }
    std::memcpy(impl.staging, payload->data(), payload->size());
    impl.transfer_bytes = payload->size();
    impl.state = TransferState::restoring;
    impl.enqueue(device_destination, impl.staging, payload->size(), cudaMemcpyHostToDevice,
                 destination_ready);
    return TransferStatus::started;
}

void CudaTransfer::finish_restore() {
    auto& impl = *impl_;
    impl.require_state(TransferState::restoring);
    const DeviceGuard device(impl.device);
    impl.wait();
    impl.release();
}

void CudaTransfer::cancel() {
    auto& impl = *impl_;
    impl.require_usable();
    if (impl.state == TransferState::idle) {
        return;
    }
    const DeviceGuard device(impl.device);
    impl.wait();
    impl.release();
}

bool CudaTransfer::ready() {
    auto& impl = *impl_;
    impl.require_usable();
    if (impl.state == TransferState::idle) {
        return true;
    }
    const DeviceGuard device(impl.device);
    const auto result = cudaEventQuery(impl.event);
    if (result == cudaErrorNotReady) {
        return false;
    }
    if (result != cudaSuccess) {
        impl.state = TransferState::failed;
        check(result, "cudaEventQuery");
    }
    return true;
}

TransferState CudaTransfer::state() const noexcept { return impl_->state; }
std::size_t CudaTransfer::staging_capacity_bytes() const noexcept { return impl_->capacity; }
int CudaTransfer::device() const noexcept { return impl_->device; }

cudaEvent_t CudaTransfer::completion_event() const {
    impl_->require_usable();
    if (impl_->state == TransferState::idle) {
        throw std::logic_error("No active transfer completion event");
    }
    return impl_->event;
}

}  // namespace kvdepot
