#include "kvdepot/cuda_transfer.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

using kvdepot::TransferState;
using kvdepot::TransferStatus;

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw kvdepot::CudaError(result, operation);
    }
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void require_logic_error(Function function) {
    bool threw = false;
    try {
        function();
    } catch (const std::logic_error&) {
        threw = true;
    }
    require(threw, "Invalid operation ordering must throw logic_error");
}

struct DeviceBuffer {
    explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc(&data, bytes), "cudaMalloc"); }
    ~DeviceBuffer() { (void)cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data = nullptr;
};

struct Stream {
    Stream() {
        check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "cudaStreamCreate");
    }
    ~Stream() {
        (void)cudaStreamSynchronize(value);
        (void)cudaStreamDestroy(value);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t value = nullptr;
};

struct Event {
    Event() { check(cudaEventCreateWithFlags(&value, cudaEventDisableTiming), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t value = nullptr;
};

kvdepot::BlockKey key(std::int32_t id = 1) {
    return {"cuda-test/layout-v1", kvdepot::DataType::float16, 1, 1, 1, 0, 0, {id}, {}};
}

kvdepot::ByteBuffer pattern(std::size_t bytes, unsigned int seed) {
    kvdepot::ByteBuffer result(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        result[i] = static_cast<std::byte>((i * 37U + seed) & 0xffU);
    }
    return result;
}

std::uint64_t checksum(const kvdepot::ByteBuffer& bytes) {
    std::uint64_t result = UINT64_C(14695981039346656037);
    for (auto byte : bytes) {
        result ^= std::to_integer<std::uint8_t>(byte);
        result *= UINT64_C(1099511628211);
    }
    return result;
}

kvdepot::ByteBuffer read_device(const DeviceBuffer& buffer, std::size_t bytes) {
    kvdepot::ByteBuffer result(bytes);
    check(cudaMemcpy(result.data(), buffer.data, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy read");
    return result;
}

void test_roundtrip_and_reuse() {
    constexpr std::size_t capacity = 65536;
    DeviceBuffer source(capacity);
    DeviceBuffer destination(capacity);
    kvdepot::HostStore store(capacity);
    kvdepot::CudaTransfer transfer(capacity);
    require(transfer.staging_capacity_bytes() == capacity && transfer.device() == 0,
            "Staging configuration mismatch");
    require(transfer.ready() && transfer.state() == TransferState::idle,
            "New transfer must be idle");
    for (unsigned int round = 0; round < 16; ++round) {
        const auto bytes = round % 2 == 0 ? capacity : 1031U;
        const auto original = pattern(bytes, round);
        const auto block_key = key(static_cast<std::int32_t>(round));
        store.clear();
        check(cudaMemcpy(source.data, original.data(), bytes, cudaMemcpyHostToDevice),
              "Initialize");
        // Pageable H2D can return before the device copy completes. The backend
        // uses a nonblocking stream, so the default stream is not a dependency.
        check(cudaStreamSynchronize(nullptr), "Wait for source initialization");
        require(transfer.begin_save(block_key, source.data, bytes) == TransferStatus::started,
                "Save must start");
        require(!store.contains(block_key), "Pending save must not publish host bytes");
        require(transfer.begin_save(block_key, source.data, bytes) == TransferStatus::busy,
                "Pending save must occupy the only slot");
        check(cudaEventSynchronize(transfer.completion_event()), "Wait for save");
        require(transfer.ready(), "Completed event must report ready");
        require(transfer.state() == TransferState::saving,
                "Ready does not release or commit a save");
        require(transfer.finish_save(store) == kvdepot::PutStatus::inserted, "Save commit failed");
        require(store.get(block_key) == original, "Saved bytes mismatch");
        require(transfer.begin_restore(store, block_key, destination.data, capacity) ==
                    TransferStatus::started,
                "Restore must start");
        // Snapshot ownership must survive changes in the source store.
        store.clear();
        transfer.finish_restore();
        const auto restored = read_device(destination, bytes);
        require(restored == original && checksum(restored) == checksum(original),
                "Roundtrip data/checksum mismatch");
        require(transfer.state() == TransferState::idle, "Finished slot must be reusable");
    }
}

void test_rejections_and_host_capacity() {
    DeviceBuffer buffer(64);
    kvdepot::HostStore store(128);
    kvdepot::CudaTransfer transfer(32);
    require(transfer.begin_save({}, buffer.data, 4) == TransferStatus::invalid_key, "Invalid key");
    require(transfer.begin_save(key(), nullptr, 4) == TransferStatus::invalid_buffer,
            "Null source");
    require(transfer.begin_save(key(), buffer.data, 0) == TransferStatus::invalid_buffer,
            "Zero bytes");
    require(transfer.begin_save(key(), buffer.data, 33) == TransferStatus::too_large,
            "Staging limit");
    auto host_bytes = pattern(64, 1);
    require(transfer.begin_save(key(), host_bytes.data(), 4) == TransferStatus::invalid_buffer,
            "Pageable host pointer must not be accepted as a device source");
    require(transfer.begin_restore(store, {}, buffer.data, 64) == TransferStatus::invalid_key,
            "Invalid restore key");
    require(transfer.begin_restore(store, key(), nullptr, 64) == TransferStatus::invalid_buffer,
            "Null destination");
    require(transfer.begin_restore(store, key(), buffer.data, 0) == TransferStatus::invalid_buffer,
            "Zero destination capacity");
    require(transfer.begin_restore(store, key(), host_bytes.data(), 64) ==
                TransferStatus::invalid_buffer,
            "Host destination must be rejected");
    check(cudaMemset(buffer.data, 0x66, 64), "Initialize destination");
    check(cudaStreamSynchronize(nullptr), "Wait for destination initialization");
    require(transfer.begin_restore(store, key(), buffer.data, 64) == TransferStatus::cache_miss,
            "Missing key");
    require(store.put(key(), pattern(64, 9)) == kvdepot::PutStatus::inserted, "Populate store");
    require(transfer.begin_restore(store, key(), buffer.data, 64) == TransferStatus::too_large,
            "Restore exceeds staging capacity");
    require(store.put(key(), pattern(32, 9)) == kvdepot::PutStatus::replaced, "Replace store");
    require(transfer.begin_restore(store, key(), buffer.data, 31) == TransferStatus::too_large,
            "Restore exceeds caller's destination capacity");
    require(read_device(buffer, 64) == kvdepot::ByteBuffer(64, std::byte{0x66}),
            "Rejected transfers must preserve destination bytes");
    require(transfer.state() == TransferState::idle, "Rejected transfers must leave slot idle");

    kvdepot::HostStore small(3);
    require(small.put(key(), pattern(2, 4)) == kvdepot::PutStatus::inserted,
            "Populate small store");
    require(transfer.begin_save(key(), buffer.data, 4) == TransferStatus::started, "Start save");
    require(transfer.finish_save(small) == kvdepot::PutStatus::rejected_too_large,
            "Host capacity must be enforced at commit");
    require(small.get(key()) == pattern(2, 4), "Rejected save must preserve old host value");
    require(transfer.state() == TransferState::idle, "Rejected host commit releases slot");
    require(transfer.begin_save(key(), buffer.data, 2) == TransferStatus::started, "Start retry");
    require(transfer.finish_save(small) == kvdepot::PutStatus::replaced, "Replace host value");
}

void test_ordering_cancel_and_destruction() {
    DeviceBuffer buffer(64);
    kvdepot::HostStore store(128);
    kvdepot::CudaTransfer transfer(64);
    require_logic_error([&] { transfer.finish_restore(); });
    require_logic_error([&] { (void)transfer.finish_save(store); });
    require_logic_error([&] { (void)transfer.completion_event(); });
    transfer.cancel();
    check(cudaMemset(buffer.data, 0x41, 64), "Initialize source");
    check(cudaStreamSynchronize(nullptr), "Wait for source initialization");
    require(transfer.begin_save(key(), buffer.data, 64) == TransferStatus::started, "Start save");
    require_logic_error([&] { transfer.finish_restore(); });
    require(transfer.begin_restore(store, key(), buffer.data, 64) == TransferStatus::busy,
            "Save and restore cannot share an active slot");
    transfer.cancel();
    require(store.size() == 0 && transfer.state() == TransferState::idle,
            "Cancel discards an uncommitted save");
    {
        kvdepot::CudaTransfer pending_save(64);
        require(pending_save.begin_save(key(), buffer.data, 64) == TransferStatus::started,
                "Start abandoned save");
    }
    require(store.size() == 0, "Destructor must not commit a save");
    require(store.put(key(), pattern(64, 7)) == kvdepot::PutStatus::inserted,
            "Populate host bytes");
    {
        kvdepot::CudaTransfer pending_restore(64);
        require(
            pending_restore.begin_restore(store, key(), buffer.data, 64) == TransferStatus::started,
            "Start abandoned restore");
        require_logic_error([&] { (void)pending_restore.finish_save(store); });
    }
    require(read_device(buffer, 64) == pattern(64, 7),
            "Destructor must wait before freeing staging");
    require(transfer.begin_restore(store, key(), buffer.data, 64) == TransferStatus::started,
            "Start restore to cancel");
    transfer.cancel();
    require(read_device(buffer, 64) == pattern(64, 7), "Cancel waits but does not undo GPU writes");
}

void test_explicit_event_dependencies() {
    constexpr std::size_t bytes = 1024 * 1024;
    DeviceBuffer source(bytes);
    DeviceBuffer destination(bytes);
    DeviceBuffer observed(bytes);
    Stream producer;
    Stream consumer;
    Event producer_done;
    Event destination_free;
    kvdepot::HostStore store(bytes);
    kvdepot::CudaTransfer transfer(bytes);
    // No host synchronize: the backend must wait for this producer event.
    check(cudaMemsetAsync(source.data, 0x5a, bytes, producer.value), "Producer memset");
    check(cudaEventRecord(producer_done.value, producer.value), "Record producer");
    require(transfer.begin_save(key(), source.data, bytes, producer_done.value) ==
                TransferStatus::started,
            "Save with producer dependency");
    require(transfer.finish_save(store) == kvdepot::PutStatus::inserted,
            "Commit event-ordered save");
    require(store.get(key()) == kvdepot::ByteBuffer(bytes, std::byte{0x5a}),
            "Producer ordering failed");

    check(cudaMemsetAsync(destination.data, 0, bytes, producer.value),
          "Previous destination writer");
    check(cudaEventRecord(destination_free.value, producer.value), "Record destination readiness");
    require(transfer.begin_restore(store, key(), destination.data, bytes, destination_free.value) ==
                TransferStatus::started,
            "Restore with destination dependency");
    check(cudaStreamWaitEvent(consumer.value, transfer.completion_event(), 0), "Consumer wait");
    check(cudaMemcpyAsync(observed.data, destination.data, bytes, cudaMemcpyDeviceToDevice,
                          consumer.value),
          "Consumer read");
    transfer.finish_restore();
    check(cudaStreamSynchronize(consumer.value), "Wait for consumer");
    require(read_device(observed, bytes) == kvdepot::ByteBuffer(bytes, std::byte{0x5a}),
            "Consumer event ordering failed");
}

}  // namespace

int main() {
    try {
        bool rejected_zero = false;
        try {
            kvdepot::CudaTransfer invalid(0);
        } catch (const std::invalid_argument&) {
            rejected_zero = true;
        }
        require(rejected_zero, "Zero staging capacity must throw invalid_argument");
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        require(count > 0, "CUDA tests require a visible GPU; they must not silently pass or skip");
        check(cudaSetDevice(0), "cudaSetDevice");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        int runtime_version = 0;
        int driver_version = 0;
        check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
        check(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
        std::cout << "device=" << properties.name << " runtime=" << runtime_version
                  << " driver=" << driver_version << '\n';
    } catch (const std::exception& error) {
        std::cerr << "CUDA setup failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    const std::pair<const char*, void (*)()> tests[] = {
        {"roundtrip and bounded slot reuse", test_roundtrip_and_reuse},
        {"validation and independent capacity limits", test_rejections_and_host_capacity},
        {"operation order, cancel and destruction", test_ordering_cancel_and_destruction},
        {"explicit producer and consumer events", test_explicit_event_dependencies},
    };
    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "PASS: " << name << '\n';
        } catch (const std::exception& error) {
            std::cerr << "FAIL: " << name << ": " << error.what() << '\n';
            ++failures;
        }
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
