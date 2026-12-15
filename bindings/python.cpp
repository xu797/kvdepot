#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <limits>
#include <stdexcept>

#include "kvdepot/host_store.hpp"
#include "kvdepot/prefix.hpp"

namespace py = pybind11;
using namespace kvdepot;

class OwnedPayload {
   public:
    explicit OwnedPayload(ByteBuffer bytes) : bytes_(std::move(bytes)) {}

    [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }
    [[nodiscard]] std::byte* data() noexcept { return bytes_.data(); }
    [[nodiscard]] const std::byte* data() const noexcept { return bytes_.data(); }

   private:
    ByteBuffer bytes_;
};

// Keep the GIL: HostStore is single-threaded. Only CPU bytes cross this boundary;
// the binding deliberately does not link against PyTorch or a CUDA runtime.
PYBIND11_MODULE(_kvdepot, module) {
    module.doc() = "Optional CPU-only bindings for kvdepot";
    py::enum_<DataType>(module, "DataType")
        .value("float16", DataType::float16)
        .value("bfloat16", DataType::bfloat16)
        .value("float32", DataType::float32);
    py::class_<CacheConfig>(module, "CacheConfig")
        .def(py::init<>())
        .def_readwrite("model_id", &CacheConfig::model_id)
        .def_readwrite("num_layers", &CacheConfig::num_layers)
        .def_readwrite("num_kv_heads", &CacheConfig::num_kv_heads)
        .def_readwrite("head_dim", &CacheConfig::head_dim)
        .def_readwrite("block_tokens", &CacheConfig::block_tokens)
        .def_readwrite("dtype", &CacheConfig::dtype)
        .def_readwrite("max_bytes", &CacheConfig::max_bytes);
    py::class_<BlockKey>(module, "BlockKey")
        .def_readonly("layer_index", &BlockKey::layer_index)
        .def_readonly("token_start", &BlockKey::token_start);
    py::class_<PrefixPlan>(module, "PrefixPlan")
        .def_readonly("cached_tokens", &PrefixPlan::cached_tokens)
        .def_readonly("uncached_tokens", &PrefixPlan::uncached_tokens)
        .def_readonly("cached_keys", &PrefixPlan::cached_keys);
    py::enum_<PutStatus>(module, "PutStatus")
        .value("inserted", PutStatus::inserted)
        .value("replaced", PutStatus::replaced)
        .value("rejected_invalid_key", PutStatus::rejected_invalid_key)
        .value("rejected_empty_payload", PutStatus::rejected_empty_payload)
        .value("rejected_too_large", PutStatus::rejected_too_large);
    py::class_<OwnedPayload>(module, "OwnedPayload", py::buffer_protocol())
        .def_buffer([](OwnedPayload& payload) {
            return py::buffer_info(payload.data(), sizeof(unsigned char),
                                   py::format_descriptor<unsigned char>::format(), 1,
                                   {static_cast<py::ssize_t>(payload.size())}, {1}, false);
        })
        .def_property_readonly("nbytes", &OwnedPayload::size)
        .def("__len__", &OwnedPayload::size)
        .def("__bytes__", [](const OwnedPayload& payload) {
            return py::bytes(reinterpret_cast<const char*>(payload.data()), payload.size());
        });
    py::class_<HostStore>(module, "HostStore")
        .def(py::init<std::size_t>(), py::arg("capacity_bytes"))
        .def("put",
             [](HostStore& store, const BlockKey& key, const py::bytes& bytes) {
                 // PyBytes_AsStringAndSize preserves embedded zero bytes.
                 char* data = nullptr;
                 Py_ssize_t length = 0;
                 if (PyBytes_AsStringAndSize(bytes.ptr(), &data, &length) != 0) {
                     throw py::error_already_set();
                 }
                 ByteBuffer payload(static_cast<std::size_t>(length));
                 if (length != 0) {
                     std::memcpy(payload.data(), data, payload.size());
                 }
                 return store.put(key, std::move(payload));
             })
        .def("put_buffer",
             [](HostStore& store, const BlockKey& key, py::buffer input) {
                 py::buffer_info info = input.request();
                 if (info.size <= 0 || info.itemsize <= 0) {
                     return store.put(key, {});
                 }
                 py::ssize_t expected_stride = info.itemsize;
                 for (py::ssize_t dimension = info.ndim; dimension-- > 0;) {
                     if (info.shape[static_cast<std::size_t>(dimension)] > 1 &&
                         info.strides[static_cast<std::size_t>(dimension)] != expected_stride) {
                         throw std::invalid_argument("Payload buffer must be C-contiguous");
                     }
                     expected_stride *= info.shape[static_cast<std::size_t>(dimension)];
                 }
                 if (info.ndim == 0) {
                     throw std::invalid_argument("Payload buffer must be C-contiguous");
                 }
                 const auto byte_count =
                     static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
                 ByteBuffer payload(byte_count);
                 std::memcpy(payload.data(), info.ptr, byte_count);
                 return store.put(key, std::move(payload));
             })
        .def("put_many",
             [](HostStore& store, const std::vector<BlockKey>& keys, py::buffer input,
                const std::vector<std::size_t>& offsets, std::size_t payload_bytes,
                std::size_t group_entries) {
                 py::buffer_info info = input.request();
                 if (info.readonly || info.ndim == 0) {
                     throw std::invalid_argument(
                         "Payload slab must be a writable C-contiguous buffer");
                 }
                 py::ssize_t expected_stride = info.itemsize;
                 for (py::ssize_t dimension = info.ndim; dimension-- > 0;) {
                     if (info.shape[static_cast<std::size_t>(dimension)] > 1 &&
                         info.strides[static_cast<std::size_t>(dimension)] != expected_stride) {
                         throw std::invalid_argument("Payload slab must be C-contiguous");
                     }
                     expected_stride *= info.shape[static_cast<std::size_t>(dimension)];
                 }
                 const auto byte_count =
                     static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
                 const auto* data = static_cast<const std::byte*>(info.ptr);
                 return store.put_many(keys, std::span<const std::byte>(data, byte_count), offsets,
                                       payload_bytes, group_entries);
             })
        .def("get",
             [](HostStore& store, const BlockKey& key) -> py::object {
                 auto payload = store.get(key);
                 if (!payload) {
                     return py::none();
                 }
                 return py::bytes(reinterpret_cast<const char*>(payload->data()), payload->size());
             })
        .def("get_view",
             [](HostStore& store, const BlockKey& key) -> py::object {
                 auto payload = store.get(key);
                 if (!payload) {
                     return py::none();
                 }
                 return py::cast(std::make_unique<OwnedPayload>(std::move(*payload)));
             })
        .def("copy_to_buffer",
             [](HostStore& store, const BlockKey& key, py::buffer output) {
                 py::buffer_info info = output.request();
                 if (info.readonly) {
                     throw std::invalid_argument("Destination buffer must be writable");
                 }
                 if (info.ndim == 0) {
                     throw std::invalid_argument("Destination buffer must be C-contiguous");
                 }
                 py::ssize_t expected_stride = info.itemsize;
                 for (py::ssize_t dimension = info.ndim; dimension-- > 0;) {
                     if (info.shape[static_cast<std::size_t>(dimension)] > 1 &&
                         info.strides[static_cast<std::size_t>(dimension)] != expected_stride) {
                         throw std::invalid_argument("Destination buffer must be C-contiguous");
                     }
                     expected_stride *= info.shape[static_cast<std::size_t>(dimension)];
                 }
                 const auto byte_count =
                     static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
                 return store.copy_to(
                     key, std::span<std::byte>(static_cast<std::byte*>(info.ptr), byte_count));
             })
        .def("copy_many_to_buffers",
             [](HostStore& store, const std::vector<BlockKey>& keys, const py::sequence& outputs) {
                 if (keys.size() != static_cast<std::size_t>(py::len(outputs))) {
                     throw std::invalid_argument("Destination count must match key count");
                 }

                 std::vector<py::buffer_info> buffers;
                 buffers.reserve(keys.size());
                 for (const auto& output : outputs) {
                     auto info = py::reinterpret_borrow<py::buffer>(output).request();
                     if (info.readonly) {
                         throw std::invalid_argument("Destination buffer must be writable");
                     }
                     if (info.ndim == 0) {
                         throw std::invalid_argument("Destination buffer must be C-contiguous");
                     }
                     py::ssize_t expected_stride = info.itemsize;
                     for (py::ssize_t dimension = info.ndim; dimension-- > 0;) {
                         if (info.shape[static_cast<std::size_t>(dimension)] > 1 &&
                             info.strides[static_cast<std::size_t>(dimension)] != expected_stride) {
                             throw std::invalid_argument("Destination buffer must be C-contiguous");
                         }
                         expected_stride *= info.shape[static_cast<std::size_t>(dimension)];
                     }
                     buffers.push_back(std::move(info));
                 }

                 std::vector<std::size_t> copied;
                 copied.reserve(keys.size());
                 for (std::size_t index = 0; index < keys.size(); ++index) {
                     const auto& info = buffers[index];
                     const auto byte_count = static_cast<std::size_t>(info.size) *
                                             static_cast<std::size_t>(info.itemsize);
                     copied.push_back(store.copy_to(
                         keys[index],
                         std::span<std::byte>(static_cast<std::byte*>(info.ptr), byte_count)));
                 }
                 return copied;
             })
        .def("copy_many_to_buffer",
             [](HostStore& store, const std::vector<BlockKey>& keys, py::buffer output,
                std::size_t bytes_per_payload) {
                 if (bytes_per_payload == 0 ||
                     (keys.size() != 0 &&
                      bytes_per_payload > std::numeric_limits<std::size_t>::max() / keys.size())) {
                     throw std::invalid_argument("Invalid payload size");
                 }
                 auto info = output.request();
                 if (info.readonly) {
                     throw std::invalid_argument("Destination buffer must be writable");
                 }
                 if (info.ndim == 0) {
                     throw std::invalid_argument("Destination buffer must be C-contiguous");
                 }
                 py::ssize_t expected_stride = info.itemsize;
                 for (py::ssize_t dimension = info.ndim; dimension-- > 0;) {
                     if (info.shape[static_cast<std::size_t>(dimension)] > 1 &&
                         info.strides[static_cast<std::size_t>(dimension)] != expected_stride) {
                         throw std::invalid_argument("Destination buffer must be C-contiguous");
                     }
                     expected_stride *= info.shape[static_cast<std::size_t>(dimension)];
                 }
                 const auto output_bytes =
                     static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
                 const auto required_bytes = keys.size() * bytes_per_payload;
                 if (output_bytes < required_bytes) {
                     throw std::invalid_argument(
                         "Destination buffer is smaller than the payload batch");
                 }

                 std::vector<std::size_t> copied;
                 copied.reserve(keys.size());
                 auto* output_data = static_cast<std::byte*>(info.ptr);
                 for (std::size_t index = 0; index < keys.size(); ++index) {
                     copied.push_back(store.copy_to(
                         keys[index], std::span<std::byte>(output_data + index * bytes_per_payload,
                                                           bytes_per_payload)));
                 }
                 return copied;
             })
        .def("copy_groups_to_buffer",
             [](HostStore& store, const std::vector<BlockKey>& first_keys, py::buffer output,
                std::size_t bytes_per_member, std::size_t group_entries) {
                 auto info = output.request();
                 if (info.readonly || info.ndim == 0) {
                     throw std::invalid_argument("Destination must be writable and contiguous");
                 }
                 py::ssize_t expected_stride = info.itemsize;
                 for (py::ssize_t dimension = info.ndim; dimension-- > 0;) {
                     if (info.shape[static_cast<std::size_t>(dimension)] > 1 &&
                         info.strides[static_cast<std::size_t>(dimension)] != expected_stride) {
                         throw std::invalid_argument("Destination buffer must be C-contiguous");
                     }
                     expected_stride *= info.shape[static_cast<std::size_t>(dimension)];
                 }
                 const auto output_bytes =
                     static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
                 return store.copy_groups_to(
                     first_keys,
                     std::span<std::byte>(static_cast<std::byte*>(info.ptr), output_bytes),
                     bytes_per_member, group_entries);
             })
        .def("contains", &HostStore::contains)
        .def("contains_group", &HostStore::contains_group)
        .def("erase", &HostStore::erase)
        .def("clear", &HostStore::clear)
        .def_property_readonly("bytes_used", &HostStore::bytes_used)
        .def_property_readonly("capacity_bytes", &HostStore::capacity_bytes)
        .def("stats", [](const HostStore& store) {
            const auto stats = store.stats();
            py::dict result;
            result["lookups"] = stats.lookups;
            result["hits"] = stats.hits;
            result["misses"] = stats.misses;
            result["inserts"] = stats.inserts;
            result["replacements"] = stats.replacements;
            result["rejections"] = stats.rejections;
            result["bytes_written"] = stats.bytes_written;
            result["bytes_read"] = stats.bytes_read;
            result["evictions"] = stats.evictions;
            result["bytes_evicted"] = stats.bytes_evicted;
            return result;
        });
    module.def("make_block_keys",
               [](const CacheConfig& config, const std::vector<std::int32_t>& tokens) {
                   auto keys = make_block_keys(config, tokens);
                   if (!keys) {
                       throw std::invalid_argument("Invalid cache configuration");
                   }
                   return std::move(*keys);
               });
    module.def("make_block_group_keys",
               [](const CacheConfig& config, const std::vector<std::int32_t>& tokens) {
                   auto keys = make_block_group_keys(config, tokens);
                   if (!keys) {
                       throw std::invalid_argument("Invalid cache configuration");
                   }
                   return std::move(*keys);
               });
    module.def("plan_prefix", [](const HostStore& store, const CacheConfig& config,
                                 const std::vector<std::int32_t>& tokens) {
        auto plan = plan_prefix(store, config, tokens);
        if (!plan) {
            throw std::invalid_argument("Invalid cache configuration");
        }
        return std::move(*plan);
    });
}
