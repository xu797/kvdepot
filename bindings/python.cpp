#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>

#include "kvdepot/host_store.hpp"
#include "kvdepot/prefix.hpp"

namespace py = pybind11;
using namespace kvdepot;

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
        .def("get",
             [](HostStore& store, const BlockKey& key) -> py::object {
                 auto payload = store.get(key);
                 if (!payload) {
                     return py::none();
                 }
                 return py::bytes(reinterpret_cast<const char*>(payload->data()), payload->size());
             })
        .def("contains", &HostStore::contains)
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
    module.def("plan_prefix", [](const HostStore& store, const CacheConfig& config,
                                 const std::vector<std::int32_t>& tokens) {
        auto plan = plan_prefix(store, config, tokens);
        if (!plan) {
            throw std::invalid_argument("Invalid cache configuration");
        }
        return std::move(*plan);
    });
}
