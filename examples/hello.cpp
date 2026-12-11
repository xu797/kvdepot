#include <iostream>
#include <utility>

#include "kvdepot/host_store.hpp"
#include "kvdepot/types.hpp"
#include "kvdepot/version.hpp"

int main() {
    kvdepot::HostStore store(1024);
    const kvdepot::BlockKey key{"demo-model", kvdepot::DataType::float16, 8, 128, 16,
                                0, 0, {101, 202, 303}};
    kvdepot::ByteBuffer payload{std::byte{1}, std::byte{2}, std::byte{3}};

    const auto status = store.put(key, std::move(payload));
    const auto restored = store.get(key);
    if (status != kvdepot::PutStatus::inserted || !restored.has_value()) {
        std::cerr << "Failed to store or retrieve the KV block\n";
        return 1;
    }

    std::cout << "kvdepot " << kvdepot::version() << ": restored " << restored->size()
              << " bytes, using " << store.bytes_used() << " bytes\n";
    return 0;
}
