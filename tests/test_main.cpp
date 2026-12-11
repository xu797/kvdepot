#include <iostream>

#include "kvdepot/version.hpp"

int main() {
    if (kvdepot::version() != "0.1.0") {
        std::cerr << "版本号与项目版本不一致\n";
        return 1;
    }

    std::cout << "所有测试通过\n";
    return 0;
}
