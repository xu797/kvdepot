#include <iostream>

#include "kvdepot/version.hpp"

int main() {
    std::cout << "kvdepot " << kvdepot::version() << "\n";
    return 0;
}
