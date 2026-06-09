cmake_minimum_required(VERSION 3.10)
project(neon_autograd)

set(CMAKE_CXX_STANDARD 17)

# check for arm to enable neon flags
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    add_definitions(-DHAS_ARM_NEON=1)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -mfpu=neon")
else()
    add_definitions(-DHAS_ARM_NEON=0)
endif()

include_directories(include)

add_executable(autograd_test
    src/tensor.cpp
    src/neon_math.cpp
    tests/test_main.cpp
)
