# The AMReX side of the time-driver comparison:
#   cmake -S . -B build -DAMReX_DIR=<amrex-install>/lib/cmake/AMReX
cmake_minimum_required(VERSION 3.20)
project(patchwork_time_benchmark LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(AMReX REQUIRED)
add_executable(bench_time bench_time.cpp)
target_link_libraries(bench_time PRIVATE AMReX::amrex)
