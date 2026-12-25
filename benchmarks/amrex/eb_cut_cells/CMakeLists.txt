# AMReX EB cut-cell Poisson driver (one build per dimension, with AMReX_EB=ON):
# cmake -S . -B build2 -DAMReX_DIR=<amrex-install2>/lib/cmake/AMReX
cmake_minimum_required(VERSION 3.20)
project(patchwork_amrex_eb_cut_cells CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(AMReX REQUIRED)
if(NOT AMReX_EB)
  message(FATAL_ERROR "This driver needs an AMReX build with AMReX_EB=ON")
endif()
add_executable(eb_poisson eb_poisson.cpp)
target_link_libraries(eb_poisson PRIVATE AMReX::amrex)
