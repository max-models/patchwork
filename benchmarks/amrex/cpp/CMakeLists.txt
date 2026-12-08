# The AMReX drivers of the patchwork vs AMReX benchmarks, built against an installed AMReX
# (one build per dimension): cmake -S . -B build2 -DAMReX_DIR=<amrex-install2>/lib/cmake/AMReX
#
# The drivers carry scope-profiler regions (profiled.hpp). Its C recorder is compiled from the
# scope-profiler of the Python environment (`python` on the PATH, or -DPython3_EXECUTABLE=...),
# so the profiles match the version that reads them.
cmake_minimum_required(VERSION 3.20)
project(patchwork_amrex_benchmarks C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(AMReX REQUIRED)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c
    "import scope_profiler.native_trace as t; print(t.c_source_path()); print(t.c_include_dir())"
  OUTPUT_VARIABLE _scope_profiler
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _scope_profiler_found)
if(NOT _scope_profiler_found EQUAL 0)
  message(FATAL_ERROR "scope-profiler is not installed for ${Python3_EXECUTABLE}")
endif()
string(REPLACE "\n" ";" _scope_profiler "${_scope_profiler}")
list(GET _scope_profiler 0 SCOPE_PROFILER_SOURCE)
list(GET _scope_profiler 1 SCOPE_PROFILER_INCLUDE)
add_library(scope_profiler_native STATIC ${SCOPE_PROFILER_SOURCE})
set_target_properties(scope_profiler_native PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
target_include_directories(scope_profiler_native PUBLIC ${SCOPE_PROFILER_INCLUDE})
find_package(Threads REQUIRED)
target_link_libraries(scope_profiler_native PUBLIC Threads::Threads)

foreach(driver bench_solve bench_mesh bench_particles)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${driver}.cpp)
    add_executable(${driver} ${driver}.cpp)
    target_link_libraries(${driver} PRIVATE AMReX::amrex scope_profiler_native)
  endif()
endforeach()
