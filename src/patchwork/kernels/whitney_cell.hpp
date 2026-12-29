// The weights of the lowest-order edge (Whitney) functions of a cell and the steps of a path
// through the grid, for the C++ kernels of any package:
//
//     #include "patchwork/kernels/whitney_cell.hpp"
//
// with include_dirs=xp.kernels.source_roots("patchwork"). They are the functions of
// whitney_cell.cuh (patchwork_edge_weight, patchwork_edge_path_weight, patchwork_plane_time,
// patchwork_first_plane), compiled as C++: one definition for both.

#ifndef PATCHWORK_KERNELS_WHITNEY_CELL_HPP
#define PATCHWORK_KERNELS_WHITNEY_CELL_HPP

// a C++ compiler has no device functions
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#include "patchwork/kernels/whitney_cell.cuh"

#endif  // PATCHWORK_KERNELS_WHITNEY_CELL_HPP
