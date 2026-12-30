// The leaf cells and nodes of a mesh of which some patches moved: the old cells outside
// the region of the move merged with the new ones in it (see splice_cells_numpy.py).
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

// Lexicographic comparison of two integer points: negative, zero or positive.
inline int compare(const int32_t* a, const int32_t* b, int64_t ndim) {
    for (int64_t axis = 0; axis < ndim; ++axis) {
        if (a[axis] != b[axis]) return a[axis] < b[axis] ? -1 : 1;
    }
    return 0;
}

}  // namespace

extern "C" void splice_cells(
    const int32_t* old_lower, const int64_t* old_lower_shape,
    const int32_t* old_span, const int64_t* old_span_shape,
    const int32_t* old_patch, const int64_t* old_patch_shape,
    const int32_t* old_corners, const int64_t* old_corners_shape,
    const int32_t* old_lattice, const int64_t* old_lattice_shape,
    const int64_t* region, const int64_t* region_shape,
    const int64_t* base_shape, const int64_t* base_shape_shape,
    const int64_t* scale, const int64_t* scale_shape,
    int64_t span_width,
    const int64_t* numbers, const int64_t* numbers_shape,
    const int32_t* new_lower, const int64_t* new_lower_shape,
    const int32_t* new_span, const int64_t* new_span_shape,
    const int32_t* new_patch, const int64_t* new_patch_shape,
    const int32_t* points, const int64_t* points_shape,
    const int64_t* new_corners, const int64_t* new_corners_shape,
    int32_t* lower, const int64_t* lower_shape,
    int32_t* span, const int64_t* span_shape,
    int32_t* patch, const int64_t* patch_shape,
    int32_t* corners, const int64_t* corners_shape,
    int32_t* lattice, const int64_t* lattice_shape,
    int64_t* to_new, const int64_t* to_new_shape,
    int64_t* cells_old, const int64_t* cells_old_shape,
    int64_t* cells_new, const int64_t* cells_new_shape,
    int64_t* cells_came, const int64_t* cells_came_shape,
    int64_t* counts, const int64_t* counts_shape) {
    (void)old_span_shape;
    (void)old_patch_shape;
    (void)region_shape;
    (void)base_shape_shape;
    (void)scale_shape;
    (void)numbers_shape;
    (void)new_span_shape;
    (void)new_patch_shape;
    (void)new_corners_shape;
    (void)lower_shape;
    (void)span_shape;
    (void)patch_shape;
    (void)corners_shape;
    (void)lattice_shape;
    (void)to_new_shape;
    (void)cells_old_shape;
    (void)cells_new_shape;
    (void)cells_came_shape;
    (void)counts_shape;
    const int64_t old_cells = old_lower_shape[0];
    const int64_t ndim = old_lower_shape[1];
    const int64_t width = old_corners_shape[1];
    const int64_t old_nodes = old_lattice_shape[0];
    const int64_t new_cells = new_lower_shape[0];
    const int64_t num_points = points_shape[0];

    // the cells that stay, and the nodes they use
    std::fill(to_new, to_new + old_nodes, int64_t{-1});
    int64_t kept = 0;
    for (int64_t cell = 0; cell < old_cells; ++cell) {
        int64_t base = 0;
        for (int64_t axis = 0; axis < ndim; ++axis) {
            base = base * base_shape[axis] + old_lower[cell * ndim + axis] / scale[axis];
        }
        if (region[base]) continue;
        cells_old[kept++] = cell;
        for (int64_t k = 0; k < width; ++k) to_new[old_corners[cell * width + k]] = 0;
    }

    // number the nodes: two lists in lexicographic order, common ones once
    std::vector<int32_t> place(static_cast<size_t>(num_points));
    int64_t node = 0;
    int64_t point = 0;
    const auto take_point = [&]() {
        std::copy_n(points + point * ndim, ndim, lattice + node * ndim);
        place[static_cast<size_t>(point++)] = static_cast<int32_t>(node++);
    };
    for (int64_t old = 0; old < old_nodes; ++old) {
        if (to_new[old] < 0) continue;
        const int32_t* here = old_lattice + old * ndim;
        int order = 1;
        while (point < num_points &&
               (order = compare(points + point * ndim, here, ndim)) < 0) {
            take_point();
        }
        std::copy_n(here, ndim, lattice + node * ndim);
        to_new[old] = node;
        if (point < num_points && order == 0) {
            place[static_cast<size_t>(point++)] = static_cast<int32_t>(node);
        }
        ++node;
    }
    while (point < num_points) take_point();

    // the cells by patch, then by position
    int64_t at = 0;
    int64_t came = 0;
    const auto take_cell = [&]() {
        std::copy_n(new_lower + came * ndim, ndim, lower + at * ndim);
        std::copy_n(new_span + came * span_width, span_width, span + at * span_width);
        patch[at] = new_patch[came];
        for (int64_t k = 0; k < width; ++k) {
            corners[at * width + k] =
                place[static_cast<size_t>(new_corners[came * width + k])];
        }
        cells_came[came++] = at++;
    };
    for (int64_t k = 0; k < kept; ++k) {
        const int64_t cell = cells_old[k];
        const int32_t* here = old_lower + cell * ndim;
        const int64_t number = numbers[old_patch[cell]];
        while (came < new_cells &&
               (new_patch[came] < number ||
                (new_patch[came] == number &&
                 compare(new_lower + came * ndim, here, ndim) < 0))) {
            take_cell();
        }
        std::copy_n(here, ndim, lower + at * ndim);
        std::copy_n(old_span + cell * span_width, span_width, span + at * span_width);
        patch[at] = static_cast<int32_t>(number);
        for (int64_t j = 0; j < width; ++j) {
            corners[at * width + j] =
                static_cast<int32_t>(to_new[old_corners[cell * width + j]]);
        }
        cells_new[k] = at++;
    }
    while (came < new_cells) take_cell();
    counts[0] = at;
    counts[1] = kept;
    counts[2] = node;
}
