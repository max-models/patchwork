// The nodes and weights of a position along one grid axis, for the C++ kernels.
//
// The C++ version of linear_cell, spline_cell, spline_edges and line_cell (.cuh for CUDA,
// .py for NumPy). `rel` is the position in cells from the first node, `num` the number of
// nodes; `periodic` is 0 (bounded), 1 (periodic: `num` nodes cover `num` cells) or, for the
// splines, 2 (clamped knots). Unlike the CUDA version the indices have 64 bits, and a NaN
// or a position too far for an integer still gives a node of the axis: a NaN gives NaN
// weights on the first nodes instead of an access outside the field.

#ifndef PATCHWORK_KERNELS_GRID_CELLS_HPP
#define PATCHWORK_KERNELS_GRID_CELLS_HPP

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace patchwork_grid {

using i64 = std::int64_t;

// The position on a periodic axis, in [0, num]; the bounds hold for far positions too,
// whose wrap loses all digits.
inline double wrapped(double rel, i64 num) {
    if (rel >= 0.0 && rel < num) return rel;
    rel -= num * std::floor(rel / num);
    if (rel < 0.0) return 0.0;
    if (rel > num) return (double)num;
    return rel;
}

// The position on a bounded axis, clamped to [0, num - 1].
inline double clamped(double rel, i64 num) {
    if (rel < 0.0) return 0.0;
    if (rel > num - 1) return num - 1.0;
    return rel;
}

// The integer part of a position already on the axis; 0 for a NaN.
inline i64 whole(double rel) { return rel >= 0.0 ? (i64)rel : 0; }

// The cell of a position for (bi)linear weights: two nodes, the fraction clamped to [0, 1].
struct Linear {
    static constexpr int size = 2;

    // The left node; `rel` is wrapped in place on a periodic axis.
    static i64 left(double& rel, i64 num, i64 periodic) {
        i64 last = num - 2;
        if (periodic == 1) {
            rel = wrapped(rel, num);
            last = num - 1;
        }
        if (rel >= last) return last;
        return whole(rel);
    }

    static void fill(double rel, i64 num, i64 periodic, i64* node, double* weight) {
        const i64 cell = left(rel, num, periodic);
        double fraction = rel - cell;
        if (fraction < 0.0) fraction = 0.0;
        if (fraction > 1.0) fraction = 1.0;
        node[0] = cell;
        node[1] = periodic == 1 && cell + 1 == num ? 0 : cell + 1;
        weight[0] = 1.0 - fraction;
        weight[1] = fraction;
    }
};

// The clamped B-spline stencil by the Cox-de Boor recursion: the nodes are the knots, the
// end ones repeated degree + 1 times (num + degree - 1 functions). With `staggered` the
// `degree` rescaled B-splines D_i = p / (t_(i+p) - t_i) B_(i,p-1), indexed i - 1.
template <int DEGREE>
inline void clamped_cell(double rel, i64 num, int staggered, i64* node, double* weight) {
    double left[4], right[4];
    const double r = clamped(rel, num);
    i64 cell = whole(r);
    if (cell > num - 2) cell = num - 2;
    const int order = DEGREE - staggered;
    weight[0] = 1.0;
    for (int k = 1; k <= order; ++k) {
        const i64 low = cell + 1 - k < 0 ? 0 : cell + 1 - k;
        const i64 high = cell + k > num - 1 ? num - 1 : cell + k;
        left[k] = r - low;
        right[k] = high - r;
        double saved = 0.0;
        for (int m = 0; m < k; ++m) {
            const double part = weight[m] / (right[m + 1] + left[k - m]);
            weight[m] = saved + right[m + 1] * part;
            saved = left[k - m] * part;
        }
        weight[k] = saved;
    }
    for (int m = 0; m <= order; ++m) {
        node[m] = cell + m;
        if (staggered) {
            const i64 upper = cell + 1 + m;
            const i64 low = upper - DEGREE < 0 ? 0 : upper - DEGREE;
            const i64 high = upper > num - 1 ? num - 1 : upper;
            weight[m] = weight[m] * DEGREE / (double)(high - low);
        }
    }
}

// The B-spline weights of degree 0 to 3 at `offset` from the middle node of the stencil.
template <int DEGREE>
inline void spline_weights(double offset, double* weight) {
    if constexpr (DEGREE == 0) {
        weight[0] = 1.0;
    } else if constexpr (DEGREE == 1) {
        weight[0] = 1.0 - offset;
        weight[1] = offset;
    } else if constexpr (DEGREE == 2) {
        weight[0] = 0.5 * (0.5 - offset) * (0.5 - offset);
        weight[1] = 0.75 - offset * offset;
        weight[2] = 0.5 * (0.5 + offset) * (0.5 + offset);
    } else {
        const double rest = 1.0 - offset, square = offset * offset, cube = square * offset;
        weight[0] = rest * rest * rest / 6.0;
        weight[1] = (3.0 * cube - 6.0 * square + 4.0) / 6.0;
        weight[2] = (-3.0 * cube + 3.0 * square + 3.0 * offset + 1.0) / 6.0;
        weight[3] = cube / 6.0;
    }
}

// The degree + 1 nodes around a position: centred on the nearest node for even degrees, on
// the cell for odd ones. Past an edge the nodes wrap (periodic) or are the edge node.
template <int DEGREE>
struct Spline {
    static constexpr int size = DEGREE + 1;

    static void fill(double rel, i64 num, i64 periodic, i64* node, double* weight) {
        if (periodic == 2) {
            clamped_cell<DEGREE>(rel, num, 0, node, weight);
            return;
        }
        const double r = periodic == 1 ? wrapped(rel, num) : clamped(rel, num);
        const i64 middle = whole(DEGREE % 2 == 0 ? r + 0.5 : r);
        spline_weights<DEGREE>(r - middle, weight);
        const i64 first = middle - DEGREE / 2;
        if (first >= 0 && first + DEGREE < num) {  // inside, as nearly every marker
            for (int a = 0; a < size; ++a) node[a] = first + a;
            return;
        }
        for (int a = 0; a < size; ++a) {
            i64 k = first + a;
            if (periodic == 1) {
                // comparisons, not a modulo: only an axis of 1 or 2 nodes needs several
                while (k < 0) k += num;
                while (k >= num) k -= num;
            } else {
                if (k < 0) k = 0;
                if (k > num - 1) k = num - 1;
            }
            node[a] = k;
        }
    }
};

// The edges along their own axis: `degree` weights B_(p-1)(rel - k - 1/2), an edge indexed
// by its first node. `rel` is on the axis. Returns how many exist: a bounded axis has
// edges 0 .. num - 2, the ones past it are left out.
template <int DEGREE>
inline int along_cell(double rel, i64 num, i64 periodic, i64* edge, double* weight) {
    if constexpr (DEGREE == 0) {
        return 0;
    } else {
        if (periodic == 2) {
            clamped_cell<DEGREE>(rel, num, 1, edge, weight);
            return DEGREE;
        }
        constexpr int lower = DEGREE - 1;
        if (periodic == 1) rel = wrapped(rel, num);
        const double shifted = rel - 0.5;
        const double cell = std::floor(lower % 2 == 0 ? shifted + 0.5 : shifted);
        i64 middle = cell == cell ? (i64)cell : 0;
        if (lower % 2 == 0 && periodic == 0 && middle > num - 2) middle = num - 2;
        spline_weights<lower>(shifted - middle, weight);
        const i64 first = middle - lower / 2;
        if (first >= 0 && first + DEGREE < num) {  // inside, as nearly every marker
            for (int a = 0; a < DEGREE; ++a) edge[a] = first + a;
            return DEGREE;
        }
        int count = 0;
        for (int a = 0; a < DEGREE; ++a) {
            i64 k = first + a;
            if (periodic == 1) {
                while (k < 0) k += num;
                while (k >= num) k -= num;
            } else if (k < 0 || k > num - 2) {
                continue;
            }
            edge[count] = k;
            weight[count++] = weight[a];  // count <= a
        }
        return count;
    }
}

// Calls body(std::integral_constant<int, degree>) for a degree 0 to 3.
template <typename Body>
inline void with_degree(i64 degree, Body&& body) {
    switch (degree) {
        case 0: body(std::integral_constant<int, 0>{}); break;
        case 1: body(std::integral_constant<int, 1>{}); break;
        case 2: body(std::integral_constant<int, 2>{}); break;
        case 3: body(std::integral_constant<int, 3>{}); break;
        default: break;  // the callers check the degree
    }
}

// A line of sorted nodes with the bucket table of patchwork.LineGrid.
struct LineAxis {
    const double* points;
    i64 cells;
    const std::int32_t* buckets;
    i64 last_bucket;
    double inverse_bucket;
    bool periodic;

    LineAxis(const double* points, const i64* points_shape, const std::int32_t* buckets,
             const i64* buckets_shape, double inverse_bucket, i64 periodic)
        : points(points), cells(points_shape[0] - 1), buckets(buckets),
          last_bucket(buckets_shape[0] - 2), inverse_bucket(inverse_bucket),
          periodic(periodic != 0) {}

    double lower() const { return points[0]; }
    double upper() const { return points[cells]; }

    // The whole periods a position is away from the line, 0 on a bounded one.
    double turns(double x) const {
        if (!periodic || (x >= lower() && x < upper())) return 0.0;
        return std::floor((x - lower()) / (upper() - lower()));
    }

    // The position wrapped into the period; unchanged on a bounded line.
    double position(double x) const {
        if (!periodic || (x >= lower() && x < upper())) return x;
        return x - (upper() - lower()) * std::floor((x - lower()) / (upper() - lower()));
    }

    // The cell of a position, the first or last one outside the line; 0 for a NaN.
    i64 cell(double x) const {
        const double scaled = (x - lower()) * inverse_bucket;
        // compared before the conversion: an int of a huge number or a NaN is undefined
        i64 bucket = 0;
        if (scaled >= last_bucket) bucket = last_bucket;
        else if (scaled > 0.0) bucket = (i64)scaled;
        i64 low = buckets[bucket], high = buckets[bucket + 1];
        while (low < high) {
            const i64 middle = (low + high + 1) / 2;
            if (x >= points[middle]) low = middle;
            else high = middle - 1;
        }
        return low;
    }

    // The weight of the right node of a cell, clamped to [0, 1]; NaN for a NaN.
    double fraction(double x, i64 cell) const {
        const double left = points[cell], right = points[cell + 1];
        return x < left ? 0.0 : (x > right ? 1.0 : (x - left) / (right - left));
    }

    i64 right_node(i64 cell) const { return periodic && cell + 1 == cells ? 0 : cell + 1; }
};

}  // namespace patchwork_grid

#endif  // PATCHWORK_KERNELS_GRID_CELLS_HPP
