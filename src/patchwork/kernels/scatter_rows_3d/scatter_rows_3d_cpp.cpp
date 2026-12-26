// The one-component trilinear deposit on contiguous rows.
//
// The C++ version (CPU); scatter_rows_3d_numpy.py next to this file has the same arguments.
// The markers go in blocks, each through these passes while it is in cache:
//
//   1. the cell and the fractions of every marker, vectorised: the plain cell in a block whose
//      markers are all inside the grid (the usual case after a push's boundaries), with the
//      wrap and the clamps in one with a marker outside;
//   2. the eight weights of every marker times its value, vectorised;
//   3. the additions. Markers sorted by cell come in runs of one cell: the weights of a run
//      are summed, four markers at a time in vector lanes, and added to its eight nodes once.
//      In a block of short runs each marker is added to its nodes instead.
//
// The markers are float32 or float64, the field and the arithmetic double. The order of the
// additions, hence the last bits, depends on the runs and on the number of threads. A marker
// with a zero value deposits nothing, whatever its position. Conditions combine with & and |:
// a short circuit is a branch, which keeps a loop from vectorising.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

// GCC keeps floating-point comparisons out of vectorised selects unless it may assume that
// the code never reads the floating-point exception flags (Clang assumes that by default).
// The functions below then have other options than <cmath>, whose std::floor is not inlined
// into them: hence __builtin_floor.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

// The largest grid (in nodes) with 32-bit node indices. AVX2 converts double to int32_t but
// not to int64_t, so larger grids deposit more slowly. A test builds the kernel with a small
// limit to run the 64-bit indices.
#ifndef SCATTER_ROWS_3D_NODES_32
#define SCATTER_ROWS_3D_NODES_32 INT32_MAX
#endif

namespace scatter_rows_3d_detail {

constexpr int BLOCK = 256;
// The arrays of a block are not 4 kB apart: no false store-to-load aliasing.
constexpr int PAD = BLOCK + 24;
// A private grid per thread pays from this many markers on, and with one per node.
constexpr int64_t MIN_PARALLEL = 20000;

// GCC keeps the passes apart otherwise, a fifth slower on sorted markers.
#define SCATTER_ROWS_INLINE static inline __attribute__((always_inline))

typedef double Four __attribute__((vector_size(32)));

// One axis of the grid.
template <typename Index>
struct Axis {
    double lower, inverse;         // positions to cells
    double nodes, inverse_nodes;   // the period
    double last;                   // the last cell; a bounded axis of one node has the cell 0
    Index num;
    bool periodic;

    Axis(double low, double cell_size, int64_t count, int64_t wraps)
        : lower(low),
          inverse(1.0 / cell_size),
          nodes(static_cast<double>(count)),
          inverse_nodes(1.0 / nodes),
          last(static_cast<double>(std::max<int64_t>(count - 2 + (wraps != 0), 0))),
          num(static_cast<Index>(count)),
          periodic(wraps != 0) {}

    double cells(double x) const { return (x - lower) * inverse; }
    Index next(Index node) const { return node + 1 == num ? Index(0) : node + 1; }
};

// The markers of a block: the fractions, the offsets of the four columns of nodes along z
// (a01: left along x, right along y), the two nodes along z, and the cell (-1: a zero value).
template <typename Index>
struct Cells {
    double fx[PAD], fy[PAD], fz[PAD];
    Index a00[PAD], a01[PAD], a10[PAD], a11[PAD], left[PAD], right[PAD], key[PAD];

    void set(int i, Index il, Index jl, Index kl, bool skip, const Axis<Index>& x,
             const Axis<Index>& y, const Axis<Index>& z) {
        const Index ir = x.next(il), jr = y.next(jl);
        a00[i] = (il * y.num + jl) * z.num;
        a01[i] = (il * y.num + jr) * z.num;
        a10[i] = (ir * y.num + jl) * z.num;
        a11[i] = (ir * y.num + jr) * z.num;
        left[i] = kl;
        right[i] = z.next(kl);
        key[i] = (a00[i] + kl) | -static_cast<Index>(skip);
    }
};

// The left node and the fraction at `rel` cells from the first node, anywhere. Beyond a
// bounded face all the weight is on it. The wrap multiplies by 1 / nodes, as a vector
// division is slow: next to a multiple of the period this may take the other side of the
// seam, the same deposit to round-off. A NaN is in cell 0 with the fraction NaN.
template <typename Index>
SCATTER_ROWS_INLINE Index locate(double rel, const Axis<Index>& axis, double& fraction) {
    const double around = rel - axis.nodes * __builtin_floor(rel * axis.inverse_nodes);
    const bool keep = !axis.periodic | ((rel >= 0.0) & (rel < axis.nodes));
    rel = keep ? rel : around;
    // clamped before the conversion, which is undefined for what an Index does not hold
    double cell = rel > 0.0 ? rel : 0.0;
    cell = cell < axis.last ? cell : axis.last;
    const Index node = static_cast<Index>(cell);
    double f = rel - static_cast<double>(node);
    f = f < 0.0 ? 0.0 : f;
    fraction = f > 1.0 ? 1.0 : f;
    return node;
}

template <typename Real, typename Index>
SCATTER_ROWS_INLINE void locate_block(const Real* __restrict px, const Real* __restrict py,
                                      const Real* __restrict pz, const Real* __restrict values,
                                      int count, const Axis<Index>& along_x,
                                      const Axis<Index>& along_y, const Axis<Index>& along_z,
                                      Cells<Index>& cells) {
    const Axis<Index> x = along_x, y = along_y, z = along_z;
    const double x_cells = x.last + 1.0, y_cells = y.last + 1.0, z_cells = z.last + 1.0;
    // the positions in cells, until the fractions take their place
    double* const fx = cells.fx;
    double* const fy = cells.fy;
    double* const fz = cells.fz;
    int outside = 0;
    #pragma omp simd reduction(| : outside)
    for (int i = 0; i < count; ++i) {
        const double rx = x.cells(px[i]), ry = y.cells(py[i]), rz = z.cells(pz[i]);
        outside |= !((rx >= 0.0) & (rx < x_cells) & (ry >= 0.0) & (ry < y_cells) & (rz >= 0.0) &
                     (rz < z_cells));
        fx[i] = rx;
        fy[i] = ry;
        fz[i] = rz;
    }
    if (outside) {
        #pragma omp simd
        for (int i = 0; i < count; ++i) {
            const Index il = locate(fx[i], x, fx[i]);
            const Index jl = locate(fy[i], y, fy[i]);
            const Index kl = locate(fz[i], z, fz[i]);
            cells.set(i, il, jl, kl, values[i] == Real(0), x, y, z);
        }
        return;
    }
    #pragma omp simd
    for (int i = 0; i < count; ++i) {
        const Index il = static_cast<Index>(fx[i]);
        const Index jl = static_cast<Index>(fy[i]);
        const Index kl = static_cast<Index>(fz[i]);
        fx[i] -= static_cast<double>(il);
        fy[i] -= static_cast<double>(jl);
        fz[i] -= static_cast<double>(kl);
        cells.set(i, il, jl, kl, values[i] == Real(0), x, y, z);
    }
}

// The weights of the eight nodes times the values: node 4 a + 2 b + c is a cells to the
// right along x, b along y and c along z.
template <typename Real, typename Index>
SCATTER_ROWS_INLINE void weigh_block(const Real* __restrict values, int count,
                                     const Cells<Index>& cells, double (*__restrict w)[PAD]) {
    #pragma omp simd
    for (int i = 0; i < count; ++i) {
        const double v = values[i];
        const double fx = cells.fx[i], fy = cells.fy[i], fz = cells.fz[i];
        const double gx = 1.0 - fx, gy = 1.0 - fy;
        const double at_left = (1.0 - fz) * v, at_right = fz * v;
        const double w00 = gx * gy, w01 = gx * fy, w10 = fx * gy, w11 = fx * fy;
        w[0][i] = w00 * at_left;
        w[1][i] = w00 * at_right;
        w[2][i] = w01 * at_left;
        w[3][i] = w01 * at_right;
        w[4][i] = w10 * at_left;
        w[5][i] = w10 * at_right;
        w[6][i] = w11 * at_left;
        w[7][i] = w11 * at_right;
    }
}

// A run of markers in one cell: its eight sums, from the scalar additions and the four lanes
// of the vector ones.
template <typename Index>
struct Run {
    Index cell = -1;  // -1: no open run
    Index node[8] = {};
    double single[8] = {};
    Four lanes[8] = {};

    void open(const Cells<Index>& cells, int i) {
        cell = cells.key[i];
        const Index column[4] = {cells.a00[i], cells.a01[i], cells.a10[i], cells.a11[i]};
        for (int j = 0; j < 4; ++j) {
            node[2 * j] = column[j] + cells.left[i];
            node[2 * j + 1] = column[j] + cells.right[i];
        }
    }

    // Add the sums to the nodes of the run and close it.
    __attribute__((always_inline)) void flush(double* __restrict field) {
        if (cell < 0) return;
        cell = -1;
        for (int j = 0; j < 8; ++j) {
            const Four l = lanes[j];
            field[node[j]] += single[j] + ((l[0] + l[1]) + (l[2] + l[3]));
            single[j] = 0.0;
            lanes[j] = Four{0.0, 0.0, 0.0, 0.0};
        }
    }
};

template <typename Index>
SCATTER_ROWS_INLINE void add_each(const Cells<Index>& cells, const double (*w)[PAD], int count,
                                  double* __restrict field) {
    for (int i = 0; i < count; ++i) {
        if (cells.key[i] < 0) continue;
        const Index kl = cells.left[i], kr = cells.right[i];
        double* const f00 = field + cells.a00[i];
        double* const f01 = field + cells.a01[i];
        double* const f10 = field + cells.a10[i];
        double* const f11 = field + cells.a11[i];
        f00[kl] += w[0][i];
        f00[kr] += w[1][i];
        f01[kl] += w[2][i];
        f01[kr] += w[3][i];
        f10[kl] += w[4][i];
        f10[kr] += w[5][i];
        f11[kl] += w[6][i];
        f11[kr] += w[7][i];
    }
}

template <typename Index>
SCATTER_ROWS_INLINE void add_runs(const Cells<Index>& cells, const double (*w)[PAD], int count,
                                  Run<Index>& run, double* __restrict field) {
    const Index* const key = cells.key;
    int i = 0;
    while (i < count) {
        if (run.cell >= 0 && i + 4 <= count && key[i] == run.cell && key[i + 3] == run.cell &&
            key[i + 1] == run.cell && key[i + 2] == run.cell) {
            for (int j = 0; j < 8; ++j) {
                Four four;
                std::memcpy(&four, &w[j][i], sizeof four);
                run.lanes[j] += four;
            }
            i += 4;
            continue;
        }
        if (key[i] >= 0) {
            if (key[i] != run.cell) {
                run.flush(field);
                run.open(cells, i);
            }
            for (int j = 0; j < 8; ++j) run.single[j] += w[j][i];
        }
        ++i;
    }
}

// Add the markers [first, last) to `field`.
template <typename Index, typename Real>
static void deposit(int64_t first, int64_t last, const Real* px, const Real* py, const Real* pz,
                    const Real* values, double* field, const Axis<Index>& x,
                    const Axis<Index>& y, const Axis<Index>& z) {
    Cells<Index> cells;
    double w[8][PAD];
    Run<Index> run;
    for (int64_t start = first; start < last; start += BLOCK) {
        const int count = static_cast<int>(std::min<int64_t>(last - start, BLOCK));
        locate_block(px + start, py + start, pz + start, values + start, count, x, y, z, cells);
        weigh_block(values + start, count, cells, w);
        const Index* const key = cells.key;
        int breaks = 0;  // cell changes between neighbours that deposit
        #pragma omp simd reduction(+ : breaks)
        for (int i = 1; i < count; ++i)
            breaks += (key[i] != key[i - 1]) & (key[i] >= 0) & (key[i - 1] >= 0);
        if (4 * breaks > count)
            add_each(cells, w, count, field);  // an open run stays open
        else
            add_runs(cells, w, count, run, field);
    }
    run.flush(field);
}

// Run deposit(first, last, grid) over the markers: straight into `field`, or on the threads,
// each part of the markers into a zeroed grid of its own, and add the grids to `field`.
template <typename Deposit>
static void on_threads(int64_t markers, double* field, int64_t nodes, const Deposit& deposit) {
    int parts = 1;
#ifdef _OPENMP
    if (markers >= MIN_PARALLEL && markers >= nodes) parts = omp_get_max_threads();
#endif
    double* const grids =
        parts > 1 ? static_cast<double*>(std::calloc(static_cast<size_t>(parts) *
                                                         static_cast<size_t>(nodes),
                                                     sizeof(double)))
                  : nullptr;
    if (grids == nullptr) {  // one thread, or no memory for the grids
        deposit(int64_t{0}, markers, field);
        return;
    }
    const int64_t share = (markers + parts - 1) / parts;
    #pragma omp parallel num_threads(parts)
    {
        // a loop over the parts: the team may be smaller than asked for
        #pragma omp for schedule(static)
        for (int part = 0; part < parts; ++part) {
            const int64_t first = std::min(part * share, markers);
            deposit(first, std::min(first + share, markers), grids + part * nodes);
        }
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nodes; ++node) {
            double total = field[node];
            for (int part = 0; part < parts; ++part) total += grids[part * nodes + node];
            field[node] = total;
        }
    }
    std::free(grids);
}

}  // namespace scatter_rows_3d_detail

template <typename S>
void scatter_rows_3d(
    S* px, const int64_t* px_shape, S* py, const int64_t* /*py_shape*/,
    S* pz, const int64_t* /*pz_shape*/, S* values, const int64_t* /*values_shape*/,
    double* field, const int64_t* field_shape,
    double lower_x, double lower_y, double lower_z,
    double cell_size_x, double cell_size_y, double cell_size_z,
    int64_t num_x, int64_t num_y, int64_t num_z,
    int64_t periodic_x, int64_t periodic_y, int64_t periodic_z) {
    using namespace scatter_rows_3d_detail;
    const auto run = [&](auto index) {
        using Index = decltype(index);
        const Axis<Index> x(lower_x, cell_size_x, num_x, periodic_x);
        const Axis<Index> y(lower_y, cell_size_y, num_y, periodic_y);
        const Axis<Index> z(lower_z, cell_size_z, num_z, periodic_z);
        on_threads(px_shape[0], field, field_shape[0],
                   [&](int64_t first, int64_t last, double* grid) {
                       deposit<Index>(first, last, px, py, pz, values, grid, x, y, z);
                   });
    };
    // each product stays below 2^62 once its factors passed the test before it
    constexpr int64_t most = SCATTER_ROWS_3D_NODES_32;
    if (num_x <= most && num_y <= most && num_z <= most && num_x * num_y <= most &&
        num_x * num_y * num_z <= most)
        run(int32_t{});
    else
        run(int64_t{});
}
