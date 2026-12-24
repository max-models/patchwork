// CPU side of the 7.2 tiled-marker spike (no patchwork API).
//
// - counting-sort buckets by linear tile / finest cell / Morton tile
// - deposit into a flat unique-node buffer: per-thread private field copies
// - gather from a flat unique-node buffer
// Positions are component-major (ndim, n). The leaf lookup, gap walls and
// cloud-in-cell weights follow patchwork.kernels.deposit_nodes_c.c.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

template <int NDIM>
struct Loc {
    bool valid;
    int64_t leaf;
    int64_t cell[NDIM];
    double local[NDIM];
};

template <int NDIM>
inline bool cell_of_marker(int64_t const* cells, int64_t const* periodic,
                           double const* origin, double const* spacing,
                           double const* points, int64_t n, int64_t p,
                           int64_t* cell, double* local) {
    for (int a = 0; a < NDIM; ++a) {
        double inv = 1.0 / spacing[a];
        double pos = (points[(int64_t)a * n + p] - origin[a]) * inv;
        if (!(pos > -1.0e300 && pos < 1.0e300)) return false;
        int64_t num = cells[a];
        double loc = pos;
        int64_t c = (int64_t)std::floor(pos);
        if (periodic[a] == 1) {
            if (!(pos >= 0.0 && pos < (double)num)) {
                loc = pos - (double)num * std::floor(pos / (double)num);
                c = (int64_t)std::floor(loc);
                if (c > num - 1) c = num - 1;
                if (c < 0) c = 0;
            }
        } else {
            if (pos < 0.0 || pos > (double)num) return false;
            if (c > num - 1) c = num - 1;
            if (c < 0) c = 0;
        }
        cell[a] = c;
        local[a] = loc;
    }
    return true;
}

inline int64_t across_plane(double local, int64_t cell, int64_t cells,
                            int64_t periodic, double far) {
    double near = std::floor(local + 0.5);
    double tol = 8.0 * 2.220446049250313e-16 * ((double)cells + far);
    if (!(std::fabs(local - near) <= tol)) return -1;
    int64_t other = (int64_t)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic == 1 ? cells - 1 : -1;
    if (other > cells - 1) return periodic == 1 ? 0 : -1;
    return other;
}

inline double plane_of(double local, int64_t cell, int64_t across) {
    return std::floor(local + 0.5) <= (double)cell ? (double)across + 1.0
                                                   : (double)across;
}

template <int NDIM>
inline bool find_leaf(int64_t const* cells, int64_t const* periodic,
                      double const* origin, double const* spacing,
                      int64_t const* leaf_map, double const* points, int64_t n,
                      int64_t p, Loc<NDIM>& loc) {
    loc.valid = false;
    loc.leaf = -1;
    if (!cell_of_marker<NDIM>(cells, periodic, origin, spacing, points, n, p,
                              loc.cell, loc.local))
        return false;
    if (NDIM == 2) {
        int64_t ny = cells[1];
        int64_t leaf = leaf_map[loc.cell[0] * ny + loc.cell[1]];
        if (leaf < 0) {
            int64_t ax = across_plane(loc.local[0], loc.cell[0], cells[0],
                                      periodic[0], std::fabs(origin[0]) / spacing[0]);
            int64_t ay = across_plane(loc.local[1], loc.cell[1], cells[1],
                                      periodic[1], std::fabs(origin[1]) / spacing[1]);
            bool cx = false, cy = false;
            if (ax >= 0) {
                leaf = leaf_map[ax * ny + loc.cell[1]];
                cx = leaf >= 0;
            }
            if (leaf < 0 && ay >= 0) {
                leaf = leaf_map[loc.cell[0] * ny + ay];
                cy = leaf >= 0;
            }
            if (leaf < 0 && ax >= 0 && ay >= 0) {
                leaf = leaf_map[ax * ny + ay];
                cx = cy = leaf >= 0;
            }
            if (leaf < 0) return false;
            if (cx) loc.local[0] = plane_of(loc.local[0], loc.cell[0], ax);
            if (cy) loc.local[1] = plane_of(loc.local[1], loc.cell[1], ay);
        }
        loc.leaf = leaf;
        loc.valid = true;
        return true;
    } else {
        int64_t leaf =
            leaf_map[(loc.cell[0] * cells[1] + loc.cell[1]) * cells[2] + loc.cell[2]];
        if (leaf < 0) {
            int64_t across[3];
            for (int a = 0; a < 3; ++a)
                across[a] = across_plane(loc.local[a], loc.cell[a], cells[a],
                                         periodic[a], std::fabs(origin[a]) / spacing[a]);
            static const int crossings[7] = {1, 2, 4, 3, 5, 6, 7};
            for (int k = 0; k < 7 && leaf < 0; ++k) {
                int64_t crossed[3];
                bool possible = true;
                for (int a = 0; a < 3; ++a) {
                    crossed[a] = ((crossings[k] >> a) & 1) ? across[a] : loc.cell[a];
                    if (crossed[a] < 0) possible = false;
                }
                if (!possible) continue;
                leaf = leaf_map[(crossed[0] * cells[1] + crossed[1]) * cells[2] +
                                crossed[2]];
                if (leaf < 0) continue;
                for (int a = 0; a < 3; ++a)
                    if ((crossings[k] >> a) & 1)
                        loc.local[a] =
                            plane_of(loc.local[a], loc.cell[a], across[a]);
            }
            if (leaf < 0) return false;
        }
        loc.leaf = leaf;
        loc.valid = true;
        return true;
    }
}

inline uint64_t spread2(uint64_t x) {
    uint64_t r = 0;
    for (int i = 0; i < 32; ++i) r |= ((x >> i) & 1ULL) << (2 * i);
    return r;
}
inline uint64_t spread3(uint64_t x) {
    uint64_t r = 0;
    for (int i = 0; i < 21; ++i) r |= ((x >> i) & 1ULL) << (3 * i);
    return r;
}

template <int NDIM>
inline int64_t bucket_key(int64_t const* cells, int64_t const* periodic,
                          double const* origin, double const* spacing,
                          double const* points, int64_t n, int64_t p, int mode,
                          int64_t tile_size, int64_t nbuckets) {
    int64_t cell[NDIM];
    double local[NDIM];
    if (!cell_of_marker<NDIM>(cells, periodic, origin, spacing, points, n, p,
                              cell, local))
        return 0;
    if (mode == 2) {
        int64_t k = cell[0];
        for (int a = 1; a < NDIM; ++a) k = k * cells[a] + cell[a];
        return k;
    }
    int64_t ts = tile_size > 0 ? tile_size : 1;
    int64_t tx = cell[0] / ts, ty = cell[1] / ts;
    int64_t tz = NDIM == 3 ? cell[2] / ts : 0;
    int64_t ntx = (cells[0] + ts - 1) / ts;
    int64_t nty = (cells[1] + ts - 1) / ts;
    if (mode == 3) {
        uint64_t key;
        if (NDIM == 2)
            key = spread2((uint64_t)tx) | (spread2((uint64_t)ty) << 1);
        else
            key = spread3((uint64_t)tx) | (spread3((uint64_t)ty) << 1) |
                  (spread3((uint64_t)tz) << 2);
        if ((int64_t)key >= nbuckets) return 0;
        return (int64_t)key;
    }
    return tx + ntx * (ty + nty * tz);
}

std::vector<int64_t> g_keys, g_counts, g_offsets, g_cursor, g_local;
double* g_priv = nullptr;
size_t g_priv_n = 0;

template <int NDIM>
void build_impl(int64_t const* cells, int64_t const* periodic,
                double const* origin, double const* spacing,
                double const* points, double const* charges, int64_t n,
                int mode, int64_t tile_size, int64_t B, int T,
                double* sorted_points, double* sorted_charges, int64_t* perm) {
    g_keys.resize((size_t)n);
    g_counts.assign((size_t)B + 1, 0);
    g_offsets.assign((size_t)B + 1, 0);
    g_cursor.assign((size_t)B + 1, 0);
    const bool local_hist = (T > 1 && B <= 65536);
    if (local_hist) g_local.assign((size_t)T * (size_t)(B + 1), 0);
    else g_local.clear();
    if (local_hist) {
        #pragma omp parallel num_threads(T)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            int64_t* mine = g_local.data() + (size_t)tid * (size_t)(B + 1);
            #pragma omp for schedule(static)
            for (int64_t p = 0; p < n; ++p) {
                int64_t k = bucket_key<NDIM>(cells, periodic, origin, spacing,
                                             points, n, p, mode, tile_size, B);
                if (k < 0 || k >= B) k = 0;
                g_keys[(size_t)p] = k;
                mine[(size_t)k] += 1;
            }
        }
        #pragma omp parallel for schedule(static) num_threads(T)
        for (int64_t b = 0; b < B; ++b) {
            int64_t sum = 0;
            for (int t = 0; t < T; ++t)
                sum += g_local[(size_t)t * (size_t)(B + 1) + (size_t)b];
            g_counts[(size_t)b] = sum;
        }
    } else if (T > 1) {
        #pragma omp parallel num_threads(T)
        {
            #pragma omp for schedule(static)
            for (int64_t p = 0; p < n; ++p) {
                int64_t k = bucket_key<NDIM>(cells, periodic, origin, spacing,
                                             points, n, p, mode, tile_size, B);
                if (k < 0 || k >= B) k = 0;
                g_keys[(size_t)p] = k;
                #pragma omp atomic
                g_counts[(size_t)k] += 1;
            }
        }
    } else {
        for (int64_t p = 0; p < n; ++p) {
            int64_t k = bucket_key<NDIM>(cells, periodic, origin, spacing,
                                         points, n, p, mode, tile_size, B);
            if (k < 0 || k >= B) k = 0;
            g_keys[(size_t)p] = k;
            g_counts[(size_t)k] += 1;
        }
    }
    g_counts[(size_t)B] = n;
    int64_t acc = 0;
    for (int64_t b = 0; b <= B; ++b) {
        g_offsets[(size_t)b] = acc;
        g_cursor[(size_t)b] = acc;
        if (b < B) acc += g_counts[(size_t)b];
    }
    if (T > 1) {
        #pragma omp parallel num_threads(T)
        {
            #pragma omp for schedule(static)
            for (int64_t p = 0; p < n; ++p) {
                int64_t k = g_keys[(size_t)p];
                int64_t slot;
                #pragma omp atomic capture
                slot = g_cursor[(size_t)k]++;
                for (int a = 0; a < NDIM; ++a)
                    sorted_points[(int64_t)a * n + slot] =
                        points[(int64_t)a * n + p];
                sorted_charges[slot] = charges[p];
                if (perm) perm[slot] = p;
            }
        }
    } else {
        for (int64_t p = 0; p < n; ++p) {
            int64_t k = g_keys[(size_t)p];
            int64_t slot = g_cursor[(size_t)k]++;
            for (int a = 0; a < NDIM; ++a)
                sorted_points[(int64_t)a * n + slot] = points[(int64_t)a * n + p];
            sorted_charges[slot] = charges[p];
            if (perm) perm[slot] = p;
        }
    }
}

template <int NDIM>
inline void deposit_marker(Loc<NDIM> const& loc, int64_t const* cell_lower,
                           int64_t const* cell_span, int64_t const* cell_corners,
                           double q, double* field) {
    double frac[NDIM];
    double span = (double)cell_span[loc.leaf];
    for (int a = 0; a < NDIM; ++a)
        frac[a] = (loc.local[a] - (double)cell_lower[loc.leaf * NDIM + a]) / span;
    int64_t const* c = cell_corners + loc.leaf * (1 << NDIM);
    if (NDIM == 2) {
        double fx = frac[0], fy = frac[1];
        double lo_y = (1.0 - fy) * q, hi_y = fy * q;
        field[c[0]] += (1.0 - fx) * lo_y;
        field[c[1]] += fx * lo_y;
        field[c[2]] += (1.0 - fx) * hi_y;
        field[c[3]] += fx * hi_y;
    } else {
        double fx = frac[0], fy = frac[1], fz = frac[2];
        double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        field[c[0]] += gx * gy * gz * q;
        field[c[1]] += fx * gy * gz * q;
        field[c[2]] += gx * fy * gz * q;
        field[c[3]] += fx * fy * gz * q;
        field[c[4]] += gx * gy * fz * q;
        field[c[5]] += fx * gy * fz * q;
        field[c[6]] += gx * fy * fz * q;
        field[c[7]] += fx * fy * fz * q;
    }
}

template <int NDIM>
inline double gather_marker(Loc<NDIM> const& loc, int64_t const* cell_lower,
                            int64_t const* cell_span,
                            int64_t const* cell_corners,
                            double const* field) {
    double frac[NDIM];
    double span = (double)cell_span[loc.leaf];
    for (int a = 0; a < NDIM; ++a)
        frac[a] = (loc.local[a] - (double)cell_lower[loc.leaf * NDIM + a]) / span;
    int64_t const* c = cell_corners + loc.leaf * (1 << NDIM);
    if (NDIM == 2) {
        double fx = frac[0], fy = frac[1];
        double gx = 1.0 - fx, gy = 1.0 - fy;
        return gx * gy * field[c[0]] + fx * gy * field[c[1]] +
               gx * fy * field[c[2]] + fx * fy * field[c[3]];
    } else {
        double fx = frac[0], fy = frac[1], fz = frac[2];
        double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        return gx * gy * gz * field[c[0]] + fx * gy * gz * field[c[1]] +
               gx * fy * gz * field[c[2]] + fx * fy * gz * field[c[3]] +
               gx * gy * fz * field[c[4]] + fx * gy * fz * field[c[5]] +
               gx * fy * fz * field[c[6]] + fx * fy * fz * field[c[7]];
    }
}

template <int NDIM>
void deposit_impl(int64_t const* cells, int64_t const* periodic,
                  double const* origin, double const* spacing,
                  int64_t const* leaf_map, int64_t const* cell_corners,
                  int64_t const* cell_lower, int64_t const* cell_span,
                  double const* points, double const* charges, int64_t n,
                  double* field, int64_t nnodes, int T, int reset,
                  double* priv) {
    if (reset) std::memset(field, 0, (size_t)nnodes * sizeof(double));
    if (T == 1) {
        for (int64_t p = 0; p < n; ++p) {
            Loc<NDIM> loc;
            if (!find_leaf<NDIM>(cells, periodic, origin, spacing, leaf_map,
                                 points, n, p, loc))
                continue;
            deposit_marker<NDIM>(loc, cell_lower, cell_span, cell_corners,
                                 charges[p], field);
        }
        return;
    }
    std::memset(priv, 0, (size_t)T * (size_t)nnodes * sizeof(double));
    #pragma omp parallel num_threads(T)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double* mine = priv + (size_t)tid * (size_t)nnodes;
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < n; ++p) {
            Loc<NDIM> loc;
            if (!find_leaf<NDIM>(cells, periodic, origin, spacing, leaf_map,
                                 points, n, p, loc))
                continue;
            deposit_marker<NDIM>(loc, cell_lower, cell_span, cell_corners,
                                 charges[p], mine);
        }
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nnodes; ++node) {
            double total = 0.0;
            for (int t = 0; t < T; ++t)
                total += priv[(size_t)t * (size_t)nnodes + (size_t)node];
            field[node] += total;
        }
    }
}

template <int NDIM>
void gather_impl(int64_t const* cells, int64_t const* periodic,
                 double const* origin, double const* spacing,
                 int64_t const* leaf_map, int64_t const* cell_corners,
                 int64_t const* cell_lower, int64_t const* cell_span,
                 double const* points, int64_t n, double const* field,
                 double* result, int T) {
    #pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t p = 0; p < n; ++p) {
        Loc<NDIM> loc;
        if (!find_leaf<NDIM>(cells, periodic, origin, spacing, leaf_map, points,
                             n, p, loc)) {
            result[p] = 0.0;
            continue;
        }
        result[p] = gather_marker<NDIM>(loc, cell_lower, cell_span, cell_corners,
                                         field);
    }
}

}  // namespace

extern "C" int tiled_cpu_build(
    int ndim, int64_t const* cells, int64_t const* periodic,
    double const* origin, double const* spacing, int64_t const* leaf_map,
    int64_t const* cell_lower, int64_t const* cell_span, double const* points,
    double const* charges, int64_t n, int mode, int64_t tile_size,
    int64_t nbuckets, int threads, double* sorted_points,
    double* sorted_charges, int64_t* perm) {
    (void)leaf_map; (void)cell_lower; (void)cell_span;
    int T = std::max(1, threads);
    if (ndim == 2)
        build_impl<2>(cells, periodic, origin, spacing, points, charges, n, mode,
                      tile_size, nbuckets, T, sorted_points, sorted_charges, perm);
    else
        build_impl<3>(cells, periodic, origin, spacing, points, charges, n, mode,
                      tile_size, nbuckets, T, sorted_points, sorted_charges, perm);
    return 0;
}

extern "C" int tiled_cpu_get_buckets(int64_t* counts_out, int64_t* offsets_out,
                                     int64_t B) {
    for (int64_t b = 0; b < B; ++b) {
        if (counts_out) counts_out[b] = g_counts[(size_t)b];
        if (offsets_out) offsets_out[b] = g_offsets[(size_t)b];
    }
    if (offsets_out) offsets_out[B] = g_offsets[(size_t)B];
    return 0;
}

extern "C" int tiled_cpu_deposit(
    int ndim, int64_t const* cells, int64_t const* periodic,
    double const* origin, double const* spacing, int64_t const* leaf_map,
    int64_t const* cell_corners, int64_t const* cell_lower,
    int64_t const* cell_span, double const* points, double const* charges,
    int64_t n, double* field, int64_t nnodes, int threads, int reset) {
    int T = std::max(1, threads);
    double* priv = nullptr;
    if (T > 1) {
        size_t need = (size_t)T * (size_t)nnodes;
        if (need > g_priv_n) {
            std::free(g_priv);
            g_priv = (double*)std::malloc(need * sizeof(double));
            g_priv_n = g_priv ? need : 0;
        }
        priv = g_priv;
    }
    // cast lower/span pointer is not needed: pass as int64_t and convert inside
    if (ndim == 2)
        deposit_impl<2>(cells, periodic, origin, spacing, leaf_map, cell_corners,
                        cell_lower, cell_span, points, charges, n, field, nnodes,
                        T, reset, priv);
    else
        deposit_impl<3>(cells, periodic, origin, spacing, leaf_map, cell_corners,
                        cell_lower, cell_span, points, charges, n, field, nnodes,
                        T, reset, priv);
    return 0;
}

extern "C" int tiled_cpu_gather(
    int ndim, int64_t const* cells, int64_t const* periodic,
    double const* origin, double const* spacing, int64_t const* leaf_map,
    int64_t const* cell_corners, int64_t const* cell_lower,
    int64_t const* cell_span, double const* points, int64_t n,
    double const* field, double* result, int threads) {
    int T = std::max(1, threads);
    if (ndim == 2)
        gather_impl<2>(cells, periodic, origin, spacing, leaf_map, cell_corners,
                       cell_lower, cell_span, points, n, field, result, T);
    else
        gather_impl<3>(cells, periodic, origin, spacing, leaf_map, cell_corners,
                       cell_lower, cell_span, points, n, field, result, T);
    return 0;
}

extern "C" int tiled_cpu_mem_usage(int64_t* bytes) {
    *bytes = (int64_t)(g_keys.capacity() + g_counts.capacity() +
                       g_offsets.capacity() + g_cursor.capacity() +
                       g_local.capacity()) *
                 8 +
             (int64_t)g_priv_n * 8;
    return 0;
}
