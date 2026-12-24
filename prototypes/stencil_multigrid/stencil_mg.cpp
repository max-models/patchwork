// Scratch prototype: matrix-free stencil geometric multigrid on flat patch
// arrays for the 2D/3D nested-patch Poisson (B1/B2) and cell diffusion (B3)
// benchmark geometries.  No production code is used or changed.
// Built as a shared library and called through ctypes by bench_stencil_mg.py.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double WIDTH = 0.1;

int ipow(int a, int e) {
    int r = 1;
    for (int i = 0; i < e; ++i) r *= a;
    return r;
}

struct BoundaryInterp {
    int node_id;
    int n;
    int parent_id[8];
    double weight[8];
};

struct Level {
    int ndim = 0;
    int mode = 0;  // 0 nodal, 1 cell
    int N = 0;
    int P = 0;
    int node_count = 0;  // nodal: (N+1)^d, cell: N^d
    int grid_size = 0;
    int nunknown = 0;
    std::vector<int> offsets;
    std::vector<int> map_child;
    std::vector<int> map_leaf;
    std::vector<std::vector<BoundaryInterp>> boundary;  // per patch
    std::vector<double> coef;  // cell mode diffusion coefficient on patch cells
    std::vector<double> diag;
    std::vector<double> inv_diag;
    std::vector<double> work_ax;
    std::vector<double> work_r;
    std::vector<double> scratch_in;
    std::vector<double> scratch_out;
    std::vector<double> scratch_rhs;
    std::vector<double> dense;  // coarse direct solve matrix factor (row-major n*n)
    int dense_n = 0;
    std::vector<int> dense_piv;
    double const_inv_diag = -1.0;
    double h_of_patch(int l) const {
        if (P == 1) return 1.0 / double(N);
        return std::ldexp(1.0 / double(N), -l);
    }
    double origin_of_patch(int l) const {
        if (P == 1) return 0.0;
        double width = std::ldexp(1.0, -l);
        return 0.5 - 0.5 * width;
    }
};

struct Solver {
    double t_levels = 0, t_diag = 0, t_transfers = 0, t_coarse = 0;
    int ndim = 0;
    int mode = 0;  // 0 nodal, 1 cell
    int n = 0;
    int nlevels = 0;
    std::vector<Level> levels;  // 0 finest ... last coarsest
    int coarsest = 0;
    double omega = 0.8;
    int nu = 2;
    int last_iterations = 0;
    std::vector<double> rhs_cache;  // source rhs for the last prepared source
    bool prepared = false;
    // precomputed transfer pair maps for composite levels (fine lev -> lev+1)
    std::vector<std::vector<int>> pair_f, pair_c;
    // persistent V-cycle work vectors per transfer lev
    std::vector<std::vector<double>> work_rc, work_ec, work_ef;
};

// ----------------------------------------------------------------------------
// Geometry helpers

void decode(int id, int ndim, int M, int* c) {
    c[0] = id % M;
    id /= M;
    c[1] = id % M;
    if (ndim == 3) c[2] = (id / M) % M;
}

int encode(const int* c, int ndim, int M) {
    if (ndim == 2) return c[0] + M * c[1];
    return c[0] + M * (c[1] + M * c[2]);
}

bool is_covered_node(const int* c, int ndim, int N) {
    int lo = N / 4, hi = 3 * N / 4;
    for (int a = 0; a < ndim; ++a)
        if (!(c[a] > lo && c[a] < hi)) return false;
    return true;
}

bool is_covered_cell(const int* c, int ndim, int N) {
    int lo = N / 4, hi = 3 * N / 4;
    for (int a = 0; a < ndim; ++a)
        if (!(c[a] >= lo && c[a] < hi)) return false;
    return true;
}

// Nodal/ cell unknown lookup for an active interior node/cell of patch l.
int unknown_index(const Level& L, int l, int node_id) {
    if (L.mode == 0) {
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int rel = map[node_id];
        if (rel < 0) return -1;
        return L.offsets[l] + rel;
    } else {
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int rel = map[node_id];
        if (rel < 0) return -1;
        return L.offsets[l] + rel;
    }
}

// Interpolate a patch grid point (in parent local node index coordinates) from
// the parent patch grid values.  Returns terms (parent node id, weight).
int interp_terms(const Level& L, int l, const int* coords, int* ids, double* w) {
    // l > 0 child patch boundary node (nodal) or cell (handled separately).
    int nd = L.ndim;
    int N = L.N;
    int opts_idx[3][3];
    double opts_w[3][3];
    int opts_n[3];
    for (int a = 0; a < nd; ++a) {
        int i = coords[a];
        if (i % 2 == 0) {
            int p = N / 4 + i / 2;
            opts_idx[a][0] = p;
            opts_w[a][0] = 1.0;
            opts_n[a] = 1;
        } else {
            int p = N / 4 + (i - 1) / 2;
            opts_idx[a][0] = p;
            opts_w[a][0] = 0.5;
            opts_idx[a][1] = p + 1;
            opts_w[a][1] = 0.5;
            opts_n[a] = 2;
        }
    }
    int n = 0;
    if (nd == 2) {
        for (int a = 0; a < opts_n[0]; ++a)
            for (int b = 0; b < opts_n[1]; ++b) {
                int c[2] = {opts_idx[0][a], opts_idx[1][b]};
                ids[n] = c[0] + (N + 1) * c[1];
                w[n] = opts_w[0][a] * opts_w[1][b];
                ++n;
            }
    } else {
        for (int a = 0; a < opts_n[0]; ++a)
            for (int b = 0; b < opts_n[1]; ++b)
                for (int c2 = 0; c2 < opts_n[2]; ++c2) {
                    int c[3] = {opts_idx[0][a], opts_idx[1][b], opts_idx[2][c2]};
                    ids[n] = c[0] + (N + 1) * (c[1] + (N + 1) * c[2]);
                    w[n] = opts_w[0][a] * opts_w[1][b] * opts_w[2][c2];
                    ++n;
                }
    }
    return n;
}

// Support of a nodal patch node in the level's independent unknown vector:
// linear combination of unknowns whose P image is this patch node value.
int nodal_support(const Level& L, int l, int node_id, int* idxs, double* ws) {
    int M = L.N + 1;
    int c[3] = {0, 0, 0};
    decode(node_id, L.ndim, M, c);
    bool boundary = false;
    for (int a = 0; a < L.ndim; ++a)
        if (c[a] == 0 || c[a] == L.N) boundary = true;
    if (boundary) {
        if (l == 0) return 0;  // Dirichlet zero
        int pids[8];
        double pw[8];
        int np = interp_terms(L, l, c, pids, pw);
        int no = 0;
        for (int k = 0; k < np; ++k) {
            // parent patch l-1 is not top when l is child? if l-1 == P-1 impossible for l<=P-1
            int rel = L.map_child[pids[k]];
            if (rel < 0) continue;
            int uidx = L.offsets[l - 1] + rel;
            // combine duplicates (none usually)
            int found = -1;
            for (int q = 0; q < no; ++q)
                if (idxs[q] == uidx) found = q;
            if (found >= 0) ws[found] += pw[k];
            else {
                idxs[no] = uidx;
                ws[no] = pw[k];
                ++no;
            }
        }
        return no;
    }
    int idx = unknown_index(L, l, node_id);
    if (idx < 0) return 0;
    idxs[0] = idx;
    ws[0] = 1.0;
    return 1;
}

// ----------------------------------------------------------------------------
// Nodal operator apply

void fill_nodal_values(const Level& L, const double* u, double* vals) {
    int nd = L.ndim;
    int M = L.N + 1;
    int nc = L.node_count;
    std::memset(vals, 0, sizeof(double) * size_t(L.grid_size));
    for (int l = 0; l < L.P; ++l) {
        double* g = vals + size_t(l) * nc;
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int off = L.offsets[l];
        for (int id = 0; id < nc; ++id) {
            int rel = map[id];
            if (rel >= 0) g[id] = u[off + rel];
        }
    }
    for (int l = 1; l < L.P; ++l) {
        double* g = vals + size_t(l) * nc;
        const double* parent = vals + size_t(l - 1) * nc;
        for (const auto& b : L.boundary[l]) {
            double v = 0.0;
            for (int k = 0; k < b.n; ++k) v += b.weight[k] * parent[b.parent_id[k]];
            g[b.node_id] = v;
        }
    }
    (void)nd;
}

void apply_nodal_edges(const Level& L, const double* vals, double* out) {
    int nd = L.ndim;
    int N = L.N;
    int M = N + 1;
    int nc = L.node_count;
    if (nd == 2) {
        for (int l = 0; l < L.P; ++l) {
            const double* g = vals + size_t(l) * nc;
            double* o = out + size_t(l) * nc;
            double gc = 0.5;
            bool child = (l < L.P - 1);
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < N; ++i) {
                    if (child && i >= N / 4 && i < 3 * N / 4 && j >= N / 4 && j < 3 * N / 4)
                        continue;
                    int p00 = i + M * j;
                    int p10 = p00 + 1;
                    int p01 = p00 + M;
                    int p11 = p01 + 1;
                    double d00, diff;
                    diff = gc * (g[p00] - g[p10]);
                    o[p00] += diff;
                    o[p10] -= diff;
                    diff = gc * (g[p01] - g[p11]);
                    o[p01] += diff;
                    o[p11] -= diff;
                    diff = gc * (g[p00] - g[p01]);
                    o[p00] += diff;
                    o[p01] -= diff;
                    diff = gc * (g[p10] - g[p11]);
                    o[p10] += diff;
                    o[p11] -= diff;
                    (void)d00;
                }
            }
        }
    } else {
        double h = L.h_of_patch(0);  // placeholder; each patch own h
        (void)h;
        for (int l = 0; l < L.P; ++l) {
            const double* g = vals + size_t(l) * nc;
            double* o = out + size_t(l) * nc;
            double hh = L.h_of_patch(l);
            double gc = 0.25 * hh;
            bool child = (l < L.P - 1);
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < N; ++j) {
                    for (int i = 0; i < N; ++i) {
                        if (child && i >= N / 4 && i < 3 * N / 4 &&
                            j >= N / 4 && j < 3 * N / 4 &&
                            k >= N / 4 && k < 3 * N / 4)
                            continue;
                        int p000 = i + M * (j + M * k);
                        int p100 = p000 + 1;
                        int p010 = p000 + M;
                        int p110 = p010 + 1;
                        int p001 = p000 + M * M;
                        int p101 = p001 + 1;
                        int p011 = p001 + M;
                        int p111 = p011 + 1;
                        // x edges
                        double diff;
#define EDGE(a, b)                                                              \
    diff = gc * (g[a] - g[b]);                                                  \
    o[a] += diff;                                                               \
    o[b] -= diff;
                        EDGE(p000, p100)
                        EDGE(p010, p110)
                        EDGE(p001, p101)
                        EDGE(p011, p111)
                        // y edges
                        EDGE(p000, p010)
                        EDGE(p100, p110)
                        EDGE(p001, p011)
                        EDGE(p101, p111)
                        // z edges
                        EDGE(p000, p001)
                        EDGE(p100, p101)
                        EDGE(p010, p011)
                        EDGE(p110, p111)
#undef EDGE
                    }
                }
            }
        }
    }
}

void project_nodal_residual(const Level& L, double* res, double* out) {
    int nd = L.ndim;
    int M = L.N + 1;
    int nc = L.node_count;
    std::memset(out, 0, sizeof(double) * size_t(L.nunknown));
    for (int l = L.P - 1; l >= 0; --l) {
        double* g = res + size_t(l) * nc;
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int off = L.offsets[l];
        for (int id = 0; id < nc; ++id) {
            int rel = map[id];
            if (rel >= 0) out[off + rel] += g[id];
        }
        if (l > 0) {
            double* parent = res + size_t(l - 1) * nc;
            for (const auto& b : L.boundary[l]) {
                double v = g[b.node_id];
                if (v == 0.0) continue;
                for (int k = 0; k < b.n; ++k)
                    parent[b.parent_id[k]] += b.weight[k] * v;
            }
        }
    }
    (void)nd;
}

void apply_nodal(Level& L, const double* u, double* out) {
    fill_nodal_values(L, u, L.scratch_in.data());
    std::fill(L.scratch_out.begin(), L.scratch_out.end(), 0.0);
    apply_nodal_edges(L, L.scratch_in.data(), L.scratch_out.data());
    project_nodal_residual(L, L.scratch_out.data(), out);
}

// ----------------------------------------------------------------------------
// Nodal setup

void build_nodal_level(Level& L) {
    int nd = L.ndim;
    int N = L.N;
    int M = N + 1;
    L.node_count = ipow(M, nd);
    L.grid_size = L.P * L.node_count;
    L.map_leaf.assign(L.node_count, -1);
    L.map_child.assign(L.node_count, -1);
    int leaf_rank = 0, child_rank = 0;
    int c[3] = {0, 0, 0};
    if (nd == 2) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < M; ++i) {
                c[0] = i;
                c[1] = j;
                int id = i + M * j;
                if (i == 0 || j == 0 || i == N || j == N) continue;
                L.map_leaf[id] = leaf_rank++;
                if (!is_covered_node(c, nd, N)) L.map_child[id] = child_rank++;
            }
    } else {
        for (int k = 0; k < M; ++k)
            for (int j = 0; j < M; ++j)
                for (int i = 0; i < M; ++i) {
                    c[0] = i;
                    c[1] = j;
                    c[2] = k;
                    int id = i + M * (j + M * k);
                    if (i == 0 || j == 0 || k == 0 || i == N || j == N || k == N)
                        continue;
                    L.map_leaf[id] = leaf_rank++;
                    if (!is_covered_node(c, nd, N)) L.map_child[id] = child_rank++;
                }
    }
    L.offsets.assign(L.P + 1, 0);
    for (int l = 0; l < L.P; ++l) {
        int cnt = (l == L.P - 1) ? leaf_rank : child_rank;
        L.offsets[l + 1] = L.offsets[l] + cnt;
    }
    L.nunknown = L.offsets[L.P];
    L.boundary.assign(L.P, {});
    for (int l = 1; l < L.P; ++l) {
        auto& bs = L.boundary[l];
        if (nd == 2) {
            for (int j = 0; j < M; ++j)
                for (int i = 0; i < M; ++i) {
                    if (!(i == 0 || j == 0 || i == N || j == N)) continue;
                    int c2[3] = {i, j, 0};
                    BoundaryInterp b;
                    b.node_id = i + M * j;
                    b.n = interp_terms(L, l, c2, b.parent_id, b.weight);
                    bs.push_back(b);
                }
        } else {
            for (int k = 0; k < M; ++k)
                for (int j = 0; j < M; ++j)
                    for (int i = 0; i < M; ++i) {
                        if (!(i == 0 || j == 0 || k == 0 || i == N || j == N || k == N))
                            continue;
                        int c2[3] = {i, j, k};
                        BoundaryInterp b;
                        b.node_id = i + M * (j + M * k);
                        b.n = interp_terms(L, l, c2, b.parent_id, b.weight);
                        bs.push_back(b);
                    }
        }
    }
    L.scratch_in.assign(L.grid_size, 0.0);
    L.scratch_out.assign(L.grid_size, 0.0);
    L.diag.assign(L.nunknown, 0.0);
}

void build_nodal_diag(Level& L) {
    int nd = L.ndim;
    int N = L.N;
    int nc = L.node_count;
    if (nd == 2) {
        // In 2D with uniform square cells the composite lumped diagonal is 4 everywhere.
        L.const_inv_diag = 0.25;
        L.diag.clear();
        L.inv_diag.clear();
        return;
    }
    // 3D: exact analytic diagonal of the lumped nodal composite operator.
    // Base value 6 h_l; nodes on the boundary of a child footprint get the
    // face/edge/corner values below (verified against the edge assembly).
    L.diag.assign(L.nunknown, 0.0);
    int lo = N / 4, hi = 3 * N / 4;
    int M = N + 1;
    for (int l = 0; l < L.P; ++l) {
        double h = L.h_of_patch(l);
        bool child = (l < L.P - 1);
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int off = L.offsets[l];
        for (int k = 0; k < M; ++k)
            for (int j = 0; j < M; ++j)
                for (int i = 0; i < M; ++i) {
                    int id = i + M * (j + M * k);
                    int rel = map[id];
                    if (rel < 0) continue;
                    double factor = 6.0;
                    if (child) {
                        bool in_i = (i >= lo && i <= hi);
                        bool in_j = (j >= lo && j <= hi);
                        bool in_k = (k >= lo && k <= hi);
                        if (in_i && in_j && in_k) {
                            int on = (i == lo || i == hi) + (j == lo || j == hi) +
                                     (k == lo || k == hi);
                            if (on == 1) factor = 39.0 / 8.0;
                            else if (on == 2) factor = 11.0 / 2.0;
                            else if (on == 3) factor = 183.0 / 32.0;
                        }
                    }
                    L.diag[off + rel] = factor * h;
                }
        (void)nc;
    }
    L.inv_diag.resize(L.nunknown);
    for (int i = 0; i < L.nunknown; ++i) L.inv_diag[i] = 1.0 / L.diag[i];
}

// ----------------------------------------------------------------------------
// Cell-centered 2D operator (B3-like: -div(a grad u)+u, conservative coarse-fine)

inline int cell_uidx(const Level& L, int l, int id) {
    const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
    int rel = map[id];
    return rel < 0 ? -1 : L.offsets[l] + rel;
}

inline double harmonic(double a, double b) { return 2.0 * a * b / (a + b); }

void build_cell_level(Level& L) {
    if (L.ndim != 2) throw std::runtime_error("cell prototype is 2D only");
    int N = L.N;
    int nc = N * N;
    L.node_count = nc;
    L.grid_size = L.P * nc;
    L.map_leaf.assign(nc, -1);
    L.map_child.assign(nc, -1);
    int leaf_rank = 0, child_rank = 0;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            int id = i + N * j;
            L.map_leaf[id] = leaf_rank++;
            bool cov = i >= N / 4 && i < 3 * N / 4 && j >= N / 4 && j < 3 * N / 4;
            if (!cov) L.map_child[id] = child_rank++;
        }
    L.offsets.assign(L.P + 1, 0);
    for (int l = 0; l < L.P; ++l) {
        int cnt = (l == L.P - 1) ? leaf_rank : child_rank;
        L.offsets[l + 1] = L.offsets[l] + cnt;
    }
    L.nunknown = L.offsets[L.P];
    L.boundary.assign(L.P, {});
    L.scratch_in.assign(L.grid_size, 0.0);
    L.scratch_out.assign(L.grid_size, 0.0);
    L.coef.assign(L.grid_size, 0.0);
    for (int l = 0; l < L.P; ++l) {
        double h = L.h_of_patch(l);
        double ox = L.origin_of_patch(l);
        double* c = L.coef.data() + size_t(l) * nc;
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                double x = ox + (i + 0.5) * h;
                double y = ox + (j + 0.5) * h;
                c[i + N * j] = 1.0 + 0.5 * std::sin(2.0 * PI * x) * std::sin(2.0 * PI * y);
            }
    }
}

void fill_cell_values(const Level& L, const double* u, double* vals) {
    int N = L.N, nc = N * N;
    std::fill(vals, vals + L.grid_size, 0.0);
    for (int l = 0; l < L.P; ++l) {
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        double* g = vals + size_t(l) * nc;
        int off = L.offsets[l];
        for (int id = 0; id < nc; ++id) {
            int rel = map[id];
            if (rel >= 0) g[id] = u[off + rel];
        }
    }
}

// Add conservative coarse-fine flux terms for one fine face.
inline void cell_cf_flux(const Level& L, const double* vals, double* out,
                         int fine_l, int fine_id, int inner_id,
                         int coarse_l, int coarse_id, int below_id, int above_id,
                         bool lower_half) {
    int N = L.N, nc = N * N;
    int uf = cell_uidx(L, fine_l, fine_id);
    int ui = cell_uidx(L, fine_l, inner_id);
    int uc = cell_uidx(L, coarse_l, coarse_id);
    int ub = cell_uidx(L, coarse_l, below_id);
    int ua = cell_uidx(L, coarse_l, above_id);
    if (uf < 0 || ui < 0 || uc < 0 || ub < 0 || ua < 0) return;
    const double* gf = vals + size_t(fine_l) * nc;
    const double* gc = vals + size_t(coarse_l) * nc;
    double af = L.coef[size_t(fine_l) * nc + fine_id];
    double ac = L.coef[size_t(coarse_l) * nc + coarse_id];
    double S = harmonic(af, ac);
    double vf = gf[fine_id], vi = gf[inner_id];
    double vc = gc[coarse_id], vb = gc[below_id], va = gc[above_id];
    double wb, wa;
    if (lower_half) { wb = 1.0 / 12.0; wa = -1.0 / 20.0; }
    else { wb = -1.0 / 20.0; wa = 1.0 / 12.0; }
    double fl = S * (-0.2 * vi - (1.0 / 3.0) * vf + 0.5 * vc + wb * vb + wa * va);
    out[uf] -= fl;
    out[uc] += fl;
}

void apply_cell(Level& L, const double* u, double* out) {
    int N = L.N, nc = N * N;
    fill_cell_values(L, u, L.scratch_in.data());
    const double* vals = L.scratch_in.data();
    std::fill(out, out + L.nunknown, 0.0);
    for (int l = 0; l < L.P; ++l) {
        const double* g = vals + size_t(l) * nc;
        const double* a = L.coef.data() + size_t(l) * nc;
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int off = L.offsets[l];
        double h = L.h_of_patch(l);
        double vol = h * h;
        bool wall_level = (l == 0);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                int id = i + N * j;
                int rel = map[id];
                if (rel < 0) continue;
                int ui = off + rel;
                double val = g[id], ai = a[id];
                // reaction
                out[ui] += vol * val;
                // +x face
                if (i + 1 < N) {
                    int id2 = id + 1;
                    if (map[id2] >= 0) {
                        double S = harmonic(ai, a[id2]);
                        double f = S * (val - g[id2]);
                        out[ui] += f;
                        out[off + map[id2]] -= f;
                    }
                } else if (wall_level) {
                    out[ui] += 2.0 * ai * val;
                }
                // -x wall
                if (i == 0 && wall_level) out[ui] += 2.0 * ai * val;
                // +y face
                if (j + 1 < N) {
                    int id2 = id + N;
                    if (map[id2] >= 0) {
                        double S = harmonic(ai, a[id2]);
                        double f = S * (val - g[id2]);
                        out[ui] += f;
                        out[off + map[id2]] -= f;
                    }
                } else if (wall_level) {
                    out[ui] += 2.0 * ai * val;
                }
                // -y wall
                if (j == 0 && wall_level) out[ui] += 2.0 * ai * val;
            }
    }
    // conservative coarse-fine faces between every parent patch l and child l+1
    int lo = N / 4, hi = 3 * N / 4;
    for (int l = 0; l + 1 < L.P; ++l) {
        int cl = l + 1;
        for (int t = 0; t < N; ++t) {
            bool lower = (t % 2) == 0;
            int m = t >> 1;
            // left side: child i=0, j=t; coarse (lo-1, lo+m)
            {
                int cj = lo + m;
                cell_cf_flux(L, vals, out, cl, 0 + N * t, 1 + N * t,
                             l, (lo - 1) + N * cj, (lo - 1) + N * (cj - 1),
                             (lo - 1) + N * (cj + 1), lower);
            }
            // right side: child i=N-1, j=t; coarse (hi, lo+m)
            {
                int cj = lo + m;
                cell_cf_flux(L, vals, out, cl, (N - 1) + N * t, (N - 2) + N * t,
                             l, hi + N * cj, hi + N * (cj - 1),
                             hi + N * (cj + 1), lower);
            }
            // bottom side: child i=t, j=0; coarse (lo+m, lo-1)
            {
                int ci = lo + m;
                cell_cf_flux(L, vals, out, cl, t + N * 0, t + N * 1,
                             l, ci + N * (lo - 1), (ci - 1) + N * (lo - 1),
                             (ci + 1) + N * (lo - 1), lower);
            }
            // top side: child i=t, j=N-1; coarse (lo+m, hi)
            {
                int ci = lo + m;
                cell_cf_flux(L, vals, out, cl, t + N * (N - 1), t + N * (N - 2),
                             l, ci + N * hi, (ci - 1) + N * hi,
                             (ci + 1) + N * hi, lower);
            }
        }
    }
}

void build_cell_diag(Level& L) {
    int N = L.N, nc = N * N;
    L.diag.assign(L.nunknown, 0.0);
    for (int l = 0; l < L.P; ++l) {
        const double* a = L.coef.data() + size_t(l) * nc;
        const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
        int off = L.offsets[l];
        double h = L.h_of_patch(l);
        double vol = h * h;
        bool wall_level = (l == 0);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                int id = i + N * j;
                int rel = map[id];
                if (rel < 0) continue;
                int ui = off + rel;
                double ai = a[id];
                L.diag[ui] += vol;
                if (i + 1 < N) {
                    int id2 = id + 1;
                    if (map[id2] >= 0) {
                        double S = harmonic(ai, a[id2]);
                        L.diag[ui] += S;
                        L.diag[off + map[id2]] += S;
                    }
                } else if (wall_level) L.diag[ui] += 2.0 * ai;
                if (i == 0 && wall_level) L.diag[ui] += 2.0 * ai;
                if (j + 1 < N) {
                    int id2 = id + N;
                    if (map[id2] >= 0) {
                        double S = harmonic(ai, a[id2]);
                        L.diag[ui] += S;
                        L.diag[off + map[id2]] += S;
                    }
                } else if (wall_level) L.diag[ui] += 2.0 * ai;
                if (j == 0 && wall_level) L.diag[ui] += 2.0 * ai;
            }
    }
    int lo = N / 4, hi = 3 * N / 4;
    for (int l = 0; l + 1 < L.P; ++l) {
        int cl = l + 1;
        for (int t = 0; t < N; ++t) {
            int m = t >> 1;
            int sides[4][3] = {
                {cl, 0 + N * t, (lo - 1) + N * (lo + m)},
                {cl, (N - 1) + N * t, hi + N * (lo + m)},
                {cl, t + N * 0, (lo + m) + N * (lo - 1)},
                {cl, t + N * (N - 1), (lo + m) + N * hi},
            };
            for (auto& sd : sides) {
                int fine_id = sd[1], coarse_id = sd[2];
                int uf = cell_uidx(L, cl, fine_id);
                int uc = cell_uidx(L, l, coarse_id);
                double af = L.coef[size_t(cl) * nc + fine_id];
                double ac = L.coef[size_t(l) * nc + coarse_id];
                double S = harmonic(af, ac);
                L.diag[uf] += (1.0 / 3.0) * S;
                L.diag[uc] += 0.5 * S;
            }
        }
    }
    L.inv_diag.resize(L.nunknown);
    for (int i = 0; i < L.nunknown; ++i) L.inv_diag[i] = 1.0 / L.diag[i];
}

// ----------------------------------------------------------------------------
// Dense coarse solve

void build_dense_coarse(Level& L) {
    int m = L.nunknown;
    L.dense_n = m;
    L.dense.assign(size_t(m) * m, 0.0);
    L.dense_piv.resize(m);
    std::vector<double> e(m, 0.0), out(m, 0.0);
    // Apply to basis columns.  apply_nodal uses scratch buffers of this level.
    for (int j = 0; j < m; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[j] = 1.0;
        if (L.mode == 0) apply_nodal(L, e.data(), out.data());
        else apply_cell(L, e.data(), out.data());
        for (int i = 0; i < m; ++i) L.dense[size_t(i) * m + j] = out[i];
    }
    // LU with partial pivoting on dense rows.
    for (int i = 0; i < m; ++i) L.dense_piv[i] = i;
    for (int k = 0; k < m; ++k) {
        int piv = k;
        double best = std::abs(L.dense[size_t(k) * m + k]);
        for (int i = k + 1; i < m; ++i) {
            double v = std::abs(L.dense[size_t(i) * m + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (piv != k) {
            for (int j = 0; j < m; ++j)
                std::swap(L.dense[size_t(k) * m + j], L.dense[size_t(piv) * m + j]);
            std::swap(L.dense_piv[k], L.dense_piv[piv]);
        }
        double d = L.dense[size_t(k) * m + k];
        if (std::abs(d) < 1e-300) throw std::runtime_error("singular coarse level");
        for (int i = k + 1; i < m; ++i) {
            double f = L.dense[size_t(i) * m + k] / d;
            L.dense[size_t(i) * m + k] = f;
            for (int j = k + 1; j < m; ++j)
                L.dense[size_t(i) * m + j] -= f * L.dense[size_t(k) * m + j];
        }
    }
}

void solve_dense_coarse(Level& L, const double* b, std::vector<double>& x) {
    int m = L.dense_n;
    x.resize(m);
    std::vector<double> y(m);
    for (int i = 0; i < m; ++i) y[i] = b[L.dense_piv[i]];
    for (int i = 0; i < m; ++i) {
        double s = y[i];
        for (int j = 0; j < i; ++j) s -= L.dense[size_t(i) * m + j] * y[j];
        y[i] = s;
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < m; ++j) s -= L.dense[size_t(i) * m + j] * y[j];
        y[i] = s / L.dense[size_t(i) * m + i];
    }
    x.swap(y);
}

// ----------------------------------------------------------------------------
// Transfer between nodal MG levels

void prolong_cell_fast(const Solver& S, int lev, const double* uc, double* uf) {
    const Level& F = S.levels[lev];
    const Level& C = S.levels[lev + 1];
    int N = F.N;
    std::fill(uf, uf + F.nunknown, 0.0);
    if (F.P > 1) {
        int Pc = C.P;
        int prefix = C.offsets[Pc - 1];
        std::copy(uc, uc + prefix, uf);
        const auto& pf = S.pair_f[lev];
        const auto& pc = S.pair_c[lev];
        int of = F.offsets[Pc - 1], oc = C.offsets[Pc - 1];
        for (size_t k = 0; k < pf.size(); ++k) uf[of + pf[k]] = uc[oc + pc[k]];
        int l = F.P - 1;
        int oftop = F.offsets[l];
        const double* parent = uc + C.offsets[Pc - 1];
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        int lo = N / 4;
        for (int j = 0; j < N; ++j) {
            int ky0, ky1;
            double wy0, wy1;
            if ((j & 1) == 0) {
                int m = j >> 1;
                ky0 = lo + m - 1; ky1 = ky0 + 1; wy0 = 0.25; wy1 = 0.75;
            } else {
                int m = j >> 1;
                ky0 = lo + m; ky1 = ky0 + 1; wy0 = 0.75; wy1 = 0.25;
            }
            for (int i = 0; i < N; ++i) {
                int kx0, kx1;
                double wx0, wx1;
                if ((i & 1) == 0) {
                    int m = i >> 1;
                    kx0 = lo + m - 1; kx1 = kx0 + 1; wx0 = 0.25; wx1 = 0.75;
                } else {
                    int m = i >> 1;
                    kx0 = lo + m; kx1 = kx0 + 1; wx0 = 0.75; wx1 = 0.25;
                }
                auto pv = [&](int ix, int iy) {
                    if (ix < 0 || ix >= N || iy < 0 || iy >= N) return 0.0;
                    return parent[mapc[ix + N * iy]];
                };
                double v = wx0 * wy0 * pv(kx0, ky0) + wx1 * wy0 * pv(kx1, ky0) +
                           wx0 * wy1 * pv(kx0, ky1) + wx1 * wy1 * pv(kx1, ky1);
                int id = i + N * j;
                uf[oftop + mapf[id]] = v;
            }
        }
    } else {
        int Nc = C.N;
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        for (int j = 0; j < N; ++j) {
            int ky[2];
            double wy[2];
            if ((j & 1) == 0) {
                int m = j >> 1;
                ky[0] = m - 1; ky[1] = m; wy[0] = 0.25; wy[1] = 0.75;
            } else {
                int m = j >> 1;
                ky[0] = m; ky[1] = m + 1; wy[0] = 0.75; wy[1] = 0.25;
            }
            for (int i = 0; i < N; ++i) {
                int kx[2];
                double wx[2];
                if ((i & 1) == 0) {
                    int m = i >> 1;
                    kx[0] = m - 1; kx[1] = m; wx[0] = 0.25; wx[1] = 0.75;
                } else {
                    int m = i >> 1;
                    kx[0] = m; kx[1] = m + 1; wx[0] = 0.75; wx[1] = 0.25;
                }
                double v = 0.0;
                for (int b = 0; b < 2; ++b) {
                    int iy = ky[b];
                    double sy = 1.0;
                    if (iy < 0) { iy = 0; sy = -1.0; }
                    else if (iy >= Nc) { iy = Nc - 1; sy = -1.0; }
                    for (int a = 0; a < 2; ++a) {
                        int ix = kx[a];
                        double sx = 1.0;
                        if (ix < 0) { ix = 0; sx = -1.0; }
                        else if (ix >= Nc) { ix = Nc - 1; sx = -1.0; }
                        v += wx[a] * wy[b] * sx * sy * uc[mapc[ix + Nc * iy]];
                    }
                }
                int id = i + N * j;
                uf[mapf[id]] = v;
            }
        }
    }
}

void restrict_cell_fast(const Solver& S, int lev, const double* rf, double* rc) {
    const Level& F = S.levels[lev];
    const Level& C = S.levels[lev + 1];
    int N = F.N;
    std::fill(rc, rc + C.nunknown, 0.0);
    if (F.P > 1) {
        int Pc = C.P;
        int prefix = C.offsets[Pc - 1];
        for (int i = 0; i < prefix; ++i) rc[i] += rf[i];
        const auto& pf = S.pair_f[lev];
        const auto& pc = S.pair_c[lev];
        int of = F.offsets[Pc - 1], oc = C.offsets[Pc - 1];
        for (size_t k = 0; k < pf.size(); ++k) rc[oc + pc[k]] += rf[of + pf[k]];
        int l = F.P - 1;
        int oftop = F.offsets[l];
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        int lo = N / 4;
        for (int j = 0; j < N; ++j) {
            int ky0, ky1;
            double wy0, wy1;
            if ((j & 1) == 0) {
                int m = j >> 1;
                ky0 = lo + m - 1; ky1 = ky0 + 1; wy0 = 0.25; wy1 = 0.75;
            } else {
                int m = j >> 1;
                ky0 = lo + m; ky1 = ky0 + 1; wy0 = 0.75; wy1 = 0.25;
            }
            for (int i = 0; i < N; ++i) {
                int id = i + N * j;
                double rv = rf[oftop + mapf[id]];
                if (rv == 0.0) continue;
                int kx0, kx1;
                double wx0, wx1;
                if ((i & 1) == 0) {
                    int m = i >> 1;
                    kx0 = lo + m - 1; kx1 = kx0 + 1; wx0 = 0.25; wx1 = 0.75;
                } else {
                    int m = i >> 1;
                    kx0 = lo + m; kx1 = kx0 + 1; wx0 = 0.75; wx1 = 0.25;
                }
                auto add = [&](int ix, int iy, double w) {
                    if (ix < 0 || ix >= N || iy < 0 || iy >= N) return;
                    rc[oc + mapc[ix + N * iy]] += w * rv;
                };
                add(kx0, ky0, wx0 * wy0);
                add(kx1, ky0, wx1 * wy0);
                add(kx0, ky1, wx0 * wy1);
                add(kx1, ky1, wx1 * wy1);
            }
        }
    } else {
        int Nc = C.N;
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        for (int j = 0; j < N; ++j) {
            int ky[2];
            double wy[2];
            if ((j & 1) == 0) {
                int m = j >> 1;
                ky[0] = m - 1; ky[1] = m; wy[0] = 0.25; wy[1] = 0.75;
            } else {
                int m = j >> 1;
                ky[0] = m; ky[1] = m + 1; wy[0] = 0.75; wy[1] = 0.25;
            }
            for (int i = 0; i < N; ++i) {
                int id = i + N * j;
                double rv = rf[mapf[id]];
                if (rv == 0.0) continue;
                int kx[2];
                double wx[2];
                if ((i & 1) == 0) {
                    int m = i >> 1;
                    kx[0] = m - 1; kx[1] = m; wx[0] = 0.25; wx[1] = 0.75;
                } else {
                    int m = i >> 1;
                    kx[0] = m; kx[1] = m + 1; wx[0] = 0.75; wx[1] = 0.25;
                }
                for (int b = 0; b < 2; ++b) {
                    int iy = ky[b];
                    double sy = 1.0;
                    if (iy < 0) { iy = 0; sy = -1.0; }
                    else if (iy >= Nc) { iy = Nc - 1; sy = -1.0; }
                    for (int a = 0; a < 2; ++a) {
                        int ix = kx[a];
                        double sx = 1.0;
                        if (ix < 0) { ix = 0; sx = -1.0; }
                        else if (ix >= Nc) { ix = Nc - 1; sx = -1.0; }
                        rc[mapc[ix + Nc * iy]] += wx[a] * wy[b] * sx * sy * rv;
                    }
                }
            }
        }
    }
}

void build_transfers(Solver& S) {
    int nl = int(S.levels.size());
    S.pair_f.assign(nl, {});
    S.pair_c.assign(nl, {});
    S.work_rc.assign(nl, {});
    S.work_ec.assign(nl, {});
    S.work_ef.assign(nl, {});
    for (int lev = 0; lev + 1 < nl; ++lev) {
        const Level& F = S.levels[lev];
        const Level& C = S.levels[lev + 1];
        S.work_rc[lev].assign(C.nunknown, 0.0);
        S.work_ec[lev].assign(C.nunknown, 0.0);
        S.work_ef[lev].assign(F.nunknown, 0.0);
        if (F.P > 1) {
            int Pc = C.P;
            const auto& mf = F.map_child;   // patch l = Pc-1 in fine level
            const auto& mc = C.map_leaf;    // patch l = Pc-1 in coarse level
            int nc = F.node_count;
            S.pair_f[lev].reserve(size_t(F.nunknown) / 2);
            S.pair_c[lev].reserve(size_t(F.nunknown) / 2);
            for (int id = 0; id < nc; ++id) {
                int rf = mf[id], rc = mc[id];
                if (rf >= 0 && rc >= 0) {
                    S.pair_f[lev].push_back(rf);
                    S.pair_c[lev].push_back(rc);
                }
            }
        }
    }
}

void prolong_nodal_fast(const Solver& S, int lev, const double* uc, double* uf) {
    const Level& F = S.levels[lev];
    const Level& C = S.levels[lev + 1];
    int nd = F.ndim, N = F.N, M = N + 1;
    std::fill(uf, uf + F.nunknown, 0.0);
    if (F.P > 1) {
        int Pc = C.P;
        int prefix = C.offsets[Pc - 1];
        std::copy(uc, uc + prefix, uf);
        const auto& pf = S.pair_f[lev];
        const auto& pc = S.pair_c[lev];
        int of = F.offsets[Pc - 1], oc = C.offsets[Pc - 1];
        for (size_t k = 0; k < pf.size(); ++k) uf[of + pf[k]] = uc[oc + pc[k]];
        // interpolate the new finest patch l = Pf-1 from the parent top patch (l = Pc-1)
        int l = F.P - 1;
        int oftop = F.offsets[l];
        const double* parent = uc + C.offsets[Pc - 1];
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        int lo = N / 4;
        if (nd == 2) {
            for (int j = 1; j < N; ++j) {
                int j0 = lo + (j >> 1);
                bool jodd = (j & 1) != 0;
                int j1 = j0 + (jodd ? 1 : 0);
                for (int i = 1; i < N; ++i) {
                    int i0 = lo + (i >> 1);
                    bool iodd = (i & 1) != 0;
                    int i1 = i0 + (iodd ? 1 : 0);
                    auto pv = [&](int ix, int iy) {
                        int rel = mapc[ix + M * iy];
                        return rel >= 0 ? parent[rel] : 0.0;
                    };
                    double v;
                    if (!iodd) {
                        double a = pv(i0, j0);
                        if (jodd) v = 0.5 * (a + pv(i0, j1));
                        else v = a;
                    } else {
                        double a = 0.5 * (pv(i0, j0) + pv(i1, j0));
                        if (jodd) v = 0.5 * (a + 0.5 * (pv(i0, j1) + pv(i1, j1)));
                        else v = a;
                    }
                    int rel = mapf[i + M * j];
                    if (rel >= 0) uf[oftop + rel] = v;
                }
            }
        } else {
            for (int k = 1; k < N; ++k) {
                int k0 = lo + (k >> 1);
                bool kodd = (k & 1) != 0;
                int k1 = k0 + (kodd ? 1 : 0);
                for (int j = 1; j < N; ++j) {
                    int j0 = lo + (j >> 1);
                    bool jodd = (j & 1) != 0;
                    int j1 = j0 + (jodd ? 1 : 0);
                    for (int i = 1; i < N; ++i) {
                        int i0 = lo + (i >> 1);
                        bool iodd = (i & 1) != 0;
                        int i1 = i0 + (iodd ? 1 : 0);
                        auto pv = [&](int ix, int iy, int iz) {
                            int rel = mapc[ix + M * (iy + M * iz)];
                            return rel >= 0 ? parent[rel] : 0.0;
                        };
                        double v;
                        if (!iodd && !jodd && !kodd) {
                            v = pv(i0, j0, k0);
                        } else if (!jodd && !kodd) {
                            v = 0.5 * (pv(i0, j0, k0) + pv(i1, j0, k0));
                        } else if (!iodd && !kodd) {
                            v = 0.5 * (pv(i0, j0, k0) + pv(i0, j1, k0));
                        } else if (!iodd && !jodd) {
                            v = 0.5 * (pv(i0, j0, k0) + pv(i0, j0, k1));
                        } else if (!kodd) {
                            v = 0.25 * (pv(i0, j0, k0) + pv(i1, j0, k0) +
                                        pv(i0, j1, k0) + pv(i1, j1, k0));
                        } else if (!jodd) {
                            v = 0.25 * (pv(i0, j0, k0) + pv(i1, j0, k0) +
                                        pv(i0, j0, k1) + pv(i1, j0, k1));
                        } else if (!iodd) {
                            v = 0.25 * (pv(i0, j0, k0) + pv(i0, j1, k0) +
                                        pv(i0, j0, k1) + pv(i0, j1, k1));
                        } else {
                            v = 0.125 * (pv(i0, j0, k0) + pv(i1, j0, k0) +
                                         pv(i0, j1, k0) + pv(i1, j1, k0) +
                                         pv(i0, j0, k1) + pv(i1, j0, k1) +
                                         pv(i0, j1, k1) + pv(i1, j1, k1));
                        }
                        int rel = mapf[i + M * (j + M * k)];
                        if (rel >= 0) uf[oftop + rel] = v;
                    }
                }
            }
        }
    } else {
        // Uniform coarsening: fine N = 2 * coarse N, P = 1.
        int Nc = C.N;
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        if (nd == 2) {
            for (int j = 1; j < N; ++j) {
                int j0 = j >> 1;
                bool jodd = (j & 1) != 0;
                int j1 = j0 + (jodd ? 1 : 0);
                bool jok0 = j0 > 0 && j0 < Nc;
                bool jok1 = jodd && j1 > 0 && j1 < Nc;
                if (!jok0 && !jok1) continue;
                for (int i = 1; i < N; ++i) {
                    int i0 = i >> 1;
                    bool iodd = (i & 1) != 0;
                    int i1 = i0 + (iodd ? 1 : 0);
                    bool iok0 = i0 > 0 && i0 < Nc;
                    bool iok1 = iodd && i1 > 0 && i1 < Nc;
                    double v = 0.0;
                    auto add = [&](int ix, int iy, double w) {
                        if (ix <= 0 || ix >= Nc || iy <= 0 || iy >= Nc) return;
                        int rel = mapc[ix + (Nc + 1) * iy];
                        if (rel >= 0) v += w * uc[rel];
                    };
                    if (iok0 && jok0) add(i0, j0, (jodd ? 0.5 : 1.0) * (iodd ? 0.5 : 1.0));
                    if (iok1 && jok0) add(i1, j0, (jodd ? 0.5 : 1.0) * 0.5);
                    if (iok0 && jok1) add(i0, j1, 0.5 * (iodd ? 0.5 : 1.0));
                    if (iok1 && jok1) add(i1, j1, 0.25);
                    int rel = mapf[i + (N + 1) * j];
                    if (rel >= 0) uf[rel] = v;
                }
            }
        } else {
            for (int k = 1; k < N; ++k) {
                int k0 = k >> 1;
                bool kodd = (k & 1) != 0;
                int k1 = k0 + (kodd ? 1 : 0);
                for (int j = 1; j < N; ++j) {
                    int j0 = j >> 1;
                    bool jodd = (j & 1) != 0;
                    int j1 = j0 + (jodd ? 1 : 0);
                    for (int i = 1; i < N; ++i) {
                        int i0 = i >> 1;
                        bool iodd = (i & 1) != 0;
                        int i1 = i0 + (iodd ? 1 : 0);
                        double v = 0.0;
                        auto add = [&](int ix, int iy, int iz, double w) {
                            if (ix <= 0 || ix >= Nc || iy <= 0 || iy >= Nc ||
                                iz <= 0 || iz >= Nc) return;
                            int rel = mapc[ix + (Nc + 1) * (iy + (Nc + 1) * iz)];
                            if (rel >= 0) v += w * uc[rel];
                        };
                        double wi0 = iodd ? 0.5 : 1.0;
                        double wj0 = jodd ? 0.5 : 1.0;
                        double wk0 = kodd ? 0.5 : 1.0;
                        add(i0, j0, k0, wi0 * wj0 * wk0);
                        if (iodd) add(i1, j0, k0, 0.5 * wj0 * wk0);
                        if (jodd) add(i0, j1, k0, wi0 * 0.5 * wk0);
                        if (kodd) add(i0, j0, k1, wi0 * wj0 * 0.5);
                        if (iodd && jodd) add(i1, j1, k0, 0.25 * wk0);
                        if (iodd && kodd) add(i1, j0, k1, 0.25 * wj0);
                        if (jodd && kodd) add(i0, j1, k1, 0.25 * wi0);
                        if (iodd && jodd && kodd) add(i1, j1, k1, 0.125);
                        int rel = mapf[i + (N + 1) * (j + (N + 1) * k)];
                        if (rel >= 0) uf[rel] = v;
                    }
                }
            }
        }
    }
}

void restrict_nodal_fast(const Solver& S, int lev, const double* rf, double* rc) {
    const Level& F = S.levels[lev];
    const Level& C = S.levels[lev + 1];
    int nd = F.ndim, N = F.N, M = N + 1;
    std::fill(rc, rc + C.nunknown, 0.0);
    if (F.P > 1) {
        int Pc = C.P;
        int prefix = C.offsets[Pc - 1];
        for (int i = 0; i < prefix; ++i) rc[i] += rf[i];
        const auto& pf = S.pair_f[lev];
        const auto& pc = S.pair_c[lev];
        int of = F.offsets[Pc - 1], oc = C.offsets[Pc - 1];
        for (size_t k = 0; k < pf.size(); ++k) rc[oc + pc[k]] += rf[of + pf[k]];
        int l = F.P - 1;
        int oftop = F.offsets[l];
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        int lo = N / 4;
        if (nd == 2) {
            for (int j = 1; j < N; ++j) {
                int j0 = lo + (j >> 1);
                bool jodd = (j & 1) != 0;
                int j1 = j0 + (jodd ? 1 : 0);
                for (int i = 1; i < N; ++i) {
                    int relf = mapf[i + M * j];
                    if (relf < 0) continue;
                    double rv = rf[oftop + relf];
                    if (rv == 0.0) continue;
                    int i0 = lo + (i >> 1);
                    bool iodd = (i & 1) != 0;
                    int i1 = i0 + (iodd ? 1 : 0);
                    double wx0 = iodd ? 0.5 : 1.0, wx1 = iodd ? 0.5 : 0.0;
                    double wy0 = jodd ? 0.5 : 1.0, wy1 = jodd ? 0.5 : 0.0;
                    auto add = [&](int ix, int iy, double w) {
                        int rel = mapc[ix + M * iy];
                        if (rel >= 0) rc[oc + rel] += w * rv;
                    };
                    if (!jodd) {
                        if (!iodd) add(i0, j0, 1.0);
                        else { add(i0, j0, 0.5); add(i1, j0, 0.5); }
                    } else {
                        if (!iodd) { add(i0, j0, 0.5); add(i0, j1, 0.5); }
                        else {
                            add(i0, j0, 0.25); add(i1, j0, 0.25);
                            add(i0, j1, 0.25); add(i1, j1, 0.25);
                        }
                    }
                    (void)wx0; (void)wx1; (void)wy0; (void)wy1;
                }
            }
        } else {
            for (int k = 1; k < N; ++k) {
                int k0 = lo + (k >> 1);
                bool kodd = (k & 1) != 0;
                int k1 = k0 + (kodd ? 1 : 0);
                for (int j = 1; j < N; ++j) {
                    int j0 = lo + (j >> 1);
                    bool jodd = (j & 1) != 0;
                    int j1 = j0 + (jodd ? 1 : 0);
                    for (int i = 1; i < N; ++i) {
                        int rel = mapf[i + M * (j + M * k)];
                        if (rel < 0) continue;
                        double rv = rf[oftop + rel];
                        if (rv == 0.0) continue;
                        int i0 = lo + (i >> 1);
                        bool iodd = (i & 1) != 0;
                        int i1 = i0 + (iodd ? 1 : 0);
                        double wi[2] = {iodd ? 0.5 : 1.0, iodd ? 0.5 : 0.0};
                        int xs[2] = {i0, i1};
                        double wj[2] = {jodd ? 0.5 : 1.0, jodd ? 0.5 : 0.0};
                        int ys[2] = {j0, j1};
                        double wk[2] = {kodd ? 0.5 : 1.0, kodd ? 0.5 : 0.0};
                        int zs[2] = {k0, k1};
                        int nx = iodd ? 2 : 1, ny = jodd ? 2 : 1, nz = kodd ? 2 : 1;
                        for (int c2 = 0; c2 < nz; ++c2)
                            for (int b = 0; b < ny; ++b)
                                for (int a = 0; a < nx; ++a) {
                                    int relc = mapc[xs[a] + M * (ys[b] + M * zs[c2])];
                                    if (relc >= 0)
                                        rc[oc + relc] += wi[a] * wj[b] * wk[c2] * rv;
                                }
                    }
                }
            }
        }
    } else {
        int Nc = C.N;
        const auto& mapc = C.map_leaf;
        const auto& mapf = F.map_leaf;
        if (nd == 2) {
            for (int j = 1; j < N; ++j) {
                int j0 = j >> 1;
                bool jodd = (j & 1) != 0;
                int j1 = j0 + (jodd ? 1 : 0);
                for (int i = 1; i < N; ++i) {
                    int relf = mapf[i + (N + 1) * j];
                    if (relf < 0) continue;
                    double rv = rf[relf];
                    if (rv == 0.0) continue;
                    int i0 = i >> 1;
                    bool iodd = (i & 1) != 0;
                    int i1 = i0 + (iodd ? 1 : 0);
                    double wi0 = iodd ? 0.5 : 1.0;
                    double wi1 = iodd ? 0.5 : 0.0;
                    double wj0 = jodd ? 0.5 : 1.0;
                    double wj1 = jodd ? 0.5 : 0.0;
                    auto add = [&](int ix, int iy, double w) {
                        if (ix <= 0 || ix >= Nc || iy <= 0 || iy >= Nc) return;
                        int rel = mapc[ix + (Nc + 1) * iy];
                        if (rel >= 0) rc[rel] += w * rv;
                    };
                    if (iodd) {
                        if (jodd) {
                            add(i0, j0, 0.25); add(i1, j0, 0.25);
                            add(i0, j1, 0.25); add(i1, j1, 0.25);
                        } else {
                            add(i0, j0, 0.5); add(i1, j0, 0.5);
                        }
                    } else {
                        if (jodd) { add(i0, j0, 0.5); add(i0, j1, 0.5); }
                        else add(i0, j0, 1.0);
                    }
                    (void)wi0; (void)wi1; (void)wj0; (void)wj1;
                }
            }
        } else {
            for (int k = 1; k < N; ++k) {
                int k0 = k >> 1;
                bool kodd = (k & 1) != 0;
                int k1 = k0 + (kodd ? 1 : 0);
                for (int j = 1; j < N; ++j) {
                    int j0 = j >> 1;
                    bool jodd = (j & 1) != 0;
                    int j1 = j0 + (jodd ? 1 : 0);
                    for (int i = 1; i < N; ++i) {
                        int relf = mapf[i + (N + 1) * (j + (N + 1) * k)];
                        if (relf < 0) continue;
                        double rv = rf[relf];
                        if (rv == 0.0) continue;
                        int i0 = i >> 1;
                        bool iodd = (i & 1) != 0;
                        int i1 = i0 + (iodd ? 1 : 0);
                        double wi[2] = {iodd ? 0.5 : 1.0, iodd ? 0.5 : 0.0};
                        int xs[2] = {i0, i1};
                        double wj[2] = {jodd ? 0.5 : 1.0, jodd ? 0.5 : 0.0};
                        int ys[2] = {j0, j1};
                        double wk[2] = {kodd ? 0.5 : 1.0, kodd ? 0.5 : 0.0};
                        int zs[2] = {k0, k1};
                        int nx = iodd ? 2 : 1, ny = jodd ? 2 : 1, nz = kodd ? 2 : 1;
                        for (int c2 = 0; c2 < nz; ++c2)
                            for (int b = 0; b < ny; ++b)
                                for (int a = 0; a < nx; ++a) {
                                    int ix = xs[a], iy = ys[b], iz = zs[c2];
                                    if (ix <= 0 || ix >= Nc || iy <= 0 || iy >= Nc ||
                                        iz <= 0 || iz >= Nc) continue;
                                    int relc = mapc[ix + (Nc + 1) * (iy + (Nc + 1) * iz)];
                                    if (relc >= 0)
                                        rc[relc] += wi[a] * wj[b] * wk[c2] * rv;
                                }
                    }
                }
            }
        }
    }
}

inline void level_apply(Level& L, const double* u, double* out) {
    if (L.mode == 0) apply_nodal(L, u, out);
    else apply_cell(L, u, out);
}
inline void prolong_fast(const Solver& S, int lev, const double* uc, double* uf) {
    if (S.mode == 0) prolong_nodal_fast(S, lev, uc, uf);
    else prolong_cell_fast(S, lev, uc, uf);
}
inline void restrict_fast(const Solver& S, int lev, const double* rf, double* rc) {
    if (S.mode == 0) restrict_nodal_fast(S, lev, rf, rc);
    else restrict_cell_fast(S, lev, rf, rc);
}

// ----------------------------------------------------------------------------
// V-cycle and Krylov

void smooth_level(Level& L, double* x, const double* b, double omega, int sweeps) {
    int n = L.nunknown;
    double* ax = L.work_ax.data();
    if (L.const_inv_diag > 0.0) {
        double om = omega * L.const_inv_diag;
        for (int s = 0; s < sweeps; ++s) {
            level_apply(L, x, ax);
            for (int i = 0; i < n; ++i) x[i] += om * (b[i] - ax[i]);
        }
    } else {
        const double* inv = L.inv_diag.data();
        for (int s = 0; s < sweeps; ++s) {
            level_apply(L, x, ax);
            for (int i = 0; i < n; ++i)
                x[i] += omega * (b[i] - ax[i]) * inv[i];
        }
    }
}

void vcycle_nodal(Solver& S, int lev, std::vector<double>& x, const double* b) {
    Level& L = S.levels[lev];
    if (lev == S.coarsest) {
        solve_dense_coarse(L, b, x);
        return;
    }
    int n = L.nunknown;
    double* xp = x.data();
    // Pre-smoothing: callers pass x = 0, so the first Jacobi sweep is diagonal.
    if (S.nu > 0) {
        if (L.const_inv_diag > 0.0) {
            double om = S.omega * L.const_inv_diag;
            for (int i = 0; i < n; ++i) xp[i] = om * b[i];
            for (int s = 1; s < S.nu; ++s) {
                level_apply(L, xp, L.work_ax.data());
                const double* ax = L.work_ax.data();
                for (int i = 0; i < n; ++i) xp[i] += om * (b[i] - ax[i]);
            }
        } else {
            const double* inv = L.inv_diag.data();
            for (int i = 0; i < n; ++i) xp[i] = S.omega * b[i] * inv[i];
            for (int s = 1; s < S.nu; ++s) {
                level_apply(L, xp, L.work_ax.data());
                const double* ax = L.work_ax.data();
                for (int i = 0; i < n; ++i)
                    xp[i] += S.omega * (b[i] - ax[i]) * inv[i];
            }
        }
    }
    double* r = L.work_r.data();
    level_apply(L, xp, r);
    for (int i = 0; i < n; ++i) r[i] = b[i] - r[i];
    std::vector<double>& rc = S.work_rc[lev];
    std::vector<double>& ec = S.work_ec[lev];
    std::vector<double>& ef = S.work_ef[lev];
    restrict_fast(S, lev, r, rc.data());
    std::fill(ec.begin(), ec.end(), 0.0);
    vcycle_nodal(S, lev + 1, ec, rc.data());
    prolong_fast(S, lev, ec.data(), ef.data());
    for (int i = 0; i < n; ++i) xp[i] += ef[i];
    smooth_level(L, xp, b, S.omega, S.nu);
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double dot_vec(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void rms_norm(const std::vector<double>& v, double& out) {
    out = std::sqrt(dot(v, v) / double(v.size()));
}

}  // namespace

// Exported C API -------------------------------------------------------------

extern "C" {

void* mg_create(int mode, int ndim, int n, int nlevels) {
    try {
        Solver* S = new Solver();
        auto now = []() {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        double tp0 = now();
        S->mode = mode;
        S->ndim = ndim;
        S->n = n;
        S->nlevels = nlevels;
        // composite levels top patches P = nlevels .. 1
        for (int P = nlevels; P >= 1; --P) {
            Level L;
            L.ndim = ndim;
            L.mode = mode;
            L.N = n;
            L.P = P;
            if (mode == 0) build_nodal_level(L);
            else build_cell_level(L);
            S->levels.push_back(std::move(L));
        }
        // uniform coarsening of the base level
        int Nc = n;
        while (true) {
            int nodes = ipow(Nc + 1, ndim);
            if (nodes <= 256) break;
            Nc /= 2;
            if (Nc < 4) break;
            Level L;
            L.ndim = ndim;
            L.mode = mode;
            L.N = Nc;
            L.P = 1;
            if (mode == 0) build_nodal_level(L);
            else build_cell_level(L);
            S->levels.push_back(std::move(L));
        }
        S->coarsest = int(S->levels.size()) - 1;
        double tp1 = now();
        S->t_levels = tp1 - tp0;
        for (auto& L : S->levels) {
            if (mode == 0) build_nodal_diag(L);
            else build_cell_diag(L);
            if (L.const_inv_diag <= 0.0 && L.inv_diag.empty()) {
                L.inv_diag.resize(L.nunknown);
                for (int i = 0; i < L.nunknown; ++i)
                    L.inv_diag[i] = 1.0 / L.diag[i];
            }
            L.work_ax.assign(L.nunknown, 0.0);
            L.work_r.assign(L.nunknown, 0.0);
        }
        double tp2 = now();
        S->t_diag = tp2 - tp1;
        build_transfers(*S);
        double tp3 = now();
        S->t_transfers = tp3 - tp2;
        build_dense_coarse(S->levels[S->coarsest]);
        double tp4 = now();
        S->t_coarse = tp4 - tp3;
        return S;
    } catch (const std::exception& e) {
        return nullptr;
    }
}

void mg_setup_times(void* ptr, double* out) {
    Solver* S = static_cast<Solver*>(ptr);
    out[0] = S->t_levels;
    out[1] = S->t_diag;
    out[2] = S->t_transfers;
    out[3] = S->t_coarse;
}

int mg_unknowns(void* ptr) {
    Solver* S = static_cast<Solver*>(ptr);
    return S->levels[0].nunknown;
}

int mg_nlevels(void* ptr) { return int(static_cast<Solver*>(ptr)->levels.size()); }

int mg_level_unknowns(void* ptr, int lev) {
    Solver* S = static_cast<Solver*>(ptr);
    return S->levels[lev].nunknown;
}

void mg_get_diag(void* ptr, int lev, double* out) {
    Solver* S = static_cast<Solver*>(ptr);
    Level& L = S->levels[lev];
    if (L.diag.empty()) {
        int m = L.nunknown;
        for (int i = 0; i < m; ++i) out[i] = 4.0;
    } else {
        std::copy(L.diag.begin(), L.diag.end(), out);
    }
}

void mg_diag_minmax(void* ptr, double* mn, double* mx) {
    Solver* S = static_cast<Solver*>(ptr);
    const auto& d = S->levels[0].diag;
    if (d.empty()) {
        *mn = *mx = 4.0;
    } else {
        *mn = *std::min_element(d.begin(), d.end());
        *mx = *std::max_element(d.begin(), d.end());
    }
}

void mg_apply(void* ptr, int lev, const double* u, double* out) {
    Solver* S = static_cast<Solver*>(ptr);
    level_apply(S->levels[lev], u, out);
}

void mg_prolong(void* ptr, int lev, const double* uc, double* uf) {
    Solver* S = static_cast<Solver*>(ptr);
    prolong_fast(*S, lev, uc, uf);
}

void mg_restrict(void* ptr, int lev, const double* rf, double* rc) {
    Solver* S = static_cast<Solver*>(ptr);
    restrict_fast(*S, lev, rf, rc);
}

void mg_precondition(void* ptr, const double* r, double* z) {
    Solver* S = static_cast<Solver*>(ptr);
    int m = S->levels[0].nunknown;
    std::vector<double> b(r, r + m);
    std::vector<double> x(m, 0.0);
    vcycle_nodal(*S, 0, x, b.data());
    std::copy(x.begin(), x.end(), z);
}

// Build the source rhs for Gaussian centered at c0 (\(-lap gaussian\)).
void mg_set_rhs(void* ptr, double center) {
    Solver* S = static_cast<Solver*>(ptr);
    Level& L = S->levels[0];
    if (S->mode == 1) {
        int N = L.N, nc = N * N;
        S->rhs_cache.assign(L.nunknown, 0.0);
        double h0 = L.h_of_patch(0);
        (void)h0;
        for (int l = 0; l < L.P; ++l) {
            double h = L.h_of_patch(l);
            double ox = L.origin_of_patch(l);
            double vol = h * h;
            const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
            const double* a = L.coef.data() + size_t(l) * nc;
            int off = L.offsets[l];
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i) {
                    int id = i + N * j;
                    int rel = map[id];
                    if (rel < 0) continue;
                    double x = ox + (i + 0.5) * h;
                    double y = ox + (j + 0.5) * h;
                    double r2 = (x - center) * (x - center) + (y - center) * (y - center);
                    double u = std::exp(-r2 / (WIDTH * WIDTH));
                    double ux = -2.0 * (x - center) / (WIDTH * WIDTH) * u;
                    double uy = -2.0 * (y - center) / (WIDTH * WIDTH) * u;
                    double lap = u * (4.0 * r2 / std::pow(WIDTH, 4) -
                                      4.0 / (WIDTH * WIDTH));
                    double ax_val = 0.5 * 2.0 * PI * std::cos(2.0 * PI * x) *
                                    std::sin(2.0 * PI * y);
                    double ay_val = 0.5 * 2.0 * PI * std::sin(2.0 * PI * x) *
                                    std::cos(2.0 * PI * y);
                    double f = -(ax_val * ux + ay_val * uy + a[id] * lap) + u;
                    S->rhs_cache[off + rel] = vol * f;
                }
        }
        S->prepared = true;
        return;
    }
    int nd = L.ndim;
    int N = L.N, M = N + 1, nc = L.node_count;
    std::fill(L.scratch_in.begin(), L.scratch_in.end(), 0.0);
    std::vector<double>& pr = L.scratch_in;
    double h0 = L.h_of_patch(0);
    (void)h0;
    for (int l = 0; l < L.P; ++l) {
        double h = L.h_of_patch(l);
        double ox = L.origin_of_patch(l);
        double vol = (nd == 2 ? h * h : h * h * h);
        double chunk = vol / double(ipow(2, nd));
        double* g = pr.data() + size_t(l) * nc;
        bool child = (l < L.P - 1);
        if (nd == 2) {
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i) {
                    if (child && i >= N / 4 && i < 3 * N / 4 && j >= N / 4 && j < 3 * N / 4)
                        continue;
                    int ids[4] = {i + M * j, i + 1 + M * j, i + M * (j + 1),
                                  i + 1 + M * (j + 1)};
                    int ci[2] = {0, 1};
                    int cj[2] = {0, 1};
                    for (int b = 0; b < 2; ++b)
                        for (int a = 0; a < 2; ++a) {
                            double x = ox + (i + ci[a]) * h;
                            double y = ox + (j + cj[b]) * h;
                            double r2 = (x - center) * (x - center) +
                                        (y - center) * (y - center);
                            double gauss = std::exp(-r2 / (WIDTH * WIDTH));
                            double lap = gauss * (4.0 * r2 / std::pow(WIDTH, 4) -
                                                  2.0 * nd / (WIDTH * WIDTH));
                            double f = -lap;
                            g[ids[a + 2 * b]] += chunk * f;
                        }
                }
        } else {
            for (int k = 0; k < N; ++k)
                for (int j = 0; j < N; ++j)
                    for (int i = 0; i < N; ++i) {
                        if (child && i >= N / 4 && i < 3 * N / 4 &&
                            j >= N / 4 && j < 3 * N / 4 &&
                            k >= N / 4 && k < 3 * N / 4)
                            continue;
                        for (int c2 = 0; c2 < 2; ++c2)
                            for (int b = 0; b < 2; ++b)
                                for (int a = 0; a < 2; ++a) {
                                    double x = ox + (i + a) * h;
                                    double y = ox + (j + b) * h;
                                    double z = ox + (k + c2) * h;
                                    double r2 = (x - center) * (x - center) +
                                                (y - center) * (y - center) +
                                                (z - center) * (z - center);
                                    double gauss = std::exp(-r2 / (WIDTH * WIDTH));
                                    double lap = gauss * (4.0 * r2 / std::pow(WIDTH, 4) -
                                                          2.0 * nd / (WIDTH * WIDTH));
                                    double f = -lap;
                                    int id = (i + a) + M * ((j + b) + M * (k + c2));
                                    g[id] += chunk * f;
                                }
                    }
        }
    }
    // project patch source to independent unknowns (rhs = R M f)
    S->rhs_cache.assign(L.nunknown, 0.0);
    project_nodal_residual(L, L.scratch_in.data(), S->rhs_cache.data());
    S->prepared = true;
}

int mg_solve(void* ptr, int max_iter, double rtol, double omega, int nu, int use_pcg,
             double* out_solution) {
    Solver* S = static_cast<Solver*>(ptr);
    S->omega = omega;
    S->nu = nu;
    Level& L0 = S->levels[0];
    int m = L0.nunknown;
    const std::vector<double>& b = S->rhs_cache;
    std::vector<double> x(m, 0.0);
    double bnorm = std::sqrt(dot(b, b));
    if (bnorm == 0.0) {
        std::copy(x.begin(), x.end(), out_solution);
        return 0;
    }
    int iterations = 0;
    if (use_pcg && S->mode != 0) {
        // Right-preconditioned restarted GMRES for the unsymmetric cell operator.
        const int restart = 10;
        std::vector<double> r = b;
        std::vector<double> z(m, 0.0), w(m, 0.0);
        std::vector<double> V(size_t(restart + 1) * m, 0.0);
        std::vector<double> H(size_t(restart + 1) * restart, 0.0);
        std::vector<double> cs(restart, 0.0), sn(restart, 0.0), g(restart + 1, 0.0);
        std::vector<double> y(restart, 0.0), corr(m, 0.0), step(m, 0.0);
        double rnorm = std::sqrt(dot(r, r));
        while (iterations < max_iter && rnorm > rtol * bnorm) {
            int mm = std::min(restart, max_iter - iterations);
            std::fill(H.begin(), H.end(), 0.0);
            std::fill(g.begin(), g.end(), 0.0);
            double* V0 = V.data();
            for (int i = 0; i < m; ++i) V0[i] = r[i] / rnorm;
            g[0] = rnorm;
            int j = 0;
            for (; j < mm; ++j) {
                double* vj = V.data() + size_t(j) * m;
                std::fill(z.begin(), z.end(), 0.0);
                vcycle_nodal(*S, 0, z, vj);
                level_apply(L0, z.data(), w.data());
                double* vn = V.data() + size_t(j + 1) * m;
                for (int q = 0; q < m; ++q) vn[q] = w[q];
                for (int i = 0; i <= j; ++i) {
                    const double* vi = V.data() + size_t(i) * m;
                    double hij = dot_vec(vn, vi, m);
                    H[size_t(i) * restart + j] = hij;
                    for (int q = 0; q < m; ++q) vn[q] -= hij * vi[q];
                }
                double hnext = std::sqrt(dot_vec(vn, vn, m));
                H[size_t(j + 1) * restart + j] = hnext;
                if (hnext > 1e-300) {
                    for (int q = 0; q < m; ++q) vn[q] /= hnext;
                }
                for (int i = 0; i < j; ++i) {
                    double temp = cs[i] * H[size_t(i) * restart + j] +
                                  sn[i] * H[size_t(i + 1) * restart + j];
                    H[size_t(i + 1) * restart + j] =
                        -sn[i] * H[size_t(i) * restart + j] +
                        cs[i] * H[size_t(i + 1) * restart + j];
                    H[size_t(i) * restart + j] = temp;
                }
                double denom = std::hypot(H[size_t(j) * restart + j],
                                          H[size_t(j + 1) * restart + j]);
                if (denom < 1e-300) denom = 1e-300;
                cs[j] = H[size_t(j) * restart + j] / denom;
                sn[j] = H[size_t(j + 1) * restart + j] / denom;
                H[size_t(j) * restart + j] = denom;
                H[size_t(j + 1) * restart + j] = 0.0;
                double gnext = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                g[j + 1] = gnext;
                rnorm = std::abs(g[j + 1]);
                ++iterations;
                if (rnorm <= rtol * bnorm) { ++j; break; }
            }
            int nj = (rnorm <= rtol * bnorm) ? j : mm;
            if (nj > 0) {
                for (int i = nj - 1; i >= 0; --i) {
                    double sval = g[i];
                    for (int q = i + 1; q < nj; ++q)
                        sval -= H[size_t(i) * restart + q] * y[q];
                    y[i] = sval / H[size_t(i) * restart + i];
                }
                std::fill(corr.begin(), corr.end(), 0.0);
                for (int i = 0; i < nj; ++i) {
                    const double* vi = V.data() + size_t(i) * m;
                    for (int q = 0; q < m; ++q) corr[q] += y[i] * vi[q];
                }
                std::fill(step.begin(), step.end(), 0.0);
                vcycle_nodal(*S, 0, step, corr.data());
                for (int q = 0; q < m; ++q) x[q] += step[q];
            }
            level_apply(L0, x.data(), w.data());
            for (int q = 0; q < m; ++q) r[q] = b[q] - w[q];
            rnorm = std::sqrt(dot(r, r));
        }
    } else if (use_pcg) {
        std::vector<double> r = b;
        std::vector<double> z(m, 0.0), p(m), Ap(m);
        vcycle_nodal(*S, 0, z, r.data());
        p = z;
        double rz = dot(r, z);
        double rnorm = std::sqrt(dot(r, r));
        while (iterations < max_iter && rnorm > rtol * bnorm) {
            level_apply(L0, p.data(), Ap.data());
            double pAp = dot(p, Ap);
            if (pAp <= 0.0) break;
            double alpha = rz / pAp;
            for (int i = 0; i < m; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
            }
            rnorm = std::sqrt(dot(r, r));
            ++iterations;
            if (rnorm <= rtol * bnorm) break;
            std::fill(z.begin(), z.end(), 0.0);
            vcycle_nodal(*S, 0, z, r.data());
            double rz_new = dot(r, z);
            double beta = rz_new / rz;
            for (int i = 0; i < m; ++i) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }
    } else {
        // Stationary Richardson with the V-cycle
        for (int i = 0; i < max_iter; ++i) {
            std::vector<double> r(m), e(m, 0.0);
            apply_nodal(L0, x.data(), r.data());
            for (int k = 0; k < m; ++k) r[k] = b[k] - r[k];
            double rn = std::sqrt(dot(r, r));
            if (rn <= rtol * bnorm) break;
            vcycle_nodal(*S, 0, e, r.data());
            for (int k = 0; k < m; ++k) x[k] += e[k];
            ++iterations;
        }
    }
    S->last_iterations = iterations;
    std::copy(x.begin(), x.end(), out_solution);
    return iterations;
}

int mg_iterations(void* ptr) { return static_cast<Solver*>(ptr)->last_iterations; }

void mg_get_rhs(void* ptr, double* out) {
    Solver* S = static_cast<Solver*>(ptr);
    std::copy(S->rhs_cache.begin(), S->rhs_cache.end(), out);
}

// Max error over all patch nodes (solve solution on unknowns -> patch values).
double mg_error(void* ptr, const double* u, double center, int* nnodes_out) {
    Solver* S = static_cast<Solver*>(ptr);
    Level& L = S->levels[0];
    if (S->mode == 1) {
        int N = L.N, nc = N * N;
        double err = 0.0;
        int count = 0;
        for (int l = 0; l < L.P; ++l) {
            double h = L.h_of_patch(l);
            double ox = L.origin_of_patch(l);
            const auto& map = (l == L.P - 1) ? L.map_leaf : L.map_child;
            int off = L.offsets[l];
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i) {
                    int rel = map[i + N * j];
                    if (rel < 0) continue;
                    double x = ox + (i + 0.5) * h;
                    double y = ox + (j + 0.5) * h;
                    double ex = std::exp(-((x - center) * (x - center) +
                                           (y - center) * (y - center)) /
                                         (WIDTH * WIDTH));
                    err = std::max(err, std::abs(u[off + rel] - ex));
                    ++count;
                }
        }
        if (nnodes_out) *nnodes_out = count;
        return err;
    }
    int nd = L.ndim, N = L.N, M = N + 1, nc = L.node_count;
    std::vector<double> vals(L.grid_size, 0.0);
    fill_nodal_values(L, u, vals.data());
    double err = 0.0;
    int count = 0;
    int lo = N / 4, hi = 3 * N / 4;
    for (int l = 0; l < L.P; ++l) {
        double h = L.h_of_patch(l), ox = L.origin_of_patch(l);
        const double* g = vals.data() + size_t(l) * nc;
        bool covered_child = (l < L.P - 1);
        if (nd == 2) {
            for (int j = 0; j < M; ++j)
                for (int i = 0; i < M; ++i) {
                    if (covered_child && i > lo && i < hi && j > lo && j < hi)
                        continue;
                    int id = i + M * j;
                    double x = ox + i * h, y = ox + j * h;
                    double r2 = (x - center) * (x - center) +
                                (y - center) * (y - center);
                    double ex = std::exp(-r2 / (WIDTH * WIDTH));
                    err = std::max(err, std::abs(g[id] - ex));
                    ++count;
                }
        } else {
            for (int k = 0; k < M; ++k)
                for (int j = 0; j < M; ++j)
                    for (int i = 0; i < M; ++i) {
                        if (covered_child && i > lo && i < hi && j > lo &&
                            j < hi && k > lo && k < hi)
                            continue;
                        int id = i + M * (j + M * k);
                        double x = ox + i * h, y = ox + j * h, z = ox + k * h;
                        double r2 = (x - center) * (x - center) +
                                    (y - center) * (y - center) +
                                    (z - center) * (z - center);
                        double ex = std::exp(-r2 / (WIDTH * WIDTH));
                        err = std::max(err, std::abs(g[id] - ex));
                        ++count;
                    }
        }
    }
    if (nnodes_out) *nnodes_out = count;
    return err;
}

void mg_free(void* ptr) { delete static_cast<Solver*>(ptr); }

}  // extern "C"
