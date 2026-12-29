// One half of a V-cycle of the matrix-free nodal multigrid, the C++ version (CPU) of the
// stencil_cycle kernel (see stencil_cycle_numpy.py).

#include "patchwork/kernels/stencil_levels.hpp"

namespace {

using namespace patchwork_stencil;

template <typename T>
struct Work {
    T *x, *b, *step, *rest;  // of one system, indexed by node
};

// step = keep * step + scale * (b - A x) / diagonal, then x += step; with `zero` x is 0 before.
template <typename T>
void relax(const System& system, const Work<T>& v, T keep, T scale, bool zero) {
    const Mesh& mesh = system.mesh;
    const double* inverse = system.inverse();
    T *__restrict__ x = v.x, *__restrict__ b = v.b, *__restrict__ step = v.step,
      *__restrict__ rest = v.rest;
    if (zero) {
        runs<T>(system, x, [&](i64 first, i64 number, auto&&, auto&& inverse_of) {
            #pragma omp simd
            for (i64 i = first; i < first + number; ++i) x[i] = step[i] = scale * b[i] * inverse_of(i);
        });
        system.each_nodes([&](i64, i64, System::Range range, i64 place) {
            for (i64 k = range.begin; k < range.end; ++k, ++place) {
                const i64 i = mesh.nodes[k];
                x[i] = step[i] = scale * T(inverse[place]) * b[i];
            }
        });
        return;
    }
    fill(system, x);
    if (keep == T(0)) {
        runs<T>(system, x, [&](i64 first, i64 number, auto&& image, auto&& inverse_of) {
            #pragma omp simd
            for (i64 i = first; i < first + number; ++i)
                step[i] = scale * (b[i] - image(i)) * inverse_of(i);
        });
    } else {
        runs<T>(system, x, [&](i64 first, i64 number, auto&& image, auto&& inverse_of) {
            #pragma omp simd
            for (i64 i = first; i < first + number; ++i)
                step[i] = keep * step[i] + scale * (b[i] - image(i)) * inverse_of(i);
        });
    }
    irregular<T>(system, x, rest, T(-1));
    reduce(system, rest);
    system.each_nodes([&](i64, i64, System::Range range, i64 place) {
        for (i64 k = range.begin; k < range.end; ++k, ++place) {
            const i64 i = mesh.nodes[k];
            const T old = keep == T(0) ? T(0) : keep * step[i];
            step[i] = old + scale * T(inverse[place]) * (b[i] + rest[i]);
        }
    });
    live_nodes(system, system.hi + 1, [&](i64 first, i64 number) {
        #pragma omp simd
        for (i64 i = first; i < first + number; ++i) x[i] += step[i];
    });
}

// Chebyshev iteration with Jacobi preconditioning on the interval [lower, upper].
template <typename T>
void smooth(const System& system, const Work<T>& v, i64 steps, double lower, double upper,
            bool zero) {
    const double theta = 0.5 * (upper + lower), delta = 0.5 * (upper - lower);
    const double sigma = theta / delta;
    double rho = 1.0 / sigma;
    for (i64 step = 0; step < steps; ++step) {
        if (step == 0) {
            relax(system, v, T(0), T(1.0 / theta), zero);
            continue;
        }
        const double next = 1.0 / (2.0 * sigma - rho);
        relax(system, v, T(next * rho), T(2.0 * next / delta), false);
        rho = next;
    }
}

}  // namespace

template <typename W>
void stencil_cycle(
    PATCHWORK_STENCIL_ARGUMENTS,
    int64_t up, int64_t steps, double lower, double upper,
    W* xs, const int64_t* /*xs_shape*/,
    W* bs, const int64_t* /*bs_shape*/,
    W* step, const int64_t* /*step_shape*/,
    W* rest, const int64_t* /*rest_shape*/) {
    const Mesh mesh = PATCHWORK_STENCIL_MESH;
    std::vector<System> all;
    all.reserve(size_t(mesh.num_systems));
    for (i64 s = 0; s < mesh.num_systems; ++s) all.emplace_back(mesh, s);
    const auto work = [&](const System& s) {
        return Work<W>{s.view(xs), s.view(bs), s.own(step), s.own(rest)};
    };
    if (!up) {
        for (size_t s = 0; s + 1 < all.size(); ++s) {
            const System &fine = all[s], &coarse = all[s + 1];
            const Work<W> v = work(fine), w = work(coarse);
            smooth(fine, v, steps, lower, upper, true);
            fill(fine, v.x);
            runs<W>(fine, v.x, [&](i64 first, i64 number, auto&& image, auto&&) {
                W *__restrict__ rest = v.rest, *__restrict__ b = v.b;
                #pragma omp simd
                for (i64 i = first; i < first + number; ++i) rest[i] = b[i] - image(i);
            });
            irregular<W>(fine, v.x, v.rest, W(-1));
            reduce(fine, v.rest);
            fine.list_nodes([&](i64 i) { v.rest[i] += v.b[i]; });
            restrict_rest(fine, coarse, v.rest, w.b);
        }
        return;
    }
    for (size_t s = all.size() - 1; s-- > 0;) {
        const System &fine = all[s], &coarse = all[s + 1];
        const Work<W> v = work(fine), w = work(coarse);
        fill(coarse, w.x);
        if (coarse.lo == fine.lo)
            live_nodes(fine, fine.hi, [&](i64 first, i64 number) {
                for (i64 i = first; i < first + number; ++i) v.x[i] += w.x[i];
            });
        prolong(fine, w.x, v.x);
        smooth(fine, v, steps, lower, upper, false);
    }
}
