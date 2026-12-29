// Move a 2D cell-centered field from one patch hierarchy to another on one rank:
// copy the points of an old patch of the same level that holds them, else
// linearly interpolate from the new level below (renormalised over the coarse
// points that a new patch holds). The non-periodic, non-conservative case of
// patchwork.mesh.transfer, in compiled C++.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../patch_bins.hpp"

namespace {

using i64 = int64_t;
using u8 = uint8_t;

using patchwork_bins::PatchBins;
using patchwork_bins::Rect;
using patchwork_bins::overlap;
using patchwork_bins::patch_rect;

}  // namespace

extern "C" void transfer_cells_2d(
    double* old_data, const int64_t* old_data_shape,
    double* new_data, const int64_t* new_data_shape,
    int64_t* old_boxes, const int64_t* old_boxes_shape,
    int64_t* old_levels, const int64_t* old_levels_shape,
    int64_t* old_offsets, const int64_t* old_offsets_shape,
    int64_t old_hx, int64_t old_hy,
    int64_t* new_boxes, const int64_t* new_boxes_shape,
    int64_t* new_levels, const int64_t* new_levels_shape,
    int64_t* new_offsets, const int64_t* new_offsets_shape,
    int64_t new_hx, int64_t new_hy,
    int64_t base_x, int64_t base_y,
    int64_t* ratios, const int64_t* ratios_shape) {
    (void)old_data_shape; (void)new_data_shape; (void)old_boxes_shape;
    (void)old_levels_shape; (void)old_offsets_shape; (void)new_boxes_shape;
    (void)new_levels_shape; (void)new_offsets_shape; (void)ratios_shape;
    const i64 n_old = old_levels_shape[0], n_new = new_levels_shape[0];
    if (n_new == 0) return;
    i64 top = 0;
    for (i64 p = 0; p < n_new; ++p) top = std::max(top, new_levels[p]);
    std::vector<std::vector<i64>> old_by_level((size_t)top + 1), new_by_level((size_t)top + 1);
    for (i64 p = 0; p < n_old; ++p) {
        const i64 level = old_levels[p];
        if (level <= top) old_by_level[(size_t)level].push_back(p);
    }
    for (i64 p = 0; p < n_new; ++p) new_by_level[(size_t)new_levels[p]].push_back(p);
    std::vector<i64> shape_x((size_t)top + 1), shape_y((size_t)top + 1);
    shape_x[0] = base_x;
    shape_y[0] = base_y;
    for (i64 level = 1; level <= top; ++level) {
        shape_x[(size_t)level] = shape_x[(size_t)(level - 1)] * ratios[2 * level];
        shape_y[(size_t)level] = shape_y[(size_t)(level - 1)] * ratios[2 * level + 1];
    }
    std::vector<Rect> covered;
    std::vector<std::pair<i64, i64>> spans;
    std::vector<double> temp;
    std::vector<u8> valid;
    // the interpolation coordinates and weights of a patch's rows and columns
    std::vector<i64> ix, iy;
    std::vector<double> wx0, wx1, wy0, wy1;
    std::vector<i64> found;
    for (i64 level = 0; level <= top; ++level) {
        const PatchBins olds(old_boxes, old_by_level[(size_t)level]);
        const std::vector<i64> none;
        const PatchBins below(new_boxes, level ? new_by_level[(size_t)(level - 1)] : none);
        for (i64 p : new_by_level[(size_t)level]) {
            const Rect nb = patch_rect(new_boxes, p);
            const i64 nx = nb.x1 - nb.x0, ny = nb.y1 - nb.y0;
            const i64 nstride = ny + 2 * new_hy;
            double* nbase = new_data + new_offsets[p] + new_hx * nstride + new_hy;
            // copy every point held by an old patch of the same level
            covered.clear();
            i64 covered_area = 0;
            for (i64 q : olds.candidates(nb, found)) {
                const Rect ob = patch_rect(old_boxes, q);
                Rect part;
                if (!overlap(nb, ob, part)) continue;
                covered.push_back(part);
                covered_area += (part.x1 - part.x0) * (part.y1 - part.y0);
                const i64 oy = ob.y1 - ob.y0;
                const i64 ostride = oy + 2 * old_hy;
                const double* obase = old_data + old_offsets[q] + old_hx * ostride + old_hy;
                for (i64 x = part.x0; x < part.x1; ++x) {
                    const double* src = obase + (x - ob.x0) * ostride + (part.y0 - ob.y0);
                    double* dst = nbase + (x - nb.x0) * nstride + (part.y0 - nb.y0);
                    std::memcpy(dst, src, (size_t)(part.y1 - part.y0) * sizeof(double));
                }
            }
            if (level == 0 || covered_area >= nx * ny) continue;
            const double rx = (double)ratios[2 * level];
            const double ry = (double)ratios[2 * level + 1];
            // dense buffer of the coarse points around this new patch
            const i64 cx_count = shape_x[(size_t)(level - 1)], cy_count = shape_y[(size_t)(level - 1)];
            i64 tx0, tx1, ty0, ty1;
            {
                double at = (nb.x0 + 0.5) / rx - 0.5;
                i64 lo = (i64)std::floor(at);
                if (cx_count >= 2) lo = std::min(std::max<i64>(lo, 0), cx_count - 2);
                tx0 = lo;
                at = (nb.x1 - 0.5) / rx - 0.5;
                lo = (i64)std::floor(at);
                if (cx_count >= 2) lo = std::min(std::max<i64>(lo, 0), cx_count - 2);
                tx1 = lo + 2;
                at = (nb.y0 + 0.5) / ry - 0.5;
                lo = (i64)std::floor(at);
                if (cy_count >= 2) lo = std::min(std::max<i64>(lo, 0), cy_count - 2);
                ty0 = lo;
                at = (nb.y1 - 1 + 0.5) / ry - 0.5;
                lo = (i64)std::floor(at);
                if (cy_count >= 2) lo = std::min(std::max<i64>(lo, 0), cy_count - 2);
                ty1 = lo + 2;
            }
            const i64 tw = tx1 - tx0, th = ty1 - ty0;
            temp.assign((size_t)(tw * th), 0.0);
            valid.assign((size_t)(tw * th), 0);
            for (i64 q : below.candidates({tx0, tx1, ty0, ty1}, found)) {
                const Rect qb = patch_rect(new_boxes, q);
                Rect part = {std::max(qb.x0, tx0), std::min(qb.x1, tx1),
                             std::max(qb.y0, ty0), std::min(qb.y1, ty1)};
                if (part.x0 >= part.x1 || part.y0 >= part.y1) continue;
                const i64 qy = qb.y1 - qb.y0;
                const i64 qstride = qy + 2 * new_hy;
                const double* qbase = new_data + new_offsets[q] + new_hx * qstride + new_hy;
                for (i64 x = part.x0; x < part.x1; ++x) {
                    const double* src = qbase + (x - qb.x0) * qstride + (part.y0 - qb.y0);
                    double* dst = temp.data() + (x - tx0) * th + (part.y0 - ty0);
                    u8* ok = valid.data() + (x - tx0) * th + (part.y0 - ty0);
                    std::memcpy(dst, src, (size_t)(part.y1 - part.y0) * sizeof(double));
                    std::memset(ok, 1, (size_t)(part.y1 - part.y0));
                }
            }
            const bool all_valid = std::find(valid.begin(), valid.end(), 0) == valid.end();
            // interpolation coordinates and weights
            ix.resize((size_t)nx); wx0.resize((size_t)nx); wx1.resize((size_t)nx);
            iy.resize((size_t)ny); wy0.resize((size_t)ny); wy1.resize((size_t)ny);
            for (i64 i = 0; i < nx; ++i) {
                const double at = (nb.x0 + i + 0.5) / rx - 0.5;
                i64 l = (i64)std::floor(at);
                if (cx_count >= 2) l = std::min(std::max<i64>(l, 0), cx_count - 2);
                const double f = at - (double)l;
                ix[(size_t)i] = l - tx0;
                wx0[(size_t)i] = 1.0 - f;
                wx1[(size_t)i] = f;
            }
            for (i64 j = 0; j < ny; ++j) {
                const double at = (nb.y0 + j + 0.5) / ry - 0.5;
                i64 l = (i64)std::floor(at);
                if (cy_count >= 2) l = std::min(std::max<i64>(l, 0), cy_count - 2);
                const double f = at - (double)l;
                iy[(size_t)j] = l - ty0;
                wy0[(size_t)j] = 1.0 - f;
                wy1[(size_t)j] = f;
            }
            for (i64 i = 0; i < nx; ++i) {
                const i64 x = nb.x0 + i;
                spans.clear();
                for (const Rect& c : covered) {
                    if (x >= c.x0 && x < c.x1) spans.push_back({c.y0, c.y1});
                }
                if (spans.size() > 1)
                    std::sort(spans.begin(), spans.end());
                const i64 ci = ix[(size_t)i] * th;
                const double xw0 = wx0[(size_t)i], xw1 = wx1[(size_t)i];
                double* out = nbase + i * nstride;
                auto fill = [&](i64 j0, i64 j1) {
                    if (j0 >= j1) return;
                    if (all_valid) {
                        for (i64 j = j0; j < j1; ++j) {
                            const i64 ci0 = ci + iy[(size_t)j];
                            const i64 ci1 = ci0 + th;
                            const double a = wy0[(size_t)j] * temp[(size_t)ci0]
                                           + wy1[(size_t)j] * temp[(size_t)(ci0 + 1)];
                            const double b = wy0[(size_t)j] * temp[(size_t)ci1]
                                           + wy1[(size_t)j] * temp[(size_t)(ci1 + 1)];
                            out[j] = xw0 * a + xw1 * b;
                        }
                    } else {
                        for (i64 j = j0; j < j1; ++j) {
                            const i64 ci0 = ci + iy[(size_t)j];
                            const i64 ci1 = ci0 + th;
                            const double w00 = xw0 * wy0[(size_t)j];
                            const double w01 = xw0 * wy1[(size_t)j];
                            const double w10 = xw1 * wy0[(size_t)j];
                            const double w11 = xw1 * wy1[(size_t)j];
                            const double v00 = valid[(size_t)ci0];
                            const double v01 = valid[(size_t)(ci0 + 1)];
                            const double v10 = valid[(size_t)ci1];
                            const double v11 = valid[(size_t)(ci1 + 1)];
                            const double total = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
                            const double value = w00 * v00 * temp[(size_t)ci0]
                                               + w01 * v01 * temp[(size_t)(ci0 + 1)]
                                               + w10 * v10 * temp[(size_t)ci1]
                                               + w11 * v11 * temp[(size_t)(ci1 + 1)];
                            out[j] = total > 0.0 ? value / total : 0.0;
                        }
                    }
                };
                if (spans.empty()) {
                    fill(0, ny);
                    continue;
                }
                i64 cursor = 0;
                for (const auto& span : spans) {
                    const i64 l = std::max<i64>(0, span.first - nb.y0);
                    const i64 r = std::min<i64>(ny, span.second - nb.y0);
                    if (r <= cursor) continue;
                    if (l > cursor) fill(cursor, std::min(l, ny));
                    if (r > cursor) cursor = r;
                    if (cursor >= ny) break;
                }
                fill(cursor, ny);
            }
        }
    }
}
