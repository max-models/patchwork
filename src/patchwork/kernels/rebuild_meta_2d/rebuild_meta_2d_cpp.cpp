// Placement and storage offsets of a 2D fast-rebuilt hierarchy: balanced rank
// assignment of the refined boxes, patch-order and owner-order metadata, and
// the flat field offsets.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
using i64 = int64_t;
}

extern "C" void rebuild_meta_2d(
    int64_t* base_boxes, const int64_t* base_boxes_shape,
    int64_t* base_owners, const int64_t* base_owners_shape,
    int64_t* boxes_out, const int64_t* boxes_out_shape,
    int64_t* counts, const int64_t* counts_shape,
    int64_t nlevels, int64_t size_comm, int64_t rank_me,
    int64_t halo_x, int64_t halo_y,
    int64_t* boxes_patch, const int64_t* boxes_patch_shape,
    int64_t* levels_patch, const int64_t* levels_patch_shape,
    int64_t* owners_patch, const int64_t* owners_patch_shape,
    int64_t* dist_boxes, const int64_t* dist_boxes_shape,
    int64_t* dist_levels, const int64_t* dist_levels_shape,
    int64_t* dist_offsets, const int64_t* dist_offsets_shape,
    int64_t* flat_offsets, const int64_t* flat_offsets_shape,
    int64_t* chunks, const int64_t* chunks_shape,
    int64_t* starts, const int64_t* starts_shape,
    int64_t* cell_counts, const int64_t* cell_counts_shape,
    int64_t npatches) {
    (void)base_owners_shape; (void)boxes_out_shape; (void)counts_shape;
    (void)boxes_patch_shape; (void)levels_patch_shape; (void)owners_patch_shape;
    (void)dist_boxes_shape; (void)dist_levels_shape; (void)dist_offsets_shape;
    (void)flat_offsets_shape; (void)chunks_shape; (void)starts_shape;
    (void)cell_counts_shape; (void)nlevels; (void)npatches;
    const i64 nb = base_boxes_shape[0];
    const i64 capacity = boxes_out_shape[1];
    const i64 top = counts[0];
    std::vector<double> loads((size_t)size_comm, 0.0);
    std::vector<i64> cells_of((size_t)size_comm, 0);
    std::vector<i64> boxes((size_t)(npatches * 4));
    std::vector<i64> levels((size_t)npatches);
    std::vector<i64> owners((size_t)npatches);
    i64 n = 0;
    for (i64 p = 0; p < nb; ++p) {
        const i64* src = base_boxes + 4 * p;
        const i64 x0 = src[0], x1 = src[1], y0 = src[2], y1 = src[3];
        const i64 cells = (x1 - x0) * (y1 - y0);
        const i64 owner = base_owners[p];
        for (i64 k = 0; k < 4; ++k) boxes[(size_t)(4 * n + k)] = src[k];
        levels[(size_t)n] = 0;
        owners[(size_t)n] = owner;
        loads[(size_t)owner] += (double)cells;
        cells_of[(size_t)owner] += cells;
        ++n;
    }
    std::vector<i64> rank_of;
    std::vector<i64> order;
    for (i64 level = 1; level <= top && level < nlevels + 1; ++level) {
        const i64 cnt = counts[level];
        if (cnt <= 0) continue;
        rank_of.assign((size_t)cnt, 0);
        order.resize((size_t)cnt);
        for (i64 j = 0; j < cnt; ++j) order[(size_t)j] = j;
        auto area_of = [&](i64 j) {
            const i64* row = boxes_out + (level * capacity + j) * 4;
            return (row[1] - row[0]) * (row[3] - row[2]);
        };
        std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) {
            return area_of(a) > area_of(b);
        });
        for (i64 j : order) {
            const i64 cells = area_of(j);
            i64 owner = 0;
            double best = loads[0];
            for (i64 r = 1; r < size_comm; ++r) {
                if (loads[(size_t)r] < best) {
                    best = loads[(size_t)r];
                    owner = r;
                }
            }
            loads[(size_t)owner] += (double)cells;
            cells_of[(size_t)owner] += cells;
            rank_of[(size_t)j] = owner;
        }
        for (i64 j = 0; j < cnt; ++j) {
            const i64* row = boxes_out + (level * capacity + j) * 4;
            for (i64 k = 0; k < 4; ++k) boxes[(size_t)(4 * n + k)] = row[k];
            levels[(size_t)n] = level;
            owners[(size_t)n] = rank_of[(size_t)j];
            ++n;
        }
    }
    for (i64 p = 0; p < n; ++p) {
        for (i64 k = 0; k < 4; ++k)
            boxes_patch[(size_t)(4 * p + k)] = boxes[(size_t)(4 * p + k)];
        levels_patch[p] = levels[(size_t)p];
        owners_patch[p] = owners[(size_t)p];
    }
    for (i64 p = 0; p < npatches; ++p) flat_offsets[p] = -1;
    for (i64 r = 0; r < size_comm; ++r) {
        chunks[r] = 0;
        starts[r] = 0;
        cell_counts[r] = cells_of[(size_t)r];
    }
    i64 pos = 0;
    i64 cursor = 0;
    for (i64 r = 0; r < size_comm; ++r) {
        const i64 begin = cursor;
        i64 local_running = 0;
        for (i64 p = 0; p < n; ++p) {
            if (owners[(size_t)p] != r) continue;
            for (i64 k = 0; k < 4; ++k)
                dist_boxes[(size_t)(4 * pos + k)] = boxes[(size_t)(4 * p + k)];
            dist_levels[pos] = levels[(size_t)p];
            const i64* row = boxes.data() + 4 * p;
            const i64 nx = row[1] - row[0], ny = row[3] - row[2];
            const i64 size = (nx + 2 * halo_x) * (ny + 2 * halo_y);
            dist_offsets[pos] = cursor;
            cursor += size;
            if (r == rank_me) {
                flat_offsets[p] = local_running;
                local_running += size;
            }
            ++pos;
        }
        chunks[r] = cursor - begin;
    }
    i64 running = 0;
    for (i64 r = 0; r < size_comm; ++r) {
        starts[r] = running;
        running += chunks[r];
    }
    (void)base_owners_shape;
}
