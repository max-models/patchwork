// Shortens the schedule of a halo fill for the many calls that follow: fast_halo_planned
// applies the result.
//
// The copies become rectangles of consecutive runs. Where several of them write one point the
// last one counts, and only that one is kept, so the threads can share them out as they like.
// The interpolation rows become groups with the same source points and, per row, the number of
// its weights in a table: a mesh has few different ones.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using i64 = int64_t;
using i32 = int32_t;

/* Most values in one rectangle, so that the threads get equal shares. */
constexpr i64 MOST = 2048;

// Runs of the same length at constant steps: seven numbers, the last one the values before.
struct Rectangle {
    i32 to, from, runs, length, step_to, step_from, before;
};
static_assert(sizeof(Rectangle) == 7 * sizeof(i32));

struct Rectangles {
    Rectangle* all;
    i64 count = 0, values = 0;

    void add(i64 to, i64 from, i64 length) {
        if (count > 0) {
            Rectangle& last = all[count - 1];
            if (last.length == length && (last.runs + 1) * length <= MOST) {
                const i64 step_to = to - (last.to + i64(last.runs - 1) * last.step_to);
                const i64 step_from = from - (last.from + i64(last.runs - 1) * last.step_from);
                if (last.runs == 1 || (step_to == last.step_to && step_from == last.step_from)) {
                    last.step_to = static_cast<i32>(step_to);
                    last.step_from = static_cast<i32>(step_from);
                    ++last.runs;
                    values += length;
                    return;
                }
            }
        }
        all[count++] = {static_cast<i32>(to), static_cast<i32>(from), 1,
                        static_cast<i32>(length), 0, 0, static_cast<i32>(values)};
        values += length;
    }
};

}  // namespace

// The indices are below `size` points, which fit in 4 bytes. counts: the rectangles, the
// groups and the rows of `table`; -1 rectangles where a copy reads a point that another one
// writes, -1 groups where there are more different weights than the table holds.
extern "C" void fast_halo_plan(
    int64_t size, int64_t* copy_to, const int64_t* copy_to_shape,
    int64_t* copy_from, const int64_t* copy_from_shape,
    int64_t* target, const int64_t* target_shape,
    int64_t* slots, const int64_t* slots_shape,
    double* weights, const int64_t* weights_shape, int64_t columns,
    int32_t* rectangles, const int64_t* rectangles_shape,
    int32_t* stencils, const int64_t* stencils_shape,
    int32_t* offsets, const int64_t* offsets_shape,
    int32_t* targets, const int64_t* targets_shape,
    int32_t* kinds, const int64_t* kinds_shape,
    double* table, const int64_t* table_shape,
    int64_t* counts, const int64_t* counts_shape) {
    (void)copy_from_shape;
    (void)slots_shape;
    (void)weights_shape;
    (void)rectangles_shape;
    (void)stencils_shape;
    (void)offsets_shape;
    (void)targets_shape;
    (void)kinds_shape;
    (void)counts_shape;
    counts[0] = counts[1] = counts[2] = 0;
    const i64 copies = copy_to_shape[0], rows = target_shape[0];
    if (copies > 0) {
        std::vector<i32> writer(static_cast<size_t>(size), -1);
        for (i64 i = 0; i < copies; ++i) writer[copy_to[i]] = static_cast<i32>(i);
        for (i64 i = 0; i < copies; ++i)
            if (writer[copy_from[i]] >= 0) {
                counts[0] = -1;
                return;
            }
        Rectangles found{reinterpret_cast<Rectangle*>(rectangles)};
        for (i64 i = 0; i < copies;) {
            if (writer[copy_to[i]] != i) {
                ++i;
                continue;
            }
            const i64 first = i++;
            while (i < copies && i - first < MOST && copy_to[i] == copy_to[i - 1] + 1 &&
                   copy_from[i] == copy_from[i - 1] + 1 && writer[copy_to[i]] == i)
                ++i;
            found.add(copy_to[first], copy_from[first], i - first);
        }
        counts[0] = found.count;
    }
    const i64 most = columns > 0 ? table_shape[0] / columns : 0;
    const size_t bytes = static_cast<size_t>(columns) * sizeof(double);
    std::vector<i64> next;  // of each kind, the one that followed it last
    i64 groups = 0, known = 0, kind = 0;
    for (i64 row = 0; row < rows; ++row) {
        const i64* from = slots + row * columns;
        bool same = groups > 0;
        for (i64 k = 0; same && k < columns; ++k)
            same = stencils[(groups - 1) * columns + k] == from[k];
        if (!same) {
            for (i64 k = 0; k < columns; ++k)
                stencils[groups * columns + k] = static_cast<i32>(from[k]);
            offsets[groups++] = static_cast<i32>(row);
        }
        targets[row] = static_cast<i32>(target[row]);
        // the kinds come in turn: first the one that followed the last row's kind before
        const double* mine = weights + row * columns;
        const auto is = [&](i64 k) {
            return std::memcmp(table + k * columns, mine, bytes) == 0;
        };
        const i64 last = kind;
        if (known == 0 || !is(kind = next[last])) {
            for (kind = 0; kind < known && !is(kind);) ++kind;
            if (kind == known) {
                if (known == most) {
                    counts[1] = -1;
                    return;
                }
                std::memcpy(table + kind * columns, mine, bytes);
                next.push_back(0);
                ++known;
            }
            next[last] = kind;
        }
        kinds[row] = static_cast<i32>(kind);
    }
    offsets[groups] = static_cast<i32>(rows);
    counts[1] = groups;
    counts[2] = known;
}
