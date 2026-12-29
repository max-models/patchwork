// The lists of one level of the matrix-free nodal multigrid, the C++ version (CPU) of the
// stencil_nodes kernel (see stencil_nodes_numpy.py).

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

using i64 = std::int64_t;
using u8 = std::uint8_t;

// What is known of a cell of a patch or next to it.
constexpr u8 DOMAIN = 1;   // in the domain
constexpr u8 LEVEL = 2;    // in a patch of this level
constexpr u8 REFINED = 4;  // under a patch of the next level
constexpr u8 OWN = 8;      // in this patch
constexpr u8 OPEN = 16;    // in the domain and not refined
constexpr u8 COARSER = 32; // in the domain, but not on this level

// Boxes in bins at least as long as the longest of them, to find those over a query box.
class Bins {
public:
    Bins(const i64* boxes, i64 count) : boxes_(boxes), count_(count) {
        if (count <= 16) return;
        i64 low[3], high[3];
        for (int a = 0; a < 3; ++a) {
            low[a] = boxes[a];
            high[a] = boxes[3 + a];
            i64 extent = 1;
            for (i64 b = 0; b < count; ++b) {
                low[a] = std::min(low[a], boxes[6 * b + a]);
                high[a] = std::max(high[a], boxes[6 * b + 3 + a]);
                extent = std::max(extent, boxes[6 * b + 3 + a] - boxes[6 * b + a]);
            }
            low_[a] = low[a];
            size_[a] = extent;
        }
        const auto bins = [&](int a) { return (high[a] - low[a] - 1) / size_[a] + 1; };
        while (bins(0) * bins(1) * bins(2) > 4 * count + 64)
            for (int a = 0; a < 3; ++a) size_[a] *= 2;
        for (int a = 0; a < 3; ++a) number_[a] = bins(a);
        start_.assign(size_t(number_[0] * number_[1] * number_[2] + 1), 0);
        for (i64 b = 0; b < count; ++b) each(boxes + 6 * b, [&](i64 bin) { ++start_[bin + 1]; });
        for (size_t bin = 1; bin < start_.size(); ++bin) start_[bin] += start_[bin - 1];
        members_.resize(size_t(start_.back()));
        std::vector<i64> next(start_.begin(), start_.end() - 1);
        for (i64 b = 0; b < count; ++b)
            each(boxes + 6 * b, [&](i64 bin) { members_[next[bin]++] = b; });
    }

    // visit(b) for the boxes that share a cell with `query`, in their order.
    template <typename Visit>
    void over(const i64* query, std::vector<i64>& found, Visit&& visit) const {
        found.clear();
        if (start_.empty()) {
            for (i64 b = 0; b < count_; ++b) found.push_back(b);
        } else {
            each(query, [&](i64 bin) {
                found.insert(found.end(), members_.begin() + start_[bin],
                             members_.begin() + start_[bin + 1]);
            });
            std::sort(found.begin(), found.end());
            found.erase(std::unique(found.begin(), found.end()), found.end());
        }
        for (const i64 b : found) {
            const i64* box = boxes_ + 6 * b;
            bool shared = true;
            for (int a = 0; a < 3; ++a)
                shared = shared && box[a] < query[3 + a] && query[a] < box[3 + a];
            if (shared) visit(b);
        }
    }

private:
    template <typename Visit>
    void each(const i64* box, Visit&& visit) const {
        i64 begin[3], end[3];
        for (int a = 0; a < 3; ++a) {
            begin[a] = std::max<i64>(box[a] - low_[a], 0) / size_[a];
            const i64 last = box[3 + a] - 1 - low_[a];
            if (last < 0) return;
            end[a] = std::min(last / size_[a], number_[a] - 1);
        }
        for (i64 i = begin[0]; i <= end[0]; ++i)
            for (i64 j = begin[1]; j <= end[1]; ++j)
                for (i64 k = begin[2]; k <= end[2]; ++k)
                    visit((i * number_[1] + j) * number_[2] + k);
    }

    const i64* boxes_;
    i64 count_;
    i64 low_[3] = {0, 0, 0}, size_[3] = {1, 1, 1}, number_[3] = {1, 1, 1};
    std::vector<i64> start_, members_;
};

// A list that counts all its entries and writes those that fit.
template <typename T>
struct List {
    T* data;
    i64 capacity, count = 0;
    void add(T value) {
        if (count < capacity) data[count] = value;
        ++count;
    }
};

struct Neighbour {
    i64 patch, shift[3];
};

}  // namespace

extern "C" void stencil_nodes(
    const int64_t* real, const int64_t* /*real_shape*/,
    const int64_t* cells, const int64_t* /*cells_shape*/,
    const int64_t* periodic, const int64_t* /*periodic_shape*/,
    const int64_t* dirichlet, const int64_t* /*dirichlet_shape*/,
    const int64_t* boxes, const int64_t* boxes_shape,
    const int64_t* offsets, const int64_t* /*offsets_shape*/,
    const int64_t* domain, const int64_t* domain_shape,
    const int64_t* finer, const int64_t* finer_shape,
    const int64_t* coarse, const int64_t* coarse_shape,
    const int64_t* coarse_offsets, const int64_t* /*coarse_offsets_shape*/,
    int64_t* ranges, const int64_t* /*ranges_shape*/,
    int32_t* segments, const int64_t* segments_shape,
    int32_t* nodes, const int64_t* nodes_shape,
    int32_t* counts, const int64_t* /*counts_shape*/,
    int32_t* link_nodes, const int64_t* link_nodes_shape,
    int32_t* link_starts, const int64_t* /*link_starts_shape*/,
    int32_t* link_sources, const int64_t* link_sources_shape,
    int32_t* zeros, const int64_t* zeros_shape,
    int64_t* transfers, const int64_t* transfers_shape,
    int64_t* sizes, const int64_t* /*sizes_shape*/) {
    const i64 patches = boxes_shape[0];
    const Bins level_bins(boxes, patches), domain_bins(domain, domain_shape[0]),
        finer_bins(finer, finer_shape[0]), coarse_bins(coarse, coarse_shape[0]);
    List<int32_t> link_list{link_nodes, link_nodes_shape[0]};
    List<int32_t> source_list{link_sources, link_sources_shape[0]};
    List<int32_t> zero_list{zeros, zeros_shape[0]};
    i64 num_segments = 0, num_nodes = 0, num_transfers = 0;

    // the cells around a node: which of the two along each axis
    std::vector<int> corners;
    for (int c = 0; c < 8; ++c) {
        bool in = true;
        for (int a = 0; a < 3; ++a) in = in && (real[a] || !((c >> a) & 1));
        if (in) corners.push_back(c);
    }
    std::vector<u8> state, row_and, row_or;
    std::vector<i64> found, parents;
    std::vector<Neighbour> neighbours;
    std::vector<int32_t> open[2];   // nodes that are no part of a run, per list
    std::vector<int32_t> open_counts[2];

    for (i64 p = 0; p < patches; ++p) {
        const i64* box = boxes + 6 * p;
        i64 number[3], wide[3], stride[3], halo[3];
        for (int a = 0; a < 3; ++a) {
            halo[a] = real[a] ? 1 : 0;
            number[a] = real[a] ? box[3 + a] - box[a] + 1 : 1;  // nodes
            wide[a] = box[3 + a] - box[a] + 2 * halo[a];        // cells and one more each way
        }
        stride[2] = 1;
        stride[1] = number[2];
        stride[0] = number[1] * number[2];
        const i64 cell_stride[3] = {wide[1] * wide[2], wide[2], 1};
        state.assign(size_t(wide[0] * wide[1] * wide[2]), 0);
        neighbours.clear();

        // paints `bit` on the cells of the boxes and their periodic images over the state
        const auto paint = [&](const Bins& bins, const i64* others, u8 bit, bool keep) {
            i64 image[3];
            for (image[0] = -1; image[0] <= 1; ++image[0])
                for (image[1] = -1; image[1] <= 1; ++image[1])
                    for (image[2] = -1; image[2] <= 1; ++image[2]) {
                        i64 query[6], shift[3];
                        bool possible = true;
                        for (int a = 0; a < 3; ++a) {
                            possible = possible && (image[a] == 0 || (periodic[a] && real[a]));
                            shift[a] = image[a] * cells[a];
                            query[a] = box[a] - halo[a] - shift[a];
                            query[3 + a] = box[3 + a] + halo[a] - shift[a];
                            possible = possible && query[a] < cells[a] && query[3 + a] > 0;
                        }
                        if (!possible) continue;
                        bins.over(query, found, [&](i64 b) {
                            const i64* other = others + 6 * b;
                            i64 begin[3], end[3];
                            for (int a = 0; a < 3; ++a) {
                                begin[a] = std::max(other[a], query[a]) - query[a];
                                end[a] = std::min(other[3 + a], query[3 + a]) - query[a];
                            }
                            for (i64 i = begin[0]; i < end[0]; ++i)
                                for (i64 j = begin[1]; j < end[1]; ++j) {
                                    u8* row = state.data() + i * cell_stride[0] +
                                              j * cell_stride[1];
                                    for (i64 k = begin[2]; k < end[2]; ++k) row[k] |= bit;
                                }
                            if (keep) neighbours.push_back({b, {shift[0], shift[1], shift[2]}});
                        });
                    }
        };
        paint(domain_bins, domain, DOMAIN, false);
        paint(level_bins, boxes, LEVEL, true);
        paint(finer_bins, finer, REFINED, false);
        for (i64 i = halo[0]; i < wide[0] - halo[0]; ++i)
            for (i64 j = halo[1]; j < wide[1] - halo[1]; ++j) {
                u8* row = state.data() + i * cell_stride[0] + j * cell_stride[1];
                for (i64 k = halo[2]; k < wide[2] - halo[2]; ++k) row[k] |= OWN;
            }
        for (u8& cell : state) {
            const u8 inside = cell & DOMAIN;
            cell = u8(cell | (inside && !(cell & REFINED) ? OPEN : 0) |
                      (inside && !(cell & LEVEL) ? COARSER : 0));
        }
        parents.clear();
        {
            i64 query[6];
            for (int a = 0; a < 3; ++a) {
                const i64 step = real[a] ? 2 : 1;
                query[a] = box[a] / step;
                query[3 + a] = (box[3 + a] - 1) / step + 1;
            }
            coarse_bins.over(query, found, [&](i64 q) { parents.push_back(q); });
        }
        for (const i64 q : parents) {
            const i64* other = coarse + 6 * q;
            if (num_transfers < transfers_shape[0]) {
                i64* row = transfers + 8 * num_transfers;
                row[0] = p;
                row[1] = q;
                for (int a = 0; a < 3; ++a) {
                    if (!real[a]) {
                        row[2 + a] = 0;
                        row[5 + a] = 1;
                        continue;
                    }
                    row[2 + a] = std::max(box[a], 2 * other[a]);
                    row[5 + a] = std::min(box[3 + a], 2 * other[3 + a]);
                    if (row[5 + a] == box[3 + a]) ++row[5 + a];  // the last node of the patch
                }
            }
            ++num_transfers;
        }

        // the cells around node (i, j, k) in `state`
        const auto cell_at = [&](const i64* node, int corner) {
            i64 at = 0;
            for (int a = 0; a < 3; ++a)
                at += (node[a] + (real[a] ? (corner >> a) & 1 : 0)) * cell_stride[a];
            return state[size_t(at)];
        };
        const auto fixed = [&](const i64* node) {
            for (const int c : corners) {
                if (!(cell_at(node, c) & DOMAIN)) continue;
                for (int a = 0; a < 3; ++a) {
                    if (!real[a] || (cell_at(node, c ^ (1 << a)) & DOMAIN)) continue;
                    // no cell beyond this side of the cell: the wall is at the node
                    const bool upper = !((c >> a) & 1);
                    const i64 g = box[a] + node[a];
                    const bool face = !periodic[a] && g == (upper ? cells[a] : 0);
                    if (dirichlet[face ? 2 * a + (upper ? 1 : 0) : 6]) return true;
                }
            }
            return false;
        };
        // the node hangs from, or is, one or more nodes of the level below
        const auto link_below = [&](const i64* node, i64 flat) {
            i64 cell[3];
            for (const int c : corners) {
                if (!(cell_at(node, c) & OWN)) continue;
                for (int a = 0; a < 3; ++a)
                    cell[a] = real[a] ? (box[a] + node[a] - 1 + ((c >> a) & 1)) / 2 : 0;
                break;
            }
            for (const i64 q : parents) {
                const i64* other = coarse + 6 * q;
                bool in = true;
                for (int a = 0; a < 3; ++a)
                    in = in && other[a] <= cell[a] && cell[a] < other[3 + a];
                if (!in) continue;
                const i64 across[2] = {real[1] ? other[4] - other[1] + 1 : 1,
                                       other[5] - other[2] + 1};
                const i64 steps[3] = {across[0] * across[1], across[1], 1};
                if (link_list.count < link_list.capacity)
                    link_starts[link_list.count] = int32_t(source_list.count);
                link_list.add(int32_t(flat));
                i64 begin[3], end[3];
                for (int a = 0; a < 3; ++a) {
                    const i64 g = box[a] + node[a];
                    begin[a] = real[a] ? g / 2 - other[a] : 0;
                    end[a] = real[a] ? (g + 1) / 2 - other[a] : 0;
                }
                for (i64 i = begin[0]; i <= end[0]; ++i)
                    for (i64 j = begin[1]; j <= end[1]; ++j)
                        for (i64 k = begin[2]; k <= end[2]; ++k)
                            source_list.add(int32_t(coarse_offsets[q] + i * steps[0] +
                                                    j * steps[1] + k * steps[2]));
                return;
            }
        };
        // the first of the copies of a node in the patches of this level
        const auto master_of = [&](const i64* node, i64 flat) {
            i64 first = flat;
            for (const Neighbour& n : neighbours) {
                const i64* other = boxes + 6 * n.patch;
                i64 at = 0;
                bool in = true;
                for (int a = 0; a < 3 && in; ++a) {
                    if (!real[a]) continue;
                    const i64 g = box[a] + node[a] - n.shift[a];
                    in = other[a] <= g && g <= other[3 + a];
                    at = at * (other[3 + a] - other[a] + 1) + g - other[a];
                }
                if (in) first = std::min(first, offsets[n.patch] + at);
            }
            return first;
        };

        for (auto& list : open) list.clear();
        for (auto& list : open_counts) list.clear();
        std::vector<int32_t> runs[2];
        row_and.resize(size_t(wide[2]));
        row_or.resize(size_t(wide[2]));
        i64 node[3];
        for (node[0] = 0; node[0] < number[0]; ++node[0]) {
            for (node[1] = 0; node[1] < number[1]; ++node[1]) {
                // the cells around the row of nodes, joined across it
                std::fill(row_and.begin(), row_and.end(), u8(255));
                std::fill(row_or.begin(), row_or.end(), u8(0));
                for (int c = 0; c < 4; ++c) {
                    if (((c & 1) && !real[0]) || ((c & 2) && !real[1])) continue;
                    const u8* row = state.data() + (node[0] + (c & 1)) * cell_stride[0] +
                                    (node[1] + (c >> 1)) * cell_stride[1];
                    u8 *both = row_and.data(), *any = row_or.data();
                    for (i64 k = 0; k < wide[2]; ++k) {
                        both[k] &= row[k];
                        any[k] |= row[k];
                    }
                }
                const i64 base = offsets[p] + node[0] * stride[0] + node[1] * stride[1];
                for (int v = 0; v < 2; ++v) {
                    i64 begin = -1;
                    const auto close = [&](i64 end) {
                        if (begin < 0) return;
                        runs[v].push_back(int32_t(base + begin));
                        runs[v].push_back(int32_t(end - begin));
                        begin = -1;
                    };
                    for (node[2] = 0; node[2] < number[2]; ++node[2]) {
                        const i64 k = node[2];
                        const u8 both = row_and[k] & row_and[k + 1];
                        const u8 any = row_or[k] | row_or[k + 1];
                        if ((both & OWN) && (v == 0 || !(any & REFINED))) {
                            if (begin < 0) begin = k;
                            continue;
                        }
                        close(k);
                        if (v == 1 && !(any & OPEN)) continue;  // under finer patches
                        open[v].push_back(int32_t(base + k));
                        int32_t around = 0;  // the leaf cells around the edges, four bits each
                        for (const int c : corners) {
                            const u8 cell = cell_at(node, c);
                            if (!(cell & OWN) || (v == 1 && (cell & REFINED))) continue;
                            for (int a = 0; a < 3; ++a)
                                if (real[a]) around += int32_t(1) << (4 * (2 * a + ((c >> a) & 1)));
                        }
                        open_counts[v].push_back(around);
                        if (v == 1) continue;
                        if (any & COARSER) {
                            link_below(node, base + k);
                            continue;
                        }
                        const i64 master = master_of(node, base + k);
                        if (master != base + k) {
                            if (link_list.count < link_list.capacity)
                                link_starts[link_list.count] = int32_t(source_list.count);
                            link_list.add(int32_t(base + k));
                            source_list.add(int32_t(master));
                        } else if (fixed(node)) {
                            zero_list.add(int32_t(base + k));
                        }
                    }
                    close(number[2]);
                }
            }
        }
        for (int v = 0; v < 2; ++v) {
            const i64 count = i64(runs[v].size()) / 2;
            ranges[8 * p + 2 * v] = num_segments;
            if (num_segments + count <= segments_shape[0])
                std::copy(runs[v].begin(), runs[v].end(), segments + 2 * num_segments);
            num_segments += count;
            ranges[8 * p + 2 * v + 1] = num_segments;
            const i64 more = i64(open[v].size());
            ranges[8 * p + 4 + 2 * v] = num_nodes;
            if (num_nodes + more <= nodes_shape[0]) {
                std::copy(open[v].begin(), open[v].end(), nodes + num_nodes);
                std::copy(open_counts[v].begin(), open_counts[v].end(), counts + num_nodes);
            }
            num_nodes += more;
            ranges[8 * p + 4 + 2 * v + 1] = num_nodes;
        }
    }
    if (link_list.count <= link_list.capacity)
        link_starts[link_list.count] = int32_t(source_list.count);
    sizes[0] = num_segments;
    sizes[1] = num_nodes;
    sizes[2] = link_list.count;
    sizes[3] = source_list.count;
    sizes[4] = zero_list.count;
    sizes[5] = num_transfers;
}
