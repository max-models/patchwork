// The 2D patches of one level in square bins, to find those over a rectangle without
// looking at all of them.

#ifndef PATCHWORK_KERNELS_PATCH_BINS_HPP
#define PATCHWORK_KERNELS_PATCH_BINS_HPP

#include <algorithm>
#include <cstdint>
#include <vector>

namespace patchwork_bins {

using i64 = std::int64_t;

struct Rect {
    i64 x0, x1, y0, y1;
};

inline Rect patch_rect(const i64* boxes, i64 p) {
    return {boxes[4 * p], boxes[4 * p + 1], boxes[4 * p + 2], boxes[4 * p + 3]};
}

inline bool overlap(const Rect& a, const Rect& b, Rect& out) {
    out = {std::max(a.x0, b.x0), std::min(a.x1, b.x1), std::max(a.y0, b.y0),
           std::min(a.y1, b.y1)};
    return out.x0 < out.x1 && out.y0 < out.y1;
}

// The bins cover the patches, not the domain: deep levels fill a small part of it. A patch
// is in every bin it touches. A few patches get no bins and are all candidates.
class PatchBins {
public:
    static constexpr i64 kFew = 16;

    PatchBins(const i64* boxes, const std::vector<i64>& patches) : patches_(patches) {
        const i64 n = (i64)patches.size();
        if (n <= kFew) return;
        bounds_ = patch_rect(boxes, patches[0]);
        i64 extent = 0;
        for (i64 p : patches) {
            const Rect b = patch_rect(boxes, p);
            bounds_ = {std::min(bounds_.x0, b.x0), std::max(bounds_.x1, b.x1),
                       std::min(bounds_.y0, b.y0), std::max(bounds_.y1, b.y1)};
            extent += (b.x1 - b.x0) + (b.y1 - b.y0);
        }
        for (i64 size = std::max<i64>(1, extent / (2 * n));; size *= 2) {
            while ((i64(1) << shift_) < size) ++shift_;
            nx_ = ((bounds_.x1 - 1 - bounds_.x0) >> shift_) + 1;
            ny_ = ((bounds_.y1 - 1 - bounds_.y0) >> shift_) + 1;
            if (nx_ <= (4 * n + 64) / ny_) break;
        }
        start_.assign((size_t)(nx_ * ny_ + 1), 0);
        for (i64 p : patches)
            each_bin(patch_rect(boxes, p), [&](i64 bin) { ++start_[(size_t)bin + 1]; });
        for (size_t bin = 1; bin < start_.size(); ++bin) start_[bin] += start_[bin - 1];
        members_.resize((size_t)start_.back());
        std::vector<i64> next(start_.begin(), start_.end() - 1);
        for (i64 p : patches)
            each_bin(patch_rect(boxes, p),
                     [&](i64 bin) { members_[(size_t)next[(size_t)bin]++] = p; });
    }

    // The patches that may overlap `box`, each once and in the order they were given.
    const std::vector<i64>& candidates(const Rect& box, std::vector<i64>& found) const {
        if (start_.empty()) return patches_;
        found.clear();
        Rect part;
        if (!overlap(box, bounds_, part)) return found;
        i64 bins = 0;
        each_bin(part, [&](i64 bin) {
            ++bins;
            found.insert(found.end(), members_.begin() + start_[(size_t)bin],
                         members_.begin() + start_[(size_t)bin + 1]);
        });
        if (bins > 1) {
            std::sort(found.begin(), found.end());
            found.erase(std::unique(found.begin(), found.end()), found.end());
        }
        return found;
    }

private:
    // Calls visit(bin) for the bins of a rectangle inside the bounds.
    template <typename Visit>
    void each_bin(const Rect& b, Visit&& visit) const {
        const i64 y0 = (b.y0 - bounds_.y0) >> shift_, y1 = (b.y1 - 1 - bounds_.y0) >> shift_;
        const i64 x1 = (b.x1 - 1 - bounds_.x0) >> shift_;
        for (i64 x = (b.x0 - bounds_.x0) >> shift_; x <= x1; ++x)
            for (i64 y = y0; y <= y1; ++y) visit(x * ny_ + y);
    }

    const std::vector<i64>& patches_;
    Rect bounds_{0, 0, 0, 0};
    i64 nx_ = 0, ny_ = 0;
    int shift_ = 0;
    std::vector<i64> start_, members_;
};

}  // namespace patchwork_bins

#endif  // PATCHWORK_KERNELS_PATCH_BINS_HPP
