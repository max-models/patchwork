// Which cells have a corner among some nodes: touching[cell] = any(nodes[corners[cell]]).
#include <cstdint>

extern "C" void cells_touching(const bool* nodes, const int64_t* nodes_shape,
                               const int32_t* corners, const int64_t* corners_shape,
                               bool* touching, const int64_t* touching_shape) {
    (void)nodes_shape;
    (void)touching_shape;
    const int64_t cells = corners_shape[0];
    const int64_t width = corners_shape[1];
    for (int64_t cell = 0; cell < cells; ++cell) {
        bool any = false;
        for (int64_t k = 0; k < width; ++k) any |= nodes[corners[cell * width + k]];
        touching[cell] = any;
    }
}
