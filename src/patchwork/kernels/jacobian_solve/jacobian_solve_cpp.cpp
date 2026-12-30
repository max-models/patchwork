// Solve J result = components at many points: the logical vector of a physical field.
//
// jacobian is (d, d, m, q), determinant (m, q), components and result (d, m, q), d = 1, 2, 3.
#include <cstdint>

extern "C" void jacobian_solve(
    const double* jacobian, const int64_t* jacobian_shape,
    const double* determinant, const int64_t* determinant_shape,
    const double* components, const int64_t* components_shape,
    double* result, const int64_t* result_shape) {
    (void)components_shape;
    (void)result_shape;
    const int64_t d = jacobian_shape[0];
    const int64_t points = determinant_shape[0] * determinant_shape[1];
    if (d == 1) {
        for (int64_t p = 0; p < points; ++p) {
            result[p] = components[p] / determinant[p];
        }
    } else if (d == 2) {
        const double* j00 = jacobian;
        const double* j01 = jacobian + points;
        const double* j10 = jacobian + 2 * points;
        const double* j11 = jacobian + 3 * points;
        const double* first = components;
        const double* second = components + points;
        double* out0 = result;
        double* out1 = result + points;
        for (int64_t p = 0; p < points; ++p) {
            const double det = determinant[p];
            out0[p] = (j11[p] * first[p] - j01[p] * second[p]) / det;
            out1[p] = (j00[p] * second[p] - j10[p] * first[p]) / det;
        }
    } else {
        const double* j00 = jacobian;
        const double* j01 = jacobian + points;
        const double* j02 = jacobian + 2 * points;
        const double* j10 = jacobian + 3 * points;
        const double* j11 = jacobian + 4 * points;
        const double* j12 = jacobian + 5 * points;
        const double* j20 = jacobian + 6 * points;
        const double* j21 = jacobian + 7 * points;
        const double* j22 = jacobian + 8 * points;
        const double* first = components;
        const double* second = components + points;
        const double* third = components + 2 * points;
        double* out0 = result;
        double* out1 = result + points;
        double* out2 = result + 2 * points;
        for (int64_t p = 0; p < points; ++p) {
            const double inverse = 1.0 / determinant[p];
            const double a = j00[p], b = j01[p], c = j02[p];
            const double d = j10[p], e = j11[p], f = j12[p];
            const double g = j20[p], h = j21[p], i = j22[p];
            const double u = first[p], v = second[p], w = third[p];
            out0[p] = ((e * i - f * h) * u + (c * h - b * i) * v + (b * f - c * e) * w)
                      * inverse;
            out1[p] = ((f * g - d * i) * u + (a * i - c * g) * v + (c * d - a * f) * w)
                      * inverse;
            out2[p] = ((d * h - e * g) * u + (b * g - a * h) * v + (a * e - b * d) * w)
                      * inverse;
        }
    }
}
