// The CUDA version of the flat_rows kernel: one thread per written point, the copies first.
//
// No point is written twice, and none that is written is read, so the threads need no order.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

extern "C" __global__ void flat_rows(
    CArray1D<double> result,
    CArray1D<double> source,
    CArray1D<int> copy_from,
    CArray1D<int> copy_to,
    CArray1D<int> target,
    CArray2D<int> samples,
    CArray2D<double> weights
) {
    const long long copies = copy_from.shape[0];
    CUNUMPY_THREAD_1D(point, copies + target.shape[0]);
    if (point < copies) {
        result(copy_to(point)) = result(copy_from(point));
        return;
    }
    const long long row = point - copies;
    const long long weight_row = weights.shape[0] == 1 ? 0 : row;
    double total = 0.0;
    for (int k = 0; k < samples.shape[1]; ++k)
        total += source(samples(row, k)) * weights(weight_row, k);
    result(target(row)) = total;
}
