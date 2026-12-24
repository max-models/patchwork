"""Weighted row sums of a flat array: ``result[i] = sum_k source[samples[i, k]] * weights[i, k]``."""


def row_sum(
    source: "float[:]",
    samples: "int[:,:]",
    weights: "float[:,:]",
    result: "float[:]",
) -> None:
    """Write the weighted sum of the sampled values of ``source`` to ``result``."""
    width = samples.shape[1]
    for row in range(result.shape[0]):
        total = 0.0
        for k in range(width):
            total += source[samples[row, k]] * weights[row, k]
        result[row] = total
