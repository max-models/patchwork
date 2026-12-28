"""The NumPy version of the ``cg_update`` kernel, with its arguments explained."""


def cg_update(alpha, num_threads, direction, image, x, residual, square) -> None:
    """``x += alpha direction``, ``residual -= alpha image``, ``square[0] = residual^2``.

    The part of a step of conjugate gradients after the sums over the ranks have given
    ``alpha``; ``square`` is this rank's share of the next one. ``num_threads`` is not used
    here; the C++ version adds the square thread by thread, so its rounding depends on it.
    """
    x += alpha * direction
    residual -= alpha * image
    square[0] = residual @ residual
