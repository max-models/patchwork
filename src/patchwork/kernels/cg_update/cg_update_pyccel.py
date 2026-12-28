"""The signature of the ``cg_update`` kernel, which has no Pyccel version."""


def cg_update(
    alpha: float,
    num_threads: int,
    direction: "float[:]",
    image: "float[:]",
    x: "float[:]",
    residual: "float[:]",
    square: "float[:]",
) -> None:
    """``x += alpha direction``, ``residual -= alpha image``, ``square[0] = residual^2``."""
    raise NotImplementedError("cg_update has C++ and NumPy versions only")
