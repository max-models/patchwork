"""Reference signature of ``jacobian_solve``; the C++ path is used when available."""


def jacobian_solve(
    jacobian: "float[:,:,:,:]",  # noqa: F821 -- a Pyccel type
    determinant: "float[:,:]",
    components: "float[:,:,:]",
    result: "float[:,:,:]",
) -> None:
    """Solve ``J result = components`` at every point of the flattened grid."""
    raise NotImplementedError("the compiled jacobian_solve kernel is unavailable")
