# exception hierarchy of the package
# kept free of third party imports so that `from electrodes_positions import ...`
# does not pull in trimesh/pyvista just to catch an error


class ElectrodePlacementError(Exception):
    # base class of every error raised by this package
    # catch this to handle any package failure without catching unrelated errors
    pass


class PathNotFoundError(ElectrodePlacementError):
    # raised when a path along the mesh cannot be isolated,
    # e.g. the plane/mesh intersection does not yield a single start or end point
    pass


class MeshGeometryError(ElectrodePlacementError):
    # raised when a geometric invariant on the mesh does not hold,
    # e.g. a rotation that should align two points fails to do so
    pass


class ConvergenceError(ElectrodePlacementError):
    # raised when an iterative procedure does not converge to an acceptable result
    pass


class CoregistrationError(ElectrodePlacementError):
    # raised when the coregistration optimization terminates unsuccessfully
    pass
