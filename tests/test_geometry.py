import numpy as np
import pytest

from electrodes_positions import coregistration
from electrodes_positions.utils import geometry


@pytest.mark.parametrize("module", [geometry, coregistration])
@pytest.mark.parametrize("target", ["x", "y", "z", [1., 2., 3.]])
@pytest.mark.parametrize("batched", [False, True])
def test_rotations_align_vectors_without_distortion(module, target, batched):
    direction = np.eye(3)["xyz".index(target)] if isinstance(target, str) else np.array(target)
    direction = direction / np.linalg.norm(direction)
    vectors = np.array([2 * direction, -3 * direction, [2., -1., 4.]])
    with np.errstate(divide="raise", invalid="raise"):
        if batched:
            rotations = module.create_rotation_matrices(vectors, target)
        else:
            rotations = np.array([module.create_rotation_matrix(v, target) for v in vectors])

    rotated = np.einsum("nij,nj->ni", rotations, vectors)
    expected = np.linalg.norm(vectors, axis=1)[:, None] * direction
    np.testing.assert_allclose(rotated, expected, atol=1e-7)
    np.testing.assert_allclose(
        rotations @ rotations.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), rotations.shape), atol=1e-12,
    )
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-12)
