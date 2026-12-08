from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from electrodes_positions.montages import length_percentiles
from electrodes_positions import montages


@pytest.mark.parametrize("percentile", [-1, 0, 100, 101, np.nan, np.inf, -np.inf])
def test_length_percentiles_rejects_invalid_values(percentile):
    path = np.array([[0., 0, 0], [10, 0, 0]])
    with pytest.raises(ValueError, match="finite values strictly"):
        length_percentiles([50, percentile], path, np.array([0]))


def test_length_percentiles_interpolates_and_tracks_faces():
    path = np.array([[0., 0, 0], [4, 0, 0], [4, 6, 0]])
    points, faces = length_percentiles([20, 70], path, np.array([3, 8]))
    np.testing.assert_allclose(points, [[2, 0, 0], [4, 3, 0]])
    np.testing.assert_array_equal(faces, [3, 8])


def test_custom_subdivision_two_is_nested_in_standard():
    mesh_path = (
        Path(__file__).resolve().parents[1]
        / "electrodes_positions/examples/outer_skin.stl"
    )
    mesh = trimesh.load(mesh_path)
    # Manually selected, mesh-projected RPA, LPA, NAS, IN from the example notebook.
    landmarks = [
        [68.39643860, -4.20798540, -31.72146225],
        [-80.22709656, -4.98303986, -20.71247101],
        [-5.07416534, 80.92662048, -2.06933212],
        [4.56930161, -101.98337555, -8.66051769],
    ]
    landmark_distances, fiducials = cKDTree(mesh.vertices).query(landmarks)
    np.testing.assert_allclose(landmark_distances, 0, atol=1e-6)
    standard = montages.create_standard_montage(
        mesh.vertices.copy(), mesh.faces.copy(), fiducials, system="10-5-full",
    )
    custom, = montages.create_custom_montage(
        mesh.vertices.copy(), mesh.faces.copy(), fiducials,
        subdivisions=2, return_landmarks=False,
    )
    standard_positions = np.array(list(standard.values()))
    assert standard_positions.shape == (345, 3)
    assert custom.shape == (329, 3)
    distances, indices = cKDTree(standard_positions).query(custom)
    np.testing.assert_allclose(distances, 0, atol=1e-3)  # 1 micrometre in this mm mesh.
    assert len(np.unique(indices)) == len(custom)
