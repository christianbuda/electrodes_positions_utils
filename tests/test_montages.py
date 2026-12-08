import numpy as np
import pytest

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


def test_standard_lower_offsets_use_full_upper_arc(monkeypatch):
    upper = np.array([[0., 0, 0], [60, 0, 0], [100, 0, 0]])
    lower = np.array([[0., 0, 0], [200, 0, 0]])
    lower_percentiles = []

    class LowerOffsetsReached(Exception):
        pass

    def get_path(*args, **kwargs):
        path = lower if kwargs.get("lower", False) else upper
        return path, np.zeros(len(path) - 1, dtype=int)

    def insert(vertices, faces, points, point_faces):
        indices = np.arange(len(vertices), len(vertices) + len(points))
        return np.concatenate([vertices, points]), faces, indices

    def sample(percentiles, path, path_faces):
        if path is lower:
            lower_percentiles.extend(percentiles)
            raise LowerOffsetsReached
        return length_percentiles(percentiles, path, path_faces)

    monkeypatch.setattr(montages, "find_Cz", lambda *a, **k: (upper[1], 0))
    monkeypatch.setattr(montages, "get_upper_path", get_path)
    monkeypatch.setattr(montages, "add_points", insert)
    monkeypatch.setattr(montages, "length_percentiles", sample)
    # Unequal halves ensure the offset cannot accidentally use one hemisphere.
    monkeypatch.setattr(
        montages, "halve_path",
        lambda point, path, faces, half: (
            (path[:2], faces[:1]) if half == "first" else (path[1:], faces[1:])
        ),
    )
    with pytest.raises(LowerOffsetsReached):
        montages.create_standard_montage(
            np.zeros((4, 3)), np.array([[0, 1, 2]]), [0, 1, 2, 3],
        )

    # 10 units along a 200-unit lower arc correspond to 5%, not 2%.
    np.testing.assert_allclose(lower_percentiles, [5, 2.5, 97.5, 95])
