import numpy as np
import pytest

from electrodes_positions.montages import length_percentiles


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
