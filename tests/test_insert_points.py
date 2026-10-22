import numpy as np
from mesh_poisson_disk_sampling import FaceTracker

from electrodes_positions.utils.insert_points import add_points


def test_face_tracker_preserves_ancestry_across_insertions():
    vertices = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2]])
    vertices, faces, indices, tracker = add_points(
        vertices, faces, np.array([[0.25, 0.25, 0]]), np.array([0]),
        return_face_tracker=True,
    )
    assert isinstance(tracker, FaceTracker)
    np.testing.assert_allclose(vertices[indices], [[0.25, 0.25, 0]])
    np.testing.assert_array_equal(tracker.find_faces(np.arange(len(faces))), [0, 0, 0])

    point = vertices[faces[1]].mean(axis=0, keepdims=True)
    vertices, faces, indices, reused_tracker = add_points(
        vertices, faces, point, np.array([1]),
        return_face_tracker=True, face_tracker=tracker,
    )
    assert reused_tracker is tracker
    np.testing.assert_allclose(vertices[indices], point)
    np.testing.assert_array_equal(tracker.find_faces(np.arange(len(faces))), np.zeros(5, dtype=int))


def test_default_insertion_return_format():
    vertices = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2]])
    result = add_points(vertices, faces, np.array([[0.25, 0.25, 0]]), np.array([0]))
    assert len(result) == 3
    new_vertices, new_faces, indices = result
    assert new_faces.shape == (3, 3)
    np.testing.assert_allclose(new_vertices[indices], [[0.25, 0.25, 0]])
