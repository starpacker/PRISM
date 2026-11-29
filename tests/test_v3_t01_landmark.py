import numpy as np

from prism.v3.t01_landmark import choose_landmarks, triangle_coordinates, triangle_lengths


def test_triangle_coordinates_round_trip_and_stay_on_physical_support():
    sides = np.array([[4.0, 3.0, 5.0], [2.0, 1.5, 1.5], [3.0, 2.0, 1.0]])
    observed = triangle_coordinates(sides)
    np.testing.assert_allclose(observed, [[4.0, 1.0, 0.25], [2.0, 0.5, 0.5], [3.0, 0.0, 2./3]])
    reconstructed = triangle_lengths(observed)
    np.testing.assert_allclose(reconstructed, sides)
    a, b, c = np.moveaxis(triangle_lengths([[2.0, .1, .99], [4.0, 3., .01]]), -1, 0)
    assert np.all((np.abs(b-c) <= a) & (a <= b+c))


def test_landmark_keeps_endpoints_and_changes_only_auxiliary_support():
    xyz = np.column_stack((np.arange(25, dtype=float), np.zeros((25, 2))))
    original, control = choose_landmarks(xyz, (2, 22), separation=3)
    assert original == 12
    assert control == 9
    assert abs(original-control) >= 3
    assert original not in (2, 22) and control not in (2, 22)
