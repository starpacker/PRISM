import numpy as np

from prism.v3 import t07_oriented_contacts as contact


def test_direction_separates_orientations_at_the_same_no_distance():
    aligned = np.array([[-.12, 0., 0.], [0., 0., 0.], [.32, 0., 0.], [.22, 0., 0.]])
    rotated = aligned.copy()
    rotated[3] = [.32, .1, 0.]
    frames = np.stack((aligned, rotated))
    distance, oriented = contact.measure(frames, [[0, 1, 2, 3]])
    np.testing.assert_array_equal(distance[0], distance[1])
    assert oriented[0] > oriented[1]
    rot, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    np.testing.assert_allclose(contact.measure(frames @ rot + 4., [[0, 1, 2, 3]]), (distance, oriented), atol=1e-13)


def test_exact_target_pack_and_two_auxiliary_scalars_fit_22_bytes():
    prefix = np.array([[0., 1 / 7., 2 / 7.], [1 / 7., 0., 1 / 7.]], dtype=np.float32)
    state = contact.pack_target(prefix, 7)
    np.testing.assert_array_equal(state, [[0, 1, 2], [1, 0, 1]])
    np.testing.assert_array_equal((state / 7).astype(np.float32), prefix)
    assert state.dtype == np.uint16
    assert state[0].nbytes + np.empty(2, dtype=np.float64).nbytes == 22
