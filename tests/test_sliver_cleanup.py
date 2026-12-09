"""Sliver/needle cleanup must collapse scratch spikes without blunting real sharp corners."""
import math

import numpy as np

import scan2dxf


def has_point(P, p, tol=1e-6):
    return bool(np.any(np.all(np.abs(np.asarray(P) - np.asarray(p)) <= tol, axis=1)))


def test_narrow_spike_is_collapsed():
    # a 0.45 mm wide, 4.10 mm deep needle on an otherwise straight wall
    P = np.array([[-10.0, 0.0], [0.0, 0.0], [0.0, -4.1], [0.45, 0.0], [10.0, 0.0], [10.0, 5.0], [-10.0, 5.0]])
    Q, removed = scan2dxf.sliver_clean(P)

    assert removed == 1
    assert len(Q) == len(P) - 2
    assert not np.any(np.hypot(Q[:, 0], Q[:, 1] + 4.1) < 0.05)   # tip gone
    assert has_point(Q, [10.0, 0.0])                             # wall on both sides kept
    assert has_point(Q, [-10.0, 0.0])


def test_sharp_35_degree_corner_is_not_blunted():
    # 35-degree apex at (0, 15.85); intermediate points keep the polygon above the 6-vertex minimum
    T = np.array([[-5.0, 0.0], [5.0, 0.0], [3.75, 3.96], [2.5, 7.925],
                  [0.0, 15.85], [-2.5, 7.925], [-3.75, 3.96]])
    a = T[3] - T[4]
    b = T[5] - T[4]
    tip_angle = math.degrees(math.acos(float(a @ b / (np.hypot(*a) * np.hypot(*b)))))
    assert 34.0 < tip_angle < 36.0

    R, removed = scan2dxf.sliver_clean(T)

    assert removed == 0
    assert len(R) == len(T)
    assert has_point(R, [0.0, 15.85])
    for p in T:
        assert has_point(R, p)
