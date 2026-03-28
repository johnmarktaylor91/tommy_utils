"""Tests for geodesic distance functions in tommy_utils.fmri.atlas.

These tests require gdist to be installed:
    pip install gdist
"""

import pytest
import numpy as np

gdist = pytest.importorskip("gdist", reason="gdist not installed")


def test_dist_calc_small_mesh():
    """_dist_calc returns correct distances on a minimal triangulated mesh."""
    from tommy_utils.fmri.atlas import _dist_calc

    # Flat equilateral triangle grid (4 vertices, 2 triangles)
    # Vertex layout:
    #  0 -- 1
    #  |  / |
    #  2 -- 3
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ], dtype=np.float64)
    triangles = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    cortex = np.array([0, 1, 2, 3], dtype=np.int32)
    source = np.array([0], dtype=np.int32)

    dist = _dist_calc((vertices, triangles), cortex, source)

    assert dist.shape == (4,)
    assert dist[0] == pytest.approx(0.0, abs=1e-6)   # source = 0
    assert dist[1] == pytest.approx(1.0, abs=1e-4)   # 1 unit away
    assert dist[2] == pytest.approx(1.0, abs=1e-4)   # 1 unit away


def test_dist_calc_medial_wall_excluded():
    """Medial wall vertices (not in cortex) receive 0.0 in the output."""
    from tommy_utils.fmri.atlas import _dist_calc

    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [5.0, 5.0, 5.0],   # medial wall vertex — far away, excluded
    ], dtype=np.float64)
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    cortex = np.array([0, 1, 2], dtype=np.int32)   # vertex 3 excluded
    source = np.array([0], dtype=np.int32)

    dist = _dist_calc((vertices, triangles), cortex, source)

    assert dist.shape == (4,)
    assert dist[3] == 0.0   # medial wall vertex gets 0.0
