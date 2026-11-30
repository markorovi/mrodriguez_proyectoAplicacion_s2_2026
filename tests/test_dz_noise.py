"""Depth component (dZ) of a tracked displacement: zero when the tracked points do not agree on it.

``suppress_noisy_dz`` sets dZ to zero when the median per-point dZ is smaller in magnitude than its
interquartile range (depth noise), and keeps a dZ the points agree on (real motion in depth).
"""

import numpy as np
import pytest
import torch

from config import CameraIntrinsics, ComparisonSettings, DevicePreference
from models import ChangeType, DepthMap, ImageData
from services.comparison import SpatialComparisonService
from services.comparison.spatial_comparison_service import _depth_shift_is_noise
from services.inference import DeviceManager
from tests.doubles import scene_depth
from utils.synthetic_scene import SyntheticSceneBuilder

INTRINSICS = CameraIntrinsics()
X, Y, SIDE, SHIFT = 250, 300, 90, 24


@pytest.fixture(scope="module")
def builder() -> SyntheticSceneBuilder:
    return SyntheticSceneBuilder(640, 480, seed=7)


def _service(**overrides) -> SpatialComparisonService:
    settings = ComparisonSettings(distance_scale_correction=1.0, **overrides)
    return SpatialComparisonService(settings, device_manager=DeviceManager(DevicePreference.AUTO))


def _move(builder, box_dz_m: float, noise_m: float):
    """A textured box that slides SHIFT px sideways; in "after" its depth changes by box_dz_m plus noise."""
    rng = np.random.default_rng(3)
    texture = rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)
    texture[..., 0] = np.maximum(texture[..., 0], 200)
    scene = builder.render([])
    before, after = scene.copy(), scene.copy()
    before[Y : Y + SIDE, X : X + SIDE] = texture
    after[Y : Y + SIDE, X + SHIFT : X + SHIFT + SIDE] = texture
    depth_before, depth_after = scene_depth(scene), scene_depth(scene)
    depth_before[Y : Y + SIDE, X : X + SIDE] -= 0.6
    noise = np.random.default_rng(11).normal(0.0, noise_m, size=(SIDE, SIDE)).astype(np.float32)
    depth_after[Y : Y + SIDE, X + SHIFT : X + SHIFT + SIDE] += -0.6 + box_dz_m + noise
    return before, after, depth_before, depth_after


def _displaced(builder, service, box_dz_m, noise_m):
    before, after, depth_before, depth_after = _move(builder, box_dz_m, noise_m)
    result = service.compare(
        ImageData(before, "before"),
        ImageData(after, "after"),
        DepthMap(values=depth_before, is_metric=True, model_name="test", device="CPU"),
        DepthMap(values=depth_after, is_metric=True, model_name="test", device="CPU"),
        INTRINSICS,
    )
    displaced = [obj for obj in result.objects if obj.change_type is ChangeType.DISPLACED]
    assert len(displaced) == 1
    return displaced[0]


def test_noise_rule_compares_the_median_with_the_interquartile_range():
    # Points that disagree: median 0.01, interquartile range 0.2 -> noise.
    assert _depth_shift_is_noise(torch.tensor([-0.2, -0.1, 0.01, 0.1, 0.2]))
    # Points that agree: median -0.1, interquartile range 0.01 -> real motion in depth.
    assert not _depth_shift_is_noise(torch.tensor([-0.11, -0.105, -0.1, -0.095, -0.09]))
    # A median equal to the interquartile range is not smaller than it: kept.
    assert not _depth_shift_is_noise(torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]))


def test_noisy_depth_shift_of_a_sideways_move_is_set_to_zero(builder):
    obj = _displaced(builder, _service(), box_dz_m=0.0, noise_m=0.03)

    assert obj.displacement.z == 0.0
    assert obj.position_after.z == obj.position_before.z
    expected_m = SHIFT * obj.position_before.z / INTRINSICS.fx
    assert obj.displacement.x == pytest.approx(expected_m, rel=0.2)


def test_coherent_depth_shift_is_kept(builder):
    # The box also comes 4 cm closer (under the 5 cm change threshold, so the detection is the same)
    # and every tracked point agrees on it.
    obj = _displaced(builder, _service(), box_dz_m=-0.04, noise_m=0.002)

    assert obj.displacement.z == pytest.approx(-0.04, abs=0.01)


def test_rule_turned_off_reports_the_median_depth_shift(builder):
    on = _displaced(builder, _service(), box_dz_m=0.0, noise_m=0.03)
    off = _displaced(builder, _service(suppress_noisy_dz=False), box_dz_m=0.0, noise_m=0.03)

    assert off.displacement.z != 0.0
    assert (off.displacement.x, off.displacement.y) == (on.displacement.x, on.displacement.y)
    assert off.position_before == on.position_before


def test_rule_is_on_by_default_and_documents_its_origin():
    field = ComparisonSettings.model_fields["suppress_noisy_dz"]
    assert ComparisonSettings().suppress_noisy_dz is True
    assert "interquartile range" in field.description and "series B" in field.description
