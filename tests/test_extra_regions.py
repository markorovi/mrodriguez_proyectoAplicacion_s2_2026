"""Removals and additions that are not objects: surface bands and remainders of a divided region.

A thin, elongated band that the view where the object should be visible
names like the surface around it (the edge of a bed seen at a slightly
different place) is discarded, also when the band is too thin for its own
class to be named and its dominant class is that surface. A compact object, or a thin one of another
class, keeps its report. The rest of a region divided among objects that is
still alone at the end joins the only piece cut from that region; a rest that
is another object with its own partner is left alone.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from config import CameraIntrinsics, ComparisonSettings, DevicePreference
from models import BoundingBox, ChangeType, DepthMap, ImageData, Point3D, SegmentationMask
from services.comparison import SpatialComparisonService
from services.comparison.spatial_comparison_service import _Candidate, _Region
from services.inference import DeviceManager
from tests.doubles import BOX_ID, FAKE_ID2LABEL, WALL_ID

INTRINSICS = CameraIntrinsics()
H, W = 480, 640
BED_ID = 7
ID2LABEL = {**FAKE_ID2LABEL, BED_ID: "bed"}
WALL, BED, RED = (200, 200, 200), (40, 120, 200), (200, 40, 40)
WALL_M, BED_M = 3.0, 2.4
BED_ROWS = slice(250, 450)


def _view(bed_cols, extras=(), labels=()):
    """Image, depth and segmentation of a wall with a bed and optional ``(rows, cols, color, depth, class)`` items.

    ``labels`` are extra ``(rows, cols, class)`` areas of the segmentation only (a class that bleeds past
    the object's pixels).
    """
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = WALL
    depth = np.full((H, W), WALL_M, np.float32)
    ids = np.full((H, W), WALL_ID, np.int32)
    rgb[BED_ROWS, bed_cols], depth[BED_ROWS, bed_cols], ids[BED_ROWS, bed_cols] = BED, BED_M, BED_ID
    for rows, cols, color, metres, class_id in extras:
        rgb[rows, cols], depth[rows, cols], ids[rows, cols] = color, metres, class_id
    for rows, cols, class_id in labels:
        ids[rows, cols] = class_id
    mask = SegmentationMask(ids, ID2LABEL, "fake", "CPU", ignored_class_ids=frozenset({WALL_ID}))
    return rgb, depth, mask


def _compare(before, after, **overrides):
    (rgb_b, depth_b, seg_b), (rgb_a, depth_a, seg_a) = before, after
    service = SpatialComparisonService(
        ComparisonSettings(**overrides), device_manager=DeviceManager(DevicePreference.AUTO)
    )
    return service.compare(
        ImageData(rgb_b, "before"), ImageData(rgb_a, "after"),
        DepthMap(values=depth_b, is_metric=True, model_name="test", device="CPU"),
        DepthMap(values=depth_a, is_metric=True, model_name="test", device="CPU"),
        INTRINSICS, segmentation_before=seg_b, segmentation_after=seg_a,
    ).objects


def _types(objects):
    return [obj.change_type for obj in objects]


# --- Surface bands --------------------------------------------------------------


def test_thin_band_named_like_the_surface_around_it_is_not_reported():
    # The bed's edge seen 12 px further left: a 12 x 200 px band that "before" names "bed", with bed around it.
    before = _view(slice(100, 560))
    after = _view(slice(100, 548))

    assert _compare(before, after) == ()
    assert _types(_compare(before, after, drop_surface_bands=False)) == [ChangeType.REMOVED]


def test_compact_object_named_like_its_surroundings_is_still_reported():
    # A removed 60 x 60 box on the wall whose class bleeds 10 px past its pixels: the ring around its
    # footprint sees only "box" (the wall is structural), so it is named like its surroundings, but it is
    # not a thin band.
    box = (slice(100, 160), slice(300, 360), RED, 2.6, BOX_ID)
    before = _view(slice(100, 560), [box], labels=[(slice(90, 170), slice(290, 370), BOX_ID)])
    after = _view(slice(100, 560))

    objects = _compare(before, after)
    assert _types(objects) == [ChangeType.REMOVED]
    assert objects[0].label.name == "caja"
    # Only the band shape keeps it: once any shape counts as a band, the surface rule discards it.
    assert _compare(before, after, surface_band_max_width=100.0, surface_band_min_elongation=1.0) == ()


def test_thin_object_of_another_class_than_its_surroundings_is_reported():
    # A thin red stick (12 x 160 px, class "box") lying on the bed is taken away.
    before = _view(slice(100, 560), [(slice(280, 440), slice(300, 312), RED, BED_M - 0.1, BOX_ID)])
    after = _view(slice(100, 560))

    assert _types(_compare(before, after)) == [ChangeType.REMOVED]


def test_thin_band_whose_own_class_is_too_thin_to_be_named_is_not_reported():
    # The bed's edge seen 12 px further left, but the band mixes bed with the wall behind it: only 2 of its
    # 12 columns are labelled bed, too little to name it. Its dominant object class is still the bed around it.
    before = _view(slice(100, 560), labels=[(BED_ROWS, slice(550, 560), WALL_ID)])
    after = _view(slice(100, 548))

    assert _compare(before, after) == ()
    assert _types(_compare(before, after, surface_band_unidentified_inside=False)) == [ChangeType.REMOVED]


def test_thin_object_of_another_class_too_thin_to_be_named_is_still_reported():
    # A thin stick taken away from the bed whose class (box) covers only 2 of its 12 columns.
    stick = (slice(280, 440), slice(300, 312), RED, BED_M - 0.1, BOX_ID)
    before = _view(slice(100, 560), [stick], labels=[(slice(280, 440), slice(302, 312), WALL_ID)])
    after = _view(slice(100, 560))

    assert _types(_compare(before, after)) == [ChangeType.REMOVED]


def test_surface_band_settings_are_validated():
    settings = ComparisonSettings()
    assert settings.surface_band_unidentified_inside is True
    assert settings.drop_surface_bands is True and settings.absorb_split_remainders is True
    assert settings.surface_band_max_width == 2.0 and settings.surface_band_min_elongation == 2.0
    with pytest.raises(ValidationError):
        ComparisonSettings(surface_band_max_width=0.0)
    with pytest.raises(ValidationError):
        ComparisonSettings(surface_band_min_elongation=0.5)


# --- Remainders of a divided region -----------------------------------------------


def _region(*boxes) -> _Region:
    mask = np.zeros((H, W), bool)
    for x, y, w, h in boxes:
        mask[y : y + h, x : x + w] = True
    ys, xs = np.nonzero(mask)
    bbox = BoundingBox(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    return _Region(mask=mask, bbox=bbox, area=int(mask.sum()), mean_change_m=0.3, centroid=Point3D(0.0, 0.0, 2.0))


@pytest.fixture
def service() -> SpatialComparisonService:
    return SpatialComparisonService(ComparisonSettings(), device_manager=DeviceManager(DevicePreference.AUTO))


def test_lone_remainder_joins_the_only_piece_of_its_region(service):
    divided = _region((100, 100, 120, 80))  # a vacated region divided by _split_shared
    piece, rest = _region((150, 100, 70, 80)), _region((100, 100, 50, 80))
    displaced = _Candidate(ChangeType.DISPLACED, [piece], [_region((400, 100, 70, 80))])
    lone = _Candidate(ChangeType.REMOVED, before=[rest])

    result = service._absorb_unpaired_remainders([displaced, lone], [(rest, True)], [displaced], [divided])
    assert result == [displaced]
    assert displaced.before == [piece, rest]


def test_remainder_paired_with_its_own_partner_is_left_alone(service):
    # As in a pair with a mug placed on a box: the rest is another object that moved and found its partner.
    divided = _region((100, 100, 120, 80))
    piece, rest = _region((150, 100, 70, 80)), _region((100, 100, 50, 80))
    displaced = _Candidate(ChangeType.DISPLACED, [piece], [_region((400, 100, 70, 80))])
    other = _Candidate(ChangeType.DISPLACED, [rest], [_region((400, 300, 50, 80))])

    result = service._absorb_unpaired_remainders([displaced, other], [(rest, True)], [displaced], [divided])
    assert result == [displaced, other]
    assert displaced.before == [piece] and other.before == [rest]


def test_lone_remainder_of_a_region_cut_into_two_pieces_is_kept(service):
    divided = _region((100, 100, 180, 80))
    first, second, rest = _region((100, 100, 60, 80)), _region((220, 100, 60, 80)), _region((160, 100, 60, 80))
    one = _Candidate(ChangeType.DISPLACED, [first], [_region((400, 100, 60, 80))])
    two = _Candidate(ChangeType.DISPLACED, [second], [_region((400, 300, 60, 80))])
    lone = _Candidate(ChangeType.REMOVED, before=[rest])

    result = service._absorb_unpaired_remainders([one, two, lone], [(rest, True)], [one, two], [divided])
    assert result == [one, two, lone]
