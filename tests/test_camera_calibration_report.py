"""Full calibration report (scripts.calibrate_camera --informe) with synthetic three-tone boards.

The boards are rendered by projecting a known camera, so the recovered parameters can be checked
exactly; no real photo and no GPU are used.
"""

import cv2
import numpy as np
import pytest

from models import CalibrationError
from scripts import calibrate_camera as cli

WIDTH, HEIGHT = 960, 540
SQUARE_MM = 24.0
TRUE_K = np.array([[760.0, 0, 485.0], [0, 760.0, 265.0], [0, 0, 1]])
PX_PER_MM = 3
CELLS_X, CELLS_Y = 11, 7  # dark squares on the even cells: 6 x 4 of them


def _texture() -> np.ndarray:
    """Three-tone board: gray stripes on white paper; dark where two stripes cross."""
    s = int(SQUARE_MM * PX_PER_MM)
    margin = s
    texture = np.full((CELLS_Y * s + 2 * margin, CELLS_X * s + 2 * margin), 235, np.uint8)
    for row in range(CELLS_Y):
        for col in range(CELLS_X):
            stripes = (row % 2 == 0) + (col % 2 == 0)
            value = {0: 235, 1: 175, 2: 45}[stripes]
            texture[margin + row * s: margin + (row + 1) * s, margin + col * s: margin + (col + 1) * s] = value
    return texture, margin


def _render(rotation_deg, translation_mm) -> np.ndarray:
    texture, margin = _texture()
    rotation, _ = cv2.Rodrigues(np.radians(np.array(rotation_deg, float)))
    to_board = np.array([[1 / PX_PER_MM, 0, -margin / PX_PER_MM], [0, 1 / PX_PER_MM, -margin / PX_PER_MM], [0, 0, 1]])
    homography = TRUE_K @ np.column_stack([rotation[:, 0], rotation[:, 1], translation_mm]) @ to_board
    gray = cv2.warpPerspective(texture, homography, (WIDTH, HEIGHT), flags=cv2.INTER_AREA, borderValue=60)
    return np.dstack([gray] * 3)


def _poses(count):
    """Board poses spread over the frame: rotations in degrees and translations in mm."""
    rng = np.random.default_rng(4)
    poses = []
    for _ in range(count):
        rot = rng.uniform(-25, 25, 3) * np.array([1, 1, 0.3])
        tx, ty = rng.uniform(-260, 0, 2)
        poses.append((tuple(rot), (tx, 0.8 * ty, rng.uniform(650, 850))))
    return poses


def _views(count):
    photos = [(f"tablero{i + 1}.png", _render(r, t)) for i, (r, t) in enumerate(_poses(count))]
    return cli.detect_views(photos, SQUARE_MM, "tres_tonos")


@pytest.fixture(scope="module")
def views():
    found, missing = _views(24)
    assert not missing
    return found


def test_three_tone_board_is_found_with_every_corner(views):
    assert len(views) == 24
    assert {len(v.object_points) for v in views} == {6 * 4 * 4}
    # Corners lie on the vertices of the 24 mm grid.
    assert np.allclose(np.mod(views[0].object_points[:, :2], SQUARE_MM), 0)


def test_calibration_recovers_the_known_camera(views):
    report = cli.analyze(views, (WIDTH, HEIGHT), first_batch=9)
    m = report["modelos"]["sin distorsión"]
    assert m["fx"] == pytest.approx(TRUE_K[0, 0], rel=0.01)
    assert m["fy"] == pytest.approx(TRUE_K[1, 1], rel=0.01)
    assert m["cx"] == pytest.approx(TRUE_K[0, 2], abs=8) and m["cy"] == pytest.approx(TRUE_K[1, 2], abs=8)
    assert m["rms_calibracion"] < 0.5 and m["rms_validacion"] < 0.5
    # Fixed split: one photo of every four validates.
    assert report["validacion"] == ["tablero4.png", "tablero8.png", "tablero12.png", "tablero16.png",
                                    "tablero20.png", "tablero24.png"]
    assert report["modelo_elegido"] == "sin distorsión"  # no lens distortion was rendered
    assert report["controles"]["Q4 estabilidad dejando una fuera"]["pasa"]


def test_too_few_photos_do_not_pass_and_too_few_to_calibrate_raise(views):
    report = cli.analyze(views[:12], (WIDTH, HEIGHT), first_batch=6)
    assert not report["controles"]["Q1 fotos con el tablero completo"]["pasa"]
    assert not report["pasa"]
    with pytest.raises(CalibrationError, match="al menos"):
        cli.calibrate_views(views[:3], (WIDTH, HEIGHT), cli.DISTORTION_MODELS["k1"])


def test_boards_only_in_the_middle_of_the_frame_fail_the_coverage_control():
    middle = [cli.BoardView(v.name, v.number, v.object_points, (v.image_points - [WIDTH / 2, HEIGHT / 2]) * 0.3
                            + [WIDTH / 2, HEIGHT / 2]) for v in _views(8)[0]]
    cover = cli.coverage(middle, (WIDTH, HEIGHT))
    assert not cover["esquinas_del_encuadre"] and not cover["suficiente"]


def test_the_simplest_model_within_tolerance_is_chosen():
    results = {"sin distorsión": {"rms_validacion": 1.01}, "k1": {"rms_validacion": 0.80},
               "k1 k2": {"rms_validacion": 0.79}, "k1 k2 k3": {"rms_validacion": 0.795}}
    assert cli.choose_model(results) == "k1"
    results["sin distorsión"]["rms_validacion"] = 0.80
    assert cli.choose_model(results) == "sin distorsión"


def test_photos_are_ordered_by_their_number():
    assert [cli.photo_number(n) for n in ("tablero2.jpg", "tablero10.jpg", "x.jpg")] == [2, 10, cli.sys.maxsize]
