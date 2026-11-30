"""Calibrate a camera with photos of a printed chessboard.

Usage:
    # 1. (Optional) take the photos with a connected camera, pressing Enter for each one
    python -m scripts.calibrate_camera FOLDER --capture 15 [--camera 0]

    # 2. Calibrate from the photos in FOLDER and save the profile in a settings file
    python -m scripts.calibrate_camera FOLDER [--columns 9] [--rows 6] [--square-mm 25]
                                              [--output settings.json]

    # 3. Full calibration report with quality controls and a camera profile
    python -m scripts.calibrate_camera FOLDER --informe CARPETA --square-mm 24 [--patron tres_tonos]
                                              [--perfil config/camera_profiles/PERFIL.json]

Use the resulting file with ``python -m ui settings.json``. Print a board of
10 x 7 squares (9 x 6 inner corners), stick it to something flat and measure
the side of one square. Take 15-20 photos with the same camera, resolution
and zoom used for the analysis, showing the whole board at different angles,
distances and positions (corners and edges of the frame included).

The full report (``--informe``) also accepts a three-tone board (dark squares
on a grid of light gray and white cells, ``--patron tres_tonos``) whose grid
size is found automatically; for a chessboard without ``--columns/--rows``
it tries board sizes. It sets aside one valid photo of every four (the 4th,
8th, ... by photo number) to validate, compares distortion models (none, k1,
k1+k2, k1+k2+k3), checks the stability leaving one photo out, the agreement
between the first photos and the rest, the coverage of the frame and the
focal length implied by each photo, and applies fixed quality controls. The
profile it writes is a settings file (``camera`` section) with the
calibration details under ``perfil``; it is only an explicit choice, never
applied by default.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from config.capture_settings import CaptureSettings
from config.image_settings import ImageSettings
from models.exceptions import CalibrationError, SceneDiffError
from services.capture.acquisition_service import ImageAcquisitionService
from services.capture.file_image_loader import FileImageLoader
from utils.camera_calibration import (
    MIN_VIEWS,
    CalibrationResult,
    board_points,
    calibrate_camera,
    find_chessboard_corners,
)
from utils.camera_model import horizontal_fov_deg
from utils.image_validator import ImageValidator

GOOD_RMS_PX = 0.5
DOUBTFUL_RMS_PX = 1.0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibración de la cámara con un tablero de ajedrez.")
    parser.add_argument("folder", type=Path, help="Carpeta con las fotos del tablero.")
    parser.add_argument("--columns", type=int, default=None, help="Esquinas internas por fila (por defecto 9).")
    parser.add_argument("--rows", type=int, default=None, help="Esquinas internas por columna (por defecto 6).")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Lado de un cuadro, en mm.")
    parser.add_argument("--output", type=Path, default=Path("settings.json"), help="Archivo de configuración.")
    parser.add_argument("--capture", type=int, default=0, metavar="N", help="Tomar N fotos con la cámara.")
    parser.add_argument("--camera", type=int, default=0, help="Número de la cámara para --capture.")
    parser.add_argument("--informe", type=Path, default=None, metavar="CARPETA",
                        help="Informe completo con controles de calidad (imágenes y JSON en CARPETA).")
    parser.add_argument("--patron", choices=["ajedrez", "tres_tonos"], default="ajedrez",
                        help="Tablero de ajedrez o de tres tonos (cuadros oscuros sobre una cuadrícula clara).")
    parser.add_argument("--perfil", type=Path, default=None, help="Con --informe: archivo de perfil de cámara (JSON).")
    args = parser.parse_args(argv)
    args.explicit_size = args.columns is not None or args.rows is not None
    args.columns = 9 if args.columns is None else args.columns
    args.rows = 6 if args.rows is None else args.rows
    return args


def capture_photos(folder: Path, count: int, camera_index: int) -> None:
    """Save ``count`` frames of the camera in ``folder``, one each time the user presses Enter."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    service = ImageAcquisitionService(capture_settings=CaptureSettings(camera_index=camera_index))
    print(f"Se tomarán {count} fotos con la cámara {camera_index}. Mueva el tablero entre una y otra.")
    for number in range(1, count + 1):
        input(f"[{number}/{count}] Coloque el tablero y pulse Enter...")
        image = service.from_camera().image
        path = folder / f"tablero_{number:02d}.png"
        Image.fromarray(image.pixels).save(path)
        print(f"    Guardada {path.name} ({image.width}x{image.height})")


def load_photos(folder: Path) -> list[tuple[str, np.ndarray]]:
    extensions = ImageSettings().allowed_extensions
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in extensions)
    validator = ImageValidator()
    return [(path.name, FileImageLoader(path, validator).acquire().pixels) for path in paths]


def save_profile(result: CalibrationResult, output: Path) -> None:
    """Write the calibrated intrinsics under ``"camera"``, keeping the rest of an existing settings file."""
    settings = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    k = result.intrinsics
    settings["camera"] = {
        "fx": round(k.fx, 2),
        "fy": round(k.fy, 2),
        "cx": round(k.cx, 2),
        "cy": round(k.cy, 2),
        "reference_width": k.reference_width,
        "reference_height": k.reference_height,
    }
    output.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_result(result: CalibrationResult) -> None:
    k = result.intrinsics
    print(f"Fotos usadas:        {len(result.used)}")
    if result.rejected:
        print(f"Sin tablero visible: {len(result.rejected)} ({', '.join(result.rejected)})")
    print(f"Resolución:          {k.reference_width}x{k.reference_height}")
    print(f"fx, fy:              {k.fx:.1f}, {k.fy:.1f} px")
    print(f"cx, cy:              {k.cx:.1f}, {k.cy:.1f} px")
    print(f"Campo de visión:     {horizontal_fov_deg(k):.1f}° horizontal")
    print(f"Distorsión:          {', '.join(f'{d:.3f}' for d in result.distortion)}")
    quality = (
        "buena" if result.rms_error_px < GOOD_RMS_PX
        else "aceptable" if result.rms_error_px < DOUBTFUL_RMS_PX
        else "dudosa: repita con fotos más nítidas y más ángulos"
    )
    print(f"Error de calibración: {result.rms_error_px:.3f} px ({quality})")


# ------------------------------------------------------------------ full report with quality controls

# Fixed quality controls (data/samples/README.md and the calibration rules of the project).
MIN_VALID_VIEWS = 20
MAX_RMS_PX = 1.0
MAX_VIEW_ERROR_PX = 2.0
MAX_VALIDATION_RATIO = 2.0  # validation RMS at most twice the calibration RMS
MAX_FOCAL_CHANGE = 0.03  # leave-one-out and between batches
VALIDATE_EVERY = 4
FIRST_BATCH = 9
COVERAGE_GRID = 5
MIN_BORDER_CELLS = 14  # of the 16 border cells of the 5 x 5 grid
MODEL_TOLERANCE = 0.02  # a simpler model "does not worsen" within 2 % of the best validation RMS
DISTORTION_MODELS = {
    "sin distorsión": cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3,
    "k1": cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3,
    "k1 k2": cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
    "k1 k2 k3": cv2.CALIB_ZERO_TANGENT_DIST,
}
_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)


@dataclass(frozen=True)
class BoardView:
    """Detected board of one photo: board points (mm, Z = 0) and their image points (px)."""

    name: str
    number: int
    object_points: np.ndarray
    image_points: np.ndarray


def photo_number(name: str) -> int:
    """Number in a photo name (``tablero12.jpg`` -> 12); photos without a number sort last."""
    digits = re.findall(r"\d+", Path(name).stem)
    return int(digits[-1]) if digits else sys.maxsize


def _dark_squares(gray: np.ndarray) -> list[np.ndarray]:
    """Dark convex quadrilaterals of similar area: the dark squares of a three-tone board."""
    block = int(max(gray.shape) * 0.06) | 1
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 12)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for contour in contours:
        if cv2.contourArea(contour) < 150:
            continue
        poly = cv2.approxPolyDP(contour, 0.06 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        points = poly.reshape(4, 2).astype(np.float64)
        sides = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        if sides.max() <= 3.0 * sides.min():
            quads.append(points)
    if not quads:
        return []
    areas = np.array([cv2.contourArea(q.astype(np.float32)) for q in quads])
    median = float(np.median(areas))
    return [q for q, a in zip(quads, areas) if 0.3 * median <= a <= 3.0 * median]


def find_three_tone_board(gray: np.ndarray, square_mm: float) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Board points and image points of a three-tone board, or ``None``.

    The dark squares sit on the cells ``(2i, 2j)`` of the board grid, so their
    corners are the vertices of the grid. The grid is grown from the dark
    square nearest to the middle, re-estimating a homography with every
    square assigned; a square is accepted only if its four corners land on
    the expected vertices. Corners are refined to sub-pixel precision.
    """
    quads = _dark_squares(gray)
    if len(quads) < 4:
        return None
    centers = np.array([q.mean(axis=0) for q in quads])
    seed = int(np.argmin(np.linalg.norm(centers - np.median(centers, axis=0), axis=1)))
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    homography, _ = cv2.findHomography(unit, quads[seed])
    assigned = {seed: (0, 0)}
    corners = {seed: unit.copy()}
    frontier = [seed]
    while frontier:
        current = frontier.pop(0)
        ci, cj = assigned[current]
        for di, dj in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            cell = (ci + di, cj + dj)
            if cell in assigned.values():
                continue
            here = cv2.perspectiveTransform(np.array([[[ci + 0.5, cj + 0.5]]]), homography)[0, 0]
            there = cv2.perspectiveTransform(np.array([[[cell[0] + 0.5, cell[1] + 0.5]]]), homography)[0, 0]
            distances = np.linalg.norm(centers - there, axis=1)
            nearest = int(np.argmin(distances))
            if nearest in assigned or distances[nearest] > 0.3 * np.linalg.norm(there - here):
                continue
            board = cv2.perspectiveTransform(quads[nearest].reshape(1, -1, 2), np.linalg.inv(homography))[0]
            lattice = np.rint(board)
            expected = {(cell[0] + a, cell[1] + b) for a in (0, 1) for b in (0, 1)}
            if np.abs(board - lattice).max() > 0.35 or {tuple(p) for p in lattice.astype(int)} != expected:
                continue
            assigned[nearest], corners[nearest] = cell, lattice
            src = np.concatenate([corners[k] for k in assigned])
            dst = np.concatenate([quads[k] for k in assigned])
            homography, _ = cv2.findHomography(src, dst)
            frontier.append(nearest)
    if len(assigned) < 4:
        return None
    lattice = np.concatenate([corners[k] for k in assigned])
    lattice -= lattice.min(axis=0)
    image = np.concatenate([quads[k] for k in assigned]).astype(np.float32).reshape(-1, 1, 2)
    side = float(np.median([np.linalg.norm(q[0] - q[1]) for q in quads]))
    window = max(3, int(side / 6))
    image = cv2.cornerSubPix(gray, image, (window, window), (-1, -1), _SUBPIX)
    objects = np.zeros((len(lattice), 3), np.float32)
    objects[:, :2] = lattice * square_mm
    return objects, image.reshape(-1, 2)


def find_any_chessboard(gray: np.ndarray, square_mm: float, sizes: Sequence[tuple[int, int]]):
    """First chessboard size of ``sizes`` found in ``gray`` (sub-pixel corners), or ``None``."""
    for size in sizes:
        corners = find_chessboard_corners(gray, size)
        if corners is not None:
            return board_points(size, square_mm), corners.reshape(-1, 2)
    return None


def detect_views(photos, square_mm: float, pattern: str, size=None) -> tuple[list[BoardView], list[str]]:
    """Boards of every photo. A three-tone board must show the most common number of squares (complete)."""
    found, missing = [], []
    sizes = [size] if size else [(c, r) for c in range(14, 3, -1) for r in range(min(c, 10), 2, -1)]
    for name, rgb in photos:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        if pattern == "tres_tonos":
            result = find_three_tone_board(gray, square_mm)
        else:
            result = find_any_chessboard(gray, square_mm, sizes)
        if result is None:
            missing.append(name)
        else:
            found.append(BoardView(name, photo_number(name), result[0], result[1]))
    if found:
        common = Counter(len(v.object_points) for v in found).most_common(1)[0][0]
        missing += [v.name for v in found if len(v.object_points) != common]
        found = [v for v in found if len(v.object_points) == common]
    return sorted(found, key=lambda v: v.number), missing


def split_views(views: Sequence[BoardView], every: int = VALIDATE_EVERY):
    """Fixed split: the 4th, 8th, ... valid photo (by number) validates; the rest calibrates."""
    ordered = sorted(views, key=lambda v: v.number)
    validation = [v for i, v in enumerate(ordered, start=1) if i % every == 0]
    calibration = [v for i, v in enumerate(ordered, start=1) if i % every != 0]
    return calibration, validation


def calibrate_views(views: Sequence[BoardView], size: tuple[int, int], flags: int):
    if len(views) < MIN_VIEWS:
        raise CalibrationError(
            f"Se necesitan al menos {MIN_VIEWS} fotos con el tablero para calibrar; hay {len(views)}."
        )
    objects = [v.object_points for v in views]
    images = [v.image_points.reshape(-1, 1, 2) for v in views]
    rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(objects, images, size, None, None, flags=flags)
    per_view = [_view_rms(v, matrix, dist, r, t) for v, r, t in zip(views, rvecs, tvecs)]
    return float(rms), matrix, dist.ravel(), per_view


def _view_rms(view: BoardView, matrix, dist, rvec, tvec) -> float:
    projected, _ = cv2.projectPoints(view.object_points, rvec, tvec, matrix, dist)
    return float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - view.image_points) ** 2, axis=1))))


def holdout_errors(views: Sequence[BoardView], matrix, dist) -> list[float]:
    """Reprojection RMS of photos not used to calibrate: only their board pose is estimated."""
    errors = []
    for view in views:
        ok, rvec, tvec = cv2.solvePnP(view.object_points, view.image_points, matrix, dist)
        errors.append(_view_rms(view, matrix, dist, rvec, tvec) if ok else float("inf"))
    return errors


def _rms(errors: Sequence[float], views: Sequence[BoardView]) -> float:
    """Pooled RMS of per-view RMS errors (weighted by the number of points)."""
    counts = [len(v.object_points) for v in views]
    return float(np.sqrt(sum(e * e * n for e, n in zip(errors, counts)) / sum(counts)))


def coverage(views: Sequence[BoardView], size: tuple[int, int], cells: int = COVERAGE_GRID) -> dict:
    """Cells of a ``cells x cells`` grid over the frame that hold at least one detected corner."""
    width, height = size
    grid = np.zeros((cells, cells), bool)
    for view in views:
        cols = np.clip((view.image_points[:, 0] / width * cells).astype(int), 0, cells - 1)
        rows = np.clip((view.image_points[:, 1] / height * cells).astype(int), 0, cells - 1)
        grid[rows, cols] = True
    last = cells - 1
    corner_cells = [(0, 0), (0, last), (last, 0), (last, last)]
    border = [(r, c) for r in range(cells) for c in range(cells) if r in (0, last) or c in (0, last)]
    corners_ok = all(grid[r, c] for r, c in corner_cells)
    border_hit = sum(bool(grid[r, c]) for r, c in border)
    return {"malla": grid.astype(int).tolist(), "esquinas_del_encuadre": corners_ok,
            "celdas_de_borde": f"{border_hit} de {len(border)}",
            "suficiente": corners_ok and border_hit >= min(MIN_BORDER_CELLS, len(border))}


def focal_per_view(views: Sequence[BoardView], size: tuple[int, int]) -> list[float]:
    """Focal length (px) implied by each photo alone: principal point at the center, no distortion."""
    flags = (cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_USE_INTRINSIC_GUESS)
    guess = np.array([[1000.0, 0, size[0] / 2], [0, 1000.0, size[1] / 2], [0, 0, 1]])
    focals = []
    for view in views:
        _, matrix, _, _, _ = cv2.calibrateCamera([view.object_points], [view.image_points.reshape(-1, 1, 2)],
                                                 size, guess.copy(), np.zeros(5), flags=flags)
        focals.append(float(matrix[0, 0]))
    return focals


def choose_model(results: dict[str, dict]) -> str:
    """Simplest model whose validation RMS is within MODEL_TOLERANCE of the best (ties: lower leave-one-out RMS)."""
    best = min(r["rms_validacion"] for r in results.values())
    for name in DISTORTION_MODELS:  # ordered from the simplest
        if results[name]["rms_validacion"] <= best * (1 + MODEL_TOLERANCE):
            return name
    return min(results, key=lambda n: results[n]["rms_validacion"])


def analyze(views: Sequence[BoardView], size: tuple[int, int], first_batch: int = FIRST_BATCH) -> dict:
    """Every measurement of the report and the verdict of each quality control."""
    calibration, validation = split_views(views)
    models = {}
    for name, flags in DISTORTION_MODELS.items():
        rms, matrix, dist, per_view = calibrate_views(calibration, size, flags)
        val = holdout_errors(validation, matrix, dist)
        loo = []
        for i in range(len(calibration)):
            rest = calibration[:i] + calibration[i + 1:]
            _, m_i, d_i, _ = calibrate_views(rest, size, flags)
            loo.append((float(m_i[0, 0]), float(m_i[1, 1]), holdout_errors([calibration[i]], m_i, d_i)[0]))
        models[name] = {"fx": float(matrix[0, 0]), "fy": float(matrix[1, 1]), "cx": float(matrix[0, 2]),
                        "cy": float(matrix[1, 2]), "distorsion": [float(x) for x in dist[:5]],
                        "rms_calibracion": rms, "rms_por_foto": dict(zip((v.name for v in calibration), per_view)),
                        "rms_validacion": _rms(val, validation) if validation else float("nan"),
                        "error_por_foto_validacion": dict(zip((v.name for v in validation), val)),
                        "rms_dejando_una_fuera": _rms([e for _, _, e in loo], calibration),
                        "fx_dejando_una_fuera": [a for a, _, _ in loo], "fy_dejando_una_fuera": [b for _, b, _ in loo]}
    chosen = choose_model(models)
    m = models[chosen]
    fx_change = max(abs(f - m["fx"]) / m["fx"] for f in m["fx_dejando_una_fuera"])
    fy_change = max(abs(f - m["fy"]) / m["fy"] for f in m["fy_dejando_una_fuera"])
    flags = DISTORTION_MODELS[chosen]
    batch_a = [v for v in views if v.number <= first_batch]
    batch_b = [v for v in views if v.number > first_batch]
    batches = {}
    for label, batch in (("primera", batch_a), ("segunda", batch_b)):
        try:
            _, mb, _, _ = calibrate_views(batch, size, flags)
            batches[label] = {"fotos": len(batch), "fx": float(mb[0, 0]), "fy": float(mb[1, 1])}
        except CalibrationError as error:
            batches[label] = {"fotos": len(batch), "error": str(error)}
    if all("fx" in b for b in batches.values()):
        a, b = batches["primera"], batches["segunda"]
        batch_diff = max(abs(a["fx"] - b["fx"]) / b["fx"], abs(a["fy"] - b["fy"]) / b["fy"])
    else:
        batch_diff = None
    cover = coverage(views, size)
    focals = focal_per_view(views, size)
    worst = max(m["rms_por_foto"].values())
    val_ok = m["rms_validacion"] <= MAX_RMS_PX and m["rms_validacion"] <= MAX_VALIDATION_RATIO * m["rms_calibracion"]
    corners_text = "sí" if cover["esquinas_del_encuadre"] else "no"
    controls = {
        "Q1 fotos con el tablero completo": (
            len(views) >= MIN_VALID_VIEWS, f"{len(views)} (mínimo {MIN_VALID_VIEWS})"),
        "Q2 RMS de calibración y error por foto": (
            m["rms_calibracion"] <= MAX_RMS_PX and worst <= MAX_VIEW_ERROR_PX,
            f"RMS {m['rms_calibracion']:.3f} px (máx. {MAX_RMS_PX}); "
            f"peor foto {worst:.3f} px (máx. {MAX_VIEW_ERROR_PX})"),
        "Q3 RMS de validación": (
            bool(validation) and val_ok,
            f"{m['rms_validacion']:.3f} px en {len(validation)} fotos "
            f"(máx. {MAX_RMS_PX} y {MAX_VALIDATION_RATIO:g} x calibración)"),
        "Q4 estabilidad dejando una fuera": (
            max(fx_change, fy_change) <= MAX_FOCAL_CHANGE,
            f"fx varía hasta {100 * fx_change:.2f} %, fy {100 * fy_change:.2f} % (máx. 3 %)"),
        "Q5 consistencia entre tandas": (
            batch_diff is not None and batch_diff <= MAX_FOCAL_CHANGE,
            "no calculable" if batch_diff is None else f"diferencia {100 * batch_diff:.2f} % (máx. 3 %)"),
        "Q6 cobertura del encuadre": (
            cover["suficiente"],
            f"esquinas del encuadre: {corners_text}; celdas de borde con esquinas: {cover['celdas_de_borde']} "
            f"(mín. {MIN_BORDER_CELLS})"),
    }
    return {"fotos_validas": len(views), "calibracion": [v.name for v in calibration],
            "validacion": [v.name for v in validation], "modelos": models, "modelo_elegido": chosen,
            "tandas": batches, "cobertura": cover, "focal_por_foto": dict(zip((v.name for v in views), focals)),
            "controles": {k: {"pasa": bool(ok), "detalle": text} for k, (ok, text) in controls.items()},
            "pasa": all(ok for ok, _ in controls.values())}


def draw_corners(rgb: np.ndarray, view: BoardView, path: Path) -> None:
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for x, y in view.image_points:
        cv2.circle(canvas, (int(round(x)), int(round(y))), 5, (0, 0, 255), 2)
    half = (canvas.shape[1] // 2, canvas.shape[0] // 2)
    cv2.imwrite(str(path), cv2.resize(canvas, half, interpolation=cv2.INTER_AREA))


def draw_residuals(
    views: Sequence[BoardView], size: tuple[int, int], model: dict, path: Path, gain: float = 40.0
) -> None:
    """Residual vectors (x ``gain``) of every corner over the frame, with the chosen model."""
    matrix = np.array([[model["fx"], 0, model["cx"]], [0, model["fy"], model["cy"]], [0, 0, 1]])
    dist = np.array(model["distorsion"])
    canvas = np.full((size[1] // 2, size[0] // 2, 3), 255, np.uint8)
    for view in views:
        ok, rvec, tvec = cv2.solvePnP(view.object_points, view.image_points, matrix, dist)
        projected, _ = cv2.projectPoints(view.object_points, rvec, tvec, matrix, dist)
        for p, q in zip(view.image_points, projected.reshape(-1, 2)):
            a = (int(p[0] / 2), int(p[1] / 2))
            b = (int((p[0] + gain * (q[0] - p[0])) / 2), int((p[1] + gain * (q[1] - p[1])) / 2))
            cv2.arrowedLine(canvas, a, b, (200, 0, 0), 1, tipLength=0.2)
    cv2.putText(canvas, f"residuos x{gain:g}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(str(path), canvas)


def write_profile(path: Path, report: dict, size: tuple[int, int], square_mm: float, pattern: str) -> None:
    """Settings file with the calibrated ``camera`` and the calibration details under ``perfil``."""
    m = report["modelos"][report["modelo_elegido"]]
    profile = {
        "camera": {"fx": round(m["fx"], 2), "fy": round(m["fy"], 2), "cx": round(m["cx"], 2),
                   "cy": round(m["cy"], 2), "reference_width": size[0], "reference_height": size[1]},
        "perfil": {"fecha": date.today().isoformat(), "resolucion": list(size), "patron": pattern,
                   "tamano_casilla_mm": square_mm, "fotos_validas": report["fotos_validas"],
                   "fotos_calibracion": len(report["calibracion"]), "fotos_validacion": len(report["validacion"]),
                   "modelo_distorsion": report["modelo_elegido"],
                   "distorsion_k1_k2_p1_p2_k3": [round(x, 6) for x in m["distorsion"]],
                   "rms_calibracion_px": round(m["rms_calibracion"], 4),
                   "rms_validacion_px": round(m["rms_validacion"], 4),
                   "controles_de_calidad": {k: v["pasa"] for k, v in report["controles"].items()}},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def format_report(report: dict) -> str:
    lines = [f"Fotos válidas: {report['fotos_validas']} ({len(report['calibracion'])} calibran, "
             f"{len(report['validacion'])} validan: {', '.join(report['validacion'])})", "", "Modelos de distorsión:"]
    for name, m in report["modelos"].items():
        radial = ", ".join(f"{x:.4f}" for x in m["distorsion"][:2] + m["distorsion"][4:5])
        lines.append(f"  {name:15} fx {m['fx']:8.1f} fy {m['fy']:8.1f} cx {m['cx']:7.1f} cy {m['cy']:6.1f}  "
                     f"RMS cal. {m['rms_calibracion']:.3f}  val. {m['rms_validacion']:.3f}  "
                     f"dejando una fuera {m['rms_dejando_una_fuera']:.3f} px  k = {radial}")
    chosen = report["modelos"][report["modelo_elegido"]]
    fov = math.degrees(2 * math.atan(report["resolucion"][0] / (2 * chosen["fx"])))
    focals = ", ".join(f"{Path(k).stem} {v:.0f}" for k, v in report["focal_por_foto"].items())
    grid = " | ".join("".join(str(c) for c in row) for row in report["cobertura"]["malla"])
    lines += [f"Modelo elegido: {report['modelo_elegido']}", f"Campo de visión horizontal: {fov:.1f}°",
              "Tandas: " + "; ".join(f"{k}: {v}" for k, v in report["tandas"].items()),
              f"Focal por foto (px): {focals}", f"Cobertura (malla 5 x 5, filas de arriba abajo): {grid}",
              "", "Controles de calidad:"]
    for name, c in report["controles"].items():
        lines.append(f"  [{'OK' if c['pasa'] else 'FALLO'}] {name}: {c['detalle']}")
    lines.append("PASA" if report["pasa"] else "NO PASA")
    return "\n".join(lines) + "\n"


def full_report(args: argparse.Namespace) -> int:
    photos = load_photos(args.folder)
    sizes = {(rgb.shape[1], rgb.shape[0]) for _, rgb in photos}
    counts = Counter((rgb.shape[1], rgb.shape[0]) for _, rgb in photos)
    size = counts.most_common(1)[0][0] if photos else None
    if size is None:
        print("No se recibieron fotos del tablero.")
        return 1
    excluded = [name for name, rgb in photos if (rgb.shape[1], rgb.shape[0]) != size]
    photos = [(n, rgb) for n, rgb in photos if n not in excluded]
    pattern_size = (args.columns, args.rows) if args.explicit_size else None
    views, missing = detect_views(photos, args.square_mm, args.patron, pattern_size)
    out = args.informe
    out.mkdir(parents=True, exist_ok=True)
    try:
        report = analyze(views, size)
    except CalibrationError as error:
        print(f"Error: {error}")
        return 1
    report.update({"resolucion": list(size), "otras_resoluciones": excluded, "sin_tablero_completo": missing,
                   "resoluciones_encontradas": sorted(sizes)})
    corners_dir = out / "esquinas"
    corners_dir.mkdir(exist_ok=True)
    by_name = dict(photos)
    for view in views:
        draw_corners(by_name[view.name], view, corners_dir / f"{Path(view.name).stem}_esquinas.jpg")
    draw_residuals(views, size, report["modelos"][report["modelo_elegido"]], out / "residuos.png")
    text = format_report(report)
    print(text, end="")
    (out / "informe_calibracion.txt").write_text(text, encoding="utf-8")
    (out / "informe_calibracion.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
    )
    if args.perfil is not None:
        write_profile(args.perfil, report, size, args.square_mm, args.patron)
        print(f"Perfil guardado en '{args.perfil}' (controles: {'PASA' if report['pasa'] else 'NO PASA'}).")
    return 0 if report["pasa"] else 3


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.informe is not None:
        return full_report(args)
    try:
        if args.capture > 0:
            capture_photos(args.folder, args.capture, args.camera)
        if not args.folder.is_dir():
            print(f"No existe la carpeta '{args.folder}'.")
            return 1
        photos = load_photos(args.folder)
        result = calibrate_camera(photos, (args.columns, args.rows), args.square_mm)
    except SceneDiffError as error:
        print(f"Error: {error}")
        return 1

    print_result(result)
    save_profile(result, args.output)
    print(f"Perfil guardado en '{args.output}'. Úselo con: python -m ui {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
