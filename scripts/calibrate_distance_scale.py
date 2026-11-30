"""Estimate an empirical scale factor for the measured displacement distances (reports only).

Usage:
    python -m scripts.calibrate_distance_scale --report RUTA.txt [--json RUTA.json]

Reads every pair of ``data/samples/real_pairs.json`` that belongs to a
calibration set (``"set"``: a series or batch of photos) and has a distance
measured by hand (see :mod:`tests.real_pairs`), analyzes it with the real
pipeline and compares the calculated distance with the reference. The
calculation always uses the uncorrected distances: the analysis runs with
``distance_scale_correction = 1.0`` whatever the settings say, so factors
never accumulate.

The factor is the median of ``reference / calculated`` over the measured
pairs. Each set is validated with the factor calibrated on the other sets
(leave one set out), with and without correction. The verdict is
"APLICAR" only when all of these hold (fixed before looking at any result):

1. at least two sets have measured reference pairs;
2. in the validation of each set, the MAPE with the factor of the other sets
   is lower than without correction;
3. no pair within the agreed margin (15 %) without correction leaves it,
   neither in the validation by set nor with the combined factor.

Otherwise it says "NO APLICAR" and which criterion failed. The script never
changes the settings: it writes a report (console and file) with the tables
and the proposed value. The measured object of a pair is its only
DESPLAZAMIENTO (or the only one named ``distance_label``); a pair with none or
several is reported and left out, never guessed.

The margin is fixed: it is agreed with the counterpart and is not a tuning
target. Run it without network access (``HF_HUB_OFFLINE=1``,
``TRANSFORMERS_OFFLINE=1``); nothing is written next to the photos.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional, Sequence

from config.paths import SAMPLES_DIR
from config.settings import AppSettings
from controllers.pipeline_controller import PipelineController
from models.comparison_report import ChangeType
from tests.real_pairs import ReferencePair, reference_pairs, unassigned_reference_names

MARGIN_PCT = 15.0  # agreed with the counterpart: a fixed acceptance criterion, never a tuning target
TREND_MIN_ABS_R = 0.5
TREND_MAX_P = 0.05
_PERMUTATIONS = 2000

MEASURED = "medido"
NO_MEASUREMENT = "sin medición"
AMBIGUOUS = "ambiguo"


class CalibrationError(Exception):
    """The reference pairs do not allow the calculation."""


@dataclass(frozen=True)
class PairMeasurement:
    """Reference and uncorrected calculated distance (cm) of one pair, with the object's depth (m)."""

    name: str
    set_name: str
    reference_cm: float
    measured_cm: Optional[float]
    depth_m: Optional[float] = None
    status: str = MEASURED
    candidates: tuple[str, ...] = ()
    intrinsics_source: Optional[str] = None
    focal_length_px: Optional[float] = None
    direction: Optional[str] = None

    @property
    def ratio(self) -> float:
        return self.reference_cm / self.measured_cm

    def error_pct(self, factor: float = 1.0) -> float:
        return 100.0 * (factor * self.measured_cm - self.reference_cm) / self.reference_cm

    def error_cm(self, factor: float = 1.0) -> float:
        return factor * self.measured_cm - self.reference_cm


@dataclass(frozen=True)
class Dispersion:
    """Spread of the ratios ``reference / calculated``."""

    n: int
    median: float
    q1: float
    q3: float
    minimum: float
    maximum: float
    mad: float
    stdev: float


@dataclass(frozen=True)
class Metrics:
    n: int
    mape_pct: float
    max_abs_pct: float
    max_abs_cm: float
    bias_cm: float
    bias_pct: float
    mae_cm: float
    inside_margin: int


@dataclass(frozen=True)
class SetValidation:
    """A set validated with the factor calibrated on the other sets."""

    set_name: str
    factor: float
    without: Metrics
    with_factor: Metrics
    left_margin: tuple[str, ...]


@dataclass(frozen=True)
class Trend:
    """Correlation (Pearson r and permutation p) of the error with depth and with the reference distance."""

    group: str
    n: int
    r_pct_depth: Optional[float]
    p_pct_depth: Optional[float]
    r_pct_reference: Optional[float]
    p_pct_reference: Optional[float]
    r_cm_depth_before: Optional[float]
    r_cm_depth_after: Optional[float]
    r_cm_reference_before: Optional[float]
    r_cm_reference_after: Optional[float]

    @property
    def clear(self) -> list[str]:
        """Variables the relative error still follows clearly (|r| and p beyond the fixed limits)."""
        found = []
        for name, r, p in (("profundidad Z", self.r_pct_depth, self.p_pct_depth),
                           ("magnitud del desplazamiento", self.r_pct_reference, self.p_pct_reference)):
            if r is not None and p is not None and abs(r) >= TREND_MIN_ABS_R and p < TREND_MAX_P:
                found.append(name)
        return found


@dataclass(frozen=True)
class Decision:
    apply: bool
    factor: Optional[float]
    failed: tuple[str, ...]


@dataclass
class Calibration:
    measurements: list[PairMeasurement]
    factor: Optional[float] = None
    dispersion: Optional[Dispersion] = None
    per_set: dict[str, Dispersion] = field(default_factory=dict)
    validations: list[SetValidation] = field(default_factory=list)
    trends: list[Trend] = field(default_factory=list)
    decision: Optional[Decision] = None
    unused: tuple[str, ...] = ()
    day: str = ""


# ------------------------------------------------------------------ calculation (no photos, no GPU)


def measured(measurements: Sequence[PairMeasurement]) -> list[PairMeasurement]:
    return [m for m in measurements if m.status == MEASURED and m.measured_cm is not None and m.measured_cm > 0]


def group_by_set(measurements: Sequence[PairMeasurement]) -> dict[str, list[PairMeasurement]]:
    """Measurements by set, in order of first appearance."""
    groups: dict[str, list[PairMeasurement]] = {}
    for m in measurements:
        groups.setdefault(m.set_name, []).append(m)
    return groups


def scale_factor(measurements: Sequence[PairMeasurement]) -> float:
    """Median of ``reference / calculated`` over the measured pairs."""
    usable = measured(measurements)
    if not usable:
        raise CalibrationError("No hay pares medidos con distancia de referencia.")
    return statistics.median(m.ratio for m in usable)


def dispersion(measurements: Sequence[PairMeasurement]) -> Dispersion:
    ratios = sorted(m.ratio for m in measured(measurements))
    if not ratios:
        raise CalibrationError("No hay pares medidos con distancia de referencia.")
    median = statistics.median(ratios)
    if len(ratios) >= 2:
        q1, _, q3 = statistics.quantiles(ratios, n=4, method="inclusive")
    else:
        q1 = q3 = ratios[0]
    return Dispersion(
        n=len(ratios), median=median, q1=q1, q3=q3, minimum=ratios[0], maximum=ratios[-1],
        mad=statistics.median(abs(r - median) for r in ratios),
        stdev=statistics.stdev(ratios) if len(ratios) >= 2 else 0.0,
    )


def metrics(measurements: Sequence[PairMeasurement], factor: float = 1.0) -> Metrics:
    usable = measured(measurements)
    if not usable:
        raise CalibrationError("No hay pares medidos con distancia de referencia.")
    pct = [m.error_pct(factor) for m in usable]
    cm = [m.error_cm(factor) for m in usable]
    return Metrics(
        n=len(usable), mape_pct=statistics.fmean(abs(e) for e in pct), max_abs_pct=max(abs(e) for e in pct),
        max_abs_cm=max(abs(e) for e in cm), bias_cm=statistics.fmean(cm), bias_pct=statistics.fmean(pct),
        mae_cm=statistics.fmean(abs(e) for e in cm), inside_margin=sum(abs(e) <= MARGIN_PCT for e in pct),
    )


def left_margin(measurements: Sequence[PairMeasurement], factor: float) -> tuple[str, ...]:
    """Pairs inside the margin without correction that the factor takes out of it."""
    return tuple(
        m.name for m in measured(measurements)
        if abs(m.error_pct()) <= MARGIN_PCT and abs(m.error_pct(factor)) > MARGIN_PCT
    )


def leave_one_set_out(measurements: Sequence[PairMeasurement]) -> list[SetValidation]:
    """Each set validated with the factor of the other sets (only when the others have measured pairs)."""
    groups = group_by_set(measured(measurements))
    validations = []
    for name, own in groups.items():
        others = [m for other, items in groups.items() if other != name for m in items]
        if not others:
            continue
        factor = scale_factor(others)
        validations.append(SetValidation(name, factor, metrics(own), metrics(own, factor), left_margin(own, factor)))
    return validations


def pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def permutation_p(x: Sequence[float], y: Sequence[float], permutations: int = _PERMUTATIONS) -> Optional[float]:
    """Two-sided p of |r| under random reorderings of ``y`` (fixed seed: the result is reproducible)."""
    observed = pearson(x, y)
    if observed is None:
        return None
    rng = random.Random(0)
    shuffled = list(y)
    hits = 0
    for _ in range(permutations):
        rng.shuffle(shuffled)
        r = pearson(x, shuffled)
        if r is not None and abs(r) >= abs(observed) - 1e-12:
            hits += 1
    return (hits + 1) / (permutations + 1)


def trend(group: str, measurements: Sequence[PairMeasurement], factor: float) -> Trend:
    """Relation of the error with Z and with the reference distance, before and after ``factor``.

    The relative error after a single factor is ``factor * (1 + e) - 1``, a
    linear function of the relative error before it, so its correlation
    with any variable does not change: a trend in the relative error is
    exactly what one factor cannot remove. The absolute error does change.
    """
    usable = [m for m in measured(measurements) if m.depth_m is not None]
    depth = [m.depth_m for m in usable]
    reference = [m.reference_cm for m in usable]
    pct = [m.error_pct() for m in usable]
    return Trend(
        group=group, n=len(usable),
        r_pct_depth=pearson(depth, pct), p_pct_depth=permutation_p(depth, pct),
        r_pct_reference=pearson(reference, pct), p_pct_reference=permutation_p(reference, pct),
        r_cm_depth_before=pearson(depth, [m.error_cm() for m in usable]),
        r_cm_depth_after=pearson(depth, [m.error_cm(factor) for m in usable]),
        r_cm_reference_before=pearson(reference, [m.error_cm() for m in usable]),
        r_cm_reference_after=pearson(reference, [m.error_cm(factor) for m in usable]),
    )


def decide(measurements: Sequence[PairMeasurement]) -> Decision:
    """The application criterion of the module docstring; every failed criterion is listed."""
    usable = measured(measurements)
    groups = group_by_set(usable)
    failed = []
    if len(groups) < 2:
        failed.append(f"1: hay {len(groups)} conjunto(s) con pares medidos; se necesitan al menos 2.")
        return Decision(False, scale_factor(usable) if usable else None, tuple(failed))
    factor = scale_factor(usable)
    validations = leave_one_set_out(usable)
    worse = [v.set_name for v in validations if not v.with_factor.mape_pct < v.without.mape_pct]
    if worse:
        failed.append("2: el MAPE no mejora al validar en: " + ", ".join(worse) + ".")
    out = [name for v in validations for name in v.left_margin] + list(left_margin(usable, factor))
    if out:
        failed.append(f"3: salen del margen de {MARGIN_PCT:g} %: " + ", ".join(sorted(set(out))) + ".")
    return Decision(not failed, factor, tuple(failed))


def calibrate(measurements: Sequence[PairMeasurement], unused: Sequence[str] = (), day: str = "") -> Calibration:
    result = Calibration(list(measurements), unused=tuple(unused), day=day)
    usable = measured(measurements)
    if not usable:
        result.decision = Decision(False, None, ("1: no hay pares medidos con distancia de referencia.",))
        return result
    result.factor = scale_factor(usable)
    result.dispersion = dispersion(usable)
    result.per_set = {name: dispersion(items) for name, items in group_by_set(usable).items()}
    result.validations = leave_one_set_out(usable)
    result.trends = [trend("combinado", usable, result.factor)] + [
        trend(name, items, result.factor) for name, items in group_by_set(usable).items()
    ]
    result.decision = decide(usable)
    return result


# ------------------------------------------------------------------ measurement (real pipeline)


def uncorrected(settings: AppSettings) -> AppSettings:
    """``settings`` with the distance scale correction set to 1.0, so the distances are the raw ones."""
    comparison = settings.comparison.model_copy(update={"distance_scale_correction": 1.0})
    return settings.model_copy(update={"comparison": comparison})


def measure_pair(controller: PipelineController, pair: ReferencePair, loaded: dict) -> PairMeasurement:
    for path in (pair.before, pair.after):
        if path not in loaded:
            loaded[path] = controller.acquisition.from_file(path)
    report = controller.analyze(loaded[pair.before], loaded[pair.after])
    displaced = [
        obj for obj in report.objects_of(ChangeType.DISPLACED)
        if pair.distance_label is None or obj.label.name == pair.distance_label
    ]
    source = report.intrinsics_source.value if report.intrinsics_source is not None else None
    common = dict(name=pair.name, set_name=pair.set_name, reference_cm=pair.distance_cm,
                  intrinsics_source=source, focal_length_px=report.focal_length_px, direction=pair.direction)
    if len(displaced) != 1:
        status = NO_MEASUREMENT if not displaced else AMBIGUOUS
        candidates = tuple(f"{obj.label.name} {obj.distance_cm:.1f} cm" for obj in displaced)
        return PairMeasurement(measured_cm=None, status=status, candidates=candidates, **common)
    obj = displaced[0]
    return PairMeasurement(measured_cm=obj.distance_cm, depth_m=obj.position_before.z, **common)


def run(controller: PipelineController, pairs: Sequence[ReferencePair]) -> list[PairMeasurement]:
    loaded: dict = {}
    return [measure_pair(controller, pair, loaded) for pair in pairs]


# ------------------------------------------------------------------ output


def _num(value: Optional[float], digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _metrics_line(label: str, m: Metrics) -> str:
    return (f"  {label:<14} MAPE {m.mape_pct:6.2f} %  máx {m.max_abs_pct:5.1f} % ({m.max_abs_cm:.2f} cm)  "
            f"sesgo {m.bias_cm:+.2f} cm ({m.bias_pct:+.2f} %)  MAE {m.mae_cm:.2f} cm  "
            f"dentro del {MARGIN_PCT:g} %: {m.inside_margin}/{m.n}")


def format_report(result: Calibration) -> str:
    lines = [f"Calibración empírica de la escala de distancia ({result.day})",
             f"Margen de error acordado (fijo): {MARGIN_PCT:g} %. Distancias calculadas SIN corregir (factor 1.0).", ""]
    factor = result.factor
    lines.append(f"{'conjunto':<8} {'par':<14} {'ref cm':>7} {'calc cm':>8} {'ref/calc':>8} {'Z m':>6} "
                 f"{'error %':>8} {'con factor %':>13}  estado")
    for m in result.measurements:
        ok = m.status == MEASURED and m.measured_cm is not None
        lines.append(
            f"{m.set_name:<8} {m.name:<14} {m.reference_cm:7.2f} {_num(m.measured_cm):>8} "
            f"{_num(m.ratio if ok else None, 4):>8} {_num(m.depth_m, 3):>6} "
            f"{_num(m.error_pct() if ok else None, 1):>8} {_num(m.error_pct(factor) if ok and factor else None, 1):>13}"
            f"  {m.status}{'' if not m.candidates else ' (' + '; '.join(m.candidates) + ')'}"
        )
    cameras = sorted({
        (m.set_name, m.intrinsics_source, None if m.focal_length_px is None else round(m.focal_length_px, 1))
        for m in result.measurements
    })
    lines += ["", "Cámara usada por conjunto (fuente de los parámetros, fx px): "
              + "; ".join(f"{s}: {src} {fx}" for s, src, fx in cameras)]
    if result.unused:
        lines.append(
            "Pares con distancia de referencia sin conjunto (no se usan para calibrar): " + ", ".join(result.unused)
        )
    if factor is None:
        lines += ["", "NO APLICAR", *[f"  criterio {text}" for text in result.decision.failed]]
        return "\n".join(lines) + "\n"

    d = result.dispersion
    lines += ["", f"Factor combinado (mediana de ref/calc, {d.n} pares): {factor:.4f}",
              f"  dispersión: Q1 {d.q1:.4f}  Q3 {d.q3:.4f}  mín {d.minimum:.4f}  máx {d.maximum:.4f}  "
              f"MAD {d.mad:.4f}  desv. estándar {d.stdev:.4f}"]
    for name, s in result.per_set.items():
        lines.append(f"  conjunto {name}: mediana {s.median:.4f} ({s.n} pares)  Q1 {s.q1:.4f}  Q3 {s.q3:.4f}  "
                     f"mín {s.minimum:.4f}  máx {s.maximum:.4f}")
    usable = measured(result.measurements)
    groups = group_by_set(usable)
    lines += ["", f"Error por conjunto, sin factor y con el factor combinado {factor:.4f}:"]
    for name, items in list(groups.items()) + [("combinado", usable)]:
        lines.append(f" {name}")
        lines.append(_metrics_line("sin factor", metrics(items)))
        lines.append(_metrics_line("con factor", metrics(items, factor)))
    by_direction: dict[str, list[PairMeasurement]] = {}
    for m in usable:
        by_direction.setdefault(m.direction or "no_declarada", []).append(m)
    lines += ["", "Por dirección declarada del movimiento (informativo: no interviene en la decisión):"]
    for direction, items in by_direction.items():
        sets = ", ".join(dict.fromkeys(m.set_name for m in items))
        lines.append(f" {direction} ({sets}): mediana ref/calc {statistics.median(m.ratio for m in items):.4f}")
        lines.append(_metrics_line("sin factor", metrics(items)))
        lines.append(_metrics_line("con factor", metrics(items, factor)))
    lines += ["", "Validación por conjunto dejado fuera (factor calibrado con los demás conjuntos):"]
    for v in result.validations:
        lines.append(f" {v.set_name} validado con factor {v.factor:.4f}")
        lines.append(_metrics_line("sin factor", v.without))
        lines.append(_metrics_line("con factor", v.with_factor))
        if v.left_margin:
            lines.append("  salen del margen: " + ", ".join(v.left_margin))
    lines += ["", "Estructura del sesgo (r de Pearson; p por permutación). El error relativo tras un factor único "
                  "es una función lineal del de antes: su correlación no cambia.",
              f"  tendencia clara si |r| >= {TREND_MIN_ABS_R:g} y p < {TREND_MAX_P:g}"]
    for t in result.trends:
        lines.append(
            f" {t.group} ({t.n} pares): error % ~ Z r={_num(t.r_pct_depth, 3)} p={_num(t.p_pct_depth, 3)}; "
            f"error % ~ magnitud r={_num(t.r_pct_reference, 3)} p={_num(t.p_pct_reference, 3)}; "
            f"error cm ~ Z r={_num(t.r_cm_depth_before, 3)} -> {_num(t.r_cm_depth_after, 3)}; "
            f"error cm ~ magnitud r={_num(t.r_cm_reference_before, 3)} -> {_num(t.r_cm_reference_after, 3)}"
        )
        if t.clear:
            lines.append(f"  [AVISO] queda una tendencia clara con {', '.join(t.clear)}: un factor único no basta.")
    decision = result.decision
    lines += ["", "APLICAR" if decision.apply else "NO APLICAR"]
    if decision.apply:
        lines.append(f"  valor propuesto: distance_scale_correction = {factor:.4f} (calculado el {result.day}, "
                     f"{d.n} pares de {len(groups)} conjuntos)")
    for text in decision.failed:
        lines.append(f"  criterio {text}")
    lines.append("El script no modifica la configuración.")
    return "\n".join(lines) + "\n"


def to_json(result: Calibration) -> dict:
    return {
        "fecha": result.day, "margen_pct": MARGIN_PCT, "factor": result.factor,
        "decision": None if result.decision is None else asdict(result.decision),
        "dispersion": None if result.dispersion is None else asdict(result.dispersion),
        "por_conjunto": {k: asdict(v) for k, v in result.per_set.items()},
        "validacion": [asdict(v) for v in result.validations],
        "tendencias": [asdict(t) | {"clara": t.clear} for t in result.trends],
        "pares": [asdict(m) for m in result.measurements], "sin_conjunto": list(result.unused),
    }


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula un factor empírico de escala de la distancia (solo informa)."
    )
    parser.add_argument("--report", type=Path, required=True, help="Informe de texto, fuera de data/samples.")
    parser.add_argument("--json", type=Path, default=None, help="Resultados en JSON, fuera de data/samples.")
    parser.add_argument("--folder", type=Path, default=SAMPLES_DIR, help="Carpeta con las fotos y real_pairs.json.")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str], controller_factory: Callable[[], PipelineController] | None = None) -> int:
    args = parse_args(argv)
    for path in (args.report, args.json):
        if path is not None and _inside(path, SAMPLES_DIR):
            print("Los archivos de salida no pueden quedar dentro de data/samples.", file=sys.stderr)
            return 2
    pairs = reference_pairs(args.folder)
    if not pairs:
        print("real_pairs.json no tiene pares con conjunto y distancia de referencia.", file=sys.stderr)
        return 1
    factory = controller_factory or (lambda: PipelineController(uncorrected(AppSettings())))
    with factory() as controller:
        measurements = run(controller, pairs)
    result = calibrate(measurements, unassigned_reference_names(args.folder), date.today().isoformat())
    text = format_report(result)
    print(text, end="")
    args.report.write_text(text, encoding="utf-8")
    if args.json is not None:
        args.json.write_text(json.dumps(to_json(result), indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
