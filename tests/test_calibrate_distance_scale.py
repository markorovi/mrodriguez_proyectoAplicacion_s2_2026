"""Calculation of the empirical distance scale factor, with synthetic measurements (no photos, no models)."""

import json
from types import SimpleNamespace

import pytest

from config import AppSettings, ComparisonSettings
from models import ChangedObject, ChangeType, Point3D, SemanticLabel
from scripts.calibrate_distance_scale import (
    AMBIGUOUS,
    MARGIN_PCT,
    MEASURED,
    NO_MEASUREMENT,
    PairMeasurement,
    calibrate,
    decide,
    format_report,
    group_by_set,
    leave_one_set_out,
    main,
    measure_pair,
    scale_factor,
    trend,
    uncorrected,
)
from tests.real_pairs import ReferencePair, reference_pairs, unassigned_reference_names


def _m(name, set_name, reference, measured, depth=2.0, status=MEASURED):
    return PairMeasurement(name, set_name, reference, measured, depth, status)


def _biased(set_name, ratio, references, depth=2.0):
    """Pairs whose calculated distance is the reference divided by ``ratio`` (a pure scale error)."""
    return [_m(f"{set_name}{i}", set_name, ref, ref / ratio, depth) for i, ref in enumerate(references)]


def test_factor_is_the_median_of_reference_over_calculated():
    odd = [_m("a", "s", 10.0, 10.0), _m("b", "s", 10.0, 8.0), _m("c", "s", 10.0, 5.0)]
    assert scale_factor(odd) == pytest.approx(1.25)
    even = odd + [_m("d", "s", 10.0, 4.0)]
    assert scale_factor(even) == pytest.approx((1.25 + 2.0) / 2)


def test_pairs_without_a_measurement_do_not_enter_the_factor():
    pairs = [_m("a", "s", 10.0, 8.0), _m("b", "s", 10.0, None, status=NO_MEASUREMENT),
             _m("c", "s", 10.0, None, status=AMBIGUOUS)]
    assert scale_factor(pairs) == pytest.approx(1.25)


def test_measurements_are_grouped_by_set_in_order_of_appearance():
    pairs = [_m("a", "pos", 1, 1), _m("b", "cajas", 1, 1), _m("c", "pos", 1, 1)]
    groups = group_by_set(pairs)
    assert list(groups) == ["pos", "cajas"]
    assert [m.name for m in groups["pos"]] == ["a", "c"]


def test_each_set_is_validated_with_the_factor_of_the_other_sets():
    pairs = _biased("pos", 1.10, [20, 40, 60]) + _biased("cajas", 1.20, [14, 14, 14])
    validations = {v.set_name: v for v in leave_one_set_out(pairs)}
    assert validations["pos"].factor == pytest.approx(1.20)
    assert validations["cajas"].factor == pytest.approx(1.10)
    assert validations["cajas"].with_factor.mape_pct < validations["cajas"].without.mape_pct


def test_a_scale_error_shared_by_two_sets_is_applied():
    pairs = _biased("pos", 1.10, [20, 40, 60, 80]) + _biased("cajas", 1.12, [14, 14, 14])
    decision = decide(pairs)
    assert decision.apply and decision.failed == ()
    assert decision.factor == pytest.approx(1.10)


def test_a_single_set_is_never_applied():
    decision = decide(_biased("pos", 1.10, [20, 40, 60]))
    assert not decision.apply
    assert decision.failed[0].startswith("1:")


def test_a_set_whose_error_grows_with_the_factor_blocks_it():
    # One set underestimates, the other overestimates: the factor of each one worsens the other.
    pairs = _biased("pos", 1.10, [20, 40, 60]) + _biased("cajas", 0.90, [14, 14, 14])
    decision = decide(pairs)
    assert not decision.apply
    assert any(text.startswith("2:") for text in decision.failed)


def test_a_pair_taken_out_of_the_margin_blocks_the_factor():
    # Every pair of the sets underestimates by 10 %, except one already 10 % too long: the factor
    # brings the others in but pushes that one beyond the margin.
    pairs = _biased("pos", 1.10, [20, 40, 60, 80]) + _biased("cajas", 1.10, [14, 14])
    pairs.append(_m("largo", "cajas", 14.0, 14.0 * 1.10))
    decision = decide(pairs)
    assert abs(pairs[-1].error_pct()) <= MARGIN_PCT
    assert not decision.apply
    assert any(text.startswith("3:") and "largo" in text for text in decision.failed)


def test_a_relative_error_that_follows_depth_is_reported_as_a_trend_one_factor_cannot_remove():
    # The calculated distance shrinks with depth: the relative error follows Z.
    pairs = [_m(f"p{i}", "s", 20.0, 20.0 * (1.0 - 0.1 * i), depth=1.0 + i) for i in range(8)]
    factor = scale_factor(pairs)
    found = trend("s", pairs, factor)
    assert found.r_pct_depth == pytest.approx(-1.0)
    assert found.clear == ["profundidad Z"]
    assert trend("s", _biased("s", 1.1, [14, 20, 30, 45, 60, 70]), 1.1).clear == []


def test_report_names_the_verdict_and_the_failed_criterion():
    text = format_report(calibrate(_biased("pos", 1.10, [20, 40, 60]), day="2026-01-01"))
    assert "NO APLICAR" in text and "criterio 1:" in text and "2026-01-01" in text
    text = format_report(calibrate(_biased("pos", 1.10, [20, 40]) + _biased("cajas", 1.10, [14, 14])))
    assert "\nAPLICAR" in text and "distance_scale_correction = 1.1000" in text
    # The declared direction of the movement is reported apart and never enters the decision.
    assert "Por dirección declarada" in text and " no_declarada (pos, cajas)" in text


# --- reading the reference pairs ------------------------------------------------------------


@pytest.fixture
def samples(tmp_path):
    (tmp_path / "series" / "pos").mkdir(parents=True)
    for name in ("series/pos/pos1.jpg", "series/pos/pos2.jpg", "series/pos/pos3.jpg", "caja1.jpg", "caja2.jpg",
                 "real_before_2.jpg", "real_after_2.jpg"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "real_pairs.json").write_text(json.dumps({
        "real_2": {"changes": ["DESPLAZAMIENTO"], "distance_cm": 5.6},
        "pos": {"set": "pos", "direction": "no_declarada",
                "series": {"prefix": "pos", "folder": "series/pos", "count": 3, "step_cm": 10.0, "pairs": "all"}},
        "caja1_caja2": {"before": "caja1.jpg", "after": "caja2.jpg", "set": "cajas", "direction": "lateral",
                        "distance_cm": 14.0},
    }), encoding="utf-8")
    return tmp_path


def test_reference_pairs_are_read_by_set_with_the_series_expanded(samples):
    pairs = reference_pairs(samples)
    assert [(p.name, p.set_name, p.distance_cm) for p in pairs] == [
        ("pos1->pos2", "pos", 10.0), ("pos1->pos3", "pos", 20.0), ("pos2->pos3", "pos", 10.0),
        ("caja1_caja2", "cajas", 14.0),
    ]
    assert (pairs[1].before.name, pairs[1].after.name) == ("pos1.jpg", "pos3.jpg")
    assert pairs[1].before.parent.name == "pos"
    assert [p.direction for p in pairs] == ["no_declarada"] * 3 + ["lateral"]
    # A set that mixes directions, or an unknown direction, is an error.
    raw = json.loads((samples / "real_pairs.json").read_text(encoding="utf-8"))
    raw["caja2_caja3"] = {"before": "caja1.jpg", "after": "caja2.jpg", "set": "cajas", "direction": "profundidad",
                          "distance_cm": 14.0}
    (samples / "real_pairs.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes directions"):
        reference_pairs(samples)
    # A distance without a set is a validation pair of another scene: listed, not calibrated.
    assert unassigned_reference_names(samples) == ["real_2"]


def test_a_missing_photo_of_a_reference_pair_is_an_error(samples):
    (samples / "caja2.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        reference_pairs(samples)


# --- measuring with a controller double -------------------------------------------------------


def _displaced(distance_m, name="caja"):
    return ChangedObject(1, ChangeType.DISPLACED, SemanticLabel(name, "box", 1.0), 10.0, 500,
                         position_before=Point3D(0.0, 0.0, 2.0), position_after=Point3D(distance_m, 0.0, 2.0))


class _Controller:
    def __init__(self, objects):
        self._objects = objects
        self.acquisition = SimpleNamespace(from_file=lambda path: path)

    def analyze(self, before, after):
        objects = self._objects
        return SimpleNamespace(
            objects_of=lambda kind: [o for o in objects if o.change_type is kind],
            intrinsics_source=None, focal_length_px=1500.0,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_pair_is_measured_only_when_it_has_one_displaced_object(tmp_path):
    pair = ReferencePair("p", "s", tmp_path / "a.jpg", tmp_path / "b.jpg", 14.0)
    one = measure_pair(_Controller([_displaced(0.12)]), pair, {})
    assert one.status == MEASURED and one.measured_cm == pytest.approx(12.0) and one.depth_m == 2.0
    two = measure_pair(_Controller([_displaced(0.12), _displaced(0.3, "silla")]), pair, {})
    assert two.status == AMBIGUOUS and two.measured_cm is None and len(two.candidates) == 2
    assert measure_pair(_Controller([]), pair, {}).status == NO_MEASUREMENT
    named = ReferencePair("p", "s", tmp_path / "a.jpg", tmp_path / "b.jpg", 14.0, distance_label="silla")
    chosen = measure_pair(_Controller([_displaced(0.12), _displaced(0.3, "silla")]), named, {})
    assert chosen.measured_cm == pytest.approx(30.0)


def test_main_writes_the_report_and_never_inside_the_samples(samples, tmp_path, capsys):
    report = tmp_path / "out" / "informe.txt"
    report.parent.mkdir()
    assert main(["--folder", str(samples), "--report", str(report)], lambda: _Controller([_displaced(0.09)])) == 0
    text = report.read_text(encoding="utf-8")
    assert text == capsys.readouterr().out
    assert "APLICAR" in text and "real_2" in text

    from config.paths import SAMPLES_DIR

    assert main(["--report", str(SAMPLES_DIR / "informe.txt")], lambda: _Controller([])) == 2
    assert not (SAMPLES_DIR / "informe.txt").exists()


def test_the_measurement_always_runs_without_the_correction():
    settings = AppSettings(comparison=ComparisonSettings(distance_scale_correction=1.3, change_threshold_m=0.07))
    raw = uncorrected(settings)
    assert raw.comparison.distance_scale_correction == 1.0
    assert raw.comparison.change_threshold_m == 0.07 and settings.comparison.distance_scale_correction == 1.3
