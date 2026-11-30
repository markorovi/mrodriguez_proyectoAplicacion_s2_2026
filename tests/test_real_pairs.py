"""Discovery of real photo pairs and their declared expectations."""

import json

import pytest

from models import ChangeType
from tests.real_pairs import find_real_pairs, missing_declared_photos, reference_pairs, unmatched_real_images


@pytest.fixture
def samples(tmp_path):
    def _touch(*names):
        for name in names:
            (tmp_path / name).write_bytes(b"")
        return tmp_path

    return _touch


def test_pairs_are_matched_by_suffix_across_extensions(samples):
    directory = samples(
        "real_before.jpg", "real_after.jpg", "real_before_2.png", "real_after_2.JPG", "scene_before.png"
    )
    pairs = find_real_pairs(directory)

    assert [pair.name for pair in pairs] == ["real", "real_2"]
    assert (pairs[1].before.name, pairs[1].after.name) == ("real_before_2.png", "real_after_2.JPG")


def test_incomplete_pairs_are_left_out_and_reported(samples):
    directory = samples("real_before.jpg", "real_after.jpg", "real_before_3.jpg", "real_afer_4.jpg")

    assert [pair.name for pair in find_real_pairs(directory)] == ["real"]
    assert unmatched_real_images(directory) == ["real_before_3.jpg"]


def test_non_image_files_are_ignored(samples):
    directory = samples("real_before.txt", "real_after.txt")
    assert find_real_pairs(directory) == []
    assert unmatched_real_images(directory) == []


def test_output_path_follows_the_pair_suffix(samples):
    directory = samples("real_before.jpg", "real_after.jpg", "real_before_2.jpg", "real_after_2.jpg")
    outputs = [pair.output_path.name for pair in find_real_pairs(directory)]
    assert outputs == ["real_comparison_output.png", "real_comparison_output_2.png"]


def test_expectations_are_read_from_json(samples):
    directory = samples("real_before.jpg", "real_after.jpg", "real_before_2.jpg", "real_after_2.jpg")
    (directory / "real_pairs.json").write_text(
        json.dumps(
            {"real_2": {"changes": ["DESPLAZAMIENTO", "REMOVED"], "label": "silla", "distance_cm": 45,
                        "distance_label": "mesa"}}
        ),
        encoding="utf-8",
    )
    first, second = find_real_pairs(directory)

    assert first.expected.changes is None and first.expected.label is None
    assert second.expected.changes == (ChangeType.DISPLACED, ChangeType.REMOVED)
    assert second.expected.label == "silla"
    assert second.expected.distance_cm == 45
    assert second.expected.distance_label == "mesa"
    assert first.expected.distance_label is None
    assert second.expected.distance_tolerance == 0.3


def test_pairs_named_explicitly_are_real_pairs_and_series_are_not(samples):
    directory = samples("real_before.jpg", "real_after.jpg", "caja1.jpg", "caja2.jpg", "pos1.jpg", "pos2.jpg")
    (directory / "real_pairs.json").write_text(
        json.dumps({
            "caja1_caja2": {"before": "caja1.jpg", "after": "caja2.jpg", "set": "cajas",
                            "changes": ["DESPLAZAMIENTO"], "distance_cm": 14.0, "distance_tolerance": 0.15},
            "pos": {"set": "pos", "series": {"prefix": "pos", "count": 2, "step_cm": 19.8}},
        }),
        encoding="utf-8",
    )
    pairs = find_real_pairs(directory)

    assert [pair.name for pair in pairs] == ["caja1_caja2", "real"]
    caja = pairs[0]
    assert (caja.before.name, caja.after.name) == ("caja1.jpg", "caja2.jpg")
    assert caja.expected.changes == (ChangeType.DISPLACED,)
    assert (caja.expected.distance_cm, caja.expected.distance_tolerance) == (14.0, 0.15)
    # Its annotated result keeps the ignored prefix of the real results.
    assert caja.output_path.name == "real_comparison_output_caja1_caja2.png"


def test_a_declared_pair_with_a_missing_photo_is_left_out_and_reported(samples):
    directory = samples("caja1.jpg")
    (directory / "real_pairs.json").write_text(
        json.dumps({"caja1_caja2": {"before": "caja1.jpg", "after": "caja2.jpg"}}), encoding="utf-8"
    )
    assert find_real_pairs(directory) == []
    assert missing_declared_photos(directory) == ["caja2.jpg"]


def test_every_photo_declared_in_the_samples_exists():
    assert missing_declared_photos() == []


def test_jpeg_photos_in_any_case_are_found_in_pairs_and_series(samples):
    directory = samples("real_before_5.JPEG", "real_after_5.jpeg", "otro1.jpeg", "otro2.JPEG", "otro3.Jpeg")
    (directory / "real_pairs.json").write_text(
        json.dumps({
            "otro1_otro2": {"before": "otro1.jpeg", "after": "otro2.JPEG", "set": "otros", "distance_cm": 10.0},
            "otro": {"set": "otros", "series": {"prefix": "otro", "count": 3, "step_cm": 10.0, "pairs": "consecutive"}},
        }),
        encoding="utf-8",
    )
    assert [pair.name for pair in find_real_pairs(directory)] == ["otro1_otro2", "real_5"]
    assert [(p.name, p.before.name, p.after.name) for p in reference_pairs(directory)] == [
        ("otro1_otro2", "otro1.jpeg", "otro2.JPEG"),
        ("otro1->otro2", "otro1.jpeg", "otro2.JPEG"),
        ("otro2->otro3", "otro2.JPEG", "otro3.Jpeg"),
    ]


def test_a_pair_that_does_not_meet_its_expectations_is_skipped_with_its_reason(samples, monkeypatch):
    import tests.real_pairs as rp

    directory = samples("otro1.jpeg", "otro2.jpeg", "real_before.jpg", "real_after.jpg")
    (directory / "real_pairs.json").write_text(
        json.dumps({"otro1_otro2": {"before": "otro1.jpeg", "after": "otro2.jpeg", "distance_cm": 10.0,
                                    "distance_tolerance": 0.15, "skip": "no se detecta el desplazamiento"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(rp, "find_real_pairs", lambda: find_real_pairs(directory))
    params = {param.id: param for param in rp.real_pair_params()}

    assert params["real"].marks == ()
    (mark,) = params["otro1_otro2"].marks
    assert mark.name == "skip" and mark.kwargs["reason"] == "otro1_otro2: no se detecta el desplazamiento"
    # The tolerance is kept as declared, not relaxed.
    assert params["otro1_otro2"].values[0].expected.distance_tolerance == 0.15


def test_a_name_repeated_with_another_extension_is_never_paired_and_is_reported(samples):
    directory = samples(
        "real_before.jpg", "real_before.jpeg", "real_after.jpg", "real_before_2.jpg", "real_after_2.jpg"
    )
    assert [pair.name for pair in find_real_pairs(directory)] == ["real_2"]
    assert unmatched_real_images(directory) == ["real_after.jpg", "real_before.jpeg", "real_before.jpg"]
    # Pairs are found in subfolders, and the same name in two subfolders is just as ambiguous.
    (directory / "pares").mkdir()
    (directory / "series").mkdir()
    for name in ("pares/real_before_7.jpg", "pares/real_after_7.jpg", "pares/real_before_2.jpg"):
        (directory / name).write_bytes(b"")
    assert [pair.name for pair in find_real_pairs(directory)] == ["real_7"]
    assert "pares/real_before_2.jpg" in unmatched_real_images(directory)


def test_pairs_named_with_their_extension_are_not_confused_by_a_namesake(samples):
    directory = samples("otro1.jpg", "otro2.jpg", "otro1.jpeg", "otro2.jpeg", "otro3.jpg")
    (directory / "real_pairs.json").write_text(
        json.dumps({
            "otro1_otro2": {"before": "otro1.jpg", "after": "otro2.jpg", "set": "otros", "distance_cm": 10.0},
            "serie": {"set": "otros", "series": {"prefix": "otro", "count": 3, "step_cm": 10.0}},
        }),
        encoding="utf-8",
    )
    (pair,) = find_real_pairs(directory)
    assert (pair.before.name, pair.after.name) == ("otro1.jpg", "otro2.jpg")
    # A series cannot tell otro1.jpg from otro1.jpeg: it refuses instead of choosing one.
    with pytest.raises(FileNotFoundError, match="otro1"):
        reference_pairs(directory)
