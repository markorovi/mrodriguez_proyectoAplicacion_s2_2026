"""Discovery of the real photo pairs placed in ``data/samples`` (see its README.md).

A pair is ``real_before<suffix>.<ext>`` plus ``real_after<suffix>.<ext>``,
for example ``real_before.jpg``/``real_after.jpg`` or
``real_before_2.jpg``/``real_after_2.jpg``, found in any subfolder (they
live in ``data/samples/pares``). Any accepted image extension works. Each
pair is named after its suffix: ``real``, ``real_2``, ... The same name in
two files (another extension or another subfolder) is ambiguous and never
paired.

The expected outcome of a pair can be declared in
``data/samples/real_pairs.json``, keyed by pair name::

    {
      "real_2": {
        "changes": ["DESPLAZAMIENTO"],
        "label": "silla",
        "distance_cm": 45.0,
        "distance_label": "silla",
        "distance_tolerance": 0.3
      }
    }

``changes`` lists the expected change types (``ChangeType`` values or
names), ``label`` the expected name of the largest changed object and
``distance_cm`` the displacement measured by hand, checked within
``distance_tolerance`` (relative, 0.3 by default) against the displaced
object named ``distance_label`` (the largest displaced object when omitted).
``skip`` (the reason, in words) keeps a registered pair out of the tests
while it does not meet its expectations; the tests report it as skipped
with that reason, and the tolerance is never relaxed to let it pass.
Every field is optional.

A pair may also name its photos explicitly, with ``before`` and ``after``
(paths relative to ``data/samples``, with their extension), instead of following the
``real_before``/``real_after`` names; it is then a real pair like the others,
named after its key.

Pairs used to calibrate the distance scale (:mod:`scripts.calibrate_distance_scale`)
also declare ``set``, the series or batch of photos they belong to, and
``direction``, how the object moved as declared by whoever took the photos:
``lateral`` (parallel to the camera), ``profundidad`` (towards or away from
it) or ``no_declarada``; every pair of a set must declare the same one. A
series of photos ``<prefix>1`` ... ``<prefix><count>`` (in ``folder``) in
which one object moved ``step_cm`` between consecutive photos is declared
once; it only feeds the calibration and is not a test pair::

    {
      "caja1_caja2": {"before": "series/cajas/caja1.jpg", "after": "series/cajas/caja2.jpg",
                      "set": "cajas", "direction": "no_declarada", "distance_cm": 14.0},
      "pos": {"set": "pos", "direction": "no_declarada",
              "series": {"prefix": "pos", "folder": "series/pos", "count": 7, "step_cm": 19.8, "pairs": "all"}}
    }

A series expands to every pair ``i < j`` (``"pairs": "all"``) or only the
consecutive ones, each with ``step_cm * (j - i)`` as its reference distance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pytest

from config.image_settings import DEFAULT_EXTENSIONS
from config.paths import SAMPLES_DIR
from models import ChangeType

EXPECTATIONS_FILE = SAMPLES_DIR / "real_pairs.json"
_BEFORE, _AFTER = "real_before", "real_after"


@dataclass(frozen=True)
class RealPairExpectation:
    changes: Optional[tuple[ChangeType, ...]] = None
    label: Optional[str] = None
    distance_cm: Optional[float] = None
    distance_label: Optional[str] = None
    distance_tolerance: float = 0.3
    skip: Optional[str] = None


@dataclass(frozen=True)
class RealPair:
    name: str
    before: Path
    after: Path
    expected: RealPairExpectation = field(default_factory=RealPairExpectation)

    @property
    def output_path(self) -> Path:
        """Where the annotated result of this pair is written."""
        if not self.name.startswith("real"):
            return SAMPLES_DIR / f"real_comparison_output_{self.name}.png"
        return SAMPLES_DIR / f"{self.name.replace('real', 'real_comparison_output', 1)}.png"


def _images_by_stem(directory: Path) -> dict[str, list[Path]]:
    """Accepted images of ``directory`` and its subfolders grouped by name without extension
    (``otro1.jpg`` and ``otro1.jpeg``, or ``pares/x.jpg`` and ``series/x.jpg``, share a stem)."""
    groups: dict[str, list[Path]] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in DEFAULT_EXTENSIONS:
            groups.setdefault(path.stem, []).append(path)
    return groups


def find_real_pairs(directory: Path = SAMPLES_DIR) -> list[RealPair]:
    """Complete pairs found in ``directory``, ordered by name.

    A ``real_before``/``real_after`` name shared by two files (different
    extensions or different subfolders) is ambiguous: it is never paired (one
    would hide the other) and :func:`unmatched_real_images` reports it. Pairs declared with
    ``before``/``after`` use full file names and are never ambiguous.
    """
    images = {stem: paths[0] for stem, paths in _images_by_stem(directory).items() if len(paths) == 1}
    expectations = _load_expectations(directory / EXPECTATIONS_FILE.name)
    pairs = []
    for stem, before in images.items():
        if not stem.startswith(_BEFORE):
            continue
        suffix = stem[len(_BEFORE):]
        after = images.get(_AFTER + suffix)
        if after is not None:
            name = "real" + suffix
            pairs.append(RealPair(name, before, after, expectations.get(name, RealPairExpectation())))
    for name, (before, after) in _declared_photos(directory).items():
        if before.is_file() and after.is_file():
            pairs.append(RealPair(name, before, after, expectations[name]))
    return sorted(pairs, key=lambda pair: pair.name)


def missing_declared_photos(directory: Path = SAMPLES_DIR) -> list[str]:
    """Photos named by ``before``/``after`` in ``real_pairs.json`` that are not in ``directory``."""
    return sorted(
        {photo.name for photos in _declared_photos(directory).values() for photo in photos if not photo.is_file()}
    )


def _declared_photos(directory: Path) -> dict[str, tuple[Path, Path]]:
    path = directory / EXPECTATIONS_FILE.name
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return {
        name: (directory / entry["before"], directory / entry["after"])
        for name, entry in raw.items()
        if "before" in entry and "after" in entry and "series" not in entry
    }


def unmatched_real_images(directory: Path = SAMPLES_DIR) -> list[str]:
    """Names of ``real_before*``/``real_after*`` images without exactly one partner.

    Also lists every file of a name repeated with another extension or in
    another subfolder (``real_before.jpg`` and ``real_before.jpeg``): such a
    pair is ambiguous.
    """
    groups = _images_by_stem(directory)
    lonely = []
    for stem, paths in groups.items():
        for own, other in ((_BEFORE, _AFTER), (_AFTER, _BEFORE)):
            if not stem.startswith(own):
                continue
            partner = groups.get(other + stem[len(own):], [])
            if len(paths) != 1 or len(partner) != 1:
                lonely += [path.relative_to(directory).as_posix() for path in paths]
    return sorted(set(lonely))


def real_pair_params() -> list:
    """``pytest.param`` per pair, or a single skipped one when there are none."""
    pairs = find_real_pairs()
    if not pairs:
        return [
            pytest.param(
                None,
                id="no-real-pairs",
                marks=pytest.mark.skip(reason="add data/samples/real_before.<ext> and real_after.<ext>"),
            )
        ]
    return [
        pytest.param(pair, id=pair.name, marks=_skip_marks(pair))
        for pair in pairs
    ]


@dataclass(frozen=True)
class ReferencePair:
    """A pair of photos with a displacement measured by hand, in the series or batch ``set_name``."""

    name: str
    set_name: str
    before: Path
    after: Path
    distance_cm: float
    distance_label: Optional[str] = None
    direction: str = "no_declarada"


DIRECTIONS = ("lateral", "profundidad", "no_declarada")


def reference_pairs(directory: Path = SAMPLES_DIR) -> list[ReferencePair]:
    """Every pair of ``real_pairs.json`` with ``set`` and a reference distance, series expanded.

    Pairs with a distance but no ``set`` (a validation pair of another scene)
    are left out: they are not part of a calibration set. Photos are not
    opened; a missing photo raises :class:`FileNotFoundError`. A set whose
    pairs declare different ``direction`` values, or an unknown one, raises
    :class:`ValueError`.
    """
    path = directory / EXPECTATIONS_FILE.name
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    pairs, directions = [], {}
    for name, entry in raw.items():
        set_name = entry.get("set")
        if set_name is None:
            continue
        direction = entry.get("direction", "no_declarada")
        if direction not in DIRECTIONS:
            raise ValueError(f"{name}: unknown direction {direction!r} (expected one of {', '.join(DIRECTIONS)}).")
        if directions.setdefault(set_name, direction) != direction:
            raise ValueError(f"{name}: the set {set_name!r} mixes directions ({directions[set_name]} and {direction}).")
        if "series" in entry:
            pairs += _series_pairs(directory, name, set_name, entry["series"], direction)
        elif entry.get("distance_cm") is not None:
            before, after = _explicit_photos(directory, name, entry)
            pairs.append(ReferencePair(name, set_name, before, after, float(entry["distance_cm"]),
                                       entry.get("distance_label"), direction))
    return pairs


def unassigned_reference_names(directory: Path = SAMPLES_DIR) -> list[str]:
    """Pairs of ``real_pairs.json`` with a reference distance but no ``set``: not used to calibrate."""
    path = directory / EXPECTATIONS_FILE.name
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return [name for name, entry in raw.items() if entry.get("set") is None and entry.get("distance_cm") is not None]


def _explicit_photos(directory: Path, name: str, entry: dict) -> tuple[Path, Path]:
    if "before" in entry and "after" in entry:
        photos = directory / entry["before"], directory / entry["after"]
    else:
        found = {pair.name: pair for pair in find_real_pairs(directory)}
        if name not in found:
            raise FileNotFoundError(f"{name}: declare 'before' and 'after' or use real_before/real_after names.")
        photos = found[name].before, found[name].after
    for photo in photos:
        if not photo.is_file():
            raise FileNotFoundError(f"{name}: {photo.name} not found.")
    return photos


def _series_pairs(
    directory: Path, name: str, set_name: str, series: dict, direction: str = "no_declarada"
) -> list[ReferencePair]:
    prefix, count, step = series["prefix"], int(series["count"]), float(series["step_cm"])
    folder = directory / series.get("folder", ".")
    photos = []
    for n in range(1, count + 1):
        matches = [
            path for path in sorted(folder.iterdir())
            if path.is_file() and path.stem == f"{prefix}{n}" and path.suffix.lower() in DEFAULT_EXTENSIONS
        ]
        if len(matches) != 1:
            raise FileNotFoundError(f"{name}: expected exactly one photo {prefix}{n}, found {len(matches)}.")
        photos.append(matches[0])
    mode = series.get("pairs", "all")
    if mode not in ("all", "consecutive"):
        raise ValueError(f"{name}: unknown pairs mode {mode!r}.")
    indices = [(i, j) for i in range(1, count) for j in range(i + 1, count + 1) if mode == "all" or j == i + 1]
    return [
        ReferencePair(f"{prefix}{i}->{prefix}{j}", set_name, photos[i - 1], photos[j - 1], step * (j - i),
                      series.get("distance_label"), direction)
        for i, j in indices
    ]


def _skip_marks(pair: RealPair) -> tuple:
    return () if pair.expected.skip is None else (pytest.mark.skip(reason=f"{pair.name}: {pair.expected.skip}"),)


def _load_expectations(path: Path) -> dict[str, RealPairExpectation]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: _expectation(entry) for name, entry in raw.items()}


def _expectation(entry: dict) -> RealPairExpectation:
    changes = entry.get("changes")
    return RealPairExpectation(
        changes=None if changes is None else tuple(_change_type(item) for item in changes),
        label=entry.get("label"),
        distance_cm=entry.get("distance_cm"),
        distance_label=entry.get("distance_label"),
        distance_tolerance=entry.get("distance_tolerance", 0.3),
        skip=entry.get("skip"),
    )


def _change_type(value: str) -> ChangeType:
    try:
        return ChangeType(value)
    except ValueError:
        return ChangeType[value]
