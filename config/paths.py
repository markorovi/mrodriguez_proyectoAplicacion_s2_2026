"""Well-known filesystem locations of the project."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
WEIGHTS_DIR: Path = PROJECT_ROOT / "models" / "weights"
SAMPLES_DIR: Path = PROJECT_ROOT / "data" / "samples"
# Inside data/samples (see its README.md): loose before/after pairs and the examples of the app,
# series of photos of a known displacement, static scenes and the versioned output samples.
PAIRS_DIR: Path = SAMPLES_DIR / "pares"
SERIES_DIR: Path = SAMPLES_DIR / "series"
OUTPUTS_DIR: Path = SAMPLES_DIR / "salidas"
# Static scenes: single photos with measured references, not pairs nor series.
SCENES_DIR: Path = SAMPLES_DIR / "escenas"
