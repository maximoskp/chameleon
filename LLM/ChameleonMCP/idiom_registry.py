"""Registry of supported idiom pickle files.

The LLM only sees the public idiom names/descriptions. File paths stay server-side.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
IDIOM_DATA_DIR = Path(__import__("os").environ.get(
    "IDIOM_DATA_DIR", str(PROJECT_DIR / "../../trained_idioms")
)).expanduser().resolve()

IDIOM_REGISTRY = {
    "BachChorales": {
        "description": "Harmonic/GCT statistics extracted from Bach chorales.",
        "filename": "BachChorales.pickle",
        "kind": "tonal_chorale",
    },
    "Fauxbourdon": {
        "description": "Pitch and simultaneity statistics extracted from fauxbourdon.",
        "filename": "fauxbourdon.pickle",
        "kind": "early_polyphony",
    },
    "Organum": {
        "description": "Pitch and simultaneity statistics extracted from organum.",
        "filename": "organum.pickle",
        "kind": "early_polyphony",
    },
    "Jazz": {
        "description": "Harmonic/GCT statistics extracted from jazz.",
        "filename": "Jazz.pickle",
        "kind": "jazz",
    },
}


def idiom_path(idiom_name: str) -> Path:
    if idiom_name not in IDIOM_REGISTRY:
        choices = ", ".join(IDIOM_REGISTRY)
        raise ValueError(f"Unknown idiom '{idiom_name}'. Available idioms: {choices}")
    return IDIOM_DATA_DIR / IDIOM_REGISTRY[idiom_name]["filename"]
