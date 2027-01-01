"""Musical data access and deterministic pitch operations.

The pickle object model inferred from the supplied utils.py is:
idiom.name; idiom.modes (mapping); mode.mode; mode.gct_info.gcts_labels;
mode.gct_info.gcts_markov. Frequency arrays are optional because their exact
attribute name is not established by utils.py.
"""
from __future__ import annotations

from typing import Any
import numpy as np

from .utils import (
    PITCHES,
    gct_label_to_pitches_dict,
    numeric_mode_to_pitches,
)
# if __package__:
#     from .utils import PITCHES, gct_label_to_pitches_dict, numeric_mode_to_pitches
# else:
#     from LLM.ChameleonMCP.utils import PITCHES, gct_label_to_pitches_dict, numeric_mode_to_pitches

PITCH_TO_PC = {p: i for i, p in enumerate(PITCHES)}
# add sharp pitches
PITCH_TO_PC['C#'] = 1
PITCH_TO_PC['D#'] = 3
PITCH_TO_PC['F#'] = 6
PITCH_TO_PC['G#'] = 8
PITCH_TO_PC['A#'] = 10
# add pitch spelling variants
PITCH_TO_PC['E#'] = 5
PITCH_TO_PC['B#'] = 0
PITCH_TO_PC['Fb'] = 4
PITCH_TO_PC['Cb'] = 11
## TODO: add double flats/sharps


def _get_attr(obj: Any, names: tuple[str, ...], default=None):
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _mode_items(idiom):
    modes = getattr(idiom, "modes", None)
    if modes is None:
        raise AttributeError("Idiom object has no 'modes' attribute")
    return list(modes.items()) if hasattr(modes, "items") else list(enumerate(modes))


def _get_mode(idiom, mode_name: str):
    modes = getattr(idiom, "modes", None)
    if hasattr(modes, "__getitem__"):
        try:
            return modes[mode_name]
        except (KeyError, TypeError, IndexError):
            pass
    # Fallback: permit a mode key to match its string form.
    for key, mode in _mode_items(idiom):
        if str(key) == str(mode_name):
            return mode
    available = [str(k) for k, _ in _mode_items(idiom)]
    raise ValueError(f"Unknown mode '{mode_name}'. Available mode keys: {available}")


def _mode_keyed_info(idiom, mode_name: str):
    mode = _get_mode(idiom, mode_name)
    gct_info = getattr(mode, "gct_info", None)
    if gct_info is None:
        raise AttributeError(f"Mode '{mode_name}' has no gct_info attribute")
    labels = list(getattr(gct_info, "gcts_labels"))
    markov = np.asarray(getattr(gct_info, "gcts_markov"))
    if markov.ndim != 2 or markov.shape[0] != len(labels) or markov.shape[1] != len(labels):
        raise ValueError(
            f"Invalid GCT Markov matrix for mode '{mode_name}': "
            f"shape={markov.shape}, number_of_labels={len(labels)}"
        )
    return mode, gct_info, labels, markov


def list_modes(idiom) -> list[dict[str, Any]]:
    result = []
    for key, mode in _mode_items(idiom):
        mode_pitches = numeric_mode_to_pitches(mode.mode)
        gct_info = getattr(mode, "gct_info", None)
        labels = getattr(gct_info, "gcts_labels", []) if gct_info is not None else []
        result.append({
            "mode_name": str(key),
            "mode_pitches": mode_pitches,
            "chord_count": len(labels),
        })
    return result


def get_mode_info(idiom, mode_name: str) -> dict[str, Any]:
    mode, gct_info, labels, markov = _mode_keyed_info(idiom, mode_name)
    return {
        "mode_name": str(mode_name),
        "mode_pitches": numeric_mode_to_pitches(mode.mode),
        "chord_count": len(labels),
        "transition_matrix_shape": list(markov.shape),
    }


def _chord_frequency_values(gct_info, n: int):
    """Return a frequency vector only when a recognized field is present."""
    candidates = (
        "gcts_frequencies", "gct_frequencies", "gcts_freqs",
        "chord_frequencies", "frequencies", "gcts_probabilities",
    )
    values = _get_attr(gct_info, candidates)
    if values is None:
        return None
    arr = np.asarray(values, dtype=float).reshape(-1)
    if len(arr) != n:
        return None
    return arr


def get_mode_chords(idiom, mode_name: str, top_k: int | None = None,
                    root: str | None = None, contains_pitch: str | None = None):
    mode, gct_info, labels, markov = _mode_keyed_info(idiom, mode_name)
    frequencies = _chord_frequency_values(gct_info, len(labels))
    chords = []
    for idx, label in enumerate(labels):
        chord = gct_label_to_pitches_dict(str(label))
        chord["gct_label"] = str(label)
        chord["index"] = idx
        if frequencies is not None:
            chord["frequency"] = float(frequencies[idx])
        if root is not None and chord["root"] != root:
            continue
        if contains_pitch is not None and contains_pitch not in [chord["root"], *chord["pitches"]]:
            continue
        chords.append(chord)

    top_k_applied = False
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if frequencies is not None:
            chords.sort(key=lambda c: c["frequency"], reverse=True)
            chords = chords[:top_k]
            top_k_applied = True
        # Never label the first K serialized entries as the most frequent.

    return {
        "idiom": getattr(idiom, "name", None),
        "mode_name": str(mode_name),
        "mode_pitches": numeric_mode_to_pitches(mode.mode),
        "frequency_available": frequencies is not None,
        "top_k_applied": top_k_applied,
        "chords": chords,
        "note": None if frequencies is not None else (
            "The supplied utils.py does not establish the occurrence-frequency "
            "attribute name; chord frequencies are omitted and top_k cannot be "
            "applied as a frequency ranking. All matching chords are returned."
        ),
    }


def get_chord_transitions(idiom, mode_name: str, root: str,
                          pitches: list[str], top_k: int = 3):
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    mode, gct_info, labels, markov = _mode_keyed_info(idiom, mode_name)
    target = {"root": root, "pitches": list(pitches)}
    match_indices = []
    for idx, label in enumerate(labels):
        chord = gct_label_to_pitches_dict(str(label))
        if chord["root"] == root and chord["pitches"] == list(pitches):
            match_indices.append(idx)
    if not match_indices:
        # Also compare pitch members as sets, but retain root as a required field.
        for idx, label in enumerate(labels):
            chord = gct_label_to_pitches_dict(str(label))
            if chord["root"] == root and set(chord["pitches"]) == set(pitches):
                match_indices.append(idx)
    if not match_indices:
        raise ValueError(f"Chord not found in mode '{mode_name}': {target}")
    chord_idx = match_indices[0]
    row = np.asarray(markov[chord_idx], dtype=float)
    # Correctly sort the complete row. The original utils.py slices before sorting.
    order = np.argsort(-row, kind="stable")[:top_k]
    transitions = []
    for idx in order:
        chord = gct_label_to_pitches_dict(str(labels[int(idx)]))
        transitions.append({
            **chord,
            "gct_label": str(labels[int(idx)]),
            "frequency": float(row[int(idx)]),
            "index": int(idx),
        })
    return {
        "idiom": getattr(idiom, "name", None),
        "mode_name": str(mode_name),
        "source_chord": {**target, "gct_label": str(labels[chord_idx]), "index": chord_idx},
        "transitions": transitions,
    }


def _validate_pitch(pitch: str) -> int:
    if pitch not in PITCH_TO_PC:
        raise ValueError(f"Unsupported pitch '{pitch}'. Use one of: {', '.join(PITCHES)}")
    return PITCH_TO_PC[pitch]

def transpose_chord_operation(root: str, pitches: list[str], semitones: int) -> dict[str, Any]:
    shift = int(semitones) % 12
    new_root = PITCHES[(_validate_pitch(root) + shift) % 12]
    new_pitches = [PITCHES[(_validate_pitch(p) + shift) % 12] for p in pitches]
    # Keep input pitch order. GCT canonical ordering should be re-applied by the
    # caller's GCT implementation if its convention requires more than this.
    return {"root": new_root, "pitches": new_pitches, "transposition_semitones": int(semitones)}


def compare_pitch_sets(pitches_a: list[str], pitches_b: list[str]) -> dict[str, list[str]]:
    a, b = set(pitches_a), set(pitches_b)
    for p in a | b:
        _validate_pitch(p)
    pitch_order = {p: i for i, p in enumerate(PITCHES)}
    ordered = lambda values: sorted(values, key=lambda p: pitch_order[p])
    return {
        "common": ordered(a & b),
        "only_a": ordered(a - b),
        "only_b": ordered(b - a),
        "union": ordered(a | b),
    }


def compare_chords_operation(root_a: str, pitches_a: list[str], root_b: str,
                   pitches_b: list[str]) -> dict[str, Any]:
    full_a = [root_a, *pitches_a]
    full_b = [root_b, *pitches_b]
    comparison = compare_pitch_sets(full_a, full_b)
    return {
        "chord_a": {"root": root_a, "pitches": pitches_a},
        "chord_b": {"root": root_b, "pitches": pitches_b},
        **comparison,
        "same_absolute_pitch_set": set(full_a) == set(full_b),
        "same_root": root_a == root_b,
    }
