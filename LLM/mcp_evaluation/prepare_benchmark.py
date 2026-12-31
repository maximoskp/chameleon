"""Resolve dataset-dependent fixtures and freeze expected outputs."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from LLM.ChameleonMCP.idiom_manager import IdiomManager
from LLM.ChameleonMCP.idiom_operations import (
    list_modes,
    get_mode_info,
    get_mode_chords,
    get_chord_transitions,
    transpose_chord_operation,
    compare_pitch_sets,
    compare_chords_operation,
)
from LLM.ChameleonMCP.utils import gct_label_to_pitches_dict

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "benchmark.json"
DESTINATION = HERE / "benchmark_resolved.json"


def replace_tokens(value, replacements):
    if isinstance(value, str):
        for token, replacement in replacements.items():
            value = value.replace(token, str(replacement))
        return value
    if isinstance(value, list):
        return [replace_tokens(v, replacements) for v in value]
    if isinstance(value, dict):
        return {k: replace_tokens(v, replacements) for k, v in value.items()}
    return value


def main():
    spec = json.loads(SOURCE.read_text(encoding="utf-8"))
    manager = IdiomManager()
    idiom_name = "BachChorales"
    idiom = manager.get_idiom(idiom_name)
    modes = list_modes(idiom)
    if not modes:
        raise RuntimeError(f"No modes found for {idiom_name}")

    # Keep the known mode identifier used in the MCP's own examples when present;
    # otherwise use the first actual mode in the dataset.
    preferred_mode = "[0 2 4 5 7 9 11]"
    mode_name = preferred_mode if preferred_mode in idiom.modes else modes[0]["mode_name"]
    mode = idiom.modes[mode_name]
    labels = list(mode.gct_info.gcts_labels)
    if not labels:
        raise RuntimeError(f"Mode {mode_name!r} contains no GCT labels")
    source_chord = gct_label_to_pitches_dict(str(labels[0]))
    source_root = source_chord["root"]
    source_pitches = source_chord["pitches"]

    # Tool-grounded expected values.
    idiom_list = manager.list_idioms(check_files=True)
    modes_result = {"idiom": idiom_name, "modes": modes}
    info_result = get_mode_info(idiom, mode_name)
    chords_result = get_mode_chords(idiom, mode_name, top_k=3)
    transitions_result = get_chord_transitions(
        idiom, mode_name, source_root, source_pitches, top_k=3
    )
    pitch_compare_result = compare_pitch_sets(
        ["C", "D", "E", "G"], ["C", "Eb", "E", "G", "Bb"]
    )
    chord_compare_result = compare_chords_operation(
        "C", ["E", "G", "Bb"], "F", ["A", "C", "Eb"]
    )
    transposed = transpose_chord_operation("C", ["E", "G", "Bb"], 5)
    transposed_compare = compare_chords_operation(
        transposed["root"], transposed["pitches"], "F", ["A", "C", "Eb"]
    )

    # Multi-tool ground truth.
    first_mode_name = modes[0]["mode_name"]
    first_mode_info = get_mode_info(idiom, first_mode_name)
    mode_pitch_compare = compare_pitch_sets(
        info_result["mode_pitches"], ["C", "D", "E", "F", "G", "A", "Bb"]
    )

    expected = {
        "IDIOM_001": {"idioms": idiom_list},
        "MODE_001": modes_result,
        "INFO_001": info_result,
        "CHORD_001": chords_result,
        "TRANS_001": transitions_result,
        "TRN_001": transposed,
        "PCMP_001": pitch_compare_result,
        "CCMP_001": chord_compare_result,
        "MULTI_001": first_mode_info,
        "MULTI_002": {
            "transposed_chord": transposed,
            "comparison": transposed_compare,
        },
        "MULTI_003": {
            "mode_pitches": info_result["mode_pitches"],
            "comparison": mode_pitch_compare,
        },
    }

    replacements = {
        "{{mode_name}}": mode_name,
        "{{source_root}}": source_root,
        "{{source_pitches_json}}": json.dumps(source_pitches, ensure_ascii=False),
    }
    resolved = copy.deepcopy(spec)
    for test in resolved["tests"]:
        test_id = test["id"]
        test["prompt"] = replace_tokens(test["prompt"], replacements)
        test["expected_tool_calls"] = replace_tokens(
            test["expected_tool_calls"], replacements
        )
        test["expected_result"] = expected[test_id]
        test.pop("ground_truth", None)

    # The source chord pitch-list placeholder must be a JSON array, not a quoted string.
    for test in resolved["tests"]:
        for call in test.get("expected_tool_calls", []):
            args = call.get("arguments", {})
            if args.get("pitches") == "{{source_pitches}}":
                args["pitches"] = source_pitches
        if test["id"] == "TRANS_001":
            test["prompt"] = test["prompt"].replace(
                "{{source_pitches}}", json.dumps(source_pitches, ensure_ascii=False)
            )

    resolved["resolved_fixtures"] = {
        "idiom_name": idiom_name,
        "mode_name": mode_name,
        "first_mode_name": first_mode_name,
        "transition_source_chord": {
            "root": source_root,
            "pitches": source_pitches,
        },
    }
    DESTINATION.write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {DESTINATION}")
    print(f"Resolved mode: {mode_name}")
    print(f"Transition source chord: {source_root} {source_pitches}")


if __name__ == "__main__":
    main()
