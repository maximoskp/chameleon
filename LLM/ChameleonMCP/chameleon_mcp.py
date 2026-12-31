"""MCP server exposing idiom knowledge and basic deterministic operations."""
from __future__ import annotations
import json
import logging

from mcp.server import MCPServer

import sys
from pathlib import Path

from .idiom_manager import IdiomManager

from .idiom_operations import (
    list_modes,
    get_mode_chords as get_mode_chords_operation,
    get_chord_transitions as get_chord_transitions_operation,
    transpose_chord_operation,
    compare_pitch_sets,
    compare_chords_operation,
    get_mode_info as mode_info_operation,
)
# PROJECT_ROOT = Path(__file__).resolve().parents[2]
# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT))

# from LLM.ChameleonMCP.idiom_manager import IdiomManager
# from LLM.ChameleonMCP.idiom_operations import (
#     list_modes, get_mode_chords as get_mode_chords_operation,
#     get_chord_transitions as get_chord_transitions_operation, transpose_chord,
#     compare_pitch_sets, compare_chords, get_mode_info as mode_info_operation,
# )

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("idiom-mcp")
manager = IdiomManager()
mcp = MCPServer("Musical Idiom Knowledge")


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


@mcp.tool()
def list_idioms() -> str:
    """List idioms available in the server registry. Does not load pickle files."""
    return _json(manager.list_idioms(check_files=True))


@mcp.tool()
def get_idiom_modes(idiom_name: str) -> str:
    """
    List the available modes for an idiom.

    IMPORTANT:
    - Each returned mode has a `mode_name` identifier.
    - When calling get_mode_info, get_mode_chords, or
      get_chord_transitions, pass this exact `mode_name` string.
    - Do not pass `mode_pitches` instead.
    - Do not convert the identifier into a musical name.

    Example:
    If mode_name is "[0 2 4 5 7 9 11]",
    pass mode_name="[0 2 4 5 7 9 11]".
    """
    idiom = manager.get_idiom(idiom_name)
    return _json({"idiom": idiom_name, "modes": list_modes(idiom)})


@mcp.tool()
def get_mode_info(idiom_name: str, mode_name: str) -> str:
    """Return a mode's pitch collection and number of GCT chords.
    The mode_name argument must be copied exactly from the
    `mode_name` field returned by get_idiom_modes.

    Example:
    idiom_name="BachChorales"
    mode_name="[0 2 4 5 7 9 11]"""
    idiom = manager.get_idiom(idiom_name)
    return _json(mode_info_operation(idiom, mode_name))


@mcp.tool()
def get_mode_chords(idiom_name: str, mode_name: str,
                    top_k: int | None = None,
                    root: str | None = None,
                    contains_pitch: str | None = None) -> str:
    """Retrieve GCT chords for a mode, optionally filtered by root/pitch or top_k.
    The mode_name argument must be copied exactly from the
    `mode_name` field returned by get_idiom_modes.

    Example:
    idiom_name="BachChorales"
    mode_name="[0 2 4 5 7 9 11]"""
    idiom = manager.get_idiom(idiom_name)
    return _json(get_mode_chords_operation(idiom, mode_name, top_k, root, contains_pitch))


@mcp.tool()
def get_chord_transitions(idiom_name: str, mode_name: str, root: str,
                          pitches: list[str], top_k: int = 3) -> str:
    """Retrieve the most probable successors of a GCT chord in an idiom/mode.
    The mode_name argument must be copied exactly from the
    `mode_name` field returned by get_idiom_modes.

    Example:
    idiom_name="BachChorales"
    mode_name="[0 2 4 5 7 9 11]"""
    idiom = manager.get_idiom(idiom_name)
    return _json(get_chord_transitions_operation(idiom, mode_name, root, pitches, top_k))


@mcp.tool()
def transpose_chord(root: str, pitches: list[str], semitones: int) -> str:
    """Transpose a root-plus-pitches chord using the project's flat pitch spelling."""
    return _json(transpose_chord_operation(root, pitches, semitones))


@mcp.tool()
def compare_pitch_collections(pitches_a: list[str], pitches_b: list[str]) -> str:
    """Return common, exclusive and union pitch names for two pitch collections."""
    return _json(compare_pitch_sets(pitches_a, pitches_b))


@mcp.tool()
def compare_chords(root_a: str, pitches_a: list[str],
                       root_b: str, pitches_b: list[str]) -> str:
    """Compare two root-plus-pitches GCT descriptions without Western chord symbols."""
    return _json(compare_chords_operation(root_a, pitches_a, root_b, pitches_b))


if __name__ == "__main__":
    mcp.run()
