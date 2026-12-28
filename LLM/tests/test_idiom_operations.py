import unittest
from types import SimpleNamespace
import numpy as np

from LLM.ChameleonMCP.idiom_manager import IdiomManager
from LLM.ChameleonMCP.idiom_operations import (
    list_modes, get_mode_info, get_mode_chords, get_chord_transitions,
    transpose_chord, compare_pitch_sets, compare_chords,
)


class FakeIdiom:
    def __init__(self):
        labels = ["[0 0 4 7]", "[7 0 4 7]", "[7 0 4 7 10]"]
        self.name = "Fake"
        self.modes = {
            "C_major": SimpleNamespace(
                mode=[0, 2, 4, 5, 7, 9, 11],
                gct_info=SimpleNamespace(
                    gcts_labels=labels,
                    gcts_markov=np.array([
                        [0.1, 0.7, 0.2],
                        [0.8, 0.1, 0.1],
                        [0.9, 0.05, 0.05],
                    ]),
                    gcts_frequencies=np.array([0.5, 0.3, 0.2]),
                ),
            )
        }


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.idiom = FakeIdiom()

    def test_list_modes(self):
        modes = list_modes(self.idiom)
        self.assertEqual(modes[0]["mode_name"], "C_major")
        self.assertEqual(modes[0]["mode_pitches"], ["C", "D", "E", "F", "G", "A", "B"])

    def test_get_mode_info(self):
        info = get_mode_info(self.idiom, "C_major")
        self.assertEqual(info["chord_count"], 3)

    def test_mode_chords_frequency_sort(self):
        result = get_mode_chords(self.idiom, "C_major", top_k=2)
        self.assertEqual(len(result["chords"]), 2)
        self.assertAlmostEqual(result["chords"][0]["frequency"], 0.5)

    def test_transitions_sort_entire_row(self):
        # Top two of row 0 are indices 1 and 2, not simply the first two cells.
        result = get_chord_transitions(self.idiom, "C_major", "C", ["E", "G"], 2)
        self.assertEqual([x["index"] for x in result["transitions"]], [1, 2])

    def test_transpose(self):
        result = transpose_chord("C", ["E", "G", "A"], 7)
        self.assertEqual(result["root"], "G")
        self.assertEqual(result["pitches"], ["B", "D", "E"])

    def test_compare_pitch_sets(self):
        result = compare_pitch_sets(["C", "E", "G", "A"], ["C", "Eb", "G", "Bb"])
        self.assertEqual(set(result["common"]), {"C", "G"})
        self.assertEqual(set(result["only_a"]), {"E", "A"})
        self.assertEqual(set(result["only_b"]), {"Eb", "Bb"})

    def test_compare_chords(self):
        result = compare_chords("C", ["E", "G"], "G", ["B", "D"])
        self.assertFalse(result["same_absolute_pitch_set"])
        self.assertFalse(result["same_root"])

    def test_manager_cache(self):
        # Exercise cache semantics without opening real pickle files.
        manager = IdiomManager(registry={"Fake": {"description": "test", "filename": "fake.pkl"}})
        manager._cache["Fake"] = self.idiom
        self.assertIs(manager.get_idiom("Fake"), self.idiom)
        self.assertTrue(manager.is_loaded("Fake"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
