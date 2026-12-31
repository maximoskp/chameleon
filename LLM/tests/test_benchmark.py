import unittest

from LLM.mcp_evaluation.benchmark import resolve_reference


class ReferenceResolutionTests(unittest.TestCase):
    def test_resolves_nested_step_result_reference(self):
        step_results = {
            1: {
                "modes": [
                    {"mode_name": "[0 2 4 5 7 9 11]"},
                ]
            }
        }

        resolved = resolve_reference(
            {"mode_name": {"$ref": "steps.1.result.modes.0.mode_name"}},
            step_results,
        )

        self.assertEqual(resolved, {"mode_name": "[0 2 4 5 7 9 11]"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
