import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from LLM.mcp_evaluation.benchmark import ollama_chat, resolve_reference, run_one_test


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


class OllamaChatTests(unittest.TestCase):
    @patch("LLM.mcp_evaluation.benchmark.requests.post")
    def test_enables_thinking_while_requesting_a_final_response(self, post):
        response = Mock()
        response.json.return_value = {"message": {"content": "answer"}}
        post.return_value = response

        result = ollama_chat(
            "http://localhost:11434/api/chat",
            "qwen3:14b",
            [],
            [],
            0,
            30,
        )

        self.assertEqual(result, {"content": "answer"})
        self.assertIs(post.call_args.kwargs["json"]["think"], True)

    @patch("LLM.mcp_evaluation.benchmark.ollama_chat")
    def test_requests_final_content_after_thinking_only_response(self, chat):
        chat.side_effect = [
            {"role": "assistant", "content": "", "thinking": "reasoning"},
            {"role": "assistant", "content": '{"ok": true}'},
        ]

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        result = asyncio.run(run_one_test(
            Session(),
            {
                "id": "test",
                "prompt": "Return JSON.",
                "expected_tool_calls": [],
                "expected_result": {"ok": True},
            },
            {
                "max_model_rounds_per_test": 3,
                "max_tool_calls_per_test": 1,
                "ollama_url": "http://localhost:11434/api/chat",
                "temperature": 0,
                "timeout_seconds": 30,
            },
            "qwen3:14b",
            "Return JSON.",
        ))

        self.assertEqual(result["model_output_parsed"], {"ok": True})
        self.assertTrue(result["evaluation"]["task_passed"])
        follow_up = chat.call_args_list[1].args[2][-2]
        self.assertEqual(follow_up["role"], "user")
        self.assertIn("final answer in its content", follow_up["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
