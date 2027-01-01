# Chameleon MCP evaluation prototype

This folder is intended to be copied to `LLM/mcp_evaluation/`.

## Recommended package layout

```text
repository-root/
├── LLM/
│   ├── __init__.py
│   ├── SYSTEM_PROMPT.md
│   ├── ChameleonMCP/
│   │   ├── __init__.py
│   │   ├── chameleon_mcp.py
│   │   ├── idiom_manager.py
│   │   ├── idiom_operations.py
│   │   ├── idiom_registry.py
│   │   └── utils.py
│   └── mcp_evaluation/
│       ├── __init__.py
│       ├── README.md
│       ├── benchmark.json
│       ├── prepare_benchmark.py
│       └── benchmark.py
└── ...
```

Run commands from `repository-root`, the directory containing `LLM/`:

```bash
# Generate frozen database-dependent ground truth and resolved prompts
python -m LLM.mcp_evaluation.prepare_benchmark

# Run all tests against a local Ollama model
python -m LLM.mcp_evaluation.benchmark --model qwen3:8b

# Optional run selection
python -m LLM.mcp_evaluation.benchmark --model qwen3:8b --test-ids TRN_001 MULTI_002
```

The MCP server is launched by the runner as a subprocess using:

```bash
python -m LLM.ChameleonMCP.chameleon_mcp
```

The runner uses the official MCP Python client and Ollama's `/api/chat` endpoint. It starts a fresh model conversation for each test. A single MCP subprocess/session is reused during a benchmark run. It sends `think: true` so supported thinking models can reason separately from their final answer. If Ollama returns a thinking-only turn, the runner requests a final answer in a follow-up turn; it never treats the `thinking` field as the answer.

## Dependencies

Install these in the environment used for the MCP:

```bash
pip install mcp numpy requests
```

`requests` is only used to call the local Ollama HTTP API. The rest of the MCP dependencies should remain those already required by ChameleonMCP.

## Important notes

- Run from the repository root, not from inside `LLM/`.
- `benchmark.json` is the editable test specification. `benchmark_resolved.json` is generated and contains database-dependent fixtures and frozen expected results. Do not hand-edit the resolved file.
- Each test starts with a new `messages` list, so no previous test's model conversation is carried forward.
- Tool-call traces are captured by the runner, not reported by the model.
- The first version uses strict expected tool order and exact argument comparison. This is intentionally conservative for a small controlled benchmark.
- `get_mode_chords(top_k=3)` may legitimately return more than three chords when the dataset does not expose a recognized frequency vector. The test checks `frequency_available` and `top_k_applied`; it does not assume that `top_k` was applied.
- Ground truth for database-backed operations is generated through the same deterministic operations used by the MCP server. This validates model tool selection/arguments/orchestration and response fidelity. It is not an independent audit of the underlying musical dataset or operation implementation; retain separate unit tests for those.

## Package import cleanup

Inside `ChameleonMCP`, use relative imports, e.g. `from .idiom_manager import IdiomManager`, `from .idiom_registry import ...`, and `from .utils import ...`. Remove `sys.path` edits and fallback import branches. Launch the server with `python -m LLM.ChameleonMCP.chameleon_mcp` from the repository root.
