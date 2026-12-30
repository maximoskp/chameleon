# Musical Idiom MCP (initial prototype)

This prototype exposes four idiom pickle files through MCP tools. The LLM only sees idiom identifiers; pickle paths and loaded Python objects remain server-side.

## 1. Expected layout

Copy your existing pickle files into `trained_idioms/`:

```text
trained_idioms/
  BachChorales.pickle
  fauxbourdon.pickle
  organum.pickle
  Jazz.pickle
```

The files are not included in this project bundle. They must be copied from your local dataset/training environment.

## 2. Important compatibility requirement

Pickle files can only be loaded when the Python environment can import the classes/modules used when they were created. If unpickling fails with `ModuleNotFoundError` or an import error, install the original project dependencies and make the defining modules importable (for example by setting `PYTHONPATH`). Only load pickle files you trust.

## 3. Install dependencies

Use the same Python environment that can load the idiom pickle files. Python 3.11+ is recommended for the current MCP Python SDK.

```bash
python -m pip install -U "mcp[cli]" numpy
```

If the original pickle files require other packages, install those too (for example the environment used to train/create them).

## 4. Configure data directory

By default, the server looks in this project's `trained_idioms/` directory. Alternatively:

```bash
export IDIOM_DATA_DIR=/absolute/path/to/trained_idioms
```

## 5. Run unit and data smoke tests

The unit tests use synthetic in-memory objects and do not require the real pickle files or the MCP package:

```bash
python -m unittest discover -s tests -v
```

Then test the real pickle files from the parent folder of LLM:

```bash
python -m LLM.tests.smoke_test_real_pickles
```

The smoke test checks that each file exists, unpickles, and exposes the mode/GCT attributes expected by the supplied `utils.py`.

## 6. Run with MCP Inspector

From the root repo folder run:

```bash
mcp dev chameleon_mcp_server_wrapper.py
```

Or run the stdio server directly:

```bash
python chameleon_mcp_server_wrapper.py
```

Do not add `print()` debugging to stdout in an MCP stdio server. Use logging/stderr instead.

## 7. Connect with ollmcp

Edit `ollmcp_servers.json`, replacing both `/ABSOLUTE/PATH/TO/...` placeholders. Then:

```bash
ollmcp --model qwen3:8b --servers-json /absolute/path/to/ollmcp_servers.json
```

The current ollmcp interface supports a configurable system prompt through `/model-config` (`/mc`), then `sp` to edit the system prompt. Paste the contents of `SYSTEM_PROMPT.md`, save the model configuration, and save the overall configuration if prompted. The exact CLI options evolve, so check `ollmcp --help` for your installed version.

## 8. Connect with Goose

Add a Standard IO extension with:
- Command: the absolute path to the Python executable in the environment containing `mcp` and the pickle dependencies.
- Arguments: the absolute path to `idiom_mcp.py`.
- Environment variable (optional): `IDIOM_DATA_DIR=/absolute/path/to/trained_idioms`.

Use `goose configure` → Add Extension → Command-line Extension, or edit `~/.config/goose/config.yaml`. Then use `goose_agent.md` as a project custom agent (save it under `.agents/agents/musical-idiom-reasoner.md`) or use `SYSTEM_PROMPT.md` as session instructions. The agent file supplies behavior; the MCP extension must still be enabled separately.

### Goose CLI custom agent and MCP yaml

For project-specific agent md: `<project-root>/.agents/agents/<your-agent-name>.md`

For isolated agent recipe, make the file: `~/.config/goose/recipes/chameleon-agent.yam` with content:

```yaml
version: 1.0.0
title: Musical Idioms Agent
description: Agent specialized in querying and working with trained musical idioms.
instructions: |
  You are a specialized assistant for the Chameleon musical idioms project.
  Use the musical-idioms tools to query and analyze idiom data.
extensions:
  - type: stdio
    name: musical-idioms
    cmd: /home/maximos/anaconda3/envs/ollama/bin/python
    args:
      - -m
      - LLM.ChameleonMCP.chameleon_mcp
    env_keys:
      - IDIOM_DATA_DIR
      - PYTHONPATH
    timeout: 300
```

Run from the repo home folder:

```bash
goose run --recipe ~/.config/goose/recipes/chameleon-agent.yaml --interactive
```

## 9. Tools included

- `list_idioms`
- `get_idiom_modes`
- `get_mode_info`
- `get_mode_chords`
- `get_chord_transitions`
- `transpose_gct_chord`
- `compare_pitch_collections`
- `compare_gct_chords`

## 10. Notes about the supplied utils.py

The implementation reuses `PITCHES` and `gct_label_to_pitches_dict()` from your uploaded `utils.py`.

Two limitations are handled explicitly:

1. `make_mode_dict()` in the supplied file does not attach overall chord occurrence probabilities. The adapter checks for common frequency-array attribute names, but omits the field if it cannot identify one. We should confirm the exact field name from a real pickle before relying on chord-frequency retrieval.
2. `most_frequent_transitions_per_chord()` slices a Markov row before sorting it. This can miss the actual highest-probability transitions. The MCP implementation instead sorts the complete row and then selects `top_k`.

The GCT label parsing itself is delegated to your original `gct_label_to_pitches_dict()` function. The transposition helper returns pitch names in the project's flat spelling convention and preserves the supplied constituent-pitch order; if your GCT has an additional canonical ordering rule, we should wire that exact rule into the transformation after inspecting examples from the real objects.
