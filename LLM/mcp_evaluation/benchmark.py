"""Run independent LLM conversations against the Chameleon MCP tools."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "benchmark_resolved.json"


def to_plain(value: Any):
    if hasattr(value, "model_dump"):
        return value.model_dump(by_alias=True, exclude_none=True)
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_plain(v) for v in value]
    return value


def parse_json_content(content: str):
    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return None


def parse_model_json(content: str):
    if not content:
        return None
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    # Tolerate a fenced or prefaced JSON response for diagnosis, while recording
    # output_compliance=False if the raw response was not a bare JSON object.
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def resolve_reference(value: Any, step_results: dict[int, Any]):
    if isinstance(value, dict) and set(value) == {"$ref"}:
        parts = value["$ref"].split(".")
        if len(parts) < 3 or parts[0] != "steps" or parts[2] != "result":
            raise ValueError(f"Unsupported reference: {value['$ref']}")
        step_no = int(parts[1])
        current = step_results[step_no]
        for part in parts[3:]:
            current = current[int(part)] if isinstance(current, list) else current[part]
        return current
    if isinstance(value, dict):
        return {k: resolve_reference(v, step_results) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_reference(v, step_results) for v in value]
    return value


def same_json(a, b):
    """Strict structural comparison; dict key order is irrelevant, list order matters."""
    return a == b


def evaluate(test, actual_calls, parsed_output, raw_output):
    expected_calls = test.get("expected_tool_calls", [])
    sequence_ok = len(actual_calls) == len(expected_calls)
    names_ok = sequence_ok and all(
        actual_calls[i].get("tool") == expected_calls[i].get("tool")
        for i in range(len(expected_calls))
    )

    step_results = {}
    for call in actual_calls:
        step_results[call["step"]] = call.get("result")

    arguments_ok = sequence_ok
    for i, expected in enumerate(expected_calls):
        if i >= len(actual_calls):
            arguments_ok = False
            break
        try:
            resolved = resolve_reference(expected.get("arguments", {}), step_results)
        except Exception:
            resolved = expected.get("arguments", {})
            arguments_ok = False
        if not same_json(actual_calls[i].get("arguments", {}), resolved):
            arguments_ok = False

    expected_result = test.get("expected_result")
    result_ok = expected_result is not None and parsed_output == expected_result
    bare_json = False
    if raw_output:
        try:
            decoded = json.loads(raw_output)
            bare_json = isinstance(decoded, dict)
        except json.JSONDecodeError:
            bare_json = False

    evaluation = {
        "tool_sequence_correct": bool(names_ok),
        "tool_arguments_correct": bool(arguments_ok),
        "tool_call_count_correct": bool(sequence_ok),
        "final_result_correct": bool(result_ok),
        "output_is_bare_json_object": bool(bare_json),
        "task_passed": bool(names_ok and arguments_ok and result_ok and bare_json),
    }
    return evaluation


def ollama_chat(url, model, messages, tools, temperature, timeout):
    response = requests.post(
        url,
        json={
            "model": model,
            "messages": messages,
            "tools": tools,
            "think": True,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json().get("message", {})


def mcp_tool_to_ollama(tool):
    tool = to_plain(tool)
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("inputSchema", {
                "type": "object", "properties": {}, "additionalProperties": False
            }),
        },
    }


async def run_one_test(session, test, settings, model, model_instructions):
    tools_response = await session.list_tools()
    available_tools = {tool.name: tool for tool in tools_response.tools}
    ollama_tools = [mcp_tool_to_ollama(t) for t in tools_response.tools]
    messages = [
        {"role": "system", "content": model_instructions},
        {"role": "user", "content": test["prompt"]},
    ]
    actual_calls = []
    raw_output = ""
    error = None
    started = time.perf_counter()

    for round_index in range(1, settings["max_model_rounds_per_test"] + 1):
        assistant_message = ollama_chat(
            settings["ollama_url"], model, messages, ollama_tools,
            settings["temperature"], settings["timeout_seconds"],
        )
        messages.append(assistant_message)
        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            raw_output = assistant_message.get("content", "") or ""
            if not raw_output and assistant_message.get("thinking"):
                messages.append({
                    "role": "user",
                    "content": (
                        "Your previous turn did not include a final answer in its content. "
                        "Now provide the required final response in content, following the "
                        "requested format. Do not call tools unless more information is needed."
                    ),
                })
                continue
            if not raw_output:
                error = "Model returned neither a final answer nor a tool call"
            break

        for requested in tool_calls:
            if len(actual_calls) >= settings["max_tool_calls_per_test"]:
                error = "Maximum tool-call count exceeded"
                break
            function = requested.get("function", {})
            tool_name = function.get("name")
            arguments = function.get("arguments", {}) or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            record = {
                "step": len(actual_calls) + 1,
                "tool": tool_name,
                "arguments": arguments,
                "result": None,
                "success": False,
            }
            try:
                if tool_name not in available_tools:
                    raise ValueError(f"Model requested unknown tool: {tool_name}")
                result = await session.call_tool(tool_name, arguments)
                content_parts = []
                for block in (result.content or []):
                    if getattr(block, "type", None) == "text":
                        content_parts.append(block.text)
                result_text = "\n".join(content_parts)
                parsed_result = parse_json_content(result_text)
                record["result"] = parsed_result if parsed_result is not None else result_text
                record["success"] = not bool(getattr(result, "isError", False))
                record["is_error"] = bool(getattr(result, "isError", False))
                tool_reply = result_text
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                tool_reply = json.dumps({"error": record["error"]})
            actual_calls.append(record)
            messages.append({
                "role": "tool",
                "tool_name": tool_name,
                "content": tool_reply,
            })
        if error:
            break
    else:
        error = "Maximum model-round count exceeded"

    parsed_output = parse_model_json(raw_output)
    elapsed = time.perf_counter() - started
    evaluation = evaluate(test, actual_calls, parsed_output, raw_output)
    if error:
        evaluation["task_passed"] = False
    return {
        "test_id": test["id"],
        "model": model,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(elapsed, 3),
        "actual_tool_calls": actual_calls,
        "model_output_raw": raw_output,
        "model_output_parsed": parsed_output,
        "evaluation": evaluation,
        "error": error,
    }


async def main_async(args):
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    settings = spec["settings"]
    selected = set(args.test_ids or [])
    tests = [t for t in spec["tests"] if not selected or t["id"] in selected]
    if selected and selected != {t["id"] for t in tests}:
        missing = selected - {t["id"] for t in tests}
        raise SystemExit(f"Unknown test IDs: {sorted(missing)}")

    env = os.environ.copy()
    root = str(HERE.parents[1])  # repository root: parent of LLM/
    old_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root + (os.pathsep + old_pythonpath if old_pythonpath else "")
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", settings["server_module"]],
        env=env,
    )

    results = []
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            for index, test in enumerate(tests, start=1):
                print(f"[{index}/{len(tests)}] {test['id']} ...", flush=True)
                try:
                    # run_one_test creates a fresh messages list for every test.
                    result = await run_one_test(
                        session, test, settings, args.model, spec["model_instructions"]
                    )
                except Exception as exc:
                    result = {
                        "test_id": test["id"],
                        "model": args.model,
                        "actual_tool_calls": [],
                        "model_output_raw": "",
                        "model_output_parsed": None,
                        "evaluation": {"task_passed": False},
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                results.append(result)
                print("  PASS" if result["evaluation"].get("task_passed") else "  FAIL")

    report = {
        "benchmark_version": spec["benchmark_version"],
        "model": args.model,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "tests": len(results),
            "passed": sum(bool(r["evaluation"].get("task_passed")) for r in results),
            "failed": sum(not bool(r["evaluation"].get("task_passed")) for r in results),
        },
        "results": results,
    }
    output_dir = HERE / "results"
    output_dir.mkdir(exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    output_path = output_dir / f"{safe_model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nPassed {report['summary']['passed']}/{report['summary']['tests']} tests")
    print(f"Report: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--test-ids", nargs="*")
    args = parser.parse_args()
    if not SPEC_PATH.exists():
        raise SystemExit(
            f"Missing {SPEC_PATH}. First run: python -m LLM.mcp_evaluation.prepare_benchmark"
        )
    import asyncio
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
