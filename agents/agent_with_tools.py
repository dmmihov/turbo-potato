"""Benchmark dynamic tool orchestration using structured outputs.

Hypothesis:
- The agent-with-tools pattern can autonomously coordinate a deep multi-step tool
  chain without explicit orchestration logic in application code.

Method:
- Generate `depth` tools at runtime (`tool_1 ... tool_n`) and matching structured
  output schemas (`step_1 ... step_n`).
- Ask only once for sequential execution; do not enforce order in code.
- Record a tool-call trace and evaluate post-run metrics.

Output:
- `run_tools_agent(...)` returns machine-readable metrics and trace for one run.
- `run_trials(...)` aggregates repeated runs for reliability analysis.
"""

import asyncio
import json
import os
from typing import Any, Literal

import dotenv
import logfire
from pydantic import BaseModel, create_model
from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits

dotenv.load_dotenv()

logfire.configure(
    send_to_logfire="if-token-present",
    token=os.getenv("LOGFIRE_KEY", None),
    service_name="agent-with-tools",
    environment=os.getenv("LOGFIRE_ENVIRONMENT", None),
)
logfire.instrument_pydantic_ai()


def _step_name_literal(max_step: int) -> Any:
    """Build Literal['step_1', ..., f'step_{max_step}'] for dynamic models."""
    return Literal.__getitem__(tuple(f"step_{i}" for i in range(1, max_step + 1)))


def _to_jsonable(value: Any) -> Any:
    """Recursively normalize values into JSON-serializable primitives."""
    if isinstance(value, BaseModel):
        return {k: _to_jsonable(v) for k, v in value.model_dump().items()}
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _create_tools_agent(
    model: str,
    depth: int,
    tool_call_log: list[dict[str, Any]],
) -> Agent[None, BaseModel]:
    """Create a dynamically generated tools agent for one benchmark run."""
    if depth < 1:
        raise ValueError("depth must be >= 1")

    main_agent = Agent[None, BaseModel](
        model=model,
        instructions="You are a helpful assistant that can use tools to help the user.",
        output_type=create_model(
            f"StructuredOutput_{str(depth)}",
            step_name=(_step_name_literal(depth), ...),
            status=(str, ...),
            data=(str, ...),
        )
    )

    output_models: dict[int, type] = {
        i: create_model(
            f"StructuredOutput_{str(i)}",
            step_name=(Literal.__getitem__((f"step_{i}",)), ...),
            status=(str, ...),
            data=(str, ...),
        )
        for i in range(1, depth + 1)
    }

    for i in range(1, depth + 1):
        previous_output_model = output_models.get(i - 1)
        _register_tool(
            main_agent,
            model=model,
            idx=i,
            output_model=output_models[i],
            previous_output_model=previous_output_model,
            tool_call_log=tool_call_log,
        )

    return main_agent


def _register_tool(
    main_agent: Agent,
    model: str,
    idx: int,
    output_model: type,
    previous_output_model: type | None = None,
    tool_call_log: list[dict[str, Any]] | None = None,
) -> None:
    tool_name = f"tool_{str(idx).lower()}"

    sub_agent: Agent = Agent(
        model=model,
        output_type=output_model,
        instructions=(
            f"You are step_{idx}. Return structured data for this step. "
            f"Set step_name exactly to 'step_{idx}'."
        ),
    )

    step_index = idx  # capture for closure

    async def _tool_fn(
        ctx: RunContext,
        previous_step_output: Any = None,
    ) -> dict[str, Any]:
        r = await sub_agent.run(
            f"Process step_{step_index}. Use {previous_step_output} as input.",
            usage=ctx.usage,
        )
        output_payload = r.output.model_dump()
        if tool_call_log is not None:
            tool_call_log.append(
                {
                    "tool": tool_name,
                    "step_index": step_index,
                    "input": _to_jsonable(previous_step_output),
                    "output": _to_jsonable(output_payload),
                }
            )
        return output_payload

    _tool_fn.__annotations__["previous_step_output"] = previous_output_model or Any
    _tool_fn.__name__ = tool_name
    _tool_fn.__qualname__ = tool_name
    _tool_fn.__doc__ = f"Execute step {idx} using the previous_step_output as input."

    main_agent.tool(_tool_fn)


async def run_tools_agent(
    model: str,
    depth: int,
    request_limit: int | None = None,
) -> dict[str, Any]:
    """Run one benchmark trial and return final output + telemetry metrics."""
    tool_call_log: list[dict[str, Any]] = []

    agent = _create_tools_agent(model, depth, tool_call_log=tool_call_log)
    effective_request_limit = (
        _recommended_request_limit(depth)
        if request_limit is None
        else request_limit
    )
    if effective_request_limit < depth:
        raise ValueError(
            "request_limit must be >= depth to allow one tool call per step."
        )

    agent_result = await agent.run(
        f"Execute all {depth} tools in sequential order, from tool_1 to tool_{depth}.",
        deps=None,
        usage_limits=UsageLimits(request_limit=effective_request_limit),
    )

    final_output = agent_result.output.model_dump()
    metrics = _analyze_trace(depth=depth, tool_call_log=tool_call_log)

    return {
        "config": {
            "model": model,
            "depth": depth,
            "request_limit": effective_request_limit,
        },
        "final_output": _to_jsonable(final_output),
        "tool_trace": _to_jsonable(tool_call_log),
        "metrics": _to_jsonable(metrics),
    }


def _expected_tool_sequence(depth: int) -> list[str]:
    return [f"tool_{i}" for i in range(1, depth + 1)]


def _analyze_trace(depth: int, tool_call_log: list[dict[str, Any]]) -> dict[str, Any]:
    expected_tools = _expected_tool_sequence(depth)
    called_tools = [event["tool"] for event in tool_call_log]

    expected_idx = 0
    for tool in called_tools:
        if expected_idx < depth and tool == expected_tools[expected_idx]:
            expected_idx += 1

    all_tools_called = len(set(expected_tools) & set(called_tools)) == depth
    ordered_coverage_depth = expected_idx
    full_ordered_coverage = expected_idx == depth

    return {
        "depth": depth,
        "expected_tools": expected_tools,
        "called_tools": called_tools,
        "called_count": len(called_tools),
        "unique_called_count": len(set(called_tools)),
        "all_tools_called": all_tools_called,
        "ordered_coverage_depth": ordered_coverage_depth,
        "full_ordered_coverage": full_ordered_coverage,
    }


def _recommended_request_limit(depth: int) -> int:
    """Return a conservative request budget for deep tool chains."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    # The main agent can require several model turns to drive each tool call.
    # Use a depth-scaled budget to avoid tripping the default request_limit=50.
    return max(50, depth * 3 + 10)




async def run_trials(
    model: str,
    depth: int,
    trials: int,
    request_limit: int | None = None,
) -> dict[str, Any]:
    """Run repeated benchmark trials and report aggregate reliability metrics."""
    if trials < 1:
        raise ValueError("trials must be >= 1")

    runs: list[dict[str, Any]] = []
    for _ in range(trials):
        runs.append(
            await run_tools_agent(
                model=model,
                depth=depth,
                request_limit=request_limit,
            )
        )

    fully_covered = sum(1 for run in runs if run["metrics"]["all_tools_called"])
    fully_ordered = sum(1 for run in runs if run["metrics"]["full_ordered_coverage"])
    avg_ordered_coverage = sum(
        run["metrics"]["ordered_coverage_depth"] for run in runs
    ) / trials

    return {
        "config": {
            "model": model,
            "depth": depth,
            "trials": trials,
            "request_limit": (
                _recommended_request_limit(depth)
                if request_limit is None
                else request_limit
            ),
        },
        "aggregate_metrics": {
            "all_tools_called_rate": fully_covered / trials,
            "full_ordered_coverage_rate": fully_ordered / trials,
            "average_ordered_coverage_depth": avg_ordered_coverage,
        },
        "runs": runs,
    }


if __name__ == "__main__":
    benchmark_result = asyncio.run(run_trials(model="gpt-5-mini", depth=75, trials=1))
    print(json.dumps(benchmark_result, indent=2))
