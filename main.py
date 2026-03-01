from __future__ import annotations

import argparse
import asyncio
import json

from agent_comparisons.graph_agent import run_graph_agent
from agent_comparisons.models import RunResult
from agent_comparisons.tools_agent import run_tools_agent


async def run_single(agent_type: str, n: int) -> RunResult:
    if agent_type == "tools":
        return await run_tools_agent(n)
    if agent_type == "graph":
        return await run_graph_agent(n)
    raise ValueError(f"Unknown agent type: {agent_type}")


async def run_sweep(
    agent_type: str, min_n: int, max_n: int,
) -> list[RunResult]:
    types = ["tools", "graph"] if agent_type == "both" else [agent_type]
    results: list[RunResult] = []
    for t in types:
        for n in range(min_n, max_n + 1):
            result = await run_single(t, n)
            results.append(result)
            _print_result_line(result)
    return results


def _print_result_line(r: RunResult) -> None:
    e = r.evaluation
    status = "PASS" if e.exact_match else "FAIL"
    print(
        f"[{status}] {r.agent_type:5s} n={r.n:2d} | "
        f"in_order={e.steps_in_order}/{r.n} "
        f"tau={e.kendall_tau:+.3f} "
        f"steps={e.total_steps} extra={e.extra_steps} "
        f"missed={e.missed_steps} | "
        f"{r.duration_seconds:.1f}s "
        f"tokens={r.input_tokens + r.output_tokens}",
    )


def _print_summary_table(results: list[RunResult]) -> None:
    print()
    header = (
        f"{'Type':>6} {'N':>3} {'Match':>6} {'Order':>7} "
        f"{'Tau':>7} {'Steps':>6} {'Extra':>6} "
        f"{'Missed':>10} {'Time':>7} {'Tokens':>8}"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        e = r.evaluation
        print(
            f"{r.agent_type:>6} {r.n:>3} "
            f"{'yes' if e.exact_match else 'NO':>6} "
            f"{e.steps_in_order:>3}/{r.n:<3} "
            f"{e.kendall_tau:>+7.3f} "
            f"{e.total_steps:>6} {e.extra_steps:>6} "
            f"{str(e.missed_steps):>10} "
            f"{r.duration_seconds:>6.1f}s "
            f"{r.input_tokens + r.output_tokens:>8}",
        )
    print("=" * len(header))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agent comparison benchmarks",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    tools_p = sub.add_parser("tools", help="Run tools-based agent")
    tools_p.add_argument("--n", type=int, required=True, help="Number of tools")

    graph_p = sub.add_parser("graph", help="Run graph-based agent")
    graph_p.add_argument("--n", type=int, required=True, help="Number of graph nodes")

    sweep_p = sub.add_parser("sweep", help="Sweep over a range of N values")
    sweep_p.add_argument(
        "--type", choices=["tools", "graph", "both"], required=True,
    )
    sweep_p.add_argument("--min", type=int, default=1, help="Minimum N (default: 1)")
    sweep_p.add_argument("--max", type=int, required=True, help="Maximum N")
    sweep_p.add_argument(
        "--json", action="store_true", help="Also emit raw JSON output",
    )

    args = parser.parse_args()

    if args.command in ("tools", "graph"):
        result = asyncio.run(run_single(args.command, args.n))
        _print_result_line(result)
        print(json.dumps(result.model_dump(), indent=2))

    elif args.command == "sweep":
        results = asyncio.run(run_sweep(args.type, getattr(args, "min"), args.max))
        _print_summary_table(results)
        if args.json:
            print(json.dumps([r.model_dump() for r in results], indent=2))


if __name__ == "__main__":
    main()
