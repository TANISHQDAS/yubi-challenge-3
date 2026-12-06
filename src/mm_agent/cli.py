"""CLI entrypoint for end-to-end execution, benchmarking, tournament, and UI server."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

import uvicorn

from mm_agent.invariants import verify_simulation_invariants
from mm_agent.simulator import SimulationConfig, run_simulation
from mm_agent.types import Regime


def _print_leaderboard(title: str, result) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Rank':<4} {'Agent':<14} {'Net PnL':>10} {'Sharpe':>8} {'MaxDD':>9} "
        f"{'Fills':>7} {'Max|Q|':>7} {'MO+5t':>8} {'p99(us)':>9}"
    )
    print(header)
    print("-" * len(header))
    for rank, m in enumerate(result.leaderboard, start=1):
        print(
            f"{rank:<4} {m.agent_id:<14} {m.net_pnl:>10.2f} {m.sharpe_ratio:>8.2f} "
            f"{m.max_drawdown:>9.2f} {m.total_fills:>7} {m.max_abs_inventory:>7} "
            f"{m.markout_5_ticks:>8.3f} {m.p99_latency_us:>9.1f}"
        )


def cmd_run(args: argparse.Namespace) -> int:
    regime = Regime(args.regime)
    cfg = SimulationConfig(
        regime=regime,
        steps=args.steps,
        seed=args.seed,
        max_inventory=args.max_inventory,
    )
    result = run_simulation(cfg)
    _print_leaderboard(f"End-to-End Adversarial Tournament ({regime.value}, seed={cfg.seed}, steps={cfg.steps})", result)

    inv = verify_simulation_invariants(result, target_agent_id="amma")
    print("\n=== Invariant Verification (amma) ===")
    for name, ok in inv.checks.items():
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:<28} ({inv.details[name]})")

    if args.json_out:
        payload = {
            "config": asdict(cfg),
            "leaderboard": [asdict(m) for m in result.leaderboard],
            "invariants": asdict(inv),
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"\nSaved report to {args.json_out}")

    return 0 if inv.passed else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    regimes = [
        Regime.NORMAL,
        Regime.TOXIC_INFORMED,
        Regime.SPOOFING_PREDATORY,
        Regime.FLASH_CRASH,
        Regime.MULTI_REGIME,
    ]
    seeds = list(range(args.seed, args.seed + args.seeds))
    all_passed = True

    print(f"Running multi-regime out-of-sample benchmark ({len(regimes)} regimes x {len(seeds)} seeds)...")
    for regime in regimes:
        agg: dict[str, list[float]] = {}
        wins = 0
        for s in seeds:
            res = run_simulation(SimulationConfig(regime=regime, steps=args.steps, seed=s))
            inv = verify_simulation_invariants(res, "amma")
            if not inv.passed:
                all_passed = False
            if res.leaderboard[0].agent_id == "amma":
                wins += 1
            for m in res.leaderboard:
                agg.setdefault(m.agent_id, []).append(m.net_pnl)

        summary = ", ".join(
            f"{aid}: {sum(vals)/len(vals):+.2f}"
            for aid, vals in sorted(agg.items(), key=lambda kv: sum(kv[1]), reverse=True)
        )
        print(f"  {regime.value:<20} | amma win rate: {wins}/{len(seeds)} | avg PnL -> {summary}")

    return 0 if all_passed else 1


def cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("mm_agent.api:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm-agent", description="Adversarial Market-Making Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("run", "tournament"):
        p = sub.add_parser(name, help="Run head-to-head adversarial market-making simulation")
        p.add_argument("--regime", default=Regime.MULTI_REGIME.value, choices=[r.value for r in Regime])
        p.add_argument("--steps", type=int, default=1200)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--max-inventory", type=int, default=40)
        p.add_argument("--json-out", default=None)
        p.set_defaults(func=cmd_run)

    b = sub.add_parser("benchmark", help="Run multi-seed out-of-sample benchmark across all regimes")
    b.add_argument("--steps", type=int, default=1000)
    b.add_argument("--seed", type=int, default=100)
    b.add_argument("--seeds", type=int, default=5)
    b.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("serve", help="Start FastAPI server and web dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
