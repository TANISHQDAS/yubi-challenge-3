"""FastAPI server for interactive market-making tournament, replay, and invariants."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mm_agent.invariants import verify_simulation_invariants
from mm_agent.simulator import SimulationConfig, run_simulation
from mm_agent.types import Regime

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Yubi Adversarial Market-Making Workbench", version="0.1.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TournamentRequest(BaseModel):
    regime: Regime = Regime.MULTI_REGIME
    steps: int = Field(default=1200, ge=100, le=3000)
    seed: int = Field(default=42, ge=0, le=1_000_000)
    max_inventory: int = Field(default=40, ge=5, le=200)
    base_quote_size: int = Field(default=4, ge=1, le=20)
    toxicity_sensitivity: float = Field(default=1.0, ge=0.1, le=3.0)
    max_drawdown: float = Field(default=250.0, ge=10.0, le=5000.0)


class BenchmarkRequest(BaseModel):
    steps: int = Field(default=800, ge=200, le=2000)
    seed: int = Field(default=100, ge=0, le=1_000_000)
    seeds: int = Field(default=5, ge=1, le=10)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/tournament")
def run_tournament_endpoint(req: TournamentRequest) -> dict:
    cfg = SimulationConfig(
        regime=req.regime,
        steps=req.steps,
        seed=req.seed,
        max_inventory=req.max_inventory,
        base_quote_size=req.base_quote_size,
        toxicity_sensitivity=req.toxicity_sensitivity,
        max_drawdown=req.max_drawdown,
    )
    res = run_simulation(cfg)
    inv = verify_simulation_invariants(res, "amma")

    amma_trace = res.telemetry["amma"]
    equity_curves = {
        aid: [t.equity for t in trace]
        for aid, trace in res.telemetry.items()
    }

    return {
        "config": {
            "regime": cfg.regime.value,
            "steps": cfg.steps,
            "seed": cfg.seed,
            "max_inventory": cfg.max_inventory,
            "base_quote_size": cfg.base_quote_size,
            "toxicity_sensitivity": cfg.toxicity_sensitivity,
            "max_drawdown": cfg.max_drawdown,
            "tick_size": cfg.tick_size,
        },
        "leaderboard": [asdict(m) for m in res.leaderboard],
        "invariants": asdict(inv),
        "series": {
            "steps": list(range(cfg.steps)),
            "mid": [round(x, 4) for x in res.mid_series],
            "fundamental": [round(x, 4) for x in res.fundamental_series],
            "regimes": res.regime_series,
            "equities": equity_curves,
            "amma": {
                "inventory": [t.inventory for t in amma_trace],
                "bid": [t.bid_price for t in amma_trace],
                "ask": [t.ask_price for t in amma_trace],
                "fair_value": [t.fair_value for t in amma_trace],
                "toxicity": [t.toxicity for t in amma_trace],
                "vpin": [t.vpin for t in amma_trace],
                "spread_ticks": [t.effective_spread_ticks for t in amma_trace],
            },
        },
        "final_book": {
            "mid_price": round(res.final_snapshot.mid_price, 4),
            "microprice": round(res.final_snapshot.microprice, 4),
            "spread_ticks": res.final_snapshot.spread_ticks,
            "bids": [asdict(lvl) for lvl in res.final_snapshot.bids],
            "asks": [asdict(lvl) for lvl in res.final_snapshot.asks],
        },
        "recent_fills": [
            {
                "trade_id": f.trade_id,
                "step": f.step,
                "price": f.price,
                "qty": f.qty,
                "side": f.aggressor_side.value,
                "maker": f.maker_id,
                "taker": f.taker_id,
            }
            for f in res.fills[-25:][::-1]
        ],
    }


@app.post("/api/benchmark")
def run_benchmark_endpoint(req: BenchmarkRequest) -> dict:
    regimes = [
        Regime.NORMAL,
        Regime.TOXIC_INFORMED,
        Regime.SPOOFING_PREDATORY,
        Regime.FLASH_CRASH,
        Regime.MULTI_REGIME,
    ]
    seeds = list(range(req.seed, req.seed + req.seeds))
    rows = []
    for regime in regimes:
        agg: dict[str, list[float]] = {}
        wins = 0
        inv_ok = 0
        for s in seeds:
            res = run_simulation(SimulationConfig(regime=regime, steps=req.steps, seed=s))
            inv = verify_simulation_invariants(res, "amma")
            if inv.passed:
                inv_ok += 1
            if res.leaderboard[0].agent_id == "amma":
                wins += 1
            for m in res.leaderboard:
                agg.setdefault(m.agent_id, []).append(m.net_pnl)
        rows.append(
            {
                "regime": regime.value,
                "amma_wins": wins,
                "total_runs": len(seeds),
                "invariants_passed": inv_ok,
                "avg_pnl": {
                    aid: round(sum(vals) / len(vals), 2)
                    for aid, vals in agg.items()
                },
            }
        )
    return {"seeds": seeds, "steps": req.steps, "results": rows}
