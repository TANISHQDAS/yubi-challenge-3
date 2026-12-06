# Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent

An end-to-end **Adversarial Market-Making Agent (`AdaptiveToxicityMM`)**, deterministic **Price-Time Priority Limit Order Book (LOB)**, **Multi-Regime Adversarial Market Simulator**, and **Head-to-Head Tournament Workbench** (CLI + FastAPI + minimal interactive web dashboard).

---

## One-Command Execution

Run the complete end-to-end tournament simulation and runtime invariant verification on sample evaluation data (completes in ~2 seconds):

```bash
uv run mm-agent run
```

Or via `Makefile` / Docker:

```bash
make run
# or containerized:
docker build -t yubi-mm-agent . && docker run --rm yubi-mm-agent
```

### Other Commands

- **Run all automated unit, edge-case, and invariant tests:**
  ```bash
  uv run pytest -v
  # or: make test
  ```
- **Run multi-regime out-of-sample benchmark (5 regimes x 5 seeds):**
  ```bash
  uv run mm-agent benchmark
  # or: make benchmark
  ```
- **Launch the interactive Web Workbench (`http://127.0.0.1:8000`):**
  ```bash
  uv run mm-agent serve --host 127.0.0.1 --port 8000
  # or: make ui
  ```

---

## Architecture & Execution Flow

```text
  Market Regimes (Normal / Toxic Informed / Spoofing / Flash Crash)
                                │
                                ▼
  ┌──────────────────────────────────────────────────────────┐
  │ LimitOrderBook (src/mm_agent/lob.py)                     │
  │  • Integer-tick price-time priority (FIFO deque/level)   │
  │  • Self-trade prevention & post-only enforcement         │
  │  • Exact cash + inventory accounting conservation        │
  └───────────────┬──────────────────────────▲───────────────┘
                  │ BookSnapshot             │ QuoteIntent / IOC
                  ▼                          │
  ┌──────────────────────────────────────────┴───────────────┐
  │ AdaptiveToxicityMM (src/mm_agent/agents/adaptive_mm.py)  │
  │  1. Anti-Spoof Capped Microprice & Cancel-Storm Damping  │
  │  2. VPIN Volume-Bucket Imbalance + EWMA OFI Drift        │
  │  3. Online Realized Fill-Markout Feedback                │
  │  4. Toxicity-Modulated Avellaneda-Stoikov + GM Skew      │
  │  5. Hard Risk Guardrails (Q_max, Bid<Ask, Kill-Switch)   │
  └──────────────────────────────────────────────────────────┘
                  │
                  ▼
  Head-to-Head Tournament vs Vanilla AS, Naive MM, Undercutter
                  │
                  ▼
  Invariant Verifier (src/mm_agent/invariants.py) & UI (src/mm_agent/api.py)
```

### Repository Structure

```text
yubi-challenge-3/
├── README.md                  # Execution flow and run commands
├── SUBMISSION.md              # Technical write-up (<= 800 words)
├── Dockerfile                 # Reproducible container definition
├── Makefile                   # One-command task shortcuts
├── pyproject.toml             # Pinned Python dependencies
├── uv.lock                    # Frozen dependency lockfile
├── src/mm_agent/
│   ├── types.py               # Core LOB, quote, fill, and telemetry dataclasses
│   ├── lob.py                 # Price-time priority Limit Order Book engine
│   ├── simulator.py           # Multi-regime adversarial simulator & tournament
│   ├── metrics.py             # Sharpe, Sortino, MaxDD, markout, latency percentiles
│   ├── invariants.py          # Runtime & post-run invariant verification suite
│   ├── cli.py                 # CLI entrypoint (`run`, `tournament`, `benchmark`, `serve`)
│   ├── live.py                # Stateful live arena & standalone quoting session wrapper
│   ├── api.py                 # FastAPI REST endpoints (batch, live arena, agent quote API)
│   ├── static/index.html      # Minimal interactive tournament, live injection & replay UI
│   └── agents/
│       ├── base.py            # BaseMarketMaker + `apply_risk_guardrails`
│       ├── adaptive_mm.py     # Flagship AdaptiveToxicityMM agent
│       └── baselines.py       # VanillaAvellanedaStoikovMM, NaiveSymmetricMM, SpreadUndercutterMM
└── tests/
    ├── test_lob.py            # Matching engine, STP, post-only, and conservation tests
    ├── test_agents.py         # Guardrail, toxicity, determinism, and multi-regime invariants
    └── test_api.py            # FastAPI & UI integration tests
```
