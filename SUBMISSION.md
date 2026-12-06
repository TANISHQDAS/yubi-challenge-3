Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Tanishq Das
Institution & Roll Identifier: VIT Bhopal | 23BAI10587
GitHub Repository Link: https://github.com/TANISHQDAS/yubi-challenge-3
Target Commit Hash: a8b59776c234223c5724b9508b4039553b6e1557 (code freeze; see HEAD)

## 1. Problem Definition

Market makers quote two-sided liquidity (`bid`, `ask`) to earn the spread from uninformed flow. Their primary failure mode is **adverse selection**: informed traders, spoofers, and crash waves snipe stale quotes ahead of price moves, leaving naive quoters with toxic inventory. We architect an automated market maker that executes profitable quoting in calm/mixed regimes while staying invariant-safe and resilient under adversarial order flow in a head-to-head tournament.

## 2. Solution Approach with usecase

**User Flow:** Run `uv run mm-agent run` for batch evaluation or `uv run mm-agent serve` for the web workbench.
1. Select regime (`normal`, `toxic_informed`, `spoofing_predatory`, `flash_crash`, `multi_regime`), seed, steps, and risk limits (`Q_max`, `max_drawdown`).
2. `LimitOrderBook` streams observable snapshots/fills to four agents (`amma`, `vanilla_as`, `naive_mm`, `undercutter`) with zero lookahead.
3. Launch **Live Arena** to step tick-by-tick and inject adversarial orders (`Toxic Buy/Sell`, `Spoof Bid/Ask`, `Crash Wave`), or call `POST /api/agent/quote`.

**Decision Trade-Off:** Causal microstructure estimators with analytical Avellaneda-Stoikov control replace black-box RL, yielding deterministic sub-100 us decisions, zero overfitting, and explicit risk bounds.

## 3. User Interface Design wherever applicable

The web workbench (`src/mm_agent/static/index.html`) uses pure HTML/CSS/SVG (zero external CDNs) backed by FastAPI (`/api/tournament`, `/api/benchmark`, `/api/live/*`, `/api/agent/*`). Every control runs live LOB simulations and updates multi-agent equity curves with shaded regime bands, quote envelopes, inventory vs. `±Q_max` rails, toxicity vs. spread charts, leaderboard stats, 8 invariant badges, final LOB depth, and the 25-fill blotter.

## 4. System Architecture & Technical Approach

- **Matching Engine (`lob.py`):** Integer-tick price-time priority LOB (`deque` FIFO levels, `bisect` price keys) with `post_only`, self-trade prevention, maker/taker fees, and exact cash-inventory accounting.
- **Signal & Quoting Stack (`adaptive_mm.py`):**
  - *Anti-Spoof Fair Value:* Caps top-of-book depth at `2.2x` EWMA baseline and dampens microprice weight during cancel storms (`cancelled_bid_qty + cancelled_ask_qty`).
  - *Toxicity Score:* Blends volume-bucketed VPIN (`bucket=16`, `window=10`), dual-timescale EWMA Order Flow Imbalance (`fast_ofi`, `slow_ofi`), and realized 3-tick fill markout feedback into `toxicity ∈ [0, 1]`.
  - *Quoting & Unwind:* Scales Avellaneda-Stoikov risk aversion `γ_eff = γ(1 + 4.0·excess_tox)`, applies Glosten-Milgrom asymmetric skew (`1 + 2.4·|OFI|·excess_tox`) on the exposed side, tapers quote size with inventory, and sends small IOC unwinds when `|q| >= 0.65·Q_max` in toxic storms.

## 5. Invariants, Concurrency & Edge Conditions

`apply_risk_guardrails` enforces hard bounds prior to order entry:
- **Zero Crossed Quotes:** `bid_tick < ask_tick`, integer tick alignment, strictly positive prices/sizes.
- **Inventory Ceiling:** Clips quote size to `Q_max - q` (bid) and `Q_max + q` (ask), ensuring `|q| <= Q_max`.
- **Accounting Conservation:** `Equity_t == Cash_t + Inventory_t * Mid_t` (`0.000000` error) and zero self-trades.
- **Circuit Breaker:** Drawdown `>= max_drawdown` halts passive quoting (`bid_size = ask_size = 0`).
- **Edge Cases Tested:** Empty book sides, spoof storms, flash crashes, seed determinism, live injection, and all 5 regimes (`tests/`).

## 6. Empirical Benchmarks & Performance Metrics

Environment: Windows Python 3.14.6 (`tick=0.01`, `mid=100.0`, `Q_max=40`, `taker_fee=1.5 bps`, `maker_fee=0.0 bps`).
- **Multi-Regime (`seed=42`, 1200 steps):** `amma` ranked #1 (`Net PnL: +3.10`, `Sharpe: 0.84`, `MaxDD: 9.13`, `Max|Q|: 18`, `5-tick Markout: +0.257 ticks`, `p99: 66.2 us`), beating `vanilla_as` (`-5.83`, `MO+5t: -0.909`), `undercutter` (`-69.09`), and `naive_mm` (`-88.08`).
- **Out-of-Sample Benchmark (5 regimes × 5 seeds, 1000 steps):**
  - `normal`: `amma +23.54` vs `naive_mm +22.33`, `undercutter +14.70`, `vanilla_as +7.22`
  - `toxic_informed`: `amma +1.92` vs `naive_mm +2.49`, `undercutter -2.82`, `vanilla_as -5.68`
  - `spoofing_predatory`: `amma +5.69` vs `naive_mm +7.02`, `vanilla_as -1.07`, `undercutter -2.98`
  - `flash_crash`: `amma -44.09` (5/5 wins) vs `vanilla_as -64.20`, `undercutter -487.03`, `naive_mm -677.81`
  - `multi_regime`: `amma +7.40` (5/5 wins; sole profitable agent) vs `vanilla_as -3.26`, `undercutter -47.18`, `naive_mm -51.59`

## 7. Trade-Off Analysis & Scalability Limits

- **Trade-Offs:** Randomized per-step agent ordering eliminates FIFO tie bias in simulation at the cost of ignoring sub-step wire jitter. Pure Python `deque`/`bisect` achieves `~66 us` p99 per-tick latency without native compilation complexity.
- **10× Scale Bottlenecks & Remediation:** At 10× order throughput, Python object allocations (`Fill`, `BookSnapshot` copies) and `list.remove` on price levels degrade tail latency. Remediation: port matching core to Cython/Rust using flat price arrays and incremental L1/L2 delta updates.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Gemini (Antigravity coding assistant) for scaffolding, LOB matching engine, and test/UI implementation.
- **Diagnosed Flaw & Fix:** Initial AI-generated Avellaneda-Stoikov parameters (`gamma=0.08, kappa=1.6`) treated `kappa` as tick-normalized rather than inverse-dollar units ($\text{price}^{-1}$). In $\frac{1}{\gamma}\ln(1+\gamma/\kappa)$, this yielded a `61`-tick half-spread (`122`-tick spread), starving `amma` of benign fills (`88` fills) while informed snipers still swept it. Checking dimensional consistency (`tick=0.01`), we recalibrated to `gamma=1.0, kappa=72.0` (`~1.4` ticks base half-spread) and added a Poisson VPIN deadband (`excess_tox`), lifting multi-regime fills to `894` and turning Net PnL (`+3.10`) and `5`-tick markout (`+0.257` ticks) positive.
