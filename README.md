# MacroShock-FM

[![CI](https://github.com/fatihaydost/macroshock-fm/actions/workflows/ci.yml/badge.svg)](https://github.com/fatihaydost/macroshock-fm/actions/workflows/ci.yml)

Hourly volatility models hit ~90% upper-tail coverage on quiet days, then break down during scheduled Federal Reserve decisions, CPI releases, and Nonfarm Payrolls. MacroShock-FM benchmarks Google's TimesFM 3.0 foundation model zero-shot against supervised tabular baselines (`Log-HAR`, `LightGBM`, L1 `QuantileRegressor`) on hourly intra-bar tail risk (`Garman-Klass`/`Parkinson` `Log-RV` and Amihud `ILaR`) using free CME futures and Binance crypto feeds, paired with proactive event-conditioned conformal calibration (`ECC`) and bar-open SHA-256 live preregistration.

All 48 configurations (208 evaluation reports) run on a single 4 GB RTX 3050 GPU with strict `>= 2026-09-01 UTC` post-release quarantine to prevent pretraining contamination.

![Real post-cutoff 2026-10-28 FOMC episode showing TimesFM 3.0 catching the 10Y Treasury spike while staying flat on Crude Oil](reports/fomc_case_study.png)

## System design

```mermaid
flowchart LR
    A["Yahoo CME 23/5 & Binance 24/7"] --> B["Intra-bar GK / Parkinson / ILaR + Roll-Gap Mask"]
    B --> C["CausalWindow (settled bars + 483-event calendar)"]
    C --> D["Forecaster (no fit): TimesFM 3.0 / HAR / LGBM / QR"]
    D --> E["Horizon-keyed (asset, h) queue: Native / ACI / VCPI / ECC"]
    E --> F["Post-cutoff eval (Wilson 95% CI) & h=2 SHA-256 locks"]
```

## Main results

Across 272 strictly post-cutoff CME shock asset-hours (`h=1`, common strict origin grid over `ES=F`, `NQ=F`, `ZN=F`, `GC=F`, `6E=F`, `HG=F`, `CL=F`, `NG=F`), zero-shot TimesFM 3.0 with a binary `0/1` schedule flag outperforms expanding `LightGBM` and L1 `QuantileRegressor`, and tracks two-year supervised `Log-HAR + Cal` within `0.0037` `Pinball(q90)` while keeping calm `W(q90-q10)` intervals 7.9% sharper.

![Post-cutoff benchmark overview comparing model rankings and proactive ECC-Pure vs reactive ACI and VCPI](reports/benchmark_overview.png)

| Model (strictly `>= 2026-09-01 UTC`, `h=1`) | Shock Pinball(q90) | Shock Cov90 (Wilson 95% CI) | Shock Winkler 80% | Calm W(q90-q10) | FOMC Cov90 |
| --- | --- | --- | --- | --- | --- |
| Supervised `Log-HAR + Cal` (expanding Ridge) | 0.1481 | 90.4% [86.4, 93.4] | 2.839 | 2.212 | 93.8% |
| TimesFM 3.0 `Binary 0/1` (`ctx=2048`) | 0.1518 | 85.7% [81.0, 89.3] | 2.948 | 2.037 | 68.8% |
| TimesFM 3.0 `Binary 0/1` (`ctx=8192`) | 0.1547 | 83.8% [79.0, 87.7] | 2.995 | 2.127 | 81.2% |
| TimesFM 3.0 `Signed Ramp` (`ctx=8192`) | 0.1660 | 80.9% [75.8, 85.1] | 3.237 | 2.155 | 81.2% |
| Supervised `LightGBM + Cal` (quantile) | 0.1993 | 75.0% [69.5, 79.8] | 3.958 | 2.225 | 50.0% |
| TimesFM 3.0 `HoD only` (`ctx=8192`) | 0.3183 | 74.3% [68.8, 79.1] | 4.893 | 2.182 | 25.0% |
| Supervised `QuantileReg + Cal` (L1 `alpha=0.01`) | 0.3619 | 69.5% [63.8, 74.7] | 5.469 | 2.201 | 25.0% |

- In-context scaling tracks event rarity: six-weekly FOMC coverage climbed monotonically from 18.8% (`ctx=512`) to 81.2% (`ctx=8192`), widening `W(q90-q50)` by +32.9% on FOMC hours (`1.106` calm to `1.469`) while holding `CL=F` and `NG=F` negative controls at 100% coverage with zero tail inflation. On 24/7 crypto (`BTCUSDT`, `ETHUSDT`), error dropped monotonically through strict `ctx=15,360` (`Log-RV`: `0.2958 -> 0.2192`; `ILaR`: `0.0485 -> 0.0413`).
- Binary `0/1` indicators beat exponential signed ramps in 6/6 paired ablations (`CME Log-RV`, `ILaR`, and a 12-family calendar). Inside TimesFM 3.0, future covariates pass step-wise through `pre_transformer_resblock` after RevIN; sharp `0/1` impulses localize cleanly on the shock hour, whereas exponential ramps leak signal into quiet pre-event bars.
- Shallow GBDT splits (`LightGBM`) and L1 shrinkage (`QuantileReg`) suppress ~0.2%-frequency calendar indicators. Unpenalized/L2 `Log-HAR + Cal` avoids that shrinkage and keeps an edge on `CME Log-RV (GK)` and `ILaR`, while zero-shot TimesFM 3.0 `T3@2048` edges it on `Parkinson Log-RV` (`0.1618` vs `0.1623`).
- On `DenseContiguousGrid` (1,406 contiguous post-cutoff hours), reactive `ACI` and `VCPI` react one hour too late for isolated macro spikes. Proactive two-sided `ECC-Pure` (using hierarchical `ALL_MACRO` shrinkage that excludes `EIA_OIL`/`EIA_GAS` to protect energy negative controls) cuts shock `Pinball(q90)` by 44.8% on `QuantileReg` and 14.4% on `LightGBM` while narrowing calm bands; on already calibrated models (`T3@2048`, `Log-HAR`), a three-month cold start (`n=2` FOMCs, `n=3` CPIs) introduces small-sample bucket variance, which is why `--include-pre-cutoff` (`ECC-Warmed`) is kept as a separate sensitivity path.

All 48 cells, `ILaR` / `Parkinson` / `full_12` / `Crypto 24/7` ablations, and the four diagnostic figures (`context_scaling.png`, `binary_vs_ramp.png`, `calibration_tradeoff.png`, `negative_control_heatmap.png`) are in [docs/RESULTS.md](docs/RESULTS.md) and [reports/summary.md](reports/summary.md).

## Live December 2026 preregistration

Three post-cutoff months give wide Wilson intervals, so `macroshock seal` writes canonical LF JSON plus a `.sha256` digest strictly before each release bar opens (`h=2`, `origin_ts <= sealed_at < shock_hour`, closed bars only), and `macroshock score` verifies digest integrity and grades settlement after `shock_hour + 1h`.

| Event | Release (UTC) | Seal deadline (`h=2`) | Scope | Status |
| --- | --- | --- | --- | --- |
| `2026-12-04_NFP` | 2026-12-04 13:30 | `< 13:00` | CME + Crypto (20 locks) | Missed (not sealed) |
| `2026-12-09_FOMC` | 2026-12-09 19:00 | `< 19:00` | CME + Crypto (20 locks) | Sealed 18:29Z (`0ce497a`) · Scored 20/20 `sha256_ok` (`73e11a0`) |
| `2026-12-10_CPI` | 2026-12-10 13:30 | `< 13:00` | CME + Crypto (20 locks) | Sealed 12:29Z (`e2439d7`) · Scored 20/20 `sha256_ok` (`dfd146e`) |

Across the 40 scored live locks (`n=2` events, 16 CME and 4 Crypto asset-hours per model; full JSON and `.scorecard.json` records in [locks/](locks/)), `TimesFM 3.0 ctx=8192 + ECC-Pure` led CME `ILaR` (`0.0498` Pinball q90, `15/16` hits vs `Log-HAR + Cal` `0.0689`, `14/16`), while native `TimesFM 3.0 ctx=8192` posted the lowest CME `Log-RV` Pinball (`0.1206`, `12/16` hits; `Log-HAR + Cal` `0.1484` at `14/16`, `ECC-Pure` `0.1770` at `14/16`). On Crypto, native TimesFM missed FOMC (`0/2`), and `ECC-Pure` restored `4/4` coverage across both targets (`ILaR` `0.0213` vs `Log-HAR` `0.0191`; `Log-RV` `0.1434` vs `0.1313`) at the cost of wider cold-start intervals on the milder CPI shock. With `n=2` live events, these locks serve as tamper-evident out-of-sample checks rather than a replacement for the post-cutoff benchmark above.

## Engineering and leakage controls

- Single-method `Forecaster` Protocol with no public `fit()`; `extract_window` enforces `bar_open + 1h <= origin_ts`, verified by a 1,000x future-mutation oracle asserting bit-identical outputs across every baseline.
- `RegimeMixingError` blocks pooling pre-cutoff (`< 2026-09-01 UTC`), strict post-cutoff, and live forecasts in `evaluate()`, and reporting renders regimes in separate panels.
- Intra-bar `Garman-Klass` / `Parkinson` estimators with explicit `ROLL_GAP` masking (`>2.5%` open-to-prior-close jumps; 19 on `CL=F`, 80 on `NG=F`), UTC-first hourly flooring for DST safety, and separate `CME 23/5` / `Crypto 24/7` grids with zero weekend padding.
- Official 483-event UTC calendar (`data/macro_calendar_2024_2026.json`) across 12 families, excluding variable-time Bank of Japan meetings and passing empirical CME uplift alignment (`160/160`, `CPI 31.2x`, `NFP 30.3x`, `FOMC 9.3x`, `EIA_GAS 1.9x`).

Design trade-offs and canonical domain terms: [docs/adr/](docs/adr/) (`ADR-0001` through `ADR-0005`) and [GLOSSARY.md](GLOSSARY.md).

## Quickstart

Python 3.12+ and [uv](https://docs.astral.sh/uv/). The 46 offline tests run in ~5 seconds with no network calls and no model weights.

```bash
uv sync                                       # core + baselines + tests
uv run pytest -m "not live and not gpu" -v

uv sync --extra timesfm                       # optional PyTorch + TimesFM 3.0
uv run macroshock fetch --panel all
uv run macroshock validate-cal --tier full_12
uv run macroshock run-matrix --suite all --dry-run
```

## License

Code, tests, calendar data, and static outputs are [Apache-2.0](LICENSE). TimesFM 3.0 weights (`google/timesfm-3.0-pytorch`) fall under Google's `timesfm-non-commercial-license-v1.0` and are never stored in this repo (`WeightHygieneError` rejects repo-local paths).
