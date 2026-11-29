# MacroShock-FM

Hourly risk models for financial markets look well-calibrated on quiet days, hitting roughly 90% upper-tail coverage when nothing is on the calendar, then break down during the exact hours when scheduled Federal Reserve decisions, US inflation prints, or payroll reports hit the tape. I built MacroShock-FM to test whether Google's TimesFM 3.0 foundation model can pick up those scheduled shocks zero-shot from long historical context on free, keyless market data, and whether proactive event-conditioned conformal calibration (`ECC`) closes the remaining coverage gap better than reactive baselines (`ACI`, `VCPI`) without inflating calm-hour risk bands.

All 48 benchmark cells (208 strict post-cutoff evaluation reports covering `2026-09-01 UTC` to `2026-11-29 UTC`, zero pretraining contamination) ran end to end on a single 4 GB RTX 3050 laptop GPU with zero out-of-memory errors. On 272 post-cutoff CME asset-shock hours (`Log-RV GK`, `h=1`), adding a simple `0/1` event indicator and scaling context from 512 to 2,048 hours cut TimesFM 3.0 shock `Pinball(q90)` by 41.1% (`0.2578` to `0.1518`, `85.7%` coverage), decisively outperforming two-year expanding `LightGBM` (`0.1993`, `75.0%`) and L1 `QuantileRegressor` (`0.3619`, `69.5%`), while coming within `0.0037` of a two-year supervised `Log-HAR + Calendar` model (`0.1481`, `90.4%`) with 7.9% sharper calm intervals (`2.037` vs `2.212`).

Before settling on this benchmark, I dropped several earlier financial forecasting ideas on live data because they either chased noisy directional returns, leaked futures contract rollovers, or required paid data feeds. MacroShock-FM focuses strictly on hourly intra-bar tail volatility (`Log-RV`) and illiquidity-at-risk (`ILaR`) across free Yahoo Finance CME continuous futures and Binance USDT perpetuals, separated by trading schedule and guarded against pretraining leakage.

## Strict post-cutoff benchmark results (RTX 3050, 48 cells / 208 reports)

All tables and figures below come from the full reproducible run saved in [reports/summary.md](reports/summary.md) and [reports/reports.json](reports/reports.json) (`timesfm==3.0.2`, `google/timesfm-3.0-pytorch` FP32, `max_ffill_bars=168`, `2026-09-01T00:00:00Z` to `2026-11-29T11:00:00Z`, strictly post-cutoff). Every `CME 23/5` core cell is evaluated on the exact same common origin set (`210` origins, `n=272` asset-shock hours across `FOMC`, `CPI`, `NFP`, `EIA_OIL`, `EIA_GAS`, plus `n=1,408` calm asset-hours).

### 1. Core `CME 23/5` `Log-RV (GK)` (`h=1`, Native, strict post-cutoff)

| Model / configuration (`tier1_core`, `h=1`) | Shock Pinball(q90) | Shock Mean Pinball | Shock Cov90 (Wilson 95% CI) | Shock Winkler 80% | Calm W(q90-q10) | FOMC Cov90 | CPI Cov90 | NFP Cov90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Supervised `Log-HAR + Cal (B1)` (expanding) | **0.1481** | **0.2467** | **90.4%** [86.4, 93.4] | **2.839** | 2.212 | 93.8% | 70.8% | 91.7% |
| TimesFM 3.0 `T3` (Binary `0/1`, `ctx=2048`) | **0.1518** | 0.2590 | 85.7% [81.0, 89.3] | 2.948 | **2.037** | 68.8% | 70.8% | 79.2% |
| TimesFM 3.0 `T3` (Binary `0/1`, `ctx=8192`) | 0.1547 | 0.2633 | 83.8% [79.0, 87.7] | 2.995 | 2.127 | **81.2%** | 45.8% | 79.2% |
| TimesFM 3.0 `T3` (`ctx=15360`, `truncate_and_record`) | 0.1562 | 0.2610 | 83.5% [78.6, 87.4] | 2.997 | 2.134 | 75.0% | 45.8% | 83.3% |
| TimesFM 3.0 `T4` (Signed Ramp, `ctx=8192`) | 0.1660 | 0.2815 | 80.9% [75.8, 85.1] | 3.237 | 2.155 | 81.2% | 41.7% | 79.2% |
| TimesFM 3.0 `T4` (Signed Ramp, `ctx=2048`) | 0.1677 | 0.2798 | 82.0% [77.0, 86.1] | 3.206 | 2.061 | 62.5% | 66.7% | 75.0% |
| Supervised `LightGBM + Cal` (expanding) | 0.1993 | 0.3541 | 75.0% [69.5, 79.8] | 3.958 | 2.225 | 50.0% | 33.3% | 54.2% |
| TimesFM 3.0 `T3` (Binary `0/1`, `ctx=512`) | 0.2578 | 0.3202 | 80.5% [75.4, 84.8] | 4.160 | 2.084 | 18.8% | 45.8% | 66.7% |
| TimesFM 3.0 `T2` (HoD only, `ctx=8192`) | 0.3183 | 0.3681 | 74.3% [68.8, 79.1] | 4.893 | 2.182 | 25.0% | 29.2% | 50.0% |
| TimesFM 3.0 `T1` (Univariate, `ctx=8192`) | 0.3358 | 0.3721 | 72.1% [66.4, 77.1] | 5.036 | 2.050 | 25.0% | 29.2% | 45.8% |
| Supervised `Log-HAR (B0)` (no calendar) | 0.3456 | 0.3954 | 73.9% [68.4, 78.8] | 5.276 | 2.233 | 25.0% | 29.2% | 41.7% |
| Supervised `QuantileReg + Cal` (L1 `alpha=0.01`) | 0.3619 | 0.4074 | 69.5% [63.8, 74.7] | 5.469 | 2.201 | 25.0% | 25.0% | 41.7% |

![Context-length scaling across strict post-cutoff CME shocks](reports/context_scaling.png)

![Covariate encoding ablation comparing Univariate, HoD-only, Binary 0/1, and Signed Ramp](reports/binary_vs_ramp.png)

### 2. Proactive `ECC-Pure` vs reactive `ACI` and `VCPI` (`DenseContiguousGrid`, 1,406 contiguous post-cutoff hours, `h=1`)

| Base forecaster (`CME 23/5`, `Log-RV GK`) | Calibration policy | Shock Pinball(q90) | Shock Cov90 | Calm Cov90 | Calm W(q90-q10) | FOMC Cov90 | CPI Cov90 | NFP Cov90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `QuantileReg + Cal` (`r24`) | Native | 0.3620 | 69.5% | 91.0% | 2.250 | 25.0% | 25.0% | 41.7% |
| `QuantileReg + Cal` (`r24`) | Reactive `ACI` | 0.3734 | 71.3% | 90.3% | 2.345 | 25.0% | 25.0% | 33.3% |
| `QuantileReg + Cal` (`r24`) | Reactive `VCPI` | 0.3621 | 69.5% | 90.3% | 2.228 | 18.8% | 29.2% | 37.5% |
| `QuantileReg + Cal` (`r24`) | **Proactive `ECC-Pure`** | **0.1997** (-44.8%) | **79.8%** | 88.9% | **2.181** | **81.2%** | **75.0%** | **66.7%** |
| `LightGBM + Cal` (`r24`) | Native | 0.2006 | 74.6% | 91.1% | 2.221 | 50.0% | 33.3% | 54.2% |
| `LightGBM + Cal` (`r24`) | Reactive `ACI` | 0.2239 | 77.2% | 90.2% | 2.185 | 37.5% | 37.5% | 54.2% |
| `LightGBM + Cal` (`r24`) | Reactive `VCPI` | 0.2057 | 73.9% | 89.9% | 2.105 | 43.8% | 37.5% | 54.2% |
| `LightGBM + Cal` (`r24`) | **Proactive `ECC-Pure`** | **0.1718** (-14.4%) | **80.5%** | 88.1% | **2.056** | **87.5%** | **79.2%** | **58.3%** |
| `TimesFM 3.0 T3 @ 2048` | Native | **0.1518** | **85.7%** | 89.9% | **1.976** | 68.8% | 70.8% | 79.2% |
| `TimesFM 3.0 T3 @ 2048` | Reactive `ACI` | 0.1716 | 83.5% | 90.1% | 2.122 | 62.5% | 75.0% | 66.7% |
| `TimesFM 3.0 T3 @ 2048` | Reactive `VCPI` | 0.1531 | 85.7% | 90.2% | 2.038 | 68.8% | 70.8% | 75.0% |
| `TimesFM 3.0 T3 @ 2048` | Proactive `ECC-Pure` | 0.1634 | 84.6% | 89.8% | 2.028 | 68.8% | **83.3%** | 75.0% |
| `Log-HAR + Cal (B1)` | Native | 0.1481 | 90.4% | 90.6% | 2.212 | 93.8% | 70.8% | 91.7% |
| `Log-HAR + Cal (B1)` | Reactive `VCPI` | **0.1474** | 90.1% | 90.2% | 2.188 | 93.8% | 70.8% | 87.5% |

![Calibration trade-off comparing Native, ACI, VCPI, and ECC-Pure on dense post-cutoff hours](reports/calibration_tradeoff.png)

![Asset-selective FOMC vs EIA negative-control heatmap](reports/negative_control_heatmap.png)

### 3. Targeted ablations (`ILaR`, `Parkinson`, `full_12`, and `Crypto 24/7` up to strict `ctx=15,360`)

| Ablation slice (`h=1`, strict post-cutoff) | Model / configuration | Shock Pinball(q90) | Shock Cov90 (Wilson 95% CI) | Calm W(q90-q10) |
| --- | --- | --- | --- | --- |
| `CME 23/5` `Log-RV (Parkinson)` (`n=272`) | **TimesFM 3.0 `T3 @ 2048` (Native)** | **0.1618** | 85.3% [80.6, 89.0] | **2.153** |
| `CME 23/5` `Log-RV (Parkinson)` (`n=272`) | Supervised `Log-HAR + Cal (B1)` (Native) | 0.1623 | 89.0% [84.7, 92.2] | 2.310 |
| `CME 23/5` `ILaR (GK)` (`n=272`) | Supervised `Log-HAR + Cal (B1)` (Native) | **0.0531** | 90.4% [86.4, 93.4] | 0.849 |
| `CME 23/5` `ILaR (GK)` (`n=272`) | TimesFM 3.0 `T3 @ 8192` (Native) | 0.0662 | 79.4% [74.2, 83.8] | **0.822** |
| `CME 23/5` `ILaR (GK)` (`n=272`) | TimesFM 3.0 `T4 Ramp @ 8192` (Native) | 0.0772 | 77.6% [72.3, 82.1] | 0.828 |
| `CME 23/5` `full_12` (`483` events, `n=424`) | Supervised `Log-HAR + Cal (B1)` (Native) | **0.1429** | 90.1% [86.9, 92.6] | 2.207 |
| `CME 23/5` `full_12` (`483` events, `n=424`) | TimesFM 3.0 `T3 @ 2048` (Native) | 0.1549 | 86.3% [82.7, 89.3] | **2.010** |
| `CME 23/5` `full_12` (`483` events, `n=424`) | TimesFM 3.0 `T4 Ramp @ 2048` (Native) | 0.1677 | 82.6% [78.6, 85.9] | 2.030 |
| `Crypto 24/7` `Log-RV (GK)` (`n=68 / 62`) | `T3 @ 2048 -> 8192 -> 15360` (Native) | `0.2958 -> 0.2734 -> 0.2192` | `67.6% -> 72.1% -> 75.8%` | `2.250 -> 2.226 -> 2.194` |
| `Crypto 24/7` `Log-RV (GK)` (`n=68`) | `T3 @ 8192 + ECC-Pure` (`FOMC 100%`, `CPI 83.3%`) | 0.2459 | 80.9% [70.0, 88.5] | 2.219 |
| `Crypto 24/7` `ILaR (GK)` (`n=68 / 62`) | `T3 @ 2048 -> 8192 -> 15360` (Native) | `0.0485 -> 0.0458 -> 0.0413` | `82.4% -> 85.3% -> 87.1%` | `0.659 -> 0.655 -> 0.645` |
| `Crypto 24/7` `ILaR (GK)` (`n=68`) | Supervised `Log-HAR + Cal (B1)` (Native) | **0.0387** | 86.8% [76.7, 92.9] | **0.636** |

### Key empirical takeaways

1. **In-context scaling tracks event frequency.** Without schedule covariates (`T1`, `T2`), TimesFM 3.0 stays flat across context lengths (`0.3358` / `0.3183`). With Binary `0/1` schedule indicators (`T3`), `Pinball(q90)` drops 41.1% from `ctx=512` (`0.2578`) to `ctx=2048` (`0.1518`), while six-weekly `FOMC` coverage climbs monotonically with the number of in-context meetings: `18.8%` (`512`) -> `68.8%` (`2048`) -> `75.0%` (`4096`) -> `81.2%` (`8192`), widening `W(q90-q50)` by `+32.9%` (`1.106` calm to `1.469` FOMC) while keeping `CL=F` and `NG=F` negative controls at `100%` coverage with zero false widening (`1.070` vs `1.077` calm). On `Crypto 24/7`, where 24/7 history supports strict `ctx=15,360` (21 months), `T3` improves monotonically all the way to `15,360` on both `Log-RV` (`0.2958 -> 0.2192`) and `ILaR` (`0.0485 -> 0.0413`).
2. **Binary `0/1` beats Signed Ramp in 6 of 6 head-to-head ablations.** Across `CME Log-RV` (`2048` and `8192`), `CME ILaR` (`2048` and `8192`), and `full_12` (`2048` and `8192`), sharp `0/1` spikes outperform exponential signed ramps by `3.9%` to `14.2%` on `Pinball(q90)`, reversing the TabPFN ramp heuristic (`arXiv:2604.16988`). Because TimesFM 3.0 routes `values_fcov` step-by-step through `pre_transformer_resblock`, sharp spikes localize cleanly on the exact shock hour whereas exponential ramps bleed into calm pre-event hours.
3. **Zero-shot TimesFM 3.0 beats `LightGBM` and `QuantileReg`, and stays close to linear `Log-HAR + Cal`.** Standard tree (`LightGBM`, `0.1993`) and L1 linear (`QuantileReg alpha=0.01`, `0.3619`) quantile baselines under-cover rare ~0.2%-frequency shocks because shallow leaves and L1 sparsity shrink rare event indicators. Unpenalized/L2 expanding `Log-HAR + Cal (B1)` remains a strong supervised anchor (`0.1481` on `CME Log-RV GK`, `0.0531` on `CME ILaR`), while zero-shot `T3 @ 2048` edges `B1` on `Parkinson Log-RV` (`0.1618` vs `0.1623`) and produces sharper calm intervals across all CME targets (`2.037` vs `2.212`).
4. **Proactive `ECC-Pure` outperforms reactive `ACI`/`VCPI`, with a clear cold-start trade-off.** On `DenseContiguousGrid`, reactive `ACI` and `VCPI` react one hour too late for isolated macro spikes and often widen calm intervals (`QuantileReg + ACI`: `0.3620 -> 0.3734`, calm width `2.250 -> 2.345`). Proactive `ECC-Pure` cuts shock `Pinball(q90)` by `44.8%` on `QuantileReg`, `14.4%` on `LightGBM`, and `33.4%` on `T2` while shrinking calm widths. On already well-calibrated models (`T3 @ 2048`, `Log-HAR B1`), a strict 3-month cold-start (`ECC-Pure` with only 2 FOMCs and 3 CPIs since September 1) still lifts under-covered families (`CPI`: `70.8% -> 83.3%` on `T3@2048`, `45.8% -> 66.7%` on `T3@8192`; `Crypto FOMC`: `25% -> 100%`) but introduces small-sample conformal variance when a 1-sample bucket starts with a negative conformity residual (`W=0.00` on `FOMC::CL=F`). This is why MacroShock-FM also ships `--include-pre-cutoff` (`ECC-Warmed`) as a separate sensitivity column and live December 2026 prospective locks.
5. **Single 4 GB RTX 3050 envelope.** All 48 cells (including strict `ctx=15,360` on `Crypto 24/7` and `truncate_and_record` `ctx=15,360` on `CME 23/5`) completed inside 4 GB VRAM with zero out-of-memory failures (`0.64 s/origin` at `ctx=2048`, `2.37 s/origin` at `ctx=8192`, `~3.9 s/origin` at `ctx=15360`).

## Architecture

MacroShock-FM is structured as four deep modules connected by four `Protocol` seams, with a thin CLI composition root (`src/macroshock/cli.py`) and a lazy reporting module (`src/macroshock/reporting.py`). All canonical domain terms live in [GLOSSARY.md](GLOSSARY.md).

| Module | Responsibility | Protocol seam(s) |
| --- | --- | --- |
| `macroshock.market_panel` | Yahoo CME and Binance feeds, UTC/DST hygiene mask, Garman-Klass and Parkinson `Log-RV` plus `ILaR` targets, official macro calendar, ex-ante encoders (`HoD`, `BinarySpike`, `SignedRamp`), causal window extraction | `OHLCVFeed`, `CovariateEncoder` |
| `macroshock.forecasting` | Single-method `CausalWindow` forecasters (TimesFM 3.0, expanding `Log-HAR`, `QuantileRegressor`, `LightGBM`, TimesFM 2.5, Chronos-2, `FakeForecaster`), origin schedules (`EventAnchorGrid`, `DenseContiguousGrid`, `LiveOrigin`), atomic chunk checkpointing | `Forecaster` |
| `macroshock.calibration` | Horizon-keyed online `calibrate`/`observe` delay-queue engine (`Native`, `ACI`, `VCPI`, proactive two-sided `ECC`) and regime-quarantined metrics with Wilson 95% CIs | None (in-process) |
| `macroshock.preregister` | Bar-open lock sealing (`h=2`), canonical SHA-256 digests, and post-settlement scorecards | `Clock` |

Architectural trade-offs are recorded in five ADRs:

- [ADR-0001](docs/adr/0001-separate-cme-and-crypto-panels.md): Keep `CME 23/5` (8 futures) and `Crypto 24/7` (2 perpetuals) as separate Asset Panels with zero weekend padding.
- [ADR-0002](docs/adr/0002-intrabar-volatility-and-roll-gap-masking.md): Use intra-bar volatility (`GK` primary, `Parkinson` sensitivity) and explicit `ROLL_GAP` masking (`>2.5%` open-to-prior-close jump) instead of close-to-close squared returns.
- [ADR-0003](docs/adr/0003-causal-window-forecaster-and-cutoff-quarantine.md): Single-method `CausalWindow` forecaster contract with no public `fit()` and hard `2026-09-01 UTC` cutoff quarantine.
- [ADR-0004](docs/adr/0004-horizon-keyed-online-calibration-engine.md): Horizon-keyed online `calibrate`/`observe` engine with a strict `h`-step settlement delay queue.
- [ADR-0005](docs/adr/0005-bar-open-cutoff-and-license-guard.md): Bar-open live preregistration cutoff (`h=2`, `origin_ts <= sealed_at < shock_hour`) and machine-enforced weight hygiene.

## Leakage and calendar hygiene

Every design invariant in the benchmark is enforced in code and tested offline:

- Official versioned calendar (`data/macro_calendar_2024_2026.json`): 483 verified ex-ante events across 12 families (`full_12`), with `tier1_core` (`FOMC`, `CPI`, `NFP`, `EIA_OIL`, `EIA_GAS`) and 7 additional families (`PCE`, `PPI`, `ISM_MFG`, `RETAIL_SALES`, `ECB`, `BOE`, `UST_AUCTION`). Live `validate-cal` verifies 160/160 realized CME uplifts (`CPI: 31.2x`, `NFP: 30.3x`, `FOMC: 9.3x`, `EIA_GAS: 1.9x`, `0` flagged). Bank of Japan (`BOJ`) meetings are excluded because they have no fixed ex-ante UTC release hour; heuristic "first Friday" NFP rules are banned because they missed four 2026 BLS holiday shifts caught during the pilot.
- Schedule separation: `CME 23/5` (`ES=F`, `NQ=F`, `ZN=F`, `GC=F`, `6E=F`, `HG=F`, `CL=F`, `NG=F`) and `Crypto 24/7` (`BTCUSDT`, `ETHUSDT`) never share a grid, preventing weekend padding from corrupting `patch_len=32` attention. Mixing symbols raises `MixedScheduleError`.
- Roll-gap and timestamp hygiene: Yahoo `=F` continuous futures contained 19 contract rollover jumps (`>2.5%`) on `CL=F` and 80 on `NG=F`. Roll-gap, bad-OHLC, missing, and (for `ILaR`) zero-volume bars are masked out of scoring and calibration. Raw timestamps are floored in UTC before `America/New_York` conversion to prevent November DST fallback collisions.
- Cutoff quarantine (`2026-09-01T00:00:00Z`): TimesFM 3.0 shipped on August 31, 2026. Pre-cutoff (`PRE_CUTOFF_CONTAMINATION_FLAGGED`), strict post-cutoff (`STRICT_POST_CUTOFF`), and live (`LIVE_PREREGISTERED`) bundles raise `RegimeMixingError` if combined in `evaluate()`, and `reporting.py` always renders them in separate sections and separate figure panels. Primary `ECC-Pure` starts cold on `2026-09-01 UTC`; pre-cutoff calibration warmup is isolated in a separate `ECC-Warmed (pre-cutoff warmup sensitivity)` column.
- Negative-control isolation: `ECC`'s hierarchical cold-start shrinkage pool (`ALL_MACRO`) explicitly excludes `EIA_OIL` and `EIA_GAS` so crude oil (`CL=F`) and natural gas (`NG=F`) never inherit energy-inventory jumps during `FOMC` hours.

## Reproducible quickstart

Install core dependencies with `uv` (`.python-version` pins Python `3.12`):

```bash
uv sync
```

Install the optional PyTorch + TimesFM 3.0 extra only if you plan to run TimesFM 3.0 locally (weights download to your external Hugging Face cache outside the repository):

```bash
uv sync --extra timesfm
```

Run the offline CPU test suite and linter (zero network calls, zero weights):

```bash
uv run pytest -m "not live and not gpu" -v
uv run ruff check src tests
```

Fetch live market panels and verify calendar alignment against realized CME shock uplifts:

```bash
uv run macroshock fetch --panel all
uv run macroshock validate-cal --tier full_12
```

Inspect the full benchmark matrix without running models, then execute a suite and render Markdown tables plus the four publication figures (`context_scaling.png`, `binary_vs_ramp.png`, `calibration_tradeoff.png`, `negative_control_heatmap.png`):

```bash
uv run macroshock run-matrix --suite all --dry-run
uv run macroshock run-matrix --suite all --checkpoint-dir checkpoints --output-dir reports
uv run macroshock report --input reports/reports.json --output-dir reports
```

`run-matrix` and `seal` default to `--max-ffill-bars 168` to handle multi-day Yahoo CME feed gaps (such as the 163-bar `NG=F` outage in Oct/Nov 2025) at `ctx=8192` and record that setting in `reports/reports.json` metadata. Available suites are `core` (`EventAnchorGrid` scaling sweep across `ctx` 512, 2048, 4096, 8192), `dense` (`DenseContiguousGrid` post-cutoff calibration comparison across `Native`, `ACI`, `VCPI`, `ECC-Pure`, plus `ECC-Warmed` when `--include-pre-cutoff` is set), `ablations` (`ilar_gk`, `log_rv_parkinson`, `full_12`, strict `ctx=15360` on `Crypto 24/7`, and `truncate_and_record` max-history probe on `CME 23/5`), or `all`.

Seal and score bar-open live preregistration locks (`h=2`):

```bash
uv run macroshock seal --event 2026-12-04_NFP --panel all --dry-run
uv run macroshock seal --event 2026-12-04_NFP --panel all --output-dir locks
# After target shock_hour + 1h settles and panels are refreshed via `macroshock fetch`:
uv run macroshock score --locks-dir locks --calendar data/macro_calendar_2024_2026.json
```

## Live December 2026 preregistration ledger

Ahead of three scheduled December 2026 US macro releases, MacroShock-FM seals tamper-evident `h=2` bar-open quantile forecast locks across both `CME 23/5` and `Crypto 24/7` for `log_rv_gk` and `ilar_gk` (5 matched configurations per panel and target: `TimesFM3 T3 @ 2048` and `@ 8192` with `Native` and `ECC-Pure`, plus expanding `Log-HAR + Calendar` `B1`, totaling 20 SHA-256 verified locks per release). Every lock enforces `origin_ts <= sealed_at < shock_hour`, using only settled bars closed at least one hour before the target bar opens.

| Event ID | Release | Scheduled UTC | Target `ShockHour` | Live `Origin` (`h=2`) | Seal deadline | Panels | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `2026-12-04_NFP` | US Nonfarm Payrolls | 2026-12-04 13:30 UTC | 2026-12-04 13:00 UTC | 2026-12-04 12:00 UTC | `< 13:00 UTC` | `cme_23x5`, `crypto_24x7` | Pending live bar-open seal |
| `2026-12-09_FOMC` | FOMC Rate Decision | 2026-12-09 19:00 UTC | 2026-12-09 19:00 UTC | 2026-12-09 18:00 UTC | `< 19:00 UTC` | `cme_23x5`, `crypto_24x7` | Pending live bar-open seal |
| `2026-12-10_CPI` | US CPI Release | 2026-12-10 13:30 UTC | 2026-12-10 13:00 UTC | 2026-12-10 12:00 UTC | `< 13:00 UTC` | `cme_23x5`, `crypto_24x7` | Pending live bar-open seal |

Locked forecasts (`locks/*.json`, `locks/*.sha256`) and post-settlement scorecards (`locks/*.scorecard.json`) are committed immutable after each deadline passes so anyone can verify both timestamps and SHA-256 digests independently.

## License and weight hygiene

All code, tests, calendar metadata, static benchmark tables/figures, and documentation in this repository are licensed under [Apache-2.0](LICENSE).

Google's TimesFM 3.0 weights (`google/timesfm-3.0-pytorch`) are governed separately by `timesfm-non-commercial-license-v1.0`. No model weights are stored, cached, or redistributed in this repository: `.gitignore` blocks `weights/`, `*.safetensors`, `*.bin`, and `*.ckpt`, and `TimesFM3Forecaster` raises `WeightHygieneError` if a configured model path resolves inside the repository root. Every `ForecastBundle` and preregistered lock records an explicit `LicenseTag` (`NON_COMMERCIAL_RESEARCH_ONLY` for TimesFM 3.0; `APACHE_2_0` for tabular baselines, TimesFM 2.5, and Chronos-2). Outputs produced with TimesFM 3.0 are static research benchmark records only and are not offered as a live end-user or commercial service.
