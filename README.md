# MacroShock-FM

Hourly risk models for financial markets look accurate on quiet days, hitting roughly 92% coverage when nothing is on the calendar, then break down to roughly 31% to 52% during the exact hours when scheduled Federal Reserve decisions, US inflation prints, or payroll reports hit the tape. I built MacroShock-FM to test whether Google's TimesFM 3.0 foundation model can pick up those scheduled shocks from long historical context on free, keyless market data, and whether pairing it with proactive event-conditioned conformal calibration closes the remaining coverage gap without bloating calm-hour risk bands. In a live pilot on a single 4 GB RTX 3050 GPU, giving TimesFM 3.0 a simple binary schedule indicator and scaling its context from 512 to 8,192 hours cut upper-tail pinball loss across all 2026 pilot events by more than half (0.554 to 0.258); on the 8 unseen post-September 2026 shocks, zero-shot `ctx=2048` beat a supervised linear volatility baseline (`0.205` vs `0.275`) on 7 of 8 futures contracts.

Before settling on this benchmark, I eliminated several earlier financial forecasting directions on live data because they either chased noisy directional returns, leaked contract rollovers, or depended on paid feeds. MacroShock-FM stays focused on hourly intra-bar tail volatility (`Log-RV`) and illiquidity-at-risk (`ILaR`) using free Yahoo Finance CME continuous futures and Binance perpetual futures, separated by market schedule and guarded against pretraining leakage.

## Pilot findings on an RTX 3050

The numbers below come from the initial RTX 3050 pilot (`timesfm==3.0.2`, `google/timesfm-3.0-pytorch` FP32, 8 CME futures, 67 evaluation windows covering 27 events in 2026 including 8 unseen post-September 2026 releases plus 40 calm control hours). These are pilot measurements; running `macroshock run-matrix` and `macroshock report` writes the full benchmark tables and figures to `reports/`.

| Model / configuration (pilot, `Log-RV GK`) | All-2026 Shock Pinball(q90) | All-2026 Shock Cov90 | Post-Sep 2026 Shock Pinball(q90) | Post-Sep 2026 Shock Cov90 |
| --- | --- | --- | --- | --- |
| TimesFM 3.0 `T2` (MV + HoD, `ctx=2048`) | 0.601 | 46.8% | 0.789 | 31.2% |
| TimesFM 3.0 `T3` (MV + Binary 0/1, `ctx=512`) | 0.554 | 54.6% | n/a | n/a |
| TimesFM 3.0 `T3` (MV + Binary 0/1, `ctx=2048`) | 0.330 | 69.0% | 0.205 | 75.0% |
| TimesFM 3.0 `T3` (MV + Binary 0/1, `ctx=8192`) | 0.258 | 75.5% | 0.267 | 68.8% |
| TimesFM 3.0 `T4` (MV + Signed Ramp, `ctx=8192`) | 0.462 | 53.2% | 0.591 | 35.9% |
| Supervised `B1` (`Log-HAR + HoD + Calendar`) | n/a | 65.6-78.2% | 0.275 | 65.6% |

Five empirical observations from the pilot shaped the full codebase:

1. Context scaling worked monotonically. At `ctx=512`, the window contained zero FOMC meetings and FOMC `q90` coverage fell to 21.4%. Scaling to `ctx=8192` lifted FOMC coverage to 73.2% (`Pinball(q90)=0.274`) while dynamically widening upper tail spread `W(q90-q50)` by 39% from calm hours (1.06) to FOMC hours (1.48). On the 8 strict post-cutoff shocks at `ctx=2048`, zero-shot `T3` beat supervised `B1` on 7 of 8 CME assets.
2. Binary `0/1` schedule spikes beat exponential signed ramps by roughly 2x (`0.258 / 75.5%` vs `0.462 / 53.2%` at `ctx=8192`), overturning the ramp preference reported for TabPFN (`arXiv:2604.16988`). Inspecting `timesfm3/torch/model.py` showed why: future covariates pass step-by-step into `pre_transformer_resblock`, where a `0/1` flag produces a sharp `+22` to `+35` standard-deviation post-RevIN impulse on the exact shock hour, whereas exponential ramps leak values between `0.61` and `0.85` into calm pre-event hours (`t-3` to `t-1`).
3. Neither zero-shot TimesFM 3.0 (`68.8-75.5%`) nor supervised `B1` (`65.6-78.2%`) reached nominal 90% shock coverage on its own, while TimesFM 3.0 slightly over-covered calm hours (`94.1-95.3%`). Rates (`ZN=F`) and FX (`6E=F`) stayed the hardest contracts. This motivated proactive two-sided Event-Conditioned Conformal (`ECC`) calibration alongside reactive `ACI` and `VCPI` baselines.
4. Illiquidity-at-Risk (`ILaR`, logarithmic realized Amihud price impact) showed a different pattern at `ctx=2048`. The covariate ordering repeated (`T3` Binary `0.124` < `T4` Ramp `0.148` < `T2` HoD `0.160`), and `T3` beat `B1` during calm hours (`0.0514` vs `0.0527`), yet lagged supervised `B1` on shock hours (`0.124 / 63.9%` vs `0.065 / 85.2%`), justifying `ctx=8192` and `ECC` on `ILaR`.
5. Everything fit inside a consumer 4 GB RTX 3050 with zero out-of-memory errors (`1.32 GB` FP32 weights, `1.56 GB` reserved at `ctx=2048` and `0.72 s/window`, peaking at `3.71-3.81 GB` at `ctx=8192` with `batch=2` and `2.72-3.28 s/window`).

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

- Official versioned calendar (`data/macro_calendar_2024_2026.json`): 483 verified ex-ante events across 12 families (`full_12`), with `tier1_core` (`FOMC`, `CPI`, `NFP`, `EIA_OIL`, `EIA_GAS`) and 7 additional families (`PCE`, `PPI`, `ISM_MFG`, `RETAIL_SALES`, `ECB`, `BOE`, `UST_AUCTION`). Bank of Japan (`BOJ`) meetings are excluded because they have no fixed ex-ante UTC release hour; heuristic "first Friday" NFP rules are banned because they missed four 2026 BLS holiday shifts caught during the pilot.
- Schedule separation: `CME 23/5` (`ES=F`, `NQ=F`, `ZN=F`, `GC=F`, `6E=F`, `HG=F`, `CL=F`, `NG=F`) and `Crypto 24/7` (`BTCUSDT`, `ETHUSDT`) never share a grid, preventing weekend padding from corrupting `patch_len=32` attention. Mixing symbols raises `MixedScheduleError`.
- Roll-gap and timestamp hygiene: Yahoo `=F` continuous futures contained 19 contract rollover jumps (`>2.5%`) on `CL=F` and 80 on `NG=F`. Roll-gap, bad-OHLC, missing, and (for `ILaR`) zero-volume bars are masked out of scoring and calibration. Raw timestamps are floored in UTC before `America/New_York` conversion to prevent November DST fallback collisions.
- Cutoff quarantine (`2026-09-01T00:00:00Z`): TimesFM 3.0 shipped on August 31, 2026. Pre-cutoff (`PRE_CUTOFF_CONTAMINATION_FLAGGED`), strict post-cutoff (`STRICT_POST_CUTOFF`), and live (`LIVE_PREREGISTERED`) bundles raise `RegimeMixingError` if combined in `evaluate()`, and `reporting.py` always renders them in separate sections and separate figure panels. Primary `ECC-Pure` starts cold on `2026-09-01 UTC`; pre-cutoff calibration warmup is isolated in a separate `ECC-Warmed (pre-cutoff warmup sensitivity)` column.
- Negative-control isolation: `ECC`'s hierarchical cold-start shrinkage pool (`ALL_MACRO`) explicitly excludes `EIA_OIL` and `EIA_GAS` so crude oil (`CL=F`) and natural gas (`NG=F`) never inherit energy-inventory jumps during `FOMC` hours.

## Reproducible quickstart

Install core dependencies with `uv` (Python 3.12+):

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
uv run macroshock validate-cal --tier tier1_core
```

Inspect the full benchmark matrix without running models, then execute a suite and render Markdown tables plus the four publication figures (`context_scaling.png`, `binary_vs_ramp.png`, `calibration_tradeoff.png`, `negative_control_heatmap.png`):

```bash
uv run macroshock run-matrix --suite all --dry-run
uv run macroshock run-matrix --suite core --forecasters timesfm3,log_har,quantile_reg,lightgbm --checkpoint-dir checkpoints --output-dir reports
uv run macroshock report --input reports/reports.json --output-dir reports
```

`run-matrix` defaults to `--max-ffill-bars 168` to handle multi-day Yahoo CME feed gaps at `ctx=8192` and records that setting in `reports/reports.json` metadata. Available suites are `core` (`EventAnchorGrid` scaling sweep across `ctx` 512, 2048, 4096, 8192), `dense` (`DenseContiguousGrid` post-cutoff calibration comparison across `Native`, `ACI`, `VCPI`, `ECC-Pure`, plus `ECC-Warmed` when `--include-pre-cutoff` is set), `ablations` (`ilar_gk`, `log_rv_parkinson`, `full_12`, strict `ctx=15360` on `Crypto 24/7`, and `truncate_and_record` max-history probe on `CME 23/5`), or `all`.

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

All code, tests, calendar metadata, and documentation in this repository are licensed under [Apache-2.0](LICENSE).

Google's TimesFM 3.0 weights (`google/timesfm-3.0-pytorch`) are governed separately by `timesfm-non-commercial-license-v1.0`. No model weights are stored, cached, or redistributed in this repository: `.gitignore` blocks `weights/`, `*.safetensors`, `*.bin`, and `*.ckpt`, and `TimesFM3Forecaster` raises `WeightHygieneError` if a configured model path resolves inside the repository root. Every `ForecastBundle` and preregistered lock records an explicit `LicenseTag` (`NON_COMMERCIAL_RESEARCH_ONLY` for TimesFM 3.0; `APACHE_2_0` for tabular baselines, TimesFM 2.5, and Chronos-2). Outputs produced with TimesFM 3.0 are static research benchmark records only and are not offered as a live end-user or commercial service.
