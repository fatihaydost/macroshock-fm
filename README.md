# MacroShock-FM

Financial risk models look accurate on quiet days, then fail during the exact hours when Federal Reserve decisions, inflation prints, or jobs reports hit the market. I built MacroShock-FM to test whether Google's TimesFM 3.0 time-series model can anticipate those scheduled volatility spikes from raw hourly CME futures and crypto data, and whether event-aware calibration fixes the misses without inflating quiet-day risk limits.

Everything runs on free, keyless market feeds and a single 4 GB laptop GPU. All headline numbers start strictly after September 1, 2026 (after TimesFM 3.0's release), and a SHA-256 CLI locks live forecasts before upcoming December 2026 releases open.

## Headline results

Across 272 post-release CME futures shock hours (`ES=F`, `NQ=F`, `ZN=F`, `GC=F`, `6E=F`, `HG=F`, `CL=F`, `NG=F`; hourly Garman-Klass log volatility, `h=1`), zero-shot TimesFM 3.0 with a binary `0/1` event flag beats expanding LightGBM and L1 quantile regression, and lands close to a two-year supervised `Log-HAR` baseline with narrower quiet-hour bands.

| Model (strictly after Sep 1, 2026) | Shock Pinball (q90) | Shock q90 coverage | Quiet-hour width | FOMC coverage |
| --- | --- | --- | --- | --- |
| Supervised `Log-HAR + Cal` | 0.1481 | 90.4% | 2.212 | 93.8% |
| TimesFM 3.0 `Binary 0/1` (`ctx=2048`) | 0.1518 | 85.7% | 2.037 | 68.8% |
| TimesFM 3.0 `Binary 0/1` (`ctx=8192`) | 0.1547 | 83.8% | 2.127 | 81.2% |
| TimesFM 3.0 `Signed Ramp` (`ctx=8192`) | 0.1660 | 80.9% | 2.155 | 81.2% |
| Supervised `LightGBM + Cal` | 0.1993 | 75.0% | 2.225 | 50.0% |
| TimesFM 3.0 `No calendar` (`ctx=8192`) | 0.3183 | 74.3% | 2.182 | 25.0% |
| Supervised `QuantileReg + Cal` (L1) | 0.3619 | 69.5% | 2.201 | 25.0% |

![Context-length scaling on post-cutoff CME shocks](reports/context_scaling.png)

- Longer context helped most on rare releases: FOMC coverage climbed from 18.8% (`ctx=512`) to 81.2% (`ctx=8192`) while oil and gas negative controls stayed flat. On 24/7 crypto (`BTCUSDT`, `ETHUSDT`), error kept dropping through `ctx=15,360` (21 months).
- A plain `0/1` shock spike beat exponential pre-event ramps in all six paired ablations.
- Tree (`LightGBM`) and L1 (`QuantileReg`) baselines under-covered ~0.2%-frequency shocks; linear `Log-HAR + Cal` stayed slightly ahead on `CME Log-RV` and `ILaR`, while TimesFM 3.0 edged it on `Parkinson Log-RV`.
- Reactive conformal methods (`ACI`, `VCPI`) adjusted an hour too late for isolated spikes. Proactive event calibration (`ECC-Pure`) cut shock loss by 44.8% on `QuantileReg` and 14.4% on `LightGBM` without widening quiet bands.

Full 48-cell results (calibration trade-offs, `ILaR`, crypto, and the other three figures) are in [docs/RESULTS.md](docs/RESULTS.md) and [reports/summary.md](reports/summary.md).

## Live December 2026 preregistration

Three post-release months give wide confidence intervals, so `macroshock seal` writes canonical JSON plus a `.sha256` digest strictly before each target bar opens (`h=2`, closed bars only), and `macroshock score` verifies and grades it after settlement.

| Event | Release (UTC) | Seal deadline | Scope | Status |
| --- | --- | --- | --- | --- |
| `2026-12-04_NFP` | 2026-12-04 13:30 | `< 13:00` | CME + Crypto (20 locks) | Pending |
| `2026-12-09_FOMC` | 2026-12-09 19:00 | `< 19:00` | CME + Crypto (20 locks) | Pending |
| `2026-12-10_CPI` | 2026-12-10 13:30 | `< 13:00` | CME + Crypto (20 locks) | Pending |

## Leakage and data controls

- No public `fit()` on forecasters; inputs end at `bar_open + 1h <= origin_ts`, checked by a 1,000x future-mutation test asserting bit-identical outputs.
- Hard `2026-09-01 UTC` cutoff quarantine (`RegimeMixingError` prevents mixing pre- and post-release periods).
- Intra-bar volatility (`Garman-Klass`, `Parkinson`) with futures rollover gaps (`>2.5%`) masked out, and separate `CME 23/5` / `Crypto 24/7` grids with zero weekend padding.
- Verified 483-event UTC calendar (`data/macro_calendar_2024_2026.json`) validated against realized CME shock uplifts (`160/160`), excluding variable-time Bank of Japan releases.

Architecture notes and domain terms: [docs/adr/](docs/adr/) and [GLOSSARY.md](GLOSSARY.md).

## Quickstart

Python 3.12+ and [uv](https://docs.astral.sh/uv/). The 46 offline tests run in ~5 seconds with no network calls and no weights.

```bash
uv sync                                       # core + baselines + tests
uv run pytest -m "not live and not gpu" -v

uv sync --extra timesfm                       # optional PyTorch + TimesFM 3.0
uv run macroshock fetch --panel all
uv run macroshock validate-cal --tier full_12
uv run macroshock run-matrix --suite all --dry-run
```

## License

Code, tests, calendar data, and static outputs are [Apache-2.0](LICENSE). TimesFM 3.0 weights (`google/timesfm-3.0-pytorch`) fall under Google's `timesfm-non-commercial-license-v1.0` and are never stored in this repo (`WeightHygieneError` blocks repo-local paths).
