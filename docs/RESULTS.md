# Full benchmark results (RTX 3050, 48 cells / 208 reports)

All numbers come from `reports/reports.json` and `reports/summary.md`, produced with `timesfm==3.0.2` (`google/timesfm-3.0-pytorch` FP32), `max_ffill_bars=168`, on strictly post-cutoff data (`2026-09-01T00:00:00Z` to `2026-11-29T11:00:00Z`). All 48 cells completed inside 4 GB VRAM with zero out-of-memory failures (`0.64 s/origin` at `ctx=2048`, `2.37 s/origin` at `ctx=8192`, `~3.9 s/origin` at `ctx=15360`).

## 1. Core `CME 23/5` `Log-RV (GK)` (`h=1`, Native, `n=272` shock asset-hours)

| Model / configuration (`tier1_core`, `h=1`) | Shock Pinball (q90) | Shock Mean Pinball | Shock Cov90 (Wilson 95% CI) | Shock Winkler 80% | Calm W(q90-q10) | FOMC | CPI | NFP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Supervised `Log-HAR + Cal (B1)` (expanding) | 0.1481 | 0.2467 | 90.4% [86.4, 93.4] | 2.839 | 2.212 | 93.8% | 70.8% | 91.7% |
| TimesFM 3.0 `T3` (Binary `0/1`, `ctx=2048`) | 0.1518 | 0.2590 | 85.7% [81.0, 89.3] | 2.948 | 2.037 | 68.8% | 70.8% | 79.2% |
| TimesFM 3.0 `T3` (Binary `0/1`, `ctx=8192`) | 0.1547 | 0.2633 | 83.8% [79.0, 87.7] | 2.995 | 2.127 | 81.2% | 45.8% | 79.2% |
| TimesFM 3.0 `T3` (`ctx=15360`, `truncate_and_record`) | 0.1562 | 0.2610 | 83.5% [78.6, 87.4] | 2.997 | 2.134 | 75.0% | 45.8% | 83.3% |
| TimesFM 3.0 `T4` (Signed Ramp, `ctx=8192`) | 0.1660 | 0.2815 | 80.9% [75.8, 85.1] | 3.237 | 2.155 | 81.2% | 41.7% | 79.2% |
| TimesFM 3.0 `T4` (Signed Ramp, `ctx=2048`) | 0.1677 | 0.2798 | 82.0% [77.0, 86.1] | 3.206 | 2.061 | 62.5% | 66.7% | 75.0% |
| Supervised `LightGBM + Cal` (expanding) | 0.1993 | 0.3541 | 75.0% [69.5, 79.8] | 3.958 | 2.225 | 50.0% | 33.3% | 54.2% |
| TimesFM 3.0 `T3` (Binary `0/1`, `ctx=512`) | 0.2578 | 0.3202 | 80.5% [75.4, 84.8] | 4.160 | 2.084 | 18.8% | 45.8% | 66.7% |
| TimesFM 3.0 `T2` (HoD only, `ctx=8192`) | 0.3183 | 0.3681 | 74.3% [68.8, 79.1] | 4.893 | 2.182 | 25.0% | 29.2% | 50.0% |
| TimesFM 3.0 `T1` (Univariate, `ctx=8192`) | 0.3358 | 0.3721 | 72.1% [66.4, 77.1] | 5.036 | 2.050 | 25.0% | 29.2% | 45.8% |
| Supervised `Log-HAR (B0)` (no calendar) | 0.3456 | 0.3954 | 73.9% [68.4, 78.8] | 5.276 | 2.233 | 25.0% | 29.2% | 41.7% |
| Supervised `QuantileReg + Cal` (L1 `alpha=0.01`) | 0.3619 | 0.4074 | 69.5% [63.8, 74.7] | 5.469 | 2.201 | 25.0% | 25.0% | 41.7% |

![Context-length scaling across strict post-cutoff CME shocks](../reports/context_scaling.png)

![Covariate encoding ablation comparing Univariate, HoD-only, Binary 0/1, and Signed Ramp](../reports/binary_vs_ramp.png)

## 2. Calibration comparison (`DenseContiguousGrid`, 1,406 contiguous hours, `h=1`)

| Base forecaster (`CME 23/5`, `Log-RV GK`) | Policy | Shock Pinball (q90) | Shock Cov90 | Calm Cov90 | Calm W(q90-q10) | FOMC | CPI | NFP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `QuantileReg + Cal` (`r24`) | Native | 0.3620 | 69.5% | 91.0% | 2.250 | 25.0% | 25.0% | 41.7% |
| `QuantileReg + Cal` (`r24`) | Reactive `ACI` | 0.3734 | 71.3% | 90.3% | 2.345 | 25.0% | 25.0% | 33.3% |
| `QuantileReg + Cal` (`r24`) | Reactive `VCPI` | 0.3621 | 69.5% | 90.3% | 2.228 | 18.8% | 29.2% | 37.5% |
| `QuantileReg + Cal` (`r24`) | Proactive `ECC-Pure` | 0.1997 | 79.8% | 88.9% | 2.181 | 81.2% | 75.0% | 66.7% |
| `LightGBM + Cal` (`r24`) | Native | 0.2006 | 74.6% | 91.1% | 2.221 | 50.0% | 33.3% | 54.2% |
| `LightGBM + Cal` (`r24`) | Reactive `ACI` | 0.2239 | 77.2% | 90.2% | 2.185 | 37.5% | 37.5% | 54.2% |
| `LightGBM + Cal` (`r24`) | Reactive `VCPI` | 0.2057 | 73.9% | 89.9% | 2.105 | 43.8% | 37.5% | 54.2% |
| `LightGBM + Cal` (`r24`) | Proactive `ECC-Pure` | 0.1718 | 80.5% | 88.1% | 2.056 | 87.5% | 79.2% | 58.3% |
| `TimesFM 3.0 T3 @ 2048` | Native | 0.1518 | 85.7% | 89.9% | 1.976 | 68.8% | 70.8% | 79.2% |
| `TimesFM 3.0 T3 @ 2048` | Reactive `ACI` | 0.1716 | 83.5% | 90.1% | 2.122 | 62.5% | 75.0% | 66.7% |
| `TimesFM 3.0 T3 @ 2048` | Reactive `VCPI` | 0.1531 | 85.7% | 90.2% | 2.038 | 68.8% | 70.8% | 75.0% |
| `TimesFM 3.0 T3 @ 2048` | Proactive `ECC-Pure` | 0.1634 | 84.6% | 89.8% | 2.028 | 68.8% | 83.3% | 75.0% |
| `Log-HAR + Cal (B1)` | Native | 0.1481 | 90.4% | 90.6% | 2.212 | 93.8% | 70.8% | 91.7% |
| `Log-HAR + Cal (B1)` | Reactive `VCPI` | 0.1474 | 90.1% | 90.2% | 2.188 | 93.8% | 70.8% | 87.5% |

![Calibration trade-off comparing Native, ACI, VCPI, and ECC-Pure on dense post-cutoff hours](../reports/calibration_tradeoff.png)

![Asset-selective FOMC vs EIA negative-control heatmap](../reports/negative_control_heatmap.png)

## 3. Targeted ablations (`ILaR`, `Parkinson`, `full_12`, and `Crypto 24/7`)

| Slice (`h=1`, strict post-cutoff) | Model / configuration | Shock Pinball (q90) | Shock Cov90 (Wilson 95% CI) | Calm W(q90-q10) |
| --- | --- | --- | --- | --- |
| `CME 23/5` `Log-RV (Parkinson)` (`n=272`) | TimesFM 3.0 `T3 @ 2048` (Native) | 0.1618 | 85.3% [80.6, 89.0] | 2.153 |
| `CME 23/5` `Log-RV (Parkinson)` (`n=272`) | Supervised `Log-HAR + Cal (B1)` (Native) | 0.1623 | 89.0% [84.7, 92.2] | 2.310 |
| `CME 23/5` `ILaR (GK)` (`n=272`) | Supervised `Log-HAR + Cal (B1)` (Native) | 0.0531 | 90.4% [86.4, 93.4] | 0.849 |
| `CME 23/5` `ILaR (GK)` (`n=272`) | TimesFM 3.0 `T3 @ 8192` (Native) | 0.0662 | 79.4% [74.2, 83.8] | 0.822 |
| `CME 23/5` `ILaR (GK)` (`n=272`) | TimesFM 3.0 `T4 Ramp @ 8192` (Native) | 0.0772 | 77.6% [72.3, 82.1] | 0.828 |
| `CME 23/5` `full_12` (`483` events, `n=424`) | Supervised `Log-HAR + Cal (B1)` (Native) | 0.1429 | 90.1% [86.9, 92.6] | 2.207 |
| `CME 23/5` `full_12` (`483` events, `n=424`) | TimesFM 3.0 `T3 @ 2048` (Native) | 0.1549 | 86.3% [82.7, 89.3] | 2.010 |
| `CME 23/5` `full_12` (`483` events, `n=424`) | TimesFM 3.0 `T4 Ramp @ 2048` (Native) | 0.1677 | 82.6% [78.6, 85.9] | 2.030 |
| `Crypto 24/7` `Log-RV (GK)` (`n=68 / 62`) | `T3 @ 2048 -> 8192 -> 15360` (Native) | `0.2958 -> 0.2734 -> 0.2192` | `67.6% -> 72.1% -> 75.8%` | `2.250 -> 2.226 -> 2.194` |
| `Crypto 24/7` `Log-RV (GK)` (`n=68`) | `T3 @ 8192 + ECC-Pure` (`FOMC 100%`, `CPI 83.3%`) | 0.2459 | 80.9% [70.0, 88.5] | 2.219 |
| `Crypto 24/7` `ILaR (GK)` (`n=68 / 62`) | `T3 @ 2048 -> 8192 -> 15360` (Native) | `0.0485 -> 0.0458 -> 0.0413` | `82.4% -> 85.3% -> 87.1%` | `0.659 -> 0.655 -> 0.645` |
| `Crypto 24/7` `ILaR (GK)` (`n=68`) | Supervised `Log-HAR + Cal (B1)` (Native) | 0.0387 | 86.8% [76.7, 92.9] | 0.636 |

## Reproducing the matrix

```bash
uv run macroshock fetch --panel all
uv run macroshock validate-cal --tier full_12
uv run macroshock run-matrix --suite all --checkpoint-dir checkpoints --output-dir reports
uv run macroshock report --input reports/reports.json --output-dir reports
```

`run-matrix` and `seal` default to `--max-ffill-bars 168` to handle multi-day Yahoo CME feed gaps (such as the 163-bar `NG=F` outage in Oct/Nov 2025) at `ctx=8192` and record that setting in `reports/reports.json`. Add `--include-pre-cutoff` to include the `ECC-Warmed` pre-cutoff sensitivity column and pre-cutoff diagnostic sections.
