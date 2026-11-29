# ADR-0004: Horizon-Keyed Online calibrate/observe Engine with h-Step Delay Queue

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Empirical pilot runs showed that zero-shot TimesFM 3.0 under-covers nominal `q90` tail risk during scheduled macro shock hours (`~68.8–75.5%`) while slightly over-covering calm hours (`~94–95%`). Furthermore, MacroShock-FM evaluates dual horizons: `h = 1` (primary 1-hour-ahead research benchmark) and `h = 2` (strict bar-open live preregistration horizon). Multi-step forecasts (`h > 1`) introduce a subtle causal pitfall: at `origin_ts`, the realized outcome for a forecast issued one hour earlier at `h = 2` has not yet settled. Vectorized offline conformal scripts also diverge from live sequential calibration, creating train/serve skew.

## Decision

Implement all conformal calibration policies (`Native`, `ACI`, `VCPI`, `ECC`) behind a single sequential `Calibrator` protocol (`calibrate`, `observe`, `clone_fresh`) driven by `OnlineCalibrationEngine`:

1. **Strict `h`-step settlement delay queue:** The engine orders bundles chronologically by `origin_ts` and holds pending forecasts in a min-heap keyed by settlement time (`target_hour + 1h`). Before calling `calibrator.calibrate(bundle_t)` at `origin_ts`, it flushes only outcomes satisfying `target_hour + 1h <= origin_ts` and `hygiene_ok == True`.
2. **Horizon-keyed state partitioning:** Every calibrator partitions its residual state strictly by `(asset, [regime_bucket], h)` so `h = 1` and `h = 2` conformity scores never cross-contaminate.
3. **Explicit warmup isolation:** Primary `ECC-Pure` sets `warmup_before_utc = None` (cold-start on `2026-09-01T00:00:00Z`). The `ECC-Warmed` sensitivity column uses `warmup_before_utc = 2026-09-01T00:00:00Z`, feeding pre-cutoff residuals into `observe()` while dropping warmup bundles from the scored `CalibratedRun`.

## Alternatives Considered

- **Vectorized offline conformal array post-processing:** Rejected because it risks train/serve skew relative to live December 2026 locks and makes multi-horizon settlement delays error-prone.
- **Horizon-agnostic residual pooling:** Rejected because `h = 2` forecasts have systematically wider uncertainty than `h = 1` forecasts; pooling residuals biases both horizons.

## Consequences

- **Positive:** One causal code path powers `h = 1` backtests, `h = 2` live-parity backtests, and live December 2026 locks with zero `h > 1` lookahead leakage.
- **Trade-off:** Sequential Python loop overhead instead of vectorized NumPy post-processing (negligible at thousands of hourly origins).
