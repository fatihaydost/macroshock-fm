# ADR-0003: Single-Method CausalWindow Forecaster Contract and 2026-09-01 Cutoff Quarantine

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Benchmarking zero-shot time-series foundation models (TimesFM 3.0, released August 31, 2026) against supervised tabular baselines (`Log-HAR`, `QuantileRegressor`, `LightGBM`) creates two acute leakage hazards:

1. **Structural lookahead in trainable baselines:** Conventional `fit(train_df)` / `predict(test_df)` APIs allow accidental leakage of future target observations, global scalers, or post-origin covariates into model parameters.
2. **Pretraining contamination pooling:** TimesFM 3.0's pretraining window precedes `2026-09-01T00:00:00Z`. Pooling pre-cutoff (`< 2026-09-01Z`) and strict post-cutoff (`>= 2026-09-01Z`) results into a single headline metric obscures genuine out-of-sample generalization.

## Decision

1. **Single-method `Forecaster` Protocol (no public `fit()`):** Every forecaster — zero-shot foundation model or trainable supervised baseline — implements only `forecast_batch(windows: Sequence[CausalWindow], *, quantiles=...) -> list[ForecastBundle]`. Trainable baselines fit causally inside `forecast_batch` using exclusively `CausalWindow.past_targets` (where `bar_open + 1h <= origin_ts` and future targets are structurally absent).
2. **Hard cutoff quarantine (`TIMESFM3_CUTOFF_UTC = 2026-09-01T00:00:00Z`):** Every `CausalWindow` and `ForecastBundle` is explicitly tagged with its `LeakageRegime` (`STRICT_POST_CUTOFF`, `PRE_CUTOFF_CONTAMINATION_FLAGGED`, or `LIVE_PREREGISTERED`). Evaluation rejects mixed-regime inputs (`RegimeMixingError`) unless explicitly overridden, and primary calibration (`ECC-Pure`) starts cold on `2026-09-01T00:00:00Z`.

## Alternatives Considered

- **Separate `fit()` / `predict()` interface for supervised baselines:** Rejected because it invites split-boundary mistakes and complicates future-mutation oracle verification.
- **Single full-year 2026 headline score:** Rejected because pre-September 2026 market data could overlap TimesFM 3.0 pretraining corpora.

## Consequences

- **Positive:** Future targets cannot reach any forecaster by construction (verified by the Future-Mutation Oracle), and all headline benchmark claims are strictly post-cutoff.
- **Trade-off:** Narrower post-cutoff sample size (mitigated by Wilson 95% confidence intervals, pre-cutoff diagnostic comparisons, and live December 2026 preregistered locks) and slightly higher baseline compute overhead (mitigated via causal memoization / periodic refits).
