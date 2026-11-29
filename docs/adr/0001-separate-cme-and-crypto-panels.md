# ADR-0001: Separate CME 23/5 and Crypto 24/7 Asset Panels

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

MacroShock-FM evaluates multivariate foundation models (including TimesFM 3.0 with `max_variates = 32` and `patch_len = 32`) on hourly macro-shock tail risk across eight CME continuous futures (`ES=F`, `NQ=F`, `ZN=F`, `GC=F`, `6E=F`, `HG=F`, `CL=F`, `NG=F`) and two perpetual crypto futures (`BTCUSDT`, `ETHUSDT`). Although all 10 assets plus covariates would fit inside the 32-variate limit of a single multivariate call, CME futures trade roughly 23 hours per day, 5 days per week (`CME 23/5`), whereas Binance perpetuals trade continuously (`Crypto 24/7`).

## Decision

Model `CME 23/5` and `Crypto 24/7` as strictly separated **Asset Panels**:

1. Every `PanelSpec` declares an explicit `schedule` (`"CME_23x5"` or `"CRYPTO_24x7"`).
2. Mixing CME futures symbols and Crypto perpetual symbols in one panel raises `MixedScheduleError`.
3. `CME 23/5` retains active trading bars where at least `4/8` (`>= 50%`) of assets have valid OHLC observations, preserving the natural 23/5 trading grid without weekend padding.
4. `Crypto 24/7` operates on a continuous hourly UTC grid (`24/7`), enabling strict full-context (`ctx = 15,360`) scaling probes without trading-hour gaps.

## Alternatives Considered

- **Combined 10-asset 24/7 panel with weekend padding:** Rejected because roughly 30% of CME timestamps fall on closed weekend or maintenance hours. Filling those slots with `NaN`, zeros, or forward-filled constants corrupts `patch_len = 32` temporal patches and RevIN normalization statistics, distorting attention weights across all variates.
- **Combined 10-asset CME-only grid (dropping crypto weekend bars):** Rejected because it destroys crypto's continuous 24/7 market dynamics and prevents true 15,360-hour continuous context evaluation.

## Consequences

- **Positive:** Clean panel physics, uncontaminated `patch_len = 32` representations, honest negative controls, and independent preregistered locks for both market regimes.
- **Trade-off:** Sacrifices direct cross-attention between CME futures and crypto perpetuals inside a single forward pass.
