# ADR-0002: Intra-bar Volatility (GK/Parkinson) and Explicit Roll-Gap Masking

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

MacroShock-FM relies on zero-cost, keyless live feeds (`Yahoo Finance v8` continuous futures `=F` for CME and `Binance Futures` for Crypto) so any researcher can reproduce both historical benchmarks and live preregistered locks. Empirical inspection of Yahoo Finance `=F` continuous futures revealed frequent contract-rollover open-to-prior-close price discontinuities exceeding 2.5% — notably 19 roll-gap jumps on `CL=F` and 80 on `NG=F` over a two-year window. Standard close-to-close squared returns interpret these synthetic rollover stitches as extreme volatility spikes, contaminating both risk targets and energy negative controls.

## Decision

1. Define hourly volatility exclusively via **Intra-bar Volatility** estimators computed from single-bar `O, H, L, C` prices, clamped at $\epsilon = 10^{-11}$ before taking logarithms or square roots:
   - **Garman-Klass (`log_rv_gk`, primary):**
     $$\sigma^2_{GK} = 0.5\left(\ln\frac{H}{L}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C}{O}\right)^2, \quad \text{log\_rv\_gk} = \ln\left(\max(\sigma^2_{GK}, \epsilon)\right)$$
   - **Parkinson (`log_rv_parkinson`, sensitivity check):**
     $$\sigma^2_{P} = \frac{(\ln(H/L))^2}{4\ln 2}, \quad \text{log\_rv\_parkinson} = \ln\left(\max(\sigma^2_{P}, \epsilon)\right)$$
2. Define **Illiquidity-at-Risk (`ilar_gk`, `ilar_parkinson`)** as logarithmic realized Amihud price impact per square-root dollar traded volume (valid only when RV is valid, `volume > 0`, and `close > 0`):
   $$\text{ILaR} = \ln\left(\frac{\sqrt{\max(\sigma^2, \epsilon)}}{\sqrt{\text{volume} \cdot \text{close}}}\right)$$
3. Record an explicit per-bar `HygieneFlag` bitmask (`OK=0`, `BAD_OHLC=1`, `ROLL_GAP=2`, `ZERO_VOLUME=4`, `FLAT_BAR=8`, `MISSING=16`), flagging any bar with $|O_t / C_{\text{prev}} - 1| > 0.025$ as `ROLL_GAP`. Masked bars (`BAD_OHLC`, `ROLL_GAP`, `MISSING`, plus `ZERO_VOLUME` for `ILaR`) are excluded from evaluation scoring and calibration observation.

## Alternatives Considered

- **Close-to-close realized variance:** Rejected because continuous futures rollovers inject severe artificial spikes into `CL=F` and `NG=F`, invalidating energy negative controls.
- **Paid back-adjusted tick/futures feeds (Databento, Polygon, Bloomberg):** Rejected as violating the zero-cost, keyless reproducibility goal.

## Consequences

- **Positive:** Free live reproducibility, clean energy negative controls (`CL=F`, `NG=F`), finite targets even on flat (`H == L`) or near-flat bars via $\epsilon = 10^{-11}$ clamping, and transparent hygiene auditing.
- **Trade-off:** Intra-bar estimators intentionally exclude overnight and rollover gap risk in favor of pure intra-hour dispersion.
