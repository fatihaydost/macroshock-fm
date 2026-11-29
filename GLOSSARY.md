# MacroShock-FM Domain Glossary

Pure domain vocabulary for the MacroShock-FM benchmark and preregistration framework. All interfaces, documentation, and tests must use these canonical terms consistently.

1. **Asset Panel:** A homogeneous group of financial instruments sharing one **Trading Schedule** (`CME 23/5` or `Crypto 24/7`) modeled jointly without synthetic cross-schedule padding. *(Avoid: dataset, universe, portfolio)*
2. **Trading Schedule:** The market-hours regime defining when an **Asset Panel** trades (`23/5` futures vs continuous `24/7` digital assets). *(Avoid: timezone, session grid)*
3. **Hourly Bar:** A single one-hour market observation on an **Asset Panel**'s natural trading grid, anchored at its UTC opening hour and settled when its closing hour is reached. *(Avoid: candle, tick, row)*
4. **Roll-Gap Bar:** An **Hourly Bar** in a continuous futures series containing a contract-rollover open-to-prior-close price discontinuity rather than genuine market risk. *(Avoid: outlier, price glitch)*
5. **Hygiene Mask:** A per-bar validity record flagging malformed price bounds, **Roll-Gap Bar** jumps, zero trading volume, flat zero-range intervals, or missing observations. *(Avoid: clean flag, NaN filter)*
6. **Intra-bar Volatility:** Hourly price dispersion computed strictly from prices inside a single **Hourly Bar** (Garman-Klass or Parkinson), immune to **Roll-Gap Bar** jumps. *(Avoid: close-to-close RV, return variance)*
7. **Illiquidity-at-Risk (ILaR):** Hourly realized tail price impact per square-root dollar traded volume inside an **Hourly Bar** (logarithmic realized Amihud illiquidity). *(Avoid: bid-ask spread, volume forecast)*
8. **Macro Event:** A scheduled macroeconomic release, central-bank rate decision, sovereign auction, or energy inventory report whose exact publication timestamp is publicly known ex-ante. *(Avoid: news item, headline)*
9. **Event Family:** A recurring institutional class of **Macro Event** sharing a similar asset-impact profile (e.g., `FOMC`, `CPI`, `NFP`, `EIA_GAS`). *(Avoid: tag, dummy, category)*
10. **Shock Hour:** An **Hourly Bar** whose interval contains one or more **Macro Event** release timestamps. *(Avoid: event bar, spike timestamp)*
11. **Calm Hour:** An **Hourly Bar** containing no scheduled **Macro Event**. *(Avoid: normal bar, baseline hour)*
12. **Negative Control Asset:** An instrument inside an **Asset Panel** empirically insensitive to a given **Event Family** (e.g., crude oil on FOMC) used to verify selective rather than blanket risk inflation. *(Avoid: dummy ticker)*
13. **Ex-Ante Covariate:** A deterministic past-and-future timing signal derived solely from clock time and **Macro Event** schedules already known at the **Forecast Origin**. *(Avoid: feature vector, exogenous signal)*
14. **Forecast Origin:** The UTC moment at which a prediction is issued; every historical **Hourly Bar** supplied as input must have fully settled at or before this moment. *(Avoid: split date, anchor)*
15. **Causal Window:** An input slice at one **Forecast Origin** containing strictly settled past risk observations, their **Hygiene Mask**, and past-and-future **Ex-Ante Covariates**, with future risk outcomes structurally absent. *(Avoid: sample, batch)*
16. **Leakage Regime:** The pretraining-contamination status of a **Forecast Origin** relative to a foundation model's release cutoff (`Strict Post-Cutoff`, `Pre-Cutoff Contamination-Flagged`, or `Live Preregistered`). *(Avoid: test split, OOS flag)*
17. **Proactive vs Reactive Calibration:** Causal horizon-keyed interval adjustment that either widens bounds *before* a **Shock Hour** using known **Event Family** identity (**Proactive**) or adjusts only *after* observing a coverage miss or residual surge (**Reactive**). *(Avoid: post-processor)*
18. **Preregistered Lock & Lock Scorecard:** A tamper-evident record of a quantile forecast sealed strictly before its target **Shock Hour** opens, paired with its post-settlement audit once that bar closes. *(Avoid: prediction log, backtest report)*
