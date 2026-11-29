# ADR-0005: Bar-Open Preregistration Cutoff and Machine-Enforced Non-Commercial License Guard

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Two integrity requirements govern live December 2026 preregistration locks (Dec 4 NFP, Dec 9 FOMC, Dec 10 CPI) and model weight distribution:

1. **Zero-leakage live proof:** Scheduled releases occur inside an hourly bar (e.g., NFP at `13:30 UTC` inside the `[13:00Z, 14:00Z)` bar). Issuing a forecast after `13:00 UTC` — or reading an unclosed `12:00Z` bar at `12:45 UTC` — compromises strict ex-ante preregistration.
2. **TimesFM 3.0 license compliance:** While MacroShock-FM's repository code is licensed under `Apache-2.0`, Google's `google/timesfm-3.0-pytorch` weights are governed by `timesfm-non-commercial-license-v1.0`, forbidding weight redistribution in the repository and prohibiting commercial or end-user deployment.

## Decision

1. **Strict bar-open preregistration cutoff (`h = 2`):**
   - `seal_lock()` enforces `bundle.target_hours[horizon_step - 1] == event.shock_hour` AND `bundle.origin_ts <= sealed_at < event.shock_hour <= event.scheduled_utc < event.shock_hour + 1h`.
   - Standard live locks use `horizon_step = 2` (`origin_ts = event.shock_hour - 1h`, last settled bar = `event.shock_hour - 2h`), sealed strictly before `event.shock_hour` opens using 100% closed bars with zero partial-bar leakage.
   - Violations raise `LateSealError`, `ClockSkewError`, or `TargetEventMismatchError`. Existing lock files are never overwritten (`LockAlreadyExistsError`), and post-settlement `score_lock()` verifies canonical SHA-256 integrity (`TamperedLockError`) only after `clock() >= event.shock_hour + 1h` (`UnsettledTargetError`).
2. **Machine-enforced license and weight hygiene:**
   - Repository `.gitignore` blocks `weights/`, `*.safetensors`, `*.bin`, and `*.ckpt`.
   - `TimesFM3Forecaster` raises `WeightHygieneError` if a configured model path resolves inside the repository root; weights reside exclusively in external Hugging Face cache (`~/.cache/huggingface` or `HF_HOME`).
   - Every `ForecastBundle` and `PreregisteredLock` carries an explicit `LicenseTag` (`NON_COMMERCIAL_RESEARCH_ONLY` for TimesFM 3.0; `APACHE_2_0` for baselines and TimesFM 2.5) and `weights_in_repo: false` metadata.

## Alternatives Considered

- **Sealing `h = 1` locks at `13:00:05 UTC` (or using a partial `12:00Z` bar at `12:45 UTC`):** Rejected because post-bar-open sealing fails cryptographic ex-ante proof and partial-bar inputs break settled-bar causality.
- **Documentation-only license disclaimer:** Rejected because accidental weight commits or untagged model outputs are easy to miss without automated code guards.

## Consequences

- **Positive:** Cryptographically verifiable zero-leakage live locks across both `CME 23/5` and `Crypto 24/7`, paired with enforceable license boundaries.
- **Trade-off:** Live locks operate at `h = 2` (trading one hour of bar freshness for airtight settled-bar causality), which is explicitly mirrored in `h = 2` backtest parity tables.
