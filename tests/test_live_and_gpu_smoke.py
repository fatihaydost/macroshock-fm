"""Seam S7 opt-in live API and GPU smoke tests (excluded from default offline CI)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    BinanceFuturesFeed,
    HygieneFlag,
    YahooCMEFeed,
    build_panel,
)


def _latest_cme_48h_window(now_utc: datetime) -> tuple[datetime, datetime]:
    """Return a live 48h UTC window ending in an active CME trading session."""
    # CME is closed from Friday ~22:00Z until Sunday ~23:00Z.
    if now_utc.weekday() == 5:  # Saturday
        end_utc = (now_utc - timedelta(days=1)).replace(hour=22, minute=0, second=0, microsecond=0)
    elif now_utc.weekday() == 6 and now_utc.hour < 23:  # Sunday before reopen
        end_utc = (now_utc - timedelta(days=2)).replace(hour=22, minute=0, second=0, microsecond=0)
    else:
        end_utc = now_utc.replace(microsecond=0)
    return end_utc - timedelta(hours=48), end_utc


@pytest.mark.live
def test_live_yahoo_cme_48h_contract() -> None:
    """Verify live Yahoo Finance v8 1h contract over 48h on CME_PANEL_SPEC."""
    now_utc = datetime.now(UTC)
    start_utc, end_utc = _latest_cme_48h_window(now_utc)
    feed = YahooCMEFeed()

    panel = build_panel(
        CME_PANEL_SPEC,
        feed=feed,
        start_utc=start_utc,
        end_utc=end_utc,
    )

    assert len(panel.timestamps_utc) > 0
    assert panel.timestamps_utc.dtype == np.dtype("datetime64[s]")
    assert np.all(np.diff(panel.timestamps_utc.astype("int64")) > 0)
    bad_ohlc = int(np.sum((panel.hygiene & np.uint16(HygieneFlag.BAD_OHLC)) != 0))
    assert bad_ohlc == 0


@pytest.mark.live
def test_live_binance_futures_48h_contract() -> None:
    """Verify live Binance USDT-M Futures 1h contract over 48h on CRYPTO_PANEL_SPEC."""
    end_utc = datetime.now(UTC).replace(microsecond=0)
    start_utc = end_utc - timedelta(hours=48)
    feed = BinanceFuturesFeed()

    raw_frames = feed.fetch_ohlcv(CRYPTO_PANEL_SPEC.symbols, start_utc, end_utc)
    for symbol in CRYPTO_PANEL_SPEC.symbols:
        frame = raw_frames[symbol]
        assert len(frame) >= 46
        assert frame.index.tz == UTC
        assert frame.index.is_monotonic_increasing
        assert not frame.index.has_duplicates
        # Every returned bar must already be closed (open + 1h <= now_utc)
        last_close_boundary = frame.index[-1].to_pydatetime() + timedelta(hours=1)
        assert last_close_boundary <= datetime.now(UTC) + timedelta(seconds=5)

    panel = build_panel(
        CRYPTO_PANEL_SPEC,
        feed=feed,
        start_utc=start_utc,
        end_utc=end_utc,
    )

    assert len(panel.timestamps_utc) >= 47
    assert panel.timestamps_utc.dtype == np.dtype("datetime64[s]")
    assert np.all(np.diff(panel.timestamps_utc.astype("int64")) > 0)
    bad_ohlc = int(np.sum((panel.hygiene & np.uint16(HygieneFlag.BAD_OHLC)) != 0))
    assert bad_ohlc == 0


@pytest.mark.gpu
def test_gpu_timesfm3_single_window_vram_and_finite() -> None:
    """Seam S7 GPU smoke: real google/timesfm-3.0-pytorch on 1 synthetic (8+7, ctx=2048) window."""
    import torch

    from macroshock.forecasting import DEFAULT_QUANTILES, TimesFM3Config, TimesFM3Forecaster
    from macroshock.market_panel import CausalWindow

    assert torch.cuda.is_available(), "CUDA GPU is required for @pytest.mark.gpu smoke test"

    rng = np.random.default_rng(42)
    n_assets = 8
    context_len = 2048
    horizon = 4
    origin_ts = datetime(2026, 9, 15, 18, 0, tzinfo=UTC)
    origin_np = np.datetime64(origin_ts.replace(tzinfo=None), "s")
    target_hours = origin_np + np.arange(horizon, dtype=np.int64) * np.timedelta64(3600, "s")

    # Synthetic AR(1) negative Log-RV trajectories matching CME 8-asset scale (-11..-6)
    past_targets = np.empty((n_assets, context_len), dtype=np.float64)
    for a in range(n_assets):
        y = np.empty(context_len, dtype=np.float64)
        cur = -9.0 + 0.25 * a
        for t in range(context_len):
            cur = 0.65 * cur + 0.35 * (-9.0 + 0.25 * a) + float(rng.normal(0.0, 0.35))
            y[t] = cur
        past_targets[a] = y

    hours_total = np.arange(context_len + horizon, dtype=np.float64)
    hod_sin = np.sin(2.0 * np.pi * (hours_total % 24.0) / 24.0).astype(np.float32)
    hod_cos = np.cos(2.0 * np.pi * (hours_total % 24.0) / 24.0).astype(np.float32)
    spikes = np.zeros((5, context_len + horizon), dtype=np.float32)
    spikes[0, context_len] = 1.0  # Scheduled shock on h=1
    spikes[0, ::500] = 1.0
    all_covs = np.vstack([hod_sin[None, :], hod_cos[None, :], spikes]).astype(np.float32)

    window = CausalWindow(
        panel_id="cme_23x5",
        origin_ts=origin_ts,
        target_hours=target_hours,
        target_kind="log_rv_gk",
        symbols=CME_PANEL_SPEC.symbols,
        past_targets=past_targets,
        past_hygiene=np.zeros((n_assets, context_len), dtype=np.uint16),
        past_covariates=np.ascontiguousarray(all_covs[:, :context_len]),
        future_covariates=np.ascontiguousarray(all_covs[:, context_len:]),
        covariate_names=(
            "hod_sin",
            "hod_cos",
            "is_fomc",
            "is_cpi",
            "is_nfp",
            "is_eia_oil",
            "is_eia_gas",
        ),
        requested_context_len=context_len,
        actual_context_len=context_len,
        underfilled=False,
        leakage_regime="STRICT_POST_CUTOFF",
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    forecaster = TimesFM3Forecaster(
        TimesFM3Config(
            model_id="google/timesfm-3.0-pytorch",
            multivariate=True,
            horizon=horizon,
        )
    )
    bundles = forecaster.forecast_batch([window], quantiles=DEFAULT_QUANTILES)
    torch.cuda.synchronize()

    peak_vram_alloc_mb = torch.cuda.max_memory_allocated() / 1e6
    peak_vram_reserved_mb = torch.cuda.max_memory_reserved() / 1e6

    assert len(bundles) == 1
    bundle = bundles[0]
    assert bundle.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"
    assert bundle.leakage_regime == "STRICT_POST_CUTOFF"
    assert bundle.values.shape == (n_assets, horizon, len(DEFAULT_QUANTILES))
    assert int(np.isnan(bundle.values).sum()) == 0
    assert bool(np.all(np.isfinite(bundle.values)))
    assert bool(np.all(bundle.values[..., 1:] >= bundle.values[..., :-1]))
    assert peak_vram_alloc_mb < 4000.0
    assert peak_vram_reserved_mb < 4000.0

