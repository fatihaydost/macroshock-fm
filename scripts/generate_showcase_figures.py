"""Generate hero showcase visuals from real cached panels, checkpoints, and reports.json."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from macroshock.cli import load_panel_cache
from macroshock.reporting import load_reports_json


def _load_dense_series(
    parquet_path: Path,
    *,
    symbol: str,
    start_s: int,
    end_s: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (target_epoch_s, q10, q50, q90) for h=1 over [start_s, end_s]."""
    df = pq.read_table(parquet_path).to_pandas()
    sub = df[(df["symbol"] == symbol) & (df["horizon_idx"] == 0)].copy()
    sub = sub[
        (sub["target_hour_epoch_s"] >= start_s) & (sub["target_hour_epoch_s"] <= end_s)
    ].sort_values("target_hour_epoch_s")
    return (
        sub["target_hour_epoch_s"].to_numpy(dtype=np.int64),
        sub["q_0"].to_numpy(dtype=np.float64),
        sub["q_4"].to_numpy(dtype=np.float64),
        sub["q_8"].to_numpy(dtype=np.float64),
    )


def build_fomc_case_study(
    *,
    panel_dir: Path,
    checkpoints_dir: Path,
    output_path: Path,
    dpi: int = 160,
) -> Path:
    """Plot real post-cutoff 2026-10-28 FOMC episode: ZN=F (shock) vs CL=F (negative control)."""
    panel = load_panel_cache(panel_dir, "cme_23x5")
    ts_sec = panel.timestamps_utc.astype("int64")

    t3_pq = next(
        checkpoints_dir.glob("cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__74a5659*.parquet")
    )
    lgbm_pq = next(checkpoints_dir.glob("cme_23x5__log_rv_gk__lgbm_quantile_cal_r24__*.parquet"))
    qr_pq = next(checkpoints_dir.glob("cme_23x5__log_rv_gk__quantile_reg_cal_r24__*.parquet"))

    # 2026-10-28 06:00Z to 2026-10-29 06:00Z (strictly post-cutoff: EIA_OIL 14:00Z & FOMC 18:00Z)
    start_s = int(datetime(2026, 10, 28, 6, 0, tzinfo=UTC).timestamp())
    end_s = int(datetime(2026, 10, 29, 6, 0, tzinfo=UTC).timestamp())
    fomc_s = int(datetime(2026, 10, 28, 18, 0, tzinfo=UTC).timestamp())
    eia_s = int(datetime(2026, 10, 28, 14, 0, tzinfo=UTC).timestamp())

    fig = Figure(figsize=(10.5, 6.4), dpi=dpi, layout="constrained")
    fig.suptitle(
        "Real Post-Cutoff FOMC Episode (2026-10-28, Strict >= 2026-09-01 UTC): "
        "Asset-Selective Tail Response",
        fontsize=11.5,
        fontweight="bold",
    )

    specs = [
        (
            "ZN=F",
            "10-Year US Treasury Futures (ZN=F): Rate-Sensitive Target",
            True,
        ),
        (
            "CL=F",
            "WTI Crude Oil Futures (CL=F): FOMC Negative Control",
            False,
        ),
    ]

    for row_idx, (symbol, panel_title, is_target) in enumerate(specs, start=1):
        ax = fig.add_subplot(2, 1, row_idx)
        sym_idx = panel.spec.symbols.index(symbol)

        t_arr, t3_q10, t3_q50, t3_q90 = _load_dense_series(
            t3_pq, symbol=symbol, start_s=start_s, end_s=end_s
        )
        _, _, _, lg_q90 = _load_dense_series(lgbm_pq, symbol=symbol, start_s=start_s, end_s=end_s)
        _, _, _, qr_q90 = _load_dense_series(qr_pq, symbol=symbol, start_s=start_s, end_s=end_s)

        # Map exact realized Log-RV (GK) on the matching trading bars
        y_real = np.array(
            [
                float(panel.targets["log_rv_gk"][sym_idx, np.where(ts_sec == t)[0][0]])
                for t in t_arr
            ],
            dtype=np.float64,
        )

        # Plot on compact active-bar index (no synthetic 21:00Z CME maintenance hole)
        x = np.arange(len(t_arr))
        x_labels = [
            datetime.fromtimestamp(int(t), tz=UTC).strftime("%d %b\n%H:00Z")
            if i == 0 or datetime.fromtimestamp(int(t), tz=UTC).hour in (0, 14, 18)
            else datetime.fromtimestamp(int(t), tz=UTC).strftime("%H:00Z")
            for i, t in enumerate(t_arr)
        ]

        fomc_x = int(np.where(t_arr == fomc_s)[0][0])
        eia_x = int(np.where(t_arr == eia_s)[0][0])

        # Event markers
        ax.axvline(fomc_x, color="#B2182B", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
        ax.axvline(eia_x, color="#7F7F7F", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)

        # TimesFM 3.0 q10..q90 band + q90 line
        ax.fill_between(
            x,
            t3_q10,
            t3_q90,
            color="#0072B2",
            alpha=0.16,
            label="TimesFM 3.0 T3 (Binary 0/1) q10-q90 band",
            zorder=2,
        )
        ax.plot(
            x,
            t3_q90,
            color="#0072B2",
            linewidth=2.2,
            marker="o",
            markersize=3.8,
            label="TimesFM 3.0 T3 q90 (zero-shot)",
            zorder=4,
        )
        ax.plot(
            x,
            lg_q90,
            color="#E69F00",
            linewidth=1.6,
            linestyle="--",
            label="LightGBM + Cal q90 (2y expanding)",
            zorder=3,
        )
        ax.plot(
            x,
            qr_q90,
            color="#CC79A7",
            linewidth=1.6,
            linestyle="-.",
            label="QuantileReg L1 + Cal q90 (2y expanding)",
            zorder=3,
        )
        ax.plot(
            x,
            y_real,
            color="#111111",
            linewidth=1.9,
            marker="o",
            markersize=4.0,
            label="Realized Log-RV (Garman-Klass)",
            zorder=5,
        )

        # Highlight FOMC realized point
        ax.scatter(
            [fomc_x],
            [y_real[fomc_x]],
            color="#D55E00",
            edgecolors="#111111",
            s=65,
            zorder=6,
        )

        ax.set_title(panel_title, fontsize=10, loc="left", fontweight="bold")
        ax.set_ylabel("Hourly Log-RV (GK)", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.35, color="#888888")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        tick_step = 2
        tick_idx = sorted(set(list(range(0, len(x), tick_step)) + [eia_x, fomc_x]))
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([x_labels[i] for i in tick_idx], fontsize=7.5)

        if is_target:
            ax.set_ylim(-16.9, -9.6)
            ax.text(
                eia_x + 0.15,
                -10.0,
                "EIA Oil\n14:00Z",
                fontsize=7.5,
                color="#555555",
                va="top",
            )
            ax.annotate(
                f"FOMC 18:00Z (+3.38 spike)\n"
                f"Realized: {y_real[fomc_x]:.2f}\n"
                f"TimesFM 3.0 q90: {t3_q90[fomc_x]:.2f} (HIT)\n"
                f"LightGBM q90: {lg_q90[fomc_x]:.2f} (MISS)\n"
                f"QuantileReg q90: {qr_q90[fomc_x]:.2f} (MISS)",
                xy=(fomc_x, y_real[fomc_x]),
                xytext=(fomc_x + 2.2, -10.1),
                fontsize=7.8,
                va="top",
                bbox={"boxstyle": "round,pad=0.35", "fc": "#FFFDF7", "ec": "#B2182B", "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": "#B2182B", "lw": 1.1},
                zorder=7,
            )
            ax.legend(fontsize=7.3, loc="upper left", ncol=1, framealpha=0.92)
        else:
            ax.set_ylim(-13.2, -8.3)
            ax.text(
                eia_x + 0.15,
                -8.55,
                "EIA Oil\n14:00Z",
                fontsize=7.5,
                color="#555555",
                va="top",
            )
            ax.annotate(
                f"FOMC 18:00Z (negative control)\n"
                f"Realized: {y_real[fomc_x]:.2f} (quiet)\n"
                f"TimesFM 3.0 q90: {t3_q90[fomc_x]:.2f} (no false inflation)",
                xy=(fomc_x, t3_q90[fomc_x]),
                xytext=(fomc_x + 2.0, -8.65),
                fontsize=7.8,
                va="top",
                bbox={"boxstyle": "round,pad=0.35", "fc": "#F7FBFF", "ec": "#0072B2", "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.1},
                zorder=7,
            )
            ax.set_xlabel("Active CME Trading Hours (UTC, 2026-10-28 to 2026-10-29)", fontsize=9)

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    fig.savefig(output_path, dpi=dpi)
    return output_path


def build_benchmark_overview(
    *,
    reports_json: Path,
    output_path: Path,
    dpi: int = 160,
) -> Path:
    """Plot 2-panel summary: (A) model ranking on CME shocks; (B) ECC-Pure vs ACI/VCPI."""
    reports = load_reports_json(reports_json)

    # Panel A: Headline models on CME Log-RV (GK) h=1 Native
    model_rows = [
        (
            "Supervised Log-HAR + Cal (B1)",
            "core__post__cme_23x5__log_rv_gk__tier1_core__log_har_b1__expand__native__h1",
            "#2E7D32",
        ),
        (
            "TimesFM 3.0 Binary 0/1 (ctx=2048)",
            "core__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t3_mv_binary__ctx2048__native__h1",
            "#0072B2",
        ),
        (
            "TimesFM 3.0 Binary 0/1 (ctx=8192)",
            "core__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t3_mv_binary__ctx8192__native__h1",
            "#0072B2",
        ),
        (
            "TimesFM 3.0 Signed Ramp (ctx=8192)",
            "core__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t4_mv_ramp__ctx8192__native__h1",
            "#56B4E9",
        ),
        (
            "Supervised LightGBM + Cal",
            "core__post__cme_23x5__log_rv_gk__tier1_core__lightgbm__expand__native__h1",
            "#E69F00",
        ),
        (
            "TimesFM 3.0 Binary 0/1 (ctx=512)",
            "core__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t3_mv_binary__ctx512__native__h1",
            "#8AB8D0",
        ),
        (
            "TimesFM 3.0 No Calendar (ctx=8192)",
            "core__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t2_mv_hod__ctx8192__native__h1",
            "#999999",
        ),
        (
            "Supervised QuantileReg L1 + Cal",
            "core__post__cme_23x5__log_rv_gk__tier1_core__quantile_reg__expand__native__h1",
            "#CC79A7",
        ),
    ]

    fig = Figure(figsize=(12.2, 5.2), dpi=dpi, layout="constrained")
    fig.suptitle(
        "Strict Post-Cutoff Benchmark Overview (CME 23/5 Log-RV GK, h=1, >= 2026-09-01 UTC)",
        fontsize=11.5,
        fontweight="bold",
    )

    # Left subplot: Horizontal bar ranking
    ax_left = fig.add_subplot(1, 2, 1)
    labels = [r[0] for r in model_rows][::-1]
    keys = [r[1] for r in model_rows][::-1]
    colors = [r[2] for r in model_rows][::-1]
    pbs = [reports[k].by_regime["ALL_SHOCKS"].pinball_q90 for k in keys]
    covs = [reports[k].by_regime["ALL_SHOCKS"].cov_q90 * 100.0 for k in keys]

    y_pos = np.arange(len(labels))
    bars = ax_left.barh(y_pos, pbs, color=colors, height=0.66, alpha=0.9)
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(labels, fontsize=8.3)
    ax_left.set_xlabel("All-Shocks Pinball Loss q90 (lower is better)", fontsize=9)
    ax_left.set_title(
        "A. Zero-Shot TimesFM 3.0 vs Supervised Baselines (n=272)", fontsize=9.8, fontweight="bold"
    )
    ax_left.set_xlim(0.0, max(pbs) * 1.38)
    ax_left.grid(True, axis="x", linestyle=":", alpha=0.35, color="#888888")
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    for bar, pb, cov in zip(bars, pbs, covs, strict=True):
        ax_left.text(
            pb + 0.006,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pb:.4f} ({cov:.1f}%)",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#111111",
        )

    # Right subplot: Calibration Pinball % change vs Native on DenseContiguousGrid (1,406 hours)
    ax_right = fig.add_subplot(1, 2, 2)
    base_models = [
        (
            "QuantileReg\n(shock-blind)",
            "dense__post__cme_23x5__log_rv_gk__tier1_core__quantile_reg_dense__expand",
        ),
        (
            "LightGBM\n(under-covers)",
            "dense__post__cme_23x5__log_rv_gk__tier1_core__lightgbm_dense__expand",
        ),
        (
            "TimesFM 3.0 T3\n(native 85.7%)",
            "dense__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t3_mv_binary__ctx2048",
        ),
        (
            "Log-HAR B1\n(native 90.4%)",
            "dense__post__cme_23x5__log_rv_gk__tier1_core__log_har_b1__expand",
        ),
    ]
    policies = [
        ("Proactive ECC-Pure", "ecc_pure", "#009E73"),
        ("Reactive VCPI", "vcpi", "#56B4E9"),
        ("Reactive ACI", "aci", "#E69F00"),
    ]

    x_grp = np.arange(len(base_models))
    width = 0.25
    ax_right.axhline(0.0, color="#222222", linewidth=1.0)
    for p_idx, (p_label, p_key, p_col) in enumerate(policies):
        deltas = []
        for _, prefix in base_models:
            nat = reports[f"{prefix}__native__h1"].by_regime["ALL_SHOCKS"].pinball_q90
            cal = reports[f"{prefix}__{p_key}__h1"].by_regime["ALL_SHOCKS"].pinball_q90
            deltas.append(((cal - nat) / nat) * 100.0)
        offset = (p_idx - 1) * width
        b_pol = ax_right.bar(
            x_grp + offset, deltas, width=width, color=p_col, label=p_label, alpha=0.92
        )
        for rect, dval in zip(b_pol, deltas, strict=True):
            va = "bottom" if dval >= 0 else "top"
            pad = 1.2 if dval >= 0 else -1.5
            ax_right.text(
                rect.get_x() + rect.get_width() / 2.0,
                dval + pad,
                f"{dval:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.0,
                color="#111111",
            )

    ax_right.set_xticks(x_grp)
    ax_right.set_xticklabels([b[0] for b in base_models], fontsize=8.3)
    ax_right.set_ylabel(
        "Shock Pinball(q90) Change vs Native (%)\n(negative = better)", fontsize=8.8
    )
    ax_right.set_title(
        "B. Proactive ECC-Pure vs Reactive ACI/VCPI (1,406h)", fontsize=9.4, fontweight="bold"
    )
    ax_right.set_ylim(-55.0, 24.0)
    ax_right.grid(True, axis="y", linestyle=":", alpha=0.35, color="#888888")
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    fig.savefig(output_path, dpi=dpi)
    return output_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out1 = build_fomc_case_study(
        panel_dir=root / ".cache" / "panels",
        checkpoints_dir=root / "checkpoints",
        output_path=root / "reports" / "fomc_case_study.png",
    )
    out2 = build_benchmark_overview(
        reports_json=root / "reports" / "reports.json",
        output_path=root / "reports" / "benchmark_overview.png",
    )
    print(f"Generated {out1} ({out1.stat().st_size} bytes)")
    print(f"Generated {out2} ({out2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
