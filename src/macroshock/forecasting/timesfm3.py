"""TimesFM 3.0 zero-shot forecaster adapter with license/weight hygiene and adaptive VRAM batching.

Enforces ADR-0003 (no public fit() method) and ADR-0005 (NON_COMMERCIAL_RESEARCH_ONLY license tag
and repository-local weight path rejection via WeightHygieneError). Imports ``torch`` and
``timesfm3`` strictly lazily so offline Tier-1 CI has zero GPU/PyTorch dependency overhead.
"""

from __future__ import annotations

import dataclasses
import gc
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from macroshock.forecasting._rolling import (
    DEFAULT_QUANTILES,
    ForecastBundle,
    LicenseTag,
    NonFiniteForecastError,
    validate_quantiles,
)
from macroshock.market_panel import MAX_VARIATES, CausalWindow, VariateLimitError

MAX_CONTEXT_LEN: int = 15_360
ADAPTIVE_BATCH2_MAX_CONTEXT: int = 8_192
ADAPTIVE_BATCH2_MAX_VARIATES: int = 16
TIMESFM3_DECILES: tuple[float, ...] = DEFAULT_QUANTILES

_VALID_PADDING_MODES: frozenset[str] = frozenset({"none", "edge"})
_WEIGHT_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".onnx", ".gguf"}
)
_BLOCKED_LOCAL_ROOT_DIRS: frozenset[str] = frozenset({"weights", "checkpoints"})
_HF_REPO_ID_RE: re.Pattern[str] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)


class WeightHygieneError(ValueError):
    """Raised when a configured TimesFM 3.0 model path resolves inside the repository root."""


class ContextLimitError(ValueError):
    """Raised when a CausalWindow exceeds TimesFM 3.0's maximum context length (15,360)."""


@dataclass(frozen=True)
class TimesFM3Config:
    """Immutable configuration for TimesFM3Forecaster."""

    model_id: str = "google/timesfm-3.0-pytorch"
    multivariate: bool = True
    horizon: int = 4
    use_symmetric_averaging: bool = True
    sort_quantiles: bool = True
    padding_mode: str = "none"
    use_znorm: bool = False
    allow_cpu_fallback: bool = True
    repo_root: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError(
                f"TimesFM3Config.model_id must be a non-empty str, got {self.model_id!r}"
            )
        object.__setattr__(self, "model_id", self.model_id.strip())
        for flag_name in (
            "multivariate",
            "use_symmetric_averaging",
            "sort_quantiles",
            "use_znorm",
            "allow_cpu_fallback",
        ):
            flag_val = getattr(self, flag_name)
            if not isinstance(flag_val, bool):
                raise ValueError(f"TimesFM3Config.{flag_name} must be a bool, got {flag_val!r}")
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon < 1
        ):
            raise ValueError(f"TimesFM3Config.horizon must be an int >= 1, got {self.horizon!r}")
        if self.padding_mode not in _VALID_PADDING_MODES:
            raise ValueError(
                f"Unsupported padding_mode {self.padding_mode!r}; "
                f"expected one of {sorted(_VALID_PADDING_MODES)}"
            )
        if self.repo_root is not None:
            if not isinstance(self.repo_root, (Path, str, os.PathLike)):
                raise ValueError(
                    f"TimesFM3Config.repo_root must be Path | None, got {type(self.repo_root)!r}"
                )
            object.__setattr__(self, "repo_root", Path(self.repo_root))


@dataclass(frozen=True)
class TimesFM3BatchRequest:
    """Packed tensor, variate-mask, and adaptive batching payload passed to a TimesFM3 backend."""

    targets: np.ndarray
    past_future_covariates: np.ndarray | None
    target_mask: tuple[int, ...]
    past_future_mask: tuple[int, ...]
    horizon: int
    per_core_batch_size: int
    multivariate: bool
    use_symmetric_averaging: bool
    sort_quantiles: bool
    padding_mode: str
    use_znorm: bool
    asset_index: int | None = None


TimesFM3Backend = Callable[[TimesFM3BatchRequest], np.ndarray]


def _find_enclosing_git_root(start: Path) -> Path | None:
    """Walk upward from start to locate an enclosing git repository or worktree root."""
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _default_repo_roots() -> tuple[Path, ...]:
    """Collect all enclosing git repository roots from both cwd and package location."""
    roots: list[Path] = []
    seen: set[Path] = set()
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        found = _find_enclosing_git_root(start)
        if found is not None:
            key = found.expanduser().resolve(strict=False)
            if key not in seen:
                seen.add(key)
                roots.append(found)
    if not roots:
        roots.append(Path.cwd())
    return tuple(roots)


def _lexical_absolute(path: Path) -> Path:
    """Normalize a path lexically without following symlinks."""
    expanded = path.expanduser()
    anchored = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    return Path(os.path.normpath(str(anchored)))


def _validate_weight_hygiene(model_id: str, repo_root: Path | None) -> None:
    """Reject any model_id pointing to or resolving inside repository roots (ADR-0005)."""
    roots = (repo_root,) if repo_root is not None else _default_repo_roots()
    root_pairs = tuple(
        (_lexical_absolute(root), root.expanduser().resolve(strict=False)) for root in roots
    )

    def _matching_root(candidate: Path) -> Path | None:
        lex = _lexical_absolute(candidate)
        res = candidate.expanduser().resolve(strict=False)
        for lexical_root, resolved_root in root_pairs:
            if (
                lex.is_relative_to(lexical_root)
                or lex.is_relative_to(resolved_root)
                or res.is_relative_to(lexical_root)
                or res.is_relative_to(resolved_root)
            ):
                return resolved_root
        return None

    cleaned = model_id.strip()
    is_file_uri = cleaned.lower().startswith("file://")
    if is_file_uri:
        parsed = urlparse(cleaned)
        candidate_str = unquote(parsed.path)
    else:
        candidate_str = cleaned

    expanded_str = os.path.expanduser(candidate_str)

    if is_file_uri or candidate_str.startswith("~") or os.path.isabs(expanded_str):
        matched_root = _matching_root(Path(expanded_str))
        if matched_root is not None:
            raise WeightHygieneError(
                f"TimesFM 3.0 model_id {model_id!r} resolves inside repository root "
                f"{matched_root}; non-commercial weights must reside exclusively in external "
                "Hugging Face cache (ADR-0005)."
            )
        return

    rel_path = Path(expanded_str)
    cwd_candidate = Path.cwd() / rel_path

    for lexical_root, resolved_root in root_pairs:
        repo_candidate = resolved_root / rel_path
        lex_repo_candidate = lexical_root / rel_path
        if (
            repo_candidate.exists()
            or repo_candidate.is_symlink()
            or lex_repo_candidate.is_symlink()
        ):
            matched_root = _matching_root(repo_candidate) or _matching_root(lex_repo_candidate)
            if matched_root is not None:
                raise WeightHygieneError(
                    f"TimesFM 3.0 model_id {model_id!r} matches a local path inside repository "
                    f"root {matched_root} (ADR-0005)."
                )

    if cwd_candidate.exists() or cwd_candidate.is_symlink():
        matched_root = _matching_root(cwd_candidate)
        if matched_root is not None:
            raise WeightHygieneError(
                f"TimesFM 3.0 model_id {model_id!r} resolves inside repository root "
                f"{matched_root} (ADR-0005)."
            )
        return

    has_weight_suffix = any(s.lower() in _WEIGHT_FILE_SUFFIXES for s in rel_path.suffixes)
    starts_relative_dot = expanded_str in (".", "..") or expanded_str.startswith(
        ("./", "../", ".\\", "..\\")
    )
    has_traversal = ".." in rel_path.parts
    has_backslash = "\\" in expanded_str
    ends_with_sep = expanded_str.endswith(("/", "\\"))
    first_part = rel_path.parts[0] if rel_path.parts else ""
    under_blocked_dir = first_part.lower() in _BLOCKED_LOCAL_ROOT_DIRS
    first_dir_in_repo = bool(first_part) and any(
        (resolved_root / first_part).exists() for _, resolved_root in root_pairs
    )
    looks_like_hf_id = bool(_HF_REPO_ID_RE.match(expanded_str))

    looks_like_local_path = (
        has_weight_suffix
        or starts_relative_dot
        or has_traversal
        or has_backslash
        or ends_with_sep
        or under_blocked_dir
        or first_dir_in_repo
        or not looks_like_hf_id
    )

    if looks_like_local_path:
        matched_root = _matching_root(cwd_candidate)
        if matched_root is None:
            for _, resolved_root in root_pairs:
                matched_root = _matching_root(resolved_root / rel_path)
                if matched_root is not None:
                    break
        if matched_root is not None:
            raise WeightHygieneError(
                f"TimesFM 3.0 model_id {model_id!r} resolves to a repository-local weight path "
                f"under {matched_root}; store weights exclusively outside the repository "
                "(ADR-0005)."
            )


def _select_per_core_batch_size(context_len: int, active_variates: int) -> int:
    """Select adaptive RTX 3050 (4 GB VRAM) per_core_batch_size."""
    if (
        context_len <= ADAPTIVE_BATCH2_MAX_CONTEXT
        and active_variates <= ADAPTIVE_BATCH2_MAX_VARIATES
    ):
        return 2
    return 1


def _map_quantiles_to_decile_indices(
    quantiles: Sequence[float],
) -> tuple[tuple[float, ...], list[int]]:
    """Validate requested quantiles and map each level to its exact TimesFM 3.0 decile index."""
    canonical = validate_quantiles(quantiles)
    indices: list[int] = []
    for q in canonical:
        matched: int | None = None
        for idx, decile in enumerate(TIMESFM3_DECILES):
            if math.isclose(q, decile, rel_tol=0.0, abs_tol=1e-9):
                matched = idx
                break
        if matched is None:
            raise ValueError(
                f"TimesFM3Forecaster only supports TimesFM 3.0 decile quantiles "
                f"{TIMESFM3_DECILES}; got unsupported quantile {q!r}"
            )
        indices.append(matched)
    return canonical, indices


def _normalize_deciles_output(
    raw: Any,
    *,
    expected_assets: int,
    min_horizon: int,
) -> np.ndarray:
    """Validate and coerce a backend decile array to (expected_assets, min_horizon, 9) float64."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"TimesFM3 backend must return a 3D (A, H, 9) decile array, got shape {arr.shape}"
        )
    if arr.shape[0] != expected_assets:
        raise ValueError(
            f"TimesFM3 backend returned {arr.shape[0]} asset rows, expected {expected_assets}"
        )
    if arr.shape[1] < min_horizon:
        raise ValueError(
            f"TimesFM3 backend returned horizon {arr.shape[1]}, expected >= {min_horizon}"
        )
    if arr.shape[2] != len(TIMESFM3_DECILES):
        raise ValueError(
            f"TimesFM3 backend returned {arr.shape[2]} quantile channels, "
            f"expected {len(TIMESFM3_DECILES)}"
        )
    return arr[:, :min_horizon, :]


class _LazyTimesFM3EvaluatorBackend:
    """Lazy PyTorch TimesFM3Evaluator backend with CUDA cache cleanup and OOM CPU fallback."""

    def __init__(self, config: TimesFM3Config, *, device: str | None = None) -> None:
        self._config = config
        self._active_device: str | None = device
        self._evaluator: Any = None

    def _import_runtime(self) -> tuple[Any, Any]:
        try:
            import torch
            from timesfm3 import TimesFM3Evaluator
        except ImportError as exc:
            raise ImportError(
                "TimesFM3Forecaster requires the optional [timesfm] extra "
                "(timesfm[torch]>=3.0.2). Install with `uv sync --extra timesfm` or supply "
                "a `model_backend` callable for offline contract testing."
            ) from exc
        return torch, TimesFM3Evaluator

    def _ensure_evaluator(self, torch: Any, evaluator_cls: Any, per_core_batch_size: int) -> Any:
        if self._active_device is None:
            self._active_device = "cuda" if torch.cuda.is_available() else "cpu"

        if self._evaluator is None:
            evaluator = evaluator_cls.from_pretrained(
                self._config.model_id,
                device=self._active_device,
                per_core_batch_size=per_core_batch_size,
            )
            loaded_quantiles = tuple(float(q) for q in evaluator.config.quantiles)
            if len(loaded_quantiles) != len(TIMESFM3_DECILES) or not np.allclose(
                loaded_quantiles, TIMESFM3_DECILES, atol=1e-6
            ):
                raise ValueError(
                    f"Loaded TimesFM 3.0 checkpoint quantiles {loaded_quantiles!r} do not match "
                    f"expected deciles {TIMESFM3_DECILES!r}"
                )
            self._evaluator = evaluator
            self._active_device = str(evaluator.device)
        return self._evaluator

    def _fallback_to_cpu(self, torch: Any) -> None:
        if self._evaluator is not None:
            try:
                cpu_device = torch.device("cpu")
                self._evaluator.model.to(cpu_device)
                self._evaluator.device = cpu_device
                self._evaluator.config = dataclasses.replace(
                    self._evaluator.config,
                    device="cpu",
                )
            except Exception:
                self._evaluator = None
        self._active_device = "cpu"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _predict_once(self, evaluator: Any, request: TimesFM3BatchRequest) -> np.ndarray:
        evaluator.config = dataclasses.replace(
            evaluator.config,
            per_core_batch_size=request.per_core_batch_size,
        )
        pf_arg = (
            [request.past_future_covariates]
            if request.past_future_covariates is not None
            else None
        )
        outputs = list(
            evaluator.predict_batch(
                contexts=[request.targets],
                horizon=request.horizon,
                past_future_covariates=pf_arg,
                return_quantiles=True,
                use_symmetric_averaging=request.use_symmetric_averaging,
                make_positive=False,
                sort_quantiles=request.sort_quantiles,
                use_znorm=request.use_znorm,
                padding_mode=request.padding_mode,
                univariate=not request.multivariate,
            )
        )
        if len(outputs) != 1 or outputs[0].quantiles is None:
            raise RuntimeError("TimesFM3Evaluator.predict_batch did not return quantile outputs")
        return np.asarray(outputs[0].quantiles, dtype=np.float64)

    def __call__(self, request: TimesFM3BatchRequest) -> np.ndarray:
        torch, evaluator_cls = self._import_runtime()
        oom_triggered = False
        evaluator: Any = None
        try:
            try:
                evaluator = self._ensure_evaluator(
                    torch, evaluator_cls, request.per_core_batch_size
                )
                return self._predict_once(evaluator, request)
            except torch.cuda.OutOfMemoryError:
                if not self._config.allow_cpu_fallback or self._active_device == "cpu":
                    raise
                oom_triggered = True

            # Exited the except block cleanly so OOM traceback tensor references are released
            # before moving the model to CPU and flushing CUDA cache (4 GB RTX 3050 safety).
            assert oom_triggered
            evaluator = None
            self._fallback_to_cpu(torch)
            evaluator = self._ensure_evaluator(torch, evaluator_cls, request.per_core_batch_size)
            return self._predict_once(evaluator, request)
        finally:
            if (
                torch.cuda.is_available()
                and self._active_device is not None
                and self._active_device.startswith("cuda")
            ):
                torch.cuda.empty_cache()


class TimesFM3Forecaster:
    """Zero-shot TimesFM 3.0 Forecaster implementing Seam 3 (no public fit(), ADR-0003).

    Enforces ADR-0005 non-commercial license tagging and repository weight-hygiene checks,
    hard variate (<= 32) and context (<= 15,360) caps, and adaptive RTX 3050 VRAM batching.
    """

    def __init__(
        self,
        config: TimesFM3Config | None = None,
        model_backend: TimesFM3Backend | None = None,
        *,
        name: str | None = None,
        device: str | None = None,
    ) -> None:
        cfg = config if config is not None else TimesFM3Config()
        if not isinstance(cfg, TimesFM3Config):
            raise TypeError(f"config must be a TimesFM3Config or None, got {type(cfg)!r}")
        if model_backend is not None and not callable(model_backend):
            raise TypeError("model_backend must be callable or None")

        _validate_weight_hygiene(cfg.model_id, cfg.repo_root)

        resolved_name = name if name is not None else (
            "timesfm3_mv" if cfg.multivariate else "timesfm3_uni"
        )
        if not isinstance(resolved_name, str) or not resolved_name:
            raise ValueError(f"TimesFM3Forecaster.name must be a non-empty str, got {name!r}")

        self._config = cfg
        self._name = resolved_name
        self._backend: TimesFM3Backend | None = model_backend
        self._device = device

    @property
    def name(self) -> str:
        return self._name

    @property
    def license_tag(self) -> LicenseTag:
        return "NON_COMMERCIAL_RESEARCH_ONLY"

    @property
    def config(self) -> TimesFM3Config:
        return self._config

    def _get_backend(self) -> TimesFM3Backend:
        if self._backend is None:
            self._backend = _LazyTimesFM3EvaluatorBackend(self._config, device=self._device)
        return self._backend

    def _validate_window(self, window: CausalWindow) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_assets = len(window.symbols)
        if n_assets < 1:
            raise ValueError("CausalWindow.symbols must be non-empty")

        past_targets = np.asarray(window.past_targets, dtype=np.float64)
        if past_targets.ndim != 2 or past_targets.shape[0] != n_assets:
            raise ValueError(
                f"CausalWindow.past_targets shape {past_targets.shape} does not match "
                f"n_assets={n_assets}"
            )
        actual_ctx = past_targets.shape[1]
        if actual_ctx != window.actual_context_len or actual_ctx < 1:
            raise ValueError(
                f"CausalWindow.past_targets length ({actual_ctx}) does not match "
                f"actual_context_len={window.actual_context_len}"
            )

        horizon_win = len(window.target_hours)
        if horizon_win < 1:
            raise ValueError("CausalWindow.target_hours must be non-empty")
        if horizon_win > self._config.horizon:
            raise ValueError(
                f"CausalWindow horizon ({horizon_win}) exceeds "
                f"TimesFM3Config.horizon ({self._config.horizon})"
            )

        n_covariates = len(window.covariate_names)
        past_cov = np.asarray(window.past_covariates, dtype=np.float32)
        fut_cov = np.asarray(window.future_covariates, dtype=np.float32)
        if past_cov.shape != (n_covariates, actual_ctx):
            raise ValueError(
                f"CausalWindow.past_covariates shape {past_cov.shape} does not match "
                f"(C={n_covariates}, L={actual_ctx})"
            )
        if fut_cov.shape != (n_covariates, horizon_win):
            raise ValueError(
                f"CausalWindow.future_covariates shape {fut_cov.shape} does not match "
                f"(C={n_covariates}, H={horizon_win})"
            )

        total_variates = n_assets + n_covariates
        if total_variates > MAX_VARIATES:
            raise VariateLimitError(
                f"CausalWindow {window.panel_id!r} has {n_assets} targets + {n_covariates} "
                f"covariates = {total_variates} variates, exceeding TimesFM 3.0 limit "
                f"{MAX_VARIATES}."
            )
        if actual_ctx > MAX_CONTEXT_LEN:
            raise ContextLimitError(
                f"CausalWindow {window.panel_id!r} has actual_context_len={actual_ctx}, "
                f"exceeding TimesFM 3.0 limit {MAX_CONTEXT_LEN}."
            )

        if not bool(np.all(np.isfinite(past_targets))):
            raise NonFiniteForecastError(
                f"Non-finite past_targets encountered at origin_ts={window.origin_ts.isoformat()}"
            )
        if self._config.multivariate and n_covariates > 0 and not (
            bool(np.all(np.isfinite(past_cov))) and bool(np.all(np.isfinite(fut_cov)))
        ):
            raise NonFiniteForecastError(
                f"Non-finite covariates encountered at origin_ts={window.origin_ts.isoformat()}"
            )

        return past_targets, past_cov, fut_cov

    def _predict_window_deciles(
        self,
        backend: TimesFM3Backend,
        window: CausalWindow,
        past_targets: np.ndarray,
        past_cov: np.ndarray,
        fut_cov: np.ndarray,
    ) -> np.ndarray:
        n_assets, actual_ctx = past_targets.shape
        n_covariates = past_cov.shape[0]
        horizon_win = len(window.target_hours)

        if self._config.multivariate:
            targets_f32 = np.ascontiguousarray(past_targets, dtype=np.float32)
            if n_covariates > 0:
                pf_f32: np.ndarray | None = np.ascontiguousarray(
                    np.concatenate((past_cov, fut_cov), axis=1),
                    dtype=np.float32,
                )
                request_horizon = horizon_win
            else:
                pf_f32 = None
                request_horizon = self._config.horizon

            request = TimesFM3BatchRequest(
                targets=targets_f32,
                past_future_covariates=pf_f32,
                target_mask=(1,) * n_assets + (0,) * n_covariates,
                past_future_mask=(0,) * n_assets + (1,) * n_covariates,
                horizon=request_horizon,
                per_core_batch_size=_select_per_core_batch_size(
                    actual_ctx, n_assets + n_covariates
                ),
                multivariate=True,
                use_symmetric_averaging=self._config.use_symmetric_averaging,
                sort_quantiles=self._config.sort_quantiles,
                padding_mode=self._config.padding_mode,
                use_znorm=self._config.use_znorm,
                asset_index=None,
            )
            return _normalize_deciles_output(
                backend(request),
                expected_assets=n_assets,
                min_horizon=horizon_win,
            )

        # Univariate mode: slice each asset independently with zero covariates and target_mask=(1,).
        per_core_batch_size = _select_per_core_batch_size(actual_ctx, 1)
        asset_deciles: list[np.ndarray] = []
        for asset_idx in range(n_assets):
            single_target = np.ascontiguousarray(
                past_targets[asset_idx : asset_idx + 1],
                dtype=np.float32,
            )
            request = TimesFM3BatchRequest(
                targets=single_target,
                past_future_covariates=None,
                target_mask=(1,),
                past_future_mask=(0,),
                horizon=self._config.horizon,
                per_core_batch_size=per_core_batch_size,
                multivariate=False,
                use_symmetric_averaging=self._config.use_symmetric_averaging,
                sort_quantiles=self._config.sort_quantiles,
                padding_mode=self._config.padding_mode,
                use_znorm=self._config.use_znorm,
                asset_index=asset_idx,
            )
            single_out = _normalize_deciles_output(
                backend(request),
                expected_assets=1,
                min_horizon=horizon_win,
            )
            asset_deciles.append(single_out)
        return np.concatenate(asset_deciles, axis=0)

    def forecast_batch(
        self,
        windows: Sequence[CausalWindow],
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> list[ForecastBundle]:
        canonical_q, decile_indices = _map_quantiles_to_decile_indices(quantiles)
        if not windows:
            return []

        backend = self._get_backend()
        bundles: list[ForecastBundle] = []

        for win in windows:
            past_targets, past_cov, fut_cov = self._validate_window(win)
            deciles = self._predict_window_deciles(backend, win, past_targets, past_cov, fut_cov)

            if not bool(np.all(np.isfinite(deciles))):
                raise NonFiniteForecastError(
                    f"TimesFM3Forecaster ({self._name}) emitted non-finite values at "
                    f"origin_ts={win.origin_ts.isoformat()}"
                )

            if self._config.sort_quantiles and deciles.shape[-1] > 1:
                crossed_rows = np.any(deciles[..., 1:] < deciles[..., :-1], axis=-1)
                crossing_fixed_count = int(np.sum(crossed_rows))
                if crossing_fixed_count > 0:
                    deciles = np.sort(deciles, axis=-1)
            else:
                crossing_fixed_count = 0

            selected = np.ascontiguousarray(deciles[:, :, decile_indices], dtype=np.float64)

            bundles.append(
                ForecastBundle(
                    panel_id=win.panel_id,
                    origin_ts=win.origin_ts,
                    target_hours=win.target_hours.copy(),
                    symbols=win.symbols,
                    target_kind=win.target_kind,
                    quantiles=canonical_q,
                    values=selected,
                    forecaster_name=self._name,
                    license_tag=self.license_tag,
                    leakage_regime=win.leakage_regime,
                    crossing_fixed_count=crossing_fixed_count,
                    underfilled=win.underfilled,
                    actual_context_len=win.actual_context_len,
                )
            )

        return bundles
