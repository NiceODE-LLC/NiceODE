"""Tolerance stack rework, optimizer backend translation, and IVP solver decoupling.

This module provides coordinate-invariant tolerance management, declarative optimizer
backend translation adapters, decoupled IVP solver configurations with matched precision,
and coordinated multi-phase optimization presets (Stage 6.5).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import diffrax as _diffrax
    from diffrax import Kvaerno5
except ImportError:
    _diffrax = None  # type: ignore
    Kvaerno5 = None  # type: ignore


def _resolve_diffrax_solver_class(solver_type: str) -> Any:
    """Resolve a canonical `solver_type` string to its Diffrax solver class."""
    if _diffrax is None:
        return None
    key = str(solver_type or "kvaerno5").strip().lower()
    solver_map = {
        "kvaerno5": getattr(_diffrax, "Kvaerno5", None),
        "kvaerno4": getattr(_diffrax, "Kvaerno4", None),
        "kvaerno3": getattr(_diffrax, "Kvaerno3", None),
        "tsit5": getattr(_diffrax, "Tsit5", None),
        "dopri5": getattr(_diffrax, "Dopri5", None),
        "dopri8": getattr(_diffrax, "Dopri8", None),
        "bosh3": getattr(_diffrax, "Bosh3", None),
        "heun": getattr(_diffrax, "Heun", None),
        "midpoint": getattr(_diffrax, "Midpoint", None),
        "euler": getattr(_diffrax, "Euler", None),
        "kencarp5": getattr(_diffrax, "KenCarp5", None),
        "ken_carp5": getattr(_diffrax, "KenCarp5", None),
    }
    if key in solver_map and solver_map[key] is not None:
        return solver_map[key]
    supported = sorted(k for k, v in solver_map.items() if v is not None)
    raise ValueError(
        f"Unsupported IVPSolverConfig solver_type={solver_type!r}. "
        f"Supported solver_type values: {supported}"
    )


_DEFAULT_METHOD_SENTINEL = object()


class _SyncedMarker:
    """Marker mix-in identifying legacy alias values populated by automatic sync rather than explicit caller input."""


class _SyncedFloat(float, _SyncedMarker):
    pass


class _SyncedInt(int, _SyncedMarker):
    pass


class _SyncedStr(str, _SyncedMarker):
    pass


def _wrap_synced_alias(value: Any) -> Any:
    """Wrap scalar alias values with `_SyncedMarker` so `dataclasses.replace()` distinguishes passive carryovers."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return _SyncedInt(value)
    if isinstance(value, float):
        return _SyncedFloat(value)
    if isinstance(value, str):
        return _SyncedStr(value)
    return value


def _set_synced_attrs(obj: Any, names: Sequence[str], value: Any) -> None:
    """Assign plain canonical value to `names[0]` and tagged synced copies to legacy alias attributes `names[1:]`."""
    if not names:
        return
    object.__setattr__(obj, names[0], value)
    alias_val = _wrap_synced_alias(value)
    for attr_name in names[1:]:
        object.__setattr__(obj, attr_name, alias_val)


_OUTER_ALIAS_GROUPS: Tuple[Tuple[Sequence[str], Callable[[Any], Any]], ...] = (
    (("gtol", "gradient_tol", "optimizer_outer_gtol"), float),
    (("xtol", "linear_step_tol", "optimizer_outer_xtol"), float),
    (("ftol", "function_tol"), float),
    (("initial_tr_radius", "exploration_radius"), float),
    (("maxiter", "scipy_maxiter"), int),
)
_OUTER_ATTR_TO_GROUP: Dict[str, Tuple[Sequence[str], Callable[[Any], Any]]] = {
    attr: spec for spec in _OUTER_ALIAS_GROUPS for attr in spec[0]
}


def _resolve_synced_value(
    canonical: Any,
    default_val: Any,
    aliases: Sequence[Any],
    caster: Callable[[Any], Any],
) -> Any:
    """Resolve the authoritative value across canonical and legacy alias fields.

    Auto-synced legacy alias values carry `_SyncedMarker`, allowing `dataclasses.replace()`
    to distinguish passive alias carryovers from explicit caller overrides in all directions
    (including 2-field groups replaced back to class defaults or updated via legacy aliases).
    """
    c = caster(canonical)
    explicit_aliases = [
        caster(a) for a in aliases if a is not None and not isinstance(a, _SyncedMarker)
    ]
    if explicit_aliases:
        for ea in explicit_aliases:
            if ea != c:
                return ea
        return explicit_aliases[0]
    non_none = [caster(a) for a in aliases if a is not None]
    if not non_none or all(a == c for a in non_none):
        return c
    if len(non_none) >= 2:
        pool = [c, *non_none]
        uniques = [v for v in pool if sum(1 for x in pool if x == v) == 1]
        if len(uniques) == 1 and any(sum(1 for x in pool if x == v) >= 2 for v in pool):
            return uniques[0]
    return c


def canonicalize_outer_optimizer_name(name: str) -> str:
    """Standardize outer optimizer name to canonical CompartmentalModel nomenclature."""
    s = str(name).lower().strip().replace("_", "-")
    if s in ("trust-constr", "scipy-trust-constr"):
        return "scipy-trust-constr"
    if s in ("l-bfgs-b", "lbfgsb", "scipy-l-bfgs-b", "scipy-lbfgsb"):
        return "scipy-l-bfgs-b"
    if s in ("bfgs", "scipy-bfgs"):
        return "scipy-bfgs"
    if s in ("optimistix-lbfgs", "optimistix-l-bfgs"):
        return "optimistix-lbfgs"
    if s in ("optimistix-bfgs",):
        return "optimistix-bfgs"
    if s in ("optimistix-gauss-newton", "optimistix-gaussnewton"):
        return "optimistix-gauss-newton"
    return s


@dataclass
class OuterOptimizerConfig:
    r"""Configuration for the outer population parameter optimizer.

    Coordinates outer optimization algorithms (SciPy trust-constr, L-BFGS-B, BFGS,
    or Optimistix), convergence tolerances, trust-region step bounds, and iteration limits.

    Parameters
    ----------
    method : str, default "scipy-trust-constr"
        Outer optimization algorithm name (e.g. "scipy-trust-constr", "scipy-l-bfgs-b", "scipy-bfgs",
        "optimistix-lbfgs", "optimistix-bfgs", "optimistix-gauss-newton").
    gtol : float, default 1e-2
        Outer population optimizer gradient convergence threshold (aliases gradient_tol, optimizer_outer_gtol).
    xtol : float, default 1e-5
        Outer parameter step tolerance (ARD shrinkage / coordinate displacement threshold;
        aliases linear_step_tol, optimizer_outer_xtol).
    ftol : float, default 1e-8
        Relative objective function reduction threshold (aliases function_tol).
    relative_step_tol : float, default 1e-3
        Log-scale step tolerance (0.1% change on multiplicative structural parameters).
    initial_tr_radius : float, default 0.1
        Trust-region initial radius / exploratory parameter step bound (aliases exploration_radius).
    maxiter : int, default 2000
        Maximum outer optimizer iterations (aliases scipy_maxiter).
    barrier_tol : Optional[float], default None
        Barrier parameter tolerance for interior point algorithms (e.g. trust-constr).
    subproblem_tol : Optional[float], default None
        Subproblem tolerance for trust-region SQP algorithms.
    verbose : int, default 2
        Verbosity level for SciPy trust-constr minimization.
    c1 : float, default 1e-4
        Armijo sufficient decrease parameter for line search.
    c2 : float, default 0.9
        Curvature parameter for line search.
    maxcor : int, default 10
        Maximum number of variable metric corrections used by L-BFGS-B.
    maxls : int, default 30
        Maximum number of line search steps per iteration in L-BFGS-B.
    history_length : int, default 30
        Memory history length for Optimistix LBFGS.
    scale_params_by_grad : bool, default True
        Whether to precondition parameters by inverse initial gradient norm in Optimistix.
    max_steps : int, default 10000
        Maximum permitted integration/step budget for Optimistix solvers.
    options : Optional[Dict[str, Any]], default None
        Algorithm-specific backend options dictionary forwarded directly to optimizer.

    Legacy / Compatibility Parameters
    ---------------------------------
    gradient_tol : Optional[float], default None
    linear_step_tol : Optional[float], default None
    function_tol : Optional[float], default None
    exploration_radius : Optional[float], default None
    optimizer_outer_gtol : Optional[float], default None
    optimizer_outer_xtol : Optional[float], default None
    outer_optimizer : Optional[str], default None
    scipy_maxiter : Optional[int], default None
    scipy_tol : Optional[float], default None
    scipy_options : Optional[Dict[str, Any]], default None
    outer_optimistix_options : Optional[Dict[str, Any]], default None
    tol_mode : Literal['1', '2', '3', '4'], default '1'
    base_tol : Optional[float], default None
    tol_cascade_factors : Optional[Union[float, Dict[str, float]]], default None
    optimizer_inner_gtol : Optional[float], default None
    augdyn_ode_solver_atol : Optional[float], default None
    augdyn_ode_solver_rtol : Optional[float], default None
    ode_solver_atol : Optional[float], default None
    ode_solver_rtol : Optional[float], default None
    """

    method: Any = _DEFAULT_METHOD_SENTINEL
    gtol: float = 1e-2
    xtol: float = 1e-5
    ftol: float = 1e-8
    relative_step_tol: float = 1e-3
    relative_step_grad_floor: Optional[float] = None
    initial_tr_radius: float = 0.1
    maxiter: int = 2000
    barrier_tol: Optional[float] = None
    subproblem_tol: Optional[float] = None
    verbose: int = 2
    c1: float = 1e-4
    c2: float = 0.9
    maxcor: int = 10
    maxls: int = 30
    history_length: int = 30
    scale_params_by_grad: bool = True
    max_steps: int = 10000
    options: Optional[Dict[str, Any]] = None

    # Legacy / Compatibility attributes
    gradient_tol: Optional[float] = None
    linear_step_tol: Optional[float] = None
    function_tol: Optional[float] = None
    exploration_radius: Optional[float] = None
    optimizer_outer_gtol: Optional[float] = None
    optimizer_outer_xtol: Optional[float] = None
    outer_optimizer: Optional[str] = None
    scipy_maxiter: Optional[int] = None
    scipy_tol: Optional[float] = None
    scipy_options: Optional[Dict[str, Any]] = None
    outer_optimistix_options: Optional[Dict[str, Any]] = None
    tol_mode: Literal["1", "2", "3", "4"] = "1"
    base_tol: Optional[float] = None
    tol_cascade_factors: Optional[Union[float, Dict[str, float]]] = None
    optimizer_inner_gtol: Optional[float] = None
    augdyn_ode_solver_atol: Optional[float] = None
    augdyn_ode_solver_rtol: Optional[float] = None
    ode_solver_atol: Optional[float] = None
    ode_solver_rtol: Optional[float] = None

    def __post_init__(self) -> None:
        """Synchronize legacy and modern tolerance attributes without mutating caller dicts."""
        object.__setattr__(self, "_initialized", False)
        try:
            # Resolve method / outer_optimizer and track explicitness
            method_explicit = (self.method is not _DEFAULT_METHOD_SENTINEL) or (self.outer_optimizer is not None)
            object.__setattr__(self, "_method_explicit", method_explicit)
            if self.method is not _DEFAULT_METHOD_SENTINEL:
                chosen_method = _resolve_synced_value(
                    self.method,
                    "scipy-trust-constr",
                    (self.outer_optimizer,),
                    lambda v: canonicalize_outer_optimizer_name(str(v)),
                )
            elif self.outer_optimizer is not None:
                chosen_method = canonicalize_outer_optimizer_name(str(self.outer_optimizer))
            else:
                chosen_method = "scipy-trust-constr"
            _set_synced_attrs(self, ("method", "outer_optimizer"), chosen_method)

            # Deprecation check and intent-based tolerance mapping for scipy_tol
            if self.scipy_tol is not None:
                warnings.warn(
                    "Passing `scipy_tol` is deprecated and will be removed in a future release. "
                    "Specify explicit semantic tolerances (`gtol`, `xtol`, `ftol`) on OuterOptimizerConfig instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                s_tol = float(self.scipy_tol)
                norm_m = chosen_method.lower().replace("-", "").replace("_", "")
                if "lbfgs" in norm_m:
                    # SciPy L-BFGS-B maps tol to ftol and gtol
                    if self.ftol == 1e-8 and self.function_tol is None:
                        object.__setattr__(self, "ftol", s_tol)
                    if self.gtol == 1e-2 and self.optimizer_outer_gtol is None and self.gradient_tol is None:
                        object.__setattr__(self, "gtol", s_tol)
                elif "trustconstr" in norm_m:
                    # SciPy trust-constr maps tol to xtol, gtol, barrier_tol
                    if self.gtol == 1e-2 and self.optimizer_outer_gtol is None and self.gradient_tol is None:
                        object.__setattr__(self, "gtol", s_tol)
                    if self.xtol == 1e-5 and self.optimizer_outer_xtol is None and self.linear_step_tol is None:
                        object.__setattr__(self, "xtol", s_tol)
                    if self.barrier_tol is None:
                        object.__setattr__(self, "barrier_tol", s_tol)
                else:
                    # General gradient-based (bfgs, cg, dogleg)
                    if self.gtol == 1e-2 and self.optimizer_outer_gtol is None and self.gradient_tol is None:
                        object.__setattr__(self, "gtol", s_tol)

            # Resolve gtol / gradient_tol / optimizer_outer_gtol
            resolved_gtol = _resolve_synced_value(
                self.gtol, 1e-2, (self.optimizer_outer_gtol, self.gradient_tol), float
            )
            _set_synced_attrs(self, ("gtol", "gradient_tol", "optimizer_outer_gtol"), resolved_gtol)

            # Resolve xtol / linear_step_tol / optimizer_outer_xtol
            resolved_xtol = _resolve_synced_value(
                self.xtol, 1e-5, (self.optimizer_outer_xtol, self.linear_step_tol), float
            )
            _set_synced_attrs(self, ("xtol", "linear_step_tol", "optimizer_outer_xtol"), resolved_xtol)

            # Resolve ftol / function_tol
            resolved_ftol = _resolve_synced_value(self.ftol, 1e-8, (self.function_tol,), float)
            _set_synced_attrs(self, ("ftol", "function_tol"), resolved_ftol)

            # Resolve initial_tr_radius / exploration_radius
            resolved_tr = _resolve_synced_value(
                self.initial_tr_radius, 0.1, (self.exploration_radius,), float
            )
            _set_synced_attrs(self, ("initial_tr_radius", "exploration_radius"), resolved_tr)

            # Copy option dicts before extracting 'maxiter' so caller dicts are never mutated
            options_copy = dict(self.options) if isinstance(self.options, dict) else self.options
            scipy_opts_copy = dict(self.scipy_options) if isinstance(self.scipy_options, dict) else self.scipy_options
            optx_opts_copy = (
                dict(self.outer_optimistix_options)
                if isinstance(self.outer_optimistix_options, dict)
                else self.outer_optimistix_options
            )

            # Resolve maxiter / scipy_maxiter and extract from copied options if provided there
            resolved_maxiter = _resolve_synced_value(self.maxiter, 2000, (self.scipy_maxiter,), int)
            if options_copy and "maxiter" in options_copy:
                resolved_maxiter = int(options_copy.pop("maxiter"))
            if scipy_opts_copy and "maxiter" in scipy_opts_copy:
                resolved_maxiter = int(scipy_opts_copy.pop("maxiter"))
            _set_synced_attrs(self, ("maxiter", "scipy_maxiter"), resolved_maxiter)

            # Resolve options / scipy_options / outer_optimistix_options without aliasing the same dict
            base_opts = scipy_opts_copy if scipy_opts_copy is not None else (
                optx_opts_copy if optx_opts_copy is not None else options_copy
            )
            object.__setattr__(self, "options", dict(options_copy) if options_copy is not None else (dict(base_opts) if isinstance(base_opts, dict) else None))
            object.__setattr__(self, "scipy_options", dict(scipy_opts_copy) if scipy_opts_copy is not None else (dict(options_copy) if isinstance(options_copy, dict) else None))
            object.__setattr__(self, "outer_optimistix_options", dict(optx_opts_copy) if optx_opts_copy is not None else (dict(options_copy) if isinstance(options_copy, dict) else None))

            # Check for legacy ODE tolerance kwargs
            legacy_ode_kwargs = [
                k for k in ("augdyn_ode_solver_atol", "augdyn_ode_solver_rtol", "ode_solver_atol", "ode_solver_rtol")
                if getattr(self, k) is not None
            ]
            if legacy_ode_kwargs:
                warnings.warn(
                    f"Specifying ODE solver tolerances {legacy_ode_kwargs} on OuterOptimizerConfig (formerly ToleranceConfig) "
                    f"is deprecated and will be removed in a future release. Configure IVP solver tolerances directly via "
                    f"IVPSolverConfig(atol=..., rtol=...).",
                    DeprecationWarning,
                    stacklevel=2,
                )
            if self.optimizer_inner_gtol is not None:
                warnings.warn(
                    "Specifying optimizer_inner_gtol on OuterOptimizerConfig (formerly ToleranceConfig) is deprecated. "
                    "Use InnerOptimizerConfig(gtol=...) to configure individual MAP mode estimation.",
                    DeprecationWarning,
                    stacklevel=2,
                )
        finally:
            object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Keep canonical fields and legacy aliases synchronized on post-init mutation."""
        if not getattr(self, "_initialized", False):
            object.__setattr__(self, name, value)
            return
        if name in ("method", "outer_optimizer"):
            chosen = canonicalize_outer_optimizer_name(str(value))
            _set_synced_attrs(self, ("method", "outer_optimizer"), chosen)
            object.__setattr__(self, "_method_explicit", True)
            return
        group = _OUTER_ATTR_TO_GROUP.get(name)
        if group is not None:
            names, caster = group
            _set_synced_attrs(self, names, caster(value))
            return
        object.__setattr__(self, name, value)

    @property
    def backend(self) -> str:
        """Optimizer backend: 'scipy' or 'optimistix'."""
        return "optimistix" if str(self.method).startswith("optimistix") else "scipy"

    @property
    def algorithm(self) -> str:
        """Underlying solver algorithm name without backend prefix."""
        m = str(self.method)
        for prefix in ("scipy-", "optimistix-"):
            if m.startswith(prefix):
                return m[len(prefix):]
        return m

    @property
    def minimize_method(self) -> str:
        """Method name formatted for SciPy minimize (e.g. 'trust-constr', 'l-bfgs-b')."""
        return self.algorithm

    def to_optimistix_options(self) -> Dict[str, Any]:
        """Compile optimizer intent into an explicit Optimistix options dictionary.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing 'rtol', 'atol', 'history_length', 'scale_params_by_grad', and 'max_steps'.
        """
        opts: Dict[str, Any] = {
            "rtol": float(self.gtol),
            "atol": float(self.gtol),
            "history_length": int(self.history_length),
            "scale_params_by_grad": bool(self.scale_params_by_grad),
            "max_steps": int(self.max_steps),
        }
        if self.outer_optimistix_options:
            opts.update(self.outer_optimistix_options)
        if self.options:
            opts.update(self.options)
        return opts

    def to_trust_constr_options(self) -> Dict[str, Any]:
        """Compile tolerance intent into SciPy trust-constr options dictionary.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing 'gtol', 'xtol', 'barrier_tol', 'initial_tr_radius', and 'verbose'.
        """
        barrier = self.barrier_tol if self.barrier_tol is not None else self.xtol
        opts: Dict[str, Any] = {
            "gtol": float(self.gtol),
            "xtol": float(self.xtol),
            "barrier_tol": float(barrier),
            "initial_tr_radius": float(self.initial_tr_radius),
            "verbose": int(self.verbose),
        }
        if self.subproblem_tol is not None:
            opts["subproblem_tol"] = float(self.subproblem_tol)
        if self.scipy_options:
            opts.update(self.scipy_options)
        if self.options:
            opts.update(self.options)
        return opts

    def to_lbfgsb_options(self) -> Dict[str, Any]:
        """Compile tolerance intent into SciPy L-BFGS-B options dictionary.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing 'gtol', 'ftol', 'maxcor', and 'maxls'.
        """
        proj_gtol = float(self.gtol * 0.1)
        opts: Dict[str, Any] = {
            "gtol": proj_gtol,
            "ftol": float(self.ftol),
            "maxcor": int(self.maxcor),
            "maxls": int(self.maxls),
        }
        if self.scipy_options:
            opts.update(self.scipy_options)
        if self.options:
            opts.update(self.options)
        return opts

    def to_bfgs_options(self) -> Dict[str, Any]:
        """Compile tolerance intent into SciPy BFGS options dictionary.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing 'gtol' and 'norm'.
        """
        opts: Dict[str, Any] = {
            "gtol": float(self.gtol),
            "norm": float("inf"),
        }
        if self.c1 != 1e-4:
            opts["c1"] = float(self.c1)
        if self.c2 != 0.9:
            opts["c2"] = float(self.c2)
        if self.scipy_options:
            opts.update(self.scipy_options)
        if self.options:
            opts.update(self.options)
        return opts

    def to_scipy_options(self, method: Optional[str] = None) -> Dict[str, Any]:
        """Compile tolerance intent into SciPy options dictionary for a named method.

        Parameters
        ----------
        method : Optional[str], default None
            SciPy optimizer method name (e.g. 'trust-constr', 'L-BFGS-B', 'BFGS').
            Defaults to `self.minimize_method`.

        Returns
        -------
        Dict[str, Any]
            Target optimizer options dictionary.
        """
        target = method if method is not None else self.minimize_method
        normalized = str(target).lower().strip()
        if normalized.startswith("scipy-"):
            normalized = normalized[6:]
        if normalized == "trust-constr":
            return self.to_trust_constr_options()
        elif normalized in ("l-bfgs-b", "lbfgsb"):
            return self.to_lbfgsb_options()
        elif normalized == "bfgs":
            return self.to_bfgs_options()
        else:
            opts: Dict[str, Any] = {
                "gtol": float(self.gtol),
            }
            if self.scipy_options:
                opts.update(self.scipy_options)
            if self.options:
                opts.update(self.options)
            return opts


# Backwards-compatibility aliases for OuterOptimizerConfig
OptimizerTolConfig = OuterOptimizerConfig
OptimizerTolsConfig = OuterOptimizerConfig
OptimizerConfig = OuterOptimizerConfig


@dataclass
class ToleranceConfig(OuterOptimizerConfig):
    r"""Deprecated alias for OuterOptimizerConfig.

    .. deprecated::
        Use :class:`OuterOptimizerConfig` for outer population optimization,
        :class:`InnerOptimizerConfig` for individual MAP mode, and :class:`IVPSolverConfig`
        for ODE integration.
    """

    def __post_init__(self) -> None:
        warnings.warn(
            "`ToleranceConfig` is deprecated and will be removed in a future release; "
            "use `OuterOptimizerConfig` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__post_init__()


@dataclass
class InnerOptimizerConfig:
    r"""Configuration for the inner individual empirical Bayes estimate (MAP/EBE) optimizer.

    Note that Optimistix's ``optx.LBFGS`` inner solver terminates via Cauchy step-size and
    objective-change criteria (``rtol``, ``atol``) rather than directly checking gradient
    infinity-norm stationarity ($\|\nabla_b \ell_i\|_\infty \le \text{gtol}$). When ``rtol``
    or ``atol`` are omitted (``None``), they default to ``gtol`` at runtime to preserve full
    baseline parity; specify explicit ``rtol``/``atol`` when stricter Cauchy convergence is needed.

    Parameters
    ----------
    gtol : float, default 5e-4
        Nominal inner convergence tolerance; also acts as the fallback for ``rtol`` and ``atol``.
    maxiter : int, default 200
        Maximum iteration limit (``max_steps``) for the inner optimizer solve.
    method : str, default "lbfgsb"
        Inner optimization algorithm identifier (e.g., "lbfgsb", "optx-lbfgs").
    rtol : Optional[float], default None
        Relative Cauchy step/loss tolerance passed to Optimistix ``optx.LBFGS``.
        Defaults to ``gtol`` when ``None``.
    atol : Optional[float], default None
        Absolute Cauchy step/loss tolerance passed to Optimistix ``optx.LBFGS``.
        Defaults to ``gtol`` when ``None``.
    """

    gtol: float = 5e-4
    maxiter: int = 200
    method: str = "lbfgsb"
    rtol: Optional[float] = None
    atol: Optional[float] = None

    # Compatibility aliases
    inner_gtol: Optional[float] = None
    optimizer_inner_gtol: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "_initialized", False)
        try:
            resolved_gtol = _resolve_synced_value(
                self.gtol, 5e-4, (self.inner_gtol, self.optimizer_inner_gtol), float
            )
            _set_synced_attrs(self, ("gtol", "inner_gtol", "optimizer_inner_gtol"), resolved_gtol)
            if self.rtol is not None:
                object.__setattr__(self, "rtol", float(self.rtol))
            if self.atol is not None:
                object.__setattr__(self, "atol", float(self.atol))
        finally:
            object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Synchronize canonical gtol with legacy inner_gtol aliases on mutation."""
        if getattr(self, "_initialized", False) and name in ("gtol", "inner_gtol", "optimizer_inner_gtol"):
            _set_synced_attrs(self, ("gtol", "inner_gtol", "optimizer_inner_gtol"), float(value))
            return
        if getattr(self, "_initialized", False) and name in ("rtol", "atol"):
            object.__setattr__(self, name, None if value is None else float(value))
            return
        object.__setattr__(self, name, value)

    @property
    def resolved_rtol(self) -> float:
        """Effective relative Cauchy tolerance resolved from ``rtol`` or fallback ``gtol``."""
        return float(self.rtol) if self.rtol is not None else float(self.gtol)

    @property
    def resolved_atol(self) -> float:
        """Effective absolute Cauchy tolerance resolved from ``atol`` or fallback ``gtol``."""
        return float(self.atol) if self.atol is not None else float(self.gtol)

    def __float__(self) -> float:
        return float(self.gtol)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (int, float)):
            return float(self.gtol) == float(other)
        if isinstance(other, InnerOptimizerConfig):
            return (self.gtol, self.maxiter, self.method, self.rtol, self.atol) == (
                other.gtol,
                other.maxiter,
                other.method,
                other.rtol,
                other.atol,
            )
        return False

    def __lt__(self, other: Any) -> bool:
        return float(self.gtol) < float(other)

    def __le__(self, other: Any) -> bool:
        return float(self.gtol) <= float(other)

    def __gt__(self, other: Any) -> bool:
        return float(self.gtol) > float(other)

    def __ge__(self, other: Any) -> bool:
        return float(self.gtol) >= float(other)

    def __repr__(self) -> str:
        extra = ""
        if self.rtol is not None:
            extra += f", rtol={self.rtol:.2e}"
        if self.atol is not None:
            extra += f", atol={self.atol:.2e}"
        return f"InnerOptimizerConfig(gtol={self.gtol:.2e}, maxiter={self.maxiter}, method='{self.method}'{extra})"


class PhasePresetBundle(NamedTuple):
    r"""Harmonized multi-phase preset bundle coordinating IVP solver, outer optimizer, and inner MAP configurations."""

    ivp_config: IVPSolverConfig
    outer_optimizer_config: OuterOptimizerConfig
    inner_optimizer_config: InnerOptimizerConfig

    @property
    def ivp_solver_config(self) -> IVPSolverConfig:
        """Alias for ivp_config."""
        return self.ivp_config

    @property
    def ode_solver_config(self) -> IVPSolverConfig:
        """Backwards-compatible alias for ivp_config."""
        return self.ivp_config

    @property
    def optimizer_tol_config(self) -> OuterOptimizerConfig:
        """Backwards-compatible alias for outer_optimizer_config."""
        return self.outer_optimizer_config

    @property
    def tolerance_config(self) -> OuterOptimizerConfig:
        """Backwards-compatible alias for outer_optimizer_config."""
        return self.outer_optimizer_config

    @property
    def optimizer_config(self) -> OuterOptimizerConfig:
        """Backwards-compatible alias for outer_optimizer_config."""
        return self.outer_optimizer_config

    @property
    def safe_fd_eps(self) -> float:
        """Recommended central-FD step coupled to this bundle's IVP solver tolerances."""
        return resolve_safe_fd_eps(self.ivp_config, include_inner=False)

    @property
    def safe_fd_eps_exactJ(self) -> float:
        """Recommended central-FD step coupled to both IVP tolerances and inner EBE gtol."""
        return resolve_safe_fd_eps(
            self.ivp_config,
            inner_config=self.inner_optimizer_config,
            include_inner=True,
        )

    @property
    def inner_gtol(self) -> float:
        """Backwards-compatible alias for inner_optimizer_config.gtol."""
        return float(self.inner_optimizer_config.gtol)


@dataclass
class IVPSolverConfig:
    r"""Unified configuration for forward and augmented sensitivity initial value problem (IVP) solves.

    Combines Diffrax ODE solver algorithms, adaptive stepsize controllers, integration step limits,
    and coordinate-invariant error tolerances under a single configuration object.

    Parameters
    ----------
    atol : Union[float, Any], default 2.5e-5
        Base absolute integration tolerance for forward and augmented ODE systems.
    rtol : Union[float, Any], default 2.5e-5
        Base relative integration tolerance for forward and augmented ODE systems.
    atol_sens : Optional[float], default None
        Optional absolute tolerance override for the sensitivity subspace in 2-tier setups.
    rtol_sens : Optional[float], default None
        Optional relative tolerance override for the sensitivity subspace in 2-tier setups.
    order_atols : Optional[Sequence[float]], default None
        Explicit user-specified absolute tolerances per derivative order [atol_0, atol_1, ...].
    order_rtols : Optional[Sequence[float]], default None
        Explicit user-specified relative tolerances per derivative order [rtol_0, rtol_1, ...].
    inter_order_relaxation_factor : float, default 3.0
        Geometric relaxation multiplier c applied across derivative orders when enable_ivp_tol_cascade=True:
        atol^(k) = atol_base * c^k.
    enable_ivp_tol_cascade : bool, default False
        Controlled ablation toggle for IVP tolerance cascading across derivative orders.
        When False (default for matched production / baseline benchmarking), all derivative orders
        receive the exact same scalar tolerance as the primal physical state (atol_k = atol_0),
        while hierarchical order-wise norm partitioning (max_k RMS_k) STILL APPLIES to eliminate
        state dimension dilution. When True, geometric relaxation (c^k) or explicit order_atols
        are applied.
    max_steps : int, default 10000
        Maximum allowed integration steps for forward ODE solves (synced with ode_max_steps).
    solver_type : str, default 'kvaerno5'
        Diffrax stiff ODE solver algorithm identifier.
    use_adjoint_seminorm : bool, default False
        Whether to employ an adjoint seminorm restricting error evaluation strictly to
        the physical state subspace during sensitivity integration (Kidger 2022).
    use_order_partitioned_norm : bool, default True
        Whether to employ hierarchical order-partitioned RMS error norm evaluation.
    n_physical_states : Optional[int], default None
        Number of driving physical state variables n_y governing the system.

    Diffrax Solver & Controller Parameters
    --------------------------------------
    ode_solver : Any, default None
        Diffrax ODE solver class or instance for forward state trajectories (defaults to Kvaerno5 if None).
    augdyn_ode_solver : Any, default None
        Diffrax ODE solver class or instance for augmented sensitivity systems (defaults to Kvaerno5 if None).
    ode_stepsize_controller : Optional[Any], default None
        Diffrax stepsize controller for forward ODE integration.
    augdyn_ode_stepsize_controller : Optional[Any], default None
        Diffrax stepsize controller for augmented sensitivity integration.
    ode_stepsize_controller_kwargs : Optional[Dict[str, Any]], default None
        Keyword arguments forwarded when instantiating `ode_stepsize_controller`.
    augdyn_ode_stepsize_controller_kwargs : Optional[Dict[str, Any]], default None
        Keyword arguments forwarded when instantiating `augdyn_ode_stepsize_controller`.
    ode_dt0 : Optional[float], default 0.1
        Initial integration step size for forward trajectories.
    augdyn_ode_dt0 : Optional[float], default 0.1
        Initial integration step size for augmented dynamics trajectories.
    dt0 : Optional[float], default None
        Convenience parameter setting both ode_dt0 and augdyn_ode_dt0.
    ode_max_steps : int, default 10000
        Maximum integration steps permitted before aborting forward ODE solves.
    augdyn_ode_max_steps : int, default 1000000
        Maximum integration steps permitted before aborting augmented sensitivity solves.
    """

    atol: Union[float, Any] = 2.5e-5
    rtol: Union[float, Any] = 2.5e-5
    atol_sens: Optional[float] = None
    rtol_sens: Optional[float] = None
    order_atols: Optional[Sequence[float]] = None
    order_rtols: Optional[Sequence[float]] = None
    inter_order_relaxation_factor: float = 3.0
    enable_ivp_tol_cascade: bool = False
    max_steps: int = 10000
    solver_type: str = "kvaerno5"
    use_adjoint_seminorm: bool = False
    use_order_partitioned_norm: bool = True
    n_physical_states: Optional[int] = None

    # Diffrax Solver & Controller parameters
    ode_solver: Any = None
    augdyn_ode_solver: Any = None
    ode_stepsize_controller: Optional[Any] = None
    augdyn_ode_stepsize_controller: Optional[Any] = None
    ode_stepsize_controller_kwargs: Optional[Dict[str, Any]] = None
    augdyn_ode_stepsize_controller_kwargs: Optional[Dict[str, Any]] = None
    ode_dt0: Optional[float] = 0.1
    augdyn_ode_dt0: Optional[float] = 0.1
    dt0: Optional[float] = None
    ode_max_steps: int = 10000
    augdyn_ode_max_steps: int = 1000000
    # Internal/testing-only hook (e.g. {"adjoint": diffrax.ForwardMode()}) for verification/benchmarks.
    # Omitted from public phase presets so production workflows preserve Diffrax's default RecursiveCheckpointAdjoint.
    testing_kwargs: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        """Validate IVP solver configuration invariants and issue hazard warnings."""
        object.__setattr__(self, "_initialized", False)
        try:
            resolved_default_solver = _resolve_diffrax_solver_class(self.solver_type)
            if self.ode_solver is None and resolved_default_solver is not None:
                object.__setattr__(self, "ode_solver", resolved_default_solver)
            if self.augdyn_ode_solver is None and resolved_default_solver is not None:
                object.__setattr__(self, "augdyn_ode_solver", resolved_default_solver)

            if self.dt0 is not None:
                dt0_val = float(self.dt0)
                if not isinstance(self.dt0, _SyncedMarker) or (
                    self.ode_dt0 == 0.1 and self.augdyn_ode_dt0 == 0.1
                ):
                    object.__setattr__(self, "ode_dt0", dt0_val)
                    object.__setattr__(self, "augdyn_ode_dt0", dt0_val)
                object.__setattr__(self, "dt0", _wrap_synced_alias(dt0_val))

            resolved_steps = _resolve_synced_value(self.max_steps, 10000, (self.ode_max_steps,), int)
            _set_synced_attrs(self, ("max_steps", "ode_max_steps"), resolved_steps)

            if self.use_adjoint_seminorm:
                warnings.warn(
                    "Adjoint seminorms blind the ODE step controller to sensitivity components. In NLME (FOCE-I / True Laplace), "
                    "sensitivities enter the scalar objective via the Laplace log-determinant (1/2 ln |H_i|), where ill-conditioned "
                    "Hessians amplify unmonitored sensitivity errors via Jacobi's formula. Use with caution for research/benchmarking only "
                    "(see docs/adjoint_seminorms_and_curvature_hazards_in_nlme.md).",
                    UserWarning,
                    stacklevel=2,
                )

            if self.order_atols is not None and len(self.order_atols) > 1:
                primal_atol = float(self.order_atols[0])
                for k, k_atol in enumerate(self.order_atols[1:], start=1):
                    if primal_atol > float(k_atol):
                        warnings.warn(
                            f"Primal physical tolerance (order 0 atol={primal_atol}) is looser than higher-order "
                            f"sensitivity tolerance (order {k} atol={k_atol}). In variational ODE systems, lower-order "
                            f"states drive higher-order sensitivities: truncation error in y(t) will contaminate S^({k})(t).",
                            UserWarning,
                            stacklevel=2,
                        )
        finally:
            object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Keep paired IVP step limits and dt0 aliases synchronized on post-init mutation."""
        if getattr(self, "_initialized", False):
            if name in ("max_steps", "ode_max_steps"):
                _set_synced_attrs(self, ("max_steps", "ode_max_steps"), int(value))
                return
            if name == "dt0":
                val_f = None if value is None else float(value)
                object.__setattr__(self, "ode_dt0", val_f)
                object.__setattr__(self, "augdyn_ode_dt0", val_f)
                object.__setattr__(self, "dt0", _wrap_synced_alias(val_f))
                return
        object.__setattr__(self, name, value)

    def build_tolerance_vectors(
        self, n_phys: int, n_sens: int
    ) -> Tuple[Any, Any]:
        """Construct static 1D tolerance arrays partitioned conformally with 2-tier state geometry."""
        import jax.numpy as jnp

        sens_atol_val = self.atol_sens if self.atol_sens is not None else self.atol
        sens_rtol_val = self.rtol_sens if self.rtol_sens is not None else self.rtol

        atol_vec = jnp.concatenate([
            jnp.full((n_phys,), float(self.atol), dtype=jnp.float64),
            jnp.full((n_sens,), float(sens_atol_val), dtype=jnp.float64),
        ])
        rtol_vec = jnp.concatenate([
            jnp.full((n_phys,), float(self.rtol), dtype=jnp.float64),
            jnp.full((n_sens,), float(sens_rtol_val), dtype=jnp.float64),
        ])
        return atol_vec, rtol_vec

    def _resolve_order_tolerances(
        self,
        n_orders: int,
        base_atol: Optional[float] = None,
        base_rtol: Optional[float] = None,
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Resolve per-order (atol_k, rtol_k) tuples honoring cascade, explicit order arrays, and sensitivity overrides."""
        c = float(self.inter_order_relaxation_factor)
        atol_0 = float(self.atol if base_atol is None else base_atol)
        rtol_0 = float(self.rtol if base_rtol is None else base_rtol)
        sens_atol = float(self.atol_sens) if self.atol_sens is not None else atol_0
        sens_rtol = float(self.rtol_sens) if self.rtol_sens is not None else rtol_0

        atols: List[float] = []
        rtols: List[float] = []
        for k in range(int(n_orders)):
            if self.order_atols is not None and k < len(self.order_atols):
                order_atol = float(self.order_atols[k])
            elif self.enable_ivp_tol_cascade:
                order_atol = (atol_0 if k == 0 else sens_atol) * (c ** k)
            else:
                order_atol = atol_0 if k == 0 else sens_atol

            if self.order_rtols is not None and k < len(self.order_rtols):
                order_rtol = float(self.order_rtols[k])
            elif self.enable_ivp_tol_cascade:
                order_rtol = (rtol_0 if k == 0 else sens_rtol) * (c ** k)
            else:
                order_rtol = rtol_0 if k == 0 else sens_rtol

            atols.append(order_atol)
            rtols.append(order_rtol)

        return tuple(atols), tuple(rtols)

    def build_hierarchical_tolerance_vectors(
        self, order_dimensions: Sequence[int]
    ) -> Tuple[Any, Any, Sequence[Tuple[int, int]]]:
        """Construct static tolerance arrays and slice boundaries across all derivative orders.

        Parameters
        ----------
        order_dimensions : Sequence[int]
            Number of state variables in each derivative order [N_0, N_1, N_2, ...].

        Returns
        -------
        Tuple[jnp.ndarray, jnp.ndarray, Sequence[Tuple[int, int]]]
            (atol_vector, rtol_vector, slice_bounds)
        """
        import jax.numpy as jnp

        atol_blocks = []
        rtol_blocks = []
        slice_bounds = []
        curr_idx = 0

        # Inversion check: warn if primal physical tolerance is looser than higher-order sensitivities
        if self.order_atols is not None and len(self.order_atols) > 1:
            primal_atol = float(self.order_atols[0])
            for k, k_atol in enumerate(self.order_atols[1:], start=1):
                if primal_atol > float(k_atol):
                    warnings.warn(
                        f"Primal physical tolerance (order 0 atol={primal_atol}) is looser than higher-order "
                        f"sensitivity tolerance (order {k} atol={k_atol}). In variational ODE systems, lower-order "
                        f"states drive higher-order sensitivities: truncation error in y(t) will contaminate S^({k})(t).",
                        UserWarning,
                        stacklevel=2,
                    )

        order_atols_t, order_rtols_t = self._resolve_order_tolerances(len(order_dimensions))
        for k, dim in enumerate(order_dimensions):
            atol_blocks.append(jnp.full((dim,), order_atols_t[k], dtype=jnp.float64))
            rtol_blocks.append(jnp.full((dim,), order_rtols_t[k], dtype=jnp.float64))
            slice_bounds.append((curr_idx, curr_idx + dim))
            curr_idx += dim

        atol_vec = jnp.concatenate(atol_blocks)
        rtol_vec = jnp.concatenate(rtol_blocks)
        return atol_vec, rtol_vec, slice_bounds

    def build_stepsize_controller(
        self,
        order: int = 0,
        n_physical_states: Optional[int] = None,
        leaf_orders: Optional[Sequence[int]] = None,
        override_controller: Optional[Any] = None,
        controller_kwargs: Optional[Dict[str, Any]] = None,
        base_atol: Optional[float] = None,
        base_rtol: Optional[float] = None,
    ) -> Any:
        """Build a Diffrax stepsize controller honoring order-partitioned norms, seminorms, and tolerance cascades."""
        if override_controller is not None:
            return override_controller

        from diffrax import PIDController

        ctrl_kwargs = dict(controller_kwargs) if controller_kwargs else {}
        if order <= 0:
            atol_0 = float(self.atol if base_atol is None else base_atol)
            rtol_0 = float(self.rtol if base_rtol is None else base_rtol)
            return PIDController(rtol=rtol_0, atol=atol_0, **ctrl_kwargs)

        order_atols_t, order_rtols_t = self._resolve_order_tolerances(
            n_orders=order + 1,
            base_atol=base_atol,
            base_rtol=base_rtol,
        )
        atol_0, rtol_0 = order_atols_t[0], order_rtols_t[0]
        resolved_leaf_orders = tuple(int(k) for k in leaf_orders) if leaf_orders is not None else None

        if "norm" not in ctrl_kwargs:
            if self.use_adjoint_seminorm:
                n_phys = n_physical_states if n_physical_states is not None else self.n_physical_states
                ctrl_kwargs["norm"] = make_adjoint_seminorm(n_physical_states=n_phys)
            elif self.use_order_partitioned_norm:
                weights = tuple(a_k / atol_0 for a_k in order_atols_t)
                ctrl_kwargs["norm"] = make_hierarchical_order_norm(
                    leaf_weights=weights,
                    leaf_orders=resolved_leaf_orders,
                )

        # Diffrax PIDController accepts scalar atol/rtol only. When relative and absolute
        # tolerances scale proportionally across orders (e.g. cascade c^k), dividing each
        # leaf's error ratio inside the norm is identical to per-order (atol_k, rtol_k).
        # Otherwise (asymmetric ratios or cascade without partitioned norm), use HierarchicalPIDController.
        ratios_equal = all(
            np.isclose(order_rtols_t[k] / rtol_0, order_atols_t[k] / atol_0, rtol=1e-12, atol=0.0)
            for k in range(len(order_atols_t))
        )
        uniform_tols = all(
            a_k == atol_0 and r_k == rtol_0
            for a_k, r_k in zip(order_atols_t, order_rtols_t)
        )
        needs_per_leaf_scaler = (not uniform_tols) and (
            self.use_adjoint_seminorm is False
            and ((not self.use_order_partitioned_norm) or (not ratios_equal))
        )
        if needs_per_leaf_scaler:
            ctrl_cls = _get_hierarchical_pid_controller_cls()
            return ctrl_cls(
                rtol=rtol_0,
                atol=atol_0,
                order_atols=order_atols_t,
                order_rtols=order_rtols_t,
                leaf_orders=resolved_leaf_orders,
                **ctrl_kwargs,
            )

        return PIDController(rtol=rtol_0, atol=atol_0, **ctrl_kwargs)


@dataclass
class ODESolverConfig(IVPSolverConfig):
    r"""Legacy alias for IVPSolverConfig.

    .. deprecated::
        Use :class:`IVPSolverConfig` instead to manage Diffrax algorithms, step controllers,
        tolerances, and order-partitioned norms under a unified interface.
    """

    def __post_init__(self) -> None:
        warnings.warn(
            "`ODESolverConfig` is deprecated and will be removed in a future release; "
            "use `IVPSolverConfig` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__post_init__()


def _get_hierarchical_pid_controller_cls() -> Any:
    """Lazily construct a Diffrax PIDController subclass supporting per-order leaf tolerances."""
    import diffrax
    import jax
    import jax.numpy as jnp
    import jax.tree_util as jtu

    try:
        import equinox.internal as eqxi
    except ImportError:
        eqxi = None

    class HierarchicalPIDController(diffrax.PIDController):
        """PIDController scaling each PyTree state leaf by its derivative-order (atol_k, rtol_k)."""

        order_atols: Tuple[float, ...] = (2.5e-5,)
        order_rtols: Tuple[float, ...] = (2.5e-5,)
        leaf_orders: Optional[Tuple[int, ...]] = None

        def adapt_step_size(
            self,
            t0: Any,
            t1: Any,
            y0: Any,
            y1_candidate: Any,
            args: Any,
            y_error: Any,
            error_order: Any,
            controller_state: Any,
        ) -> Any:
            del args
            if y_error is None and y0 is not None:
                raise RuntimeError(
                    "Cannot use adaptive step sizes with a solver that does not provide error estimates."
                )

            prev_inv_scaled_error, prev_prev_inv_scaled_error = controller_state
            error_order = self._get_error_order(error_order)
            prev_dt = t1 - t0

            leaves0, treedef = jtu.tree_flatten(y0)
            leaves1 = jtu.tree_leaves(y1_candidate)
            leaves_err = jtu.tree_leaves(y_error)
            scaled_leaves = []
            for leaf_idx, (_y0, _y1c, _yerr) in enumerate(zip(leaves0, leaves1, leaves_err)):
                order_k = self.leaf_orders[leaf_idx] if self.leaf_orders is not None else leaf_idx
                atol_k = self.order_atols[min(order_k, len(self.order_atols) - 1)]
                rtol_k = self.order_rtols[min(order_k, len(self.order_rtols) - 1)]
                _nan = jnp.isnan(_y1c).any()
                _y1c = jnp.where(_nan, _y0, _y1c)
                _y = jnp.maximum(jnp.abs(_y0), jnp.abs(_y1c))
                with jax.numpy_dtype_promotion("standard"):
                    scaled_leaves.append(_yerr / (atol_k + _y * rtol_k))

            scaled_error = self.norm(jtu.tree_unflatten(treedef, scaled_leaves))
            keep_step = scaled_error < 1
            if self.dtmin is not None:
                keep_step = keep_step | (prev_dt <= self.dtmin)

            inv_scaled_error = jax.lax.stop_gradient(1 / jnp.asarray(scaled_error))
            _zero_coeff = lambda c: isinstance(c, (int, float)) and c == 0
            coeff1 = (self.icoeff + self.pcoeff + self.dcoeff) / error_order
            coeff2 = -(self.pcoeff + 2 * self.dcoeff) / error_order
            coeff3 = self.dcoeff / error_order
            factor1 = 1 if _zero_coeff(coeff1) else inv_scaled_error ** coeff1
            factor2 = 1 if _zero_coeff(coeff2) else prev_inv_scaled_error ** coeff2
            factor3 = 1 if _zero_coeff(coeff3) else prev_prev_inv_scaled_error ** coeff3
            factormin = jnp.where(keep_step, 1, self.factormin)
            factormax = jnp.where(keep_step, self.factormax, self.safety)
            factor = jnp.clip(self.safety * factor1 * factor2 * factor3, min=factormin, max=factormax)
            factor = jax.lax.stop_gradient(factor)
            if eqxi is not None:
                factor = eqxi.nondifferentiable(factor)
            dt = prev_dt * factor.astype(jnp.result_type(prev_dt))

            pred = (inv_scaled_error == 0) | jnp.isinf(inv_scaled_error)
            inv_scaled_error = jnp.where(pred, 1, inv_scaled_error)

            result = diffrax.RESULTS.successful
            if self.dtmax is not None:
                dt = jnp.minimum(dt, self.dtmax)
            if self.dtmin is not None:
                if not self.force_dtmin:
                    result = diffrax.RESULTS.where(dt < self.dtmin, diffrax.RESULTS.dt_min_reached, result)
                dt = jnp.maximum(dt, self.dtmin)

            next_t0 = jnp.where(keep_step, t1, t0)
            next_t1 = next_t0 + dt
            inv_scaled_error = jnp.where(keep_step, inv_scaled_error, prev_inv_scaled_error)
            prev_inv_scaled_error = jnp.where(keep_step, prev_inv_scaled_error, prev_prev_inv_scaled_error)
            return keep_step, next_t0, next_t1, False, (inv_scaled_error, prev_inv_scaled_error), result

    return HierarchicalPIDController


def make_adjoint_seminorm(n_physical_states: Optional[int] = None) -> Callable[..., Any]:
    r"""Construct an adjoint seminorm restricting Diffrax step-size adaptation to physical state coordinates.

    Kidger (2022, Section 5.4.2.1) demonstrates that sensitivity and adjoint ODE systems have a
    strictly triangular feedforward structure:
        d/dt [y(t), S(t)] = [f(y, t, \theta), J_y S(t) + J_\theta]
    Because sensitivity variables S(t) accumulate derivative information along the trajectory but
    never feed back into the physical dynamics f(y), standard RMS step controllers falsely assume
    errors in S(t) propagate into y(t), triggering step-size collapse and discretization drift.

    This seminorm evaluates the error ratio strictly over the driving physical state subspace:
        ||(y_err, S_err)||_seminorm = sqrt( (1 / n_y) * sum_{j=1}^{n_y} ( |y_j^err| / SCALE_j )^2 )

    Warning & Curvature Hazard (NLME / FOCE-I / True Laplace)
    ---------------------------------------------------------
    As formalized in `docs/adjoint_seminorms_and_curvature_hazards_in_nlme.md` and Brady (2026),
    blinding the ODE step controller to sensitivity components is hazardous when sensitivities are
    embedded directly within the scalar objective function value via the Laplace log-determinant
    curvature penalty (1/2 ln |H_i|). Because Gauss-Newton Hessians H_i frequently have condition
    numbers kappa(H_i) ~ 10^3 - 10^5, Jacobi's formula:
        Delta(1/2 ln |H_i|) = 1/2 Tr(H_i^-1 Delta H_i)
    amplifies even 0.1% sensitivity truncation errors into massive 0.5 - 20.0 point OFV fluctuations,
    causing line search rejection tails and negative FIM eigenvalues.

    In NiceODE, production estimation uses unblinded matched precision (`ode_solver_atol == augdyn_ode_solver_atol`),
    relying on macroscopic gradient severance (T_trunc / stop_gradient) outside the ODE to quarantine
    solver noise. This seminorm is provided for research and benchmark comparison.

    Parameters
    ----------
    n_physical_states : Optional[int], default None
        Number of driving physical state variables n_y (optional when passing PyTree tuples
        whose first leaf holds the physical state vector).

    Returns
    -------
    Callable[[Any, Any], Any]
        Seminorm function compatible with Diffrax step controllers (norm parameter in PIDController).
    """
    n_phys = int(n_physical_states) if n_physical_states is not None else None
    warnings.warn(
        "Adjoint seminorms blind the ODE step controller to sensitivity components. In NLME (FOCE-I / True Laplace), "
        "sensitivities enter the scalar objective via the Laplace log-determinant (1/2 ln |H_i|), where ill-conditioned "
        "Hessians amplify unmonitored sensitivity errors via Jacobi's formula. Use with caution for research/benchmarking only "
        "(see docs/adjoint_seminorms_and_curvature_hazards_in_nlme.md).",
        UserWarning,
        stacklevel=2,
    )

    def adjoint_seminorm(x: Any, args: Any = None) -> Any:
        del args
        import jax.numpy as jnp
        import jax.tree_util as jtu

        leaves = jtu.tree_leaves(x)
        if len(leaves) > 1:
            phys_flat = leaves[0].ravel()
            x_phys = phys_flat[:n_phys] if n_phys is not None else phys_flat
            return jnp.sqrt(jnp.mean(jnp.square(jnp.abs(x_phys))))
        if n_phys is None:
            raise ValueError("`n_physical_states` must be provided to `make_adjoint_seminorm` for flat 1D inputs.")
        if len(leaves) == 1 and hasattr(leaves[0], "ndim") and leaves[0].ndim >= 1:
            x_phys = leaves[0].ravel()[:n_phys]
            return jnp.sqrt(jnp.mean(jnp.square(jnp.abs(x_phys))))
        import jax.flatten_util as jfu

        flat, _ = jfu.ravel_pytree(x)
        x_phys = flat[:n_phys]
        return jnp.sqrt(jnp.mean(jnp.square(jnp.abs(x_phys))))

    return adjoint_seminorm


def make_componentwise_tolerances(
    n_physical_states: int,
    n_sensitivity_states: int,
    atol_phys: float = 2.5e-5,
    atol_sens: float = 2.5e-5,
    rtol_phys: float = 2.5e-5,
    rtol_sens: float = 2.5e-5,
) -> Tuple[Any, Any]:
    r"""Construct componentwise tolerance arrays partitioned conformally with physical and sensitivity states.

    In higher-order augmented sensitivity systems (e.g. 2nd-order Exact FOCE-I with 62 states,
    or 3rd-order True Laplace with 312 states), uniform scalar tolerances become diluted
    in the aggregate RMS error norm. Componentwise tolerances scale each subspace relative
    to its own dynamic range:
        atol = [atol_phys * 1_ny; atol_sens * 1_nsens]
        rtol = [rtol_phys * 1_ny; rtol_sens * 1_nsens]

    Parameters
    ----------
    n_physical_states : int
        Number of physical state variables n_y.
    n_sensitivity_states : int
        Number of augmented sensitivity state variables n_sens.
    atol_phys : float, default 2.5e-5
        Absolute tolerance for physical state trajectory.
    atol_sens : float, default 2.5e-5
        Absolute tolerance for sensitivity tensors.
    rtol_phys : float, default 2.5e-5
        Relative tolerance for physical state trajectory.
    rtol_sens : float, default 2.5e-5
        Relative tolerance for sensitivity tensors.

    Returns
    -------
    Tuple[jnp.ndarray, jnp.ndarray]
        (atol_vector, rtol_vector) arrays of shape (n_physical_states + n_sensitivity_states,).
    """
    import jax.numpy as jnp

    atol_arr = jnp.concatenate([
        jnp.full((n_physical_states,), float(atol_phys), dtype=jnp.float64),
        jnp.full((n_sensitivity_states,), float(atol_sens), dtype=jnp.float64),
    ])
    rtol_arr = jnp.concatenate([
        jnp.full((n_physical_states,), float(rtol_phys), dtype=jnp.float64),
        jnp.full((n_sensitivity_states,), float(rtol_sens), dtype=jnp.float64),
    ])
    return atol_arr, rtol_arr


def make_block_partitioned_norm(n_physical_states: int) -> Callable[[Any, Any], Any]:
    r"""Factory creating a JIT-compiled block-partitioned ODE step controller norm.

    Prevents state dimension dilution in higher-order sensitivity systems ($N_{\text{states}} = 8$ to $312$)
    by evaluating physical and sensitivity subspaces independently and taking the worst-case supremum:
        err_phys = sqrt( (1 / n_y) * sum_{j=1}^{n_y} r_{phys, j}^2 )
        err_sens = sqrt( (1 / n_sens) * sum_{m=1}^{n_sens} r_{sens, m}^2 )
        err_block = max(err_phys, err_sens)

    Parameters
    ----------
    n_physical_states : int
        Number of physical base states n_y (static compile-time integer).

    Returns
    -------
    Callable
        A JAX-traceable norm function taking (y_error_ratio, args) -> scalar float.
    """
    n_phys = int(n_physical_states)

    def block_norm(y_error_ratio: Any, args: Any = None) -> Any:
        import jax.numpy as jnp
        import jax.tree_util as jtu

        leaves = jtu.tree_leaves(y_error_ratio)
        if len(leaves) == 1 and hasattr(leaves[0], "ndim") and leaves[0].ndim >= 1:
            flat = leaves[0].ravel()
        else:
            import jax.flatten_util as jfu
            flat, _ = jfu.ravel_pytree(y_error_ratio)

        phys_errors = flat[:n_phys]
        sens_errors = flat[n_phys:]
        phys_rms = jnp.sqrt(jnp.mean(jnp.square(phys_errors)))
        sens_rms = jnp.where(
            sens_errors.size > 0,
            jnp.sqrt(jnp.mean(jnp.square(sens_errors))),
            0.0,
        )
        return jnp.maximum(phys_rms, sens_rms)

    return block_norm


def make_hierarchical_order_norm(
    order_slice_bounds: Optional[Sequence[Tuple[int, int]]] = None,
    leaf_weights: Optional[Sequence[float]] = None,
    leaf_orders: Optional[Sequence[int]] = None,
) -> Callable[[Any, Any], Any]:
    r"""Factory creating a JIT-compiled multi-tier hierarchical order-partitioned ODE step controller norm.

    Partitions state space by derivative order k in {0, 1, ..., K}, evaluates RMS error
    independently within each order's coordinate subspace, and takes the worst-case supremum:
        err^(k) = sqrt( (1 / N_k) * sum_{j in Slice_k} r_j^2 ) / w_k
        err_order = max_k err^(k)

    Supports both flat 1D state vectors (via explicit `order_slice_bounds`) and Diffrax
    tuple PyTrees `(y, S, Q, T)` where each leaf corresponds to an order subspace (optionally
    mapped via `leaf_orders`).

    Parameters
    ----------
    order_slice_bounds : Optional[Sequence[Tuple[int, int]]], default None
        Static compile-time start and end indices for each derivative order block when integrating
        flattened 1D state vectors (e.g. [(0, 2), (2, 14), (14, 56), (56, 312)]).
    leaf_weights : Optional[Sequence[float]], default None
        Per-order tolerance relaxation weights `w_k` (e.g. `(1.0, c, c**2, c**3)`) dividing
        order `k`'s RMS error ratio.
    leaf_orders : Optional[Sequence[int]], default None
        Optional mapping from PyTree leaf index to derivative order `k` (e.g. `(0, 1, 1)` for
        local variational `(y, Phi, Psi)` tuples). Defaults to `order = leaf_idx`.

    Returns
    -------
    Callable
        A JAX-traceable norm function taking (y_error_ratio, args=None) -> scalar float.
    """
    slices = [slice(start, end) for start, end in order_slice_bounds] if order_slice_bounds is not None else None
    weights_tuple = tuple(float(w) for w in leaf_weights) if leaf_weights is not None else None
    orders_tuple = tuple(int(k) for k in leaf_orders) if leaf_orders is not None else None

    def order_norm(y_error_ratio: Any, args: Any = None) -> Any:
        del args
        import jax.numpy as jnp
        import jax.tree_util as jtu

        leaves = jtu.tree_leaves(y_error_ratio)
        if len(leaves) > 1:
            leaf_rms_list = []
            for leaf_idx, leaf in enumerate(leaves):
                order_k = orders_tuple[leaf_idx] if (orders_tuple is not None and leaf_idx < len(orders_tuple)) else leaf_idx
                w_k = weights_tuple[min(order_k, len(weights_tuple) - 1)] if weights_tuple else 1.0
                leaf_rms = jnp.where(
                    leaf.size > 0,
                    jnp.sqrt(jnp.mean(jnp.square(leaf))) / w_k,
                    0.0,
                )
                leaf_rms_list.append(leaf_rms)
            return jnp.max(jnp.stack(leaf_rms_list))

        flat = leaves[0].ravel() if len(leaves) == 1 and hasattr(leaves[0], "ndim") else jnp.ravel(leaves[0])
        if slices is None:
            w_0 = weights_tuple[0] if weights_tuple else 1.0
            return jnp.where(flat.size > 0, jnp.sqrt(jnp.mean(jnp.square(flat))) / w_0, 0.0)

        order_rms_list = []
        for k, s in enumerate(slices):
            sub_ratio = flat[s]
            w_k = weights_tuple[min(k, len(weights_tuple) - 1)] if weights_tuple else 1.0
            order_rms = jnp.where(
                sub_ratio.size > 0,
                jnp.sqrt(jnp.mean(jnp.square(sub_ratio))) / w_k,
                0.0,
            )
            order_rms_list.append(order_rms)

        stacked = jnp.stack(order_rms_list)
        return jnp.max(stacked)

    return order_norm


def check_coupling_floor(atol_ode: float, inner_gtol: Union[float, InnerOptimizerConfig]) -> bool:
    r"""Verify the cascading coupling floor assertion: atol_ODE <= 0.1 * inner_gtol.

    Under the Implicit Function Theorem (IFT), residual stationarity error from the
    inner MAP optimizer propagates directly into the outer gradient (Blondel et al., 2021).
    To guarantee inner stationarity is not corrupted by ODE truncation noise, the ODE
    solver tolerance must be at least one order of magnitude tighter than inner_gtol
    (Almquist et al., 2015).

    Parameters
    ----------
    atol_ode : float
        Absolute tolerance of the ODE solver.
    inner_gtol : Union[float, InnerOptimizerConfig]
        Gradient stopping tolerance of the inner MAP optimizer, or an InnerOptimizerConfig.

    Returns
    -------
    bool
        True if the coupling floor condition is satisfied; False if a warning was raised.
    """
    inner_val = float(inner_gtol.gtol) if isinstance(inner_gtol, InnerOptimizerConfig) else float(inner_gtol)
    threshold = 0.1 * inner_val
    if float(atol_ode) > threshold:
        warnings.warn(
            f"Coupling floor violation: ODE atol ({atol_ode:.2e}) exceeds 0.1 * inner_gtol "
            f"({threshold:.2e}). Inner optimizer stationarity may be compromised by ODE "
            f"truncation noise (Blondel et al., 2021; Almquist et al., 2015).",
            UserWarning,
            stacklevel=2,
        )
        return False
    return True


def compute_effective_gradient_floor(
    ivp_config: IVPSolverConfig,
    inner_gtol: Union[float, InnerOptimizerConfig],
    target_gtol: Optional[float] = None,
) -> float:
    r"""Compute the dynamic ODE truncation noise floor guarding outer gradient tolerances.

    Prevents outer optimizers from cycling endlessly below numerical ODE truncation noise
    (Griewank, 1989; Nocedal & Wright, 2006).

    Parameters
    ----------
    ivp_config : IVPSolverConfig
        Configured IVP solver tolerances.
    inner_gtol : Union[float, InnerOptimizerConfig]
        Configured inner MAP gradient tolerance, or an InnerOptimizerConfig.
    target_gtol : Optional[float], default None
        User-requested outer gradient tolerance to verify and potentially clamp.

    Returns
    -------
    float
        The effective gradient tolerance, clamped to sit safely above ODE truncation noise.
    """
    # Truncation noise estimate eps_ode ~ atol + rtol
    eps_ode = float(ivp_config.atol + ivp_config.rtol)
    ode_noise_floor = 10.0 * eps_ode

    if target_gtol is not None:
        target_val = float(target_gtol)
        if target_val < ode_noise_floor:
            warnings.warn(
                f"Requested outer gradient tolerance ({target_val:.2e}) is tighter than the "
                f"propagated ODE truncation noise floor ({ode_noise_floor:.2e}). Clamping "
                f"effective gradient tolerance to {ode_noise_floor:.2e} to prevent cyclic optimizer stall "
                f"(Nocedal & Wright, 2006; Griewank, 1989).",
                UserWarning,
                stacklevel=2,
            )
            return float(ode_noise_floor)
        return target_val
    return float(ode_noise_floor)


def check_fd_ode_tolerance_coupling(
    ivp_config: IVPSolverConfig,
    fd_eps: float = 1e-5,
    fd_order: int = 1,
    *,
    emit_warning: bool = True,
    anchored_hybrid: bool = False,
) -> Dict[str, Any]:
    r"""Verify that finite-difference step `fd_eps` satisfies the ODE truncation noise floor.

    Adaptive IVP truncation noise scales as $\epsilon_{\text{ODE}} \approx \text{atol} + \text{rtol}$.
    For $d$-th order central finite differences, numerical stability requires:
    $$h_{\text{fd}} \ge (\text{atol} + \text{rtol})^{1/(d+2)}$$
    (e.g., for $d=1$ central FD with $\text{atol}+\text{rtol} = 5\times 10^{-5}$, $(\epsilon_{\text{ODE}})^{1/3} \approx 3.68\times 10^{-2}$).

    When ``anchored_hybrid=True`` (opt-in Innovation B for mode-anchored outer-Hessian hybrids
    where the inner MAP mode is held fixed along the analytic IFT tangent without re-solving
    the inner optimizer), adaptive ODE step-cancellation permits ``fd_eps >= 1e-6`` without
    triggering the conservative ``(atol + rtol)^(1/3)`` coupling warning.

    Parameters
    ----------
    ivp_config : IVPSolverConfig
        Active IVP solver tolerances.
    fd_eps : float, default 1e-5
        Finite-difference perturbation step size $h_{\text{fd}}$.
    fd_order : int, default 1
        Order of the finite-difference derivative ($d \ge 1$).
    emit_warning : bool, default True
        Whether to issue a `UserWarning` when $h_{\text{fd}} < \text{min\_safe\_fd\_eps}$.
    anchored_hybrid : bool, default False
        If True, apply the opt-in anchored-hybrid floor ``1e-6`` and suppress the
        ODE-to-FD coupling warning whenever ``fd_eps >= 1e-6``.

    Returns
    -------
    Dict[str, Any]
        Diagnostic dictionary with keys `'is_coupled'`, `'fd_eps'`, `'eps_ode'`, `'min_safe_fd_eps'`.
    """
    atol_eff = float(ivp_config.atol_sens) if getattr(ivp_config, "atol_sens", None) is not None else float(ivp_config.atol)
    rtol_eff = float(ivp_config.rtol_sens) if getattr(ivp_config, "rtol_sens", None) is not None else float(ivp_config.rtol)
    eps_ode = max(float(ivp_config.atol) + float(ivp_config.rtol), atol_eff + rtol_eff, 0.0)
    h_val = float(fd_eps)
    if anchored_hybrid:
        min_safe_h = 1e-6
        is_coupled = bool(h_val >= min_safe_h)
    else:
        min_safe_h = float(eps_ode ** (1.0 / (float(max(int(fd_order), 1)) + 2.0))) if eps_ode > 0.0 else 0.0
        is_coupled = bool(h_val >= min_safe_h)
    if (not is_coupled) and emit_warning:
        warnings.warn(
            f"ODE-to-FD tolerance coupling violation: fd_eps={h_val:.2e} is smaller than "
            f"(atol + rtol)^(1/({int(fd_order)}+2))={min_safe_h:.2e} (eps_ode={eps_ode:.2e}). "
            f"Adaptive solver step rejections may amplify FD noise; tighten IVPSolverConfig tolerances "
            f"or increase fd_eps.",
            UserWarning,
            stacklevel=2,
        )
    return {
        "is_coupled": is_coupled,
        "fd_eps": h_val,
        "eps_ode": eps_ode,
        "min_safe_fd_eps": min_safe_h,
    }


def check_fd_inner_solver_coupling(
    inner_config: Union[InnerOptimizerConfig, float],
    fd_eps: float = 1e-5,
    observed_inner_grad_norm: Optional[float] = None,
    safety_factor: float = 10.0,
    *,
    emit_warning: bool = True,
) -> Dict[str, Any]:
    r"""Verify that finite-difference step `fd_eps` clears nested inner-solver stationarity noise.

    When outer finite differences perturb across an inner empirical Bayes solver (e.g.
    ``hessian_source='fd_exactJ'``), inner-mode gradient residuals of scale
    ``eps_inner = max(inner_gtol, observed_inner_grad_norm)`` amplify as ``O(eps_inner / fd_eps)``
    unless ``fd_eps >= safety_factor * eps_inner``.

    Parameters
    ----------
    inner_config : Union[InnerOptimizerConfig, float]
        Active inner EBE optimizer configuration or scalar ``gtol``.
    fd_eps : float, default 1e-5
        Outer finite-difference perturbation step size $h_{\text{fd}}$.
    observed_inner_grad_norm : Optional[float], default None
        Optional post-convergence $\max_i \|\nabla_b \ell_i\|_\infty$ from diagnostics bundle.
    safety_factor : float, default 10.0
        Minimum multiplier relating safe ``fd_eps`` to ``eps_inner``.
    emit_warning : bool, default True
        Whether to issue a ``UserWarning`` when ``fd_eps < safety_factor * eps_inner``.

    Returns
    -------
    Dict[str, Any]
        Diagnostic dictionary with keys ``'is_coupled'``, ``'fd_eps'``, ``'eps_inner'``,
        and ``'min_safe_fd_eps'``.
    """
    inner_val = (
        float(inner_config.gtol)
        if isinstance(inner_config, InnerOptimizerConfig)
        else float(inner_config)
    )
    obs_val = float(observed_inner_grad_norm) if observed_inner_grad_norm is not None else 0.0
    eps_inner = max(inner_val, obs_val, 0.0)
    min_safe_h = float(safety_factor) * eps_inner if eps_inner > 0.0 else 0.0
    h_val = float(fd_eps)
    is_coupled = bool(h_val >= min_safe_h)
    if (not is_coupled) and emit_warning:
        warnings.warn(
            f"Inner-solver-to-FD coupling violation: fd_eps={h_val:.2e} is smaller than "
            f"{float(safety_factor):.0f} * eps_inner={min_safe_h:.2e} (eps_inner={eps_inner:.2e}). "
            f"Inner solver residual jitter may amplify outer FD noise; tighten "
            f"InnerOptimizerConfig.gtol, increase fd_eps, or prefer hessian_source='analytic'.",
            UserWarning,
            stacklevel=2,
        )
    return {
        "is_coupled": is_coupled,
        "fd_eps": h_val,
        "eps_inner": eps_inner,
        "min_safe_fd_eps": min_safe_h,
    }


def resolve_safe_fd_eps(
    ivp_config: IVPSolverConfig,
    fd_order: int = 1,
    *,
    inner_config: Optional[Union[InnerOptimizerConfig, float]] = None,
    observed_inner_grad_norm: Optional[float] = None,
    include_inner: bool = False,
    inner_safety_factor: float = 10.0,
    ode_safety_factor: float = 1.05,
    floor: float = 1e-4,
    anchored_hybrid: bool = False,
) -> float:
    r"""Compute a tolerance-coupled central finite-difference step ``fd_eps``.

    Guarantees both the adaptive ODE truncation floor ``(atol + rtol)^(1/(fd_order + 2))``
    and, when ``include_inner=True`` (e.g. ``fd_exactJ``), the inner MAP stationarity floor
    ``inner_safety_factor * max(inner_gtol, observed_inner_grad_norm)``.

    When ``anchored_hybrid=True`` (opt-in Innovation B for mode-anchored hybrid outer
    Hessians), returns ``1e-5`` directly.
    """
    if anchored_hybrid:
        return 1e-5
    ode_diag = check_fd_ode_tolerance_coupling(
        ivp_config,
        fd_eps=float(floor),
        fd_order=fd_order,
        emit_warning=False,
    )
    min_ode = float(ode_diag["min_safe_fd_eps"])
    resolved = max(float(floor), min_ode * float(ode_safety_factor) if min_ode > 0.0 else float(floor))
    if include_inner and inner_config is not None:
        inner_diag = check_fd_inner_solver_coupling(
            inner_config,
            fd_eps=float(floor),
            observed_inner_grad_norm=observed_inner_grad_norm,
            safety_factor=inner_safety_factor,
            emit_warning=False,
        )
        min_inner = float(inner_diag["min_safe_fd_eps"])
        if min_inner > 0.0:
            resolved = max(resolved, min_inner * float(ode_safety_factor))
    return float(resolved)


def compute_bilevel_fd_perturbation_scale(
    inner_gtol: Union[float, InnerOptimizerConfig, OuterOptimizerConfig],
    param_norm: float = 0.35,
    scale_factor: float = 1.0,
    safety_margin: float = 50.0,
) -> float:
    r"""Compute minimum finite-difference perturbation scale epsilon avoiding bilevel optimizer stagnation.

    Under bilevel meta-learning (e.g. IFT hypergradient validation), if the perturbation scale
    epsilon is chosen such that the induced gradient perturbation:
        ||Delta g_reg|| ~ epsilon * s_scale^2 * ||beta^* - beta_0||
    is on the order of or below the bilevel MAP solver stopping tolerance (`OuterOptimizerConfig.gtol`
    for population re-solves over beta, or `InnerOptimizerConfig.gtol` for random effects), the
    unperturbed optimum already satisfies stationarity under the perturbed objective. The re-solved
    optimizer exits in 0 iterations, producing an artificial zero finite-difference gradient.

    To force active optimizer displacement and avoid stagnation, this function computes an epsilon
    satisfying:
        epsilon * s_scale^2 * ||beta^* - beta_0|| >= safety_margin * gtol

    Parameters
    ----------
    inner_gtol : Union[float, InnerOptimizerConfig, OuterOptimizerConfig]
        Stopping gradient tolerance of the bilevel MAP optimizer (float, `OuterOptimizerConfig`, or
        `InnerOptimizerConfig`).
    param_norm : float, default 0.35
        Estimated norm of the parameter displacement from the regularized center ||beta^* - beta_0||.
    scale_factor : float, default 1.0
        Coordinate scaling factor s_scale.
    safety_margin : float, default 50.0
        Ratio by which the perturbation gradient shift must exceed gtol.

    Returns
    -------
    float
        Recommended perturbation step size epsilon (at least 0.05).
    """
    if isinstance(inner_gtol, (InnerOptimizerConfig, OuterOptimizerConfig)):
        inner_val = float(inner_gtol.gtol)
    else:
        inner_val = float(inner_gtol)
    denom = (float(scale_factor) ** 2) * max(float(param_norm), 1e-4)
    min_eps = (float(safety_margin) * inner_val) / denom
    return max(0.05, float(min_eps))


def get_phase_presets(
    phase: Literal[
        "exploratory",
        "standard",
        "asymptotic",
        "verification",
        "hypergradient",
        "ard",
        "meta-learning",
    ] = "standard",
) -> PhasePresetBundle:
    r"""Return harmonized PhasePresetBundle coordinating IVP solver, outer optimizer, and inner MAP configurations.

    To eliminate preset-assertion conflicts, multi-phase presets adjust IVP solver
    tolerances, outer optimizer tolerances, and inner optimizer controls in unison:
    - Exploratory: 3x-5x faster search; atol=1e-4, inner_gtol=2e-3 (1e-4 <= 0.1 * 2e-3).
    - Standard: balanced precision; atol=2.5e-5, inner_gtol=5e-4 (2.5e-5 <= 0.1 * 5e-4).
    - Asymptotic: high precision for outer Hessian & SEs; atol=1e-9, rtol=1e-9, inner_gtol=1e-5 (1e-9 <= 0.1 * 1e-5).
    - Verification: near-machine precision offline benchmarking eliminating discretization drift;
      atol=1e-12, rtol=1e-10, inner_gtol=1e-5 (1e-12 <= 0.1 * 1e-5).
    - Hypergradient (aliases: 'ard', 'meta-learning'): strict stationarity for ARD shrinkage and IFT
      hypergradients; atol=1e-7, rtol=1e-7, outer_gtol=1e-5, xtol=1e-8, ftol=1e-10, inner_gtol=1e-5,
      maxiter=3000 (1e-7 <= 0.1 * 1e-5).

    Parameters
    ----------
    phase : Literal["exploratory", "standard", "asymptotic", "verification", "hypergradient", "ard", "meta-learning"], default "standard"
        Target optimization phase preset.

    Returns
    -------
    PhasePresetBundle
        Coordinated PhasePresetBundle containing (ivp_config, optimizer_tol_config, inner_optimizer_config).
    """
    phase_str = str(phase).lower().strip()
    if phase_str == "exploratory":
        return PhasePresetBundle(
            ivp_config=IVPSolverConfig(atol=1e-4, rtol=1e-4),
            outer_optimizer_config=OuterOptimizerConfig(
                method="trust-constr",
                gtol=2e-2,
                relative_step_tol=2e-3,
                xtol=1e-4,
                initial_tr_radius=0.2,
            ),
            inner_optimizer_config=InnerOptimizerConfig(gtol=2e-3, maxiter=200),
        )
    elif phase_str == "asymptotic":
        return PhasePresetBundle(
            ivp_config=IVPSolverConfig(atol=1e-9, rtol=1e-9),
            outer_optimizer_config=OuterOptimizerConfig(
                method="trust-constr",
                gtol=1e-3,
                relative_step_tol=5e-4,
                xtol=1e-6,
                initial_tr_radius=0.05,
            ),
            inner_optimizer_config=InnerOptimizerConfig(gtol=1e-5, maxiter=200),
        )
    elif phase_str == "verification":
        return PhasePresetBundle(
            ivp_config=IVPSolverConfig(atol=1e-12, rtol=1e-10),
            outer_optimizer_config=OuterOptimizerConfig(
                method="trust-constr",
                gtol=1e-4,
                relative_step_tol=1e-5,
                xtol=1e-8,
                initial_tr_radius=0.01,
            ),
            inner_optimizer_config=InnerOptimizerConfig(gtol=1e-5, maxiter=200),
        )
    elif phase_str in ("hypergradient", "ard", "meta-learning"):
        return PhasePresetBundle(
            ivp_config=IVPSolverConfig(atol=1e-7, rtol=1e-7),
            outer_optimizer_config=OuterOptimizerConfig(
                method="scipy-l-bfgs-b",
                gtol=1e-5,
                relative_step_tol=1e-4,
                xtol=1e-8,
                ftol=1e-10,
                maxiter=3000,
            ),
            inner_optimizer_config=InnerOptimizerConfig(gtol=1e-6, maxiter=200),
        )
    elif phase_str == "standard":
        return PhasePresetBundle(
            ivp_config=IVPSolverConfig(atol=2.5e-5, rtol=2.5e-5),
            outer_optimizer_config=OuterOptimizerConfig(
                method="trust-constr",
                gtol=1e-2,
                relative_step_tol=1e-3,
                xtol=1e-5,
                initial_tr_radius=0.1,
            ),
            inner_optimizer_config=InnerOptimizerConfig(gtol=5e-4, maxiter=200),
        )
    else:
        raise ValueError(
            f"Unknown optimization phase '{phase}'. Must be one of 'exploratory', 'standard', 'asymptotic', 'verification', or 'hypergradient' (aliases: 'ard', 'meta-learning')."
        )


class LogScaleRelativeStepCallback:
    r"""Termination callback for trust-region optimizers monitoring relative step progress on log-scale parameters.

    In heterogeneous optimization problems (combining log-scaled structural parameters with
    regularized linear ARD covariates), relaxing `xtol = 1e-5` prevents trust-region radius
    collapse on shrinking linear coefficients. However, when gradient progress stalls,
    `trust-constr` can take wasteful micro-steps along log-scale axes.

    This callback tracks fractional parameter change:
        max_{j in P_log} |Delta \tilde{theta}_j| < relative_step_tol = 1e-3
    and signals early termination as soon as log-scale parameters reach their 0.1% plateau.
    """

    def __init__(
        self,
        log_param_indices: Optional[Sequence[int]] = None,
        relative_step_tol: float = 1e-3,
        gradient_floor: Optional[float] = None,
        min_iterations: int = 2,
    ) -> None:
        self.log_param_indices = list(log_param_indices) if log_param_indices is not None else None
        self.relative_step_tol = float(relative_step_tol)
        self.gradient_floor = float(gradient_floor) if gradient_floor is not None else None
        self.min_iterations = int(min_iterations)
        self.prev_x: Optional[np.ndarray] = None
        self.termination_requested: bool = False
        self.iteration: int = 0
        self.last_max_step: float = 0.0

    def __call__(self, xk: Any, *args: Any, state: Any = None, **kwargs: Any) -> bool:
        """Evaluate step size across log-scale parameters and signal early termination if converged."""
        if state is None and len(args) > 0:
            candidate = args[0]
            if hasattr(candidate, "optimality") or hasattr(candidate, "tr_radius"):
                state = candidate
        self.iteration += 1
        x_arr = np.asarray(xk, dtype=np.float64).ravel()
        if self.prev_x is None:
            self.prev_x = x_arr.copy()
            return False

        if self.iteration <= self.min_iterations:
            self.prev_x = x_arr.copy()
            return False

        if self.log_param_indices is not None and len(self.log_param_indices) > 0:
            sub_x = x_arr[self.log_param_indices]
            sub_prev = self.prev_x[self.log_param_indices]
            diff = np.abs(sub_x - sub_prev)
        else:
            diff = np.abs(x_arr - self.prev_x)

        max_step = float(np.max(diff)) if len(diff) > 0 else 0.0
        self.last_max_step = max_step
        self.prev_x = x_arr.copy()

        grad_in_floor = True
        if state is not None and self.gradient_floor is not None:
            optimality = getattr(state, "optimality", None)
            if optimality is not None:
                grad_in_floor = float(optimality) <= self.gradient_floor

        if max_step < self.relative_step_tol and grad_in_floor:
            self.termination_requested = True
            return True

        return False


PUBLICATION_IVP_SOLVER_CONFIG = IVPSolverConfig(
    atol=2.5e-5,
    rtol=2.5e-5,
    enable_ivp_tol_cascade=False,
    use_adjoint_seminorm=False,
    use_order_partitioned_norm=False,
    ode_max_steps=10000,
    augdyn_ode_max_steps=1000000,
)

PUBLICATION_OUTER_OPTIMIZER_CONFIG = OuterOptimizerConfig(
    method="trust-constr",
    gtol=1e-2,
    xtol=1e-8,
    relative_step_tol=1e-3,
    ftol=1e-8,
    initial_tr_radius=0.1,
)

PUBLICATION_INNER_OPTIMIZER_CONFIG = InnerOptimizerConfig(
    gtol=5e-4,
    maxiter=200,
    method="lbfgsb",
)

HYPERGRADIENT_PHASE_BUNDLE = get_phase_presets("hypergradient")
HYPERGRADIENT_IVP_SOLVER_CONFIG = HYPERGRADIENT_PHASE_BUNDLE.ivp_solver_config
HYPERGRADIENT_OUTER_OPTIMIZER_CONFIG = HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config
HYPERGRADIENT_INNER_OPTIMIZER_CONFIG = HYPERGRADIENT_PHASE_BUNDLE.inner_optimizer_config

# Backwards-compatibility publication aliases
PUBLICATION_ODE_SOLVER_CONFIG = PUBLICATION_IVP_SOLVER_CONFIG
PUBLICATION_OPTIMIZER_TOL_CONFIG = PUBLICATION_OUTER_OPTIMIZER_CONFIG
PUBLICATION_TOLERANCE_CONFIG = PUBLICATION_OUTER_OPTIMIZER_CONFIG
PUBLICATION_OPTIMIZER_CONFIG = PUBLICATION_OUTER_OPTIMIZER_CONFIG

__all__ = [
    "OuterOptimizerConfig",
    "InnerOptimizerConfig",
    "IVPSolverConfig",
    "PhasePresetBundle",
    "ODESolverConfig",
    "OptimizerTolConfig",
    "OptimizerTolsConfig",
    "OptimizerConfig",
    "ToleranceConfig",
    "make_adjoint_seminorm",
    "make_componentwise_tolerances",
    "make_block_partitioned_norm",
    "make_hierarchical_order_norm",
    "check_coupling_floor",
    "compute_effective_gradient_floor",
    "compute_bilevel_fd_perturbation_scale",
    "resolve_safe_fd_eps",
    "get_phase_presets",
    "LogScaleRelativeStepCallback",
    "PUBLICATION_IVP_SOLVER_CONFIG",
    "PUBLICATION_OUTER_OPTIMIZER_CONFIG",
    "PUBLICATION_INNER_OPTIMIZER_CONFIG",
    "PUBLICATION_ODE_SOLVER_CONFIG",
    "PUBLICATION_OPTIMIZER_TOL_CONFIG",
    "PUBLICATION_TOLERANCE_CONFIG",
    "PUBLICATION_OPTIMIZER_CONFIG",
    "HYPERGRADIENT_PHASE_BUNDLE",
    "HYPERGRADIENT_IVP_SOLVER_CONFIG",
    "HYPERGRADIENT_OUTER_OPTIMIZER_CONFIG",
    "HYPERGRADIENT_INNER_OPTIMIZER_CONFIG",
]

