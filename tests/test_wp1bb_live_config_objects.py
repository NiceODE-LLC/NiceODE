"""Tests for WP-1B-B: live config objects as single source of truth on CompartmentalModel."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace

import diffrax
import numpy as np
import pandas as pd
import pytest

from niceode.diffeqs import OneCompartmentBolus_CL
from niceode.tolerances import (
    IVPSolverConfig,
    InnerOptimizerConfig,
    OuterOptimizerConfig,
    ToleranceConfig,
    compute_effective_gradient_floor,
    get_phase_presets,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ExtremeBoundsConfig,
    PopulationCoefficient,
)


def _build_bolus_model(**kwargs) -> CompartmentalModel:
    """Construct a lightweight 1-compartment IV bolus model for config wiring checks."""
    return CompartmentalModel(
        model_name="test_wp1bb_bolus",
        groupby_col="ID",
        time_col="TIME",
        ode_t0_cols=[["AMT"]],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        pk_model_class=[OneCompartmentBolus_CL],
        population_coeff=[
            PopulationCoefficient(
                "cl",
                optimization_init_val=2.0,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.2,
            ),
            PopulationCoefficient(
                "vd",
                optimization_init_val=20.0,
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.1,
            ),
        ],
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        verbose=False,
        **kwargs,
    )


def test_post_init_alias_sync_and_dataclass_compatibility():
    """Verify post-init mutation keeps aliases synced and preserves asdict/replace/deepcopy."""
    # Subtest 1: Post-init mutation of method name canonicalizes backend/method aliases.
    # Previously, alias synchronization only ran in __post_init__, leaving paired aliases stale.
    outer = OuterOptimizerConfig(method="trust-constr", gtol=1e-3, maxiter=250)
    outer.method = "optimistix-bfgs"
    assert outer.outer_optimizer == "optimistix-bfgs"
    assert outer.minimize_method == "bfgs"
    assert outer.backend == "optimistix"

    # Subtest 2: Mutating a legacy tolerance/maxiter alias after construction propagates back
    # to both the canonical field and sibling legacy aliases.
    outer.optimizer_outer_gtol = 5e-5
    assert outer.gtol == pytest.approx(5e-5)
    assert outer.gradient_tol == pytest.approx(5e-5)

    outer.scipy_maxiter = 400
    assert outer.maxiter == 400

    # Subtest 3: Same bidirectional post-init alias sync on InnerOptimizerConfig.
    inner = InnerOptimizerConfig(gtol=5e-4, maxiter=50)
    inner.optimizer_inner_gtol = 1e-5
    assert inner.gtol == pytest.approx(1e-5)
    assert inner.inner_gtol == pytest.approx(1e-5)

    # Subtest 4: Paired step-limit and initial step-size aliases on IVPSolverConfig stay synced.
    ivp = IVPSolverConfig(ode_max_steps=10000, ode_dt0=0.1)
    ivp.max_steps = 25000
    assert ivp.ode_max_steps == 25000
    ivp.dt0 = 0.05
    assert ivp.ode_dt0 == pytest.approx(0.05)
    assert ivp.augdyn_ode_dt0 == pytest.approx(0.05)

    # Subtest 5: Dataclass asdict(), JSON serialization, replace(), and deepcopy() compatibility.
    # Crucially checks that dataclasses.replace() on an already-synced config object
    # resolves both canonical updates (including reverting back to class defaults) and
    # legacy-alias overrides instead of letting stale synced carryovers overwrite them.
    import json

    d_outer = asdict(outer)
    assert d_outer["gtol"] == pytest.approx(5e-5)
    assert json.loads(json.dumps({k: v for k, v in d_outer.items() if isinstance(v, (int, float, str))}))["maxiter"] == 400
    outer_rep = replace(outer, maxiter=750, gtol=1e-7)
    assert outer_rep.maxiter == 750
    assert outer_rep.scipy_maxiter == 750
    assert outer_rep.gtol == pytest.approx(1e-7)
    assert outer_rep.optimizer_outer_gtol == pytest.approx(1e-7)

    # Revert a 2-field alias group back to exact class default and also replace via legacy alias
    outer_default_rep = replace(outer_rep, maxiter=2000, method="scipy-trust-constr")
    assert outer_default_rep.maxiter == 2000
    assert outer_default_rep.scipy_maxiter == 2000
    assert outer_default_rep.method == "scipy-trust-constr"
    assert outer_default_rep.outer_optimizer == "scipy-trust-constr"

    outer_legacy_rep = replace(outer_rep, scipy_maxiter=900, outer_optimizer="scipy-l-bfgs-b")
    assert outer_legacy_rep.maxiter == 900
    assert outer_legacy_rep.scipy_maxiter == 900
    assert outer_legacy_rep.method == "scipy-l-bfgs-b"

    inner_rep = replace(inner, gtol=2e-6)
    assert inner_rep.gtol == pytest.approx(2e-6)
    assert inner_rep.optimizer_inner_gtol == pytest.approx(2e-6)

    ivp_rep = replace(ivp, max_steps=50000, dt0=0.02)
    assert ivp_rep.max_steps == 50000
    assert ivp_rep.ode_max_steps == 50000
    assert ivp_rep.ode_dt0 == pytest.approx(0.02)

    ivp_default_rep = replace(ivp_rep, max_steps=10000)
    assert ivp_default_rep.max_steps == 10000
    assert ivp_default_rep.ode_max_steps == 10000

    ivp_legacy_rep = replace(ivp_rep, ode_max_steps=30000)
    assert ivp_legacy_rep.max_steps == 30000
    assert ivp_legacy_rep.ode_max_steps == 30000

    # Mutating a deep copy must never mutate the source config instance.
    outer_copy = deepcopy(outer)
    outer_copy.gtol = 1e-6
    assert outer.gtol == pytest.approx(5e-5)


def test_caller_configs_and_bounds_isolated_across_models():
    """Caller-supplied configs and ExtremeBoundsConfig must be deep-copied at __init__."""
    caller_scipy_opts = {"maxcor": 15}
    caller_outer = OuterOptimizerConfig(method="L-BFGS-B", gtol=1e-2, scipy_options=caller_scipy_opts)
    caller_inner = InnerOptimizerConfig(gtol=1e-4, maxiter=60)
    caller_ivp = IVPSolverConfig(atol=1e-6, rtol=1e-6)
    caller_bounds = ExtremeBoundsConfig(omega2_extreme_lower_clip=1e-4)

    # Initialize two independent models from the exact same caller config instances
    m1 = _build_bolus_model(
        outer_optimizer_config=caller_outer,
        inner_optimizer_config=caller_inner,
        ivp_solver_config=caller_ivp,
        extreme_bounds=caller_bounds,
    )
    m2 = _build_bolus_model(
        outer_optimizer_config=caller_outer,
        inner_optimizer_config=caller_inner,
        ivp_solver_config=caller_ivp,
        extreme_bounds=caller_bounds,
    )

    # Verify CompartmentalModel owns isolated deep copies rather than caller references
    assert m1.outer_optimizer_config is not caller_outer
    assert m1.inner_optimizer_config is not caller_inner
    assert m1.ivp_solver_config is not caller_ivp
    assert m1.extreme_bounds_config is not caller_bounds

    # Mutate every config object and nested options dict on model 1
    m1.outer_optimizer_config.gtol = 1e-5
    m1.outer_optimizer_config.scipy_options["maxcor"] = 99
    m1.inner_optimizer_config.gtol = 1e-6
    m1.ivp_solver_config.atol = 1e-9
    m1.extreme_bounds_config.omega2_extreme_lower_clip = 5e-3

    # Caller objects, caller dicts, and sibling model 2 must remain completely untouched
    assert caller_outer.gtol == pytest.approx(1e-2)
    assert caller_scipy_opts["maxcor"] == 15
    assert m2.optimizer_outer_gtol == pytest.approx(1e-2)
    assert m2.optimizer_inner_gtol == pytest.approx(1e-4)
    assert m2.ode_solver_atol == pytest.approx(1e-6)
    assert m2.extreme_bounds_config.omega2_extreme_lower_clip == pytest.approx(1e-4)


def test_live_outer_and_inner_config_propagation_and_solver_dispatch():
    """Mutating or reassigning outer/inner configs live-updates properties, callbacks, and fit2 dispatch."""
    model = _build_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(method="scipy-trust-constr", gtol=1e-2, maxiter=50),
        inner_optimizer_config=InnerOptimizerConfig(gtol=5e-4, maxiter=40),
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )

    # Subtest 1: Direct mutation of outer_optimizer_config dynamically updates derived model
    # properties and the live scipy_options view without any manual snapshot syncing.
    model.outer_optimizer_config.gtol = 2e-4
    model.outer_optimizer_config.xtol = 1e-6
    model.outer_optimizer_config.maxiter = 123
    assert model.optimizer_outer_gtol == pytest.approx(2e-4)
    assert model.optimizer_outer_xtol == pytest.approx(1e-6)
    assert model.scipy_maxiter == 123
    assert model.scipy_options["gtol"] == pytest.approx(2e-4)
    assert model.scipy_options["xtol"] == pytest.approx(1e-6)
    assert model.scipy_options["barrier_tol"] == pytest.approx(1e-6)

    # Subtest 2: In-place key mutation on model.scipy_options persists via override storage and
    # flows into the actual SciPy solver wrapper alongside live outer_optimizer_config edits.
    model.scipy_options["maxcor"] = 25
    assert model.scipy_options["maxcor"] == 25
    solver_wrapper, _ = model._build_scipy_solver_and_callback(lambda x: (0.0, (x, {})))
    assert solver_wrapper.options["gtol"] == pytest.approx(2e-4)
    assert solver_wrapper.options["maxcor"] == 25
    assert solver_wrapper.maxiter == 123

    # Subtest 3: Direct mutation of inner_optimizer_config immediately updates inner accessors.
    model.inner_optimizer_config.gtol = 1e-5
    model.inner_optimizer_config.maxiter = 80
    assert model.optimizer_inner_gtol == pytest.approx(1e-5)
    assert model.inner_optimizer_gtol == pytest.approx(1e-5)
    assert model.inner_optimizer_maxiter == 80

    # Subtest 4: Reassigning outer_optimizer_config clears stale SciPy dict overrides, updates
    # backend/method properties automatically, and supports in-place optimistix_options edits.
    model.outer_optimizer_config = OuterOptimizerConfig(
        method="optimistix-bfgs",
        gtol=1e-2,
        maxiter=200,
        outer_optimistix_options={"max_steps": 200},
    )
    assert model.outer_optimizer == "optimistix-bfgs"
    assert model.minimize_method == "bfgs"
    assert "maxcor" not in model.scipy_options
    model.optimistix_options["scale_params_by_grad"] = True
    assert model.optimistix_options["scale_params_by_grad"] is True

    # Subtest 5: End-to-end verification that fit2() dispatches to Optimistix BFGS solely
    # from reassigning model.outer_optimizer_config (without touching model.outer_optimizer).
    times = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    dv_s1 = 5.0 * np.exp(-0.1 * times)
    dv_s2 = 5.0 * np.exp(-0.1 * times)
    dv_s1[0] = np.nan
    dv_s2[0] = np.nan
    df = pd.DataFrame(
        {
            "ID": np.repeat([1, 2], len(times)),
            "TIME": np.tile(times, 2),
            "AMT": np.tile([100.0, 0.0, 0.0, 0.0, 0.0], 2),
            "DV": np.concatenate([dv_s1, dv_s2]),
        }
    )
    model.fit2(df)
    assert model.fit_result_ is not None
    assert "optimistix" in model.fit_result_.fit_method


def test_ivp_config_mutation_rebuilds_controllers_and_invalidates_closures():
    """Mutating or reassigning ivp_solver_config refreshes PIDControllers and invalidates compiled closures."""
    model = _build_bolus_model(
        ivp_solver_config=IVPSolverConfig(ode_solver=diffrax.Kvaerno5(), atol=1e-6, rtol=1e-6),
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-4),
    )
    ctrl_before = model.ode_stepsize_controller
    assert ctrl_before.atol == pytest.approx(1e-6)

    # Seed mock compiled 0th/1st/2nd/3rd-order solver caches to verify invalidation triggers
    model.ivp_solvers_ = [{"cached": True}]
    model.loss_static_kwargs_ = {
        "compiled_2ndorder_augdyn_ivp_solver_novmap_arr": ["cached2"],
        "compiled_3rdorder_augdyn_ivp_solver_novmap_arr": ["cached3"],
        "compositional_solver_configs": [{"cached": True}],
    }

    # Subtest 1: Direct in-place field mutation on ivp_solver_config + freshness guard
    # updates derived properties, rebuilds Diffrax PIDControllers, and clears stale caches.
    model.ivp_solver_config.atol = 1e-9
    model.ivp_solver_config.ode_solver = diffrax.Tsit5()
    model._ensure_stepsize_controllers_fresh()

    assert model.ode_solver_atol == pytest.approx(1e-9)
    assert isinstance(model.ode_solver, diffrax.Tsit5)
    assert model.ode_stepsize_controller.atol == pytest.approx(1e-9)
    assert model.ivp_solvers_ is None
    assert model.loss_static_kwargs_["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"] is None
    assert model.loss_static_kwargs_["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"] is None
    assert model.loss_static_kwargs_["compositional_solver_configs"] is None

    # Subtest 2: Full reassignment via model.ivp_solver_config immediately triggers
    # controller rebuild and closure cache invalidation via the property setter.
    model.ivp_solvers_ = [{"cached_again": True}]
    model.ivp_solver_config = IVPSolverConfig(ode_solver=diffrax.Kvaerno5(), atol=2e-7, rtol=2e-7)
    assert model.ode_stepsize_controller.atol == pytest.approx(2e-7)
    assert model.ivp_solvers_ is None
    assert isinstance(model.ode_solver, diffrax.Kvaerno5)


def test_removed_cascade_floor_clamping_and_phase_isolation():
    """Legacy tol_mode no longer cascades values, floor clamps live gtol, and phase presets isolate."""
    # Subtest 1: Legacy tol_mode emits DeprecationWarning without cascading/overwriting explicit
    # decoupled configs, while noise-floor clamping writes back onto outer_optimizer_config.gtol
    # (and therefore into live scipy_options).
    with pytest.deprecated_call(match="Passing `tol_mode` directly to CompartmentalModel is deprecated"):
        model = _build_bolus_model(
            tol_mode="2",
            outer_optimizer_config=OuterOptimizerConfig(gtol=1e-7),
            inner_optimizer_config=InnerOptimizerConfig(gtol=1e-4),
            ivp_solver_config=IVPSolverConfig(atol=1e-5, rtol=1e-5),
        )

    assert model.ode_solver_atol == pytest.approx(1e-5)
    assert model.optimizer_inner_gtol == pytest.approx(1e-4)
    expected_floor = compute_effective_gradient_floor(
        model.ivp_solver_config,
        model.inner_optimizer_config,
        1e-7,
    )
    assert model.outer_optimizer_config.gtol == pytest.approx(expected_floor)
    assert model.optimizer_outer_gtol == pytest.approx(expected_floor)
    assert model.scipy_options["gtol"] == pytest.approx(expected_floor)

    # Subtest 2: ToleranceConfig(tol_mode="1", ...) passive compatibility still initializes
    # cleanly without resetting explicit outer gtol.
    with pytest.deprecated_call(match="`ToleranceConfig` is deprecated"):
        tc = ToleranceConfig(tol_mode="1", optimizer_outer_gtol=3e-3)
    assert tc.tol_mode == "1"
    assert tc.gtol == pytest.approx(3e-3)

    # Subtest 3: configure_optimization_phase() deep-copies preset configs so mutating the model's
    # active outer_optimizer_config never contaminates shared module preset bundles.
    baseline_preset_gtol = get_phase_presets("asymptotic").outer_optimizer_config.gtol
    model.configure_optimization_phase("asymptotic")
    model.outer_optimizer_config.gtol = 9e-2
    assert get_phase_presets("asymptotic").outer_optimizer_config.gtol == pytest.approx(baseline_preset_gtol)


def test_post_fit_config_tightening_syncs_loss_kwargs_and_restores_cleanly():
    """Verify WP-1C-style post-fit dataclasses.replace tightening refreshes loss_static_kwargs_ and objectives."""
    times = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    dv_s1 = 5.0 * np.exp(-0.1 * times)
    dv_s2 = 5.0 * np.exp(-0.1 * times)
    dv_s1[0] = np.nan
    dv_s2[0] = np.nan
    df = pd.DataFrame(
        {
            "ID": np.repeat([1, 2], len(times)),
            "TIME": np.tile(times, 2),
            "AMT": np.tile([100.0, 0.0, 0.0, 0.0, 0.0], 2),
            "DV": np.concatenate([dv_s1, dv_s2]),
        }
    )

    model = _build_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(method="optimistix-bfgs", gtol=1e-2, maxiter=200, outer_optimistix_options={"max_steps": 200}),
        inner_optimizer_config=InnerOptimizerConfig(gtol=5e-4, maxiter=40),
        ivp_solver_config=IVPSolverConfig(atol=1e-5, rtol=1e-5),
    )
    model.fit2(df)
    assert model.loss_static_kwargs_["optimizer_inner_tol"] == pytest.approx(5e-4)
    assert model.loss_static_kwargs_["inner_optimizer_maxiter"] == 40
    assert model.loss_static_kwargs_["compiled_ivp_solver_novmap_arr"][0].keywords["diffrax_step_ctrl"].atol == pytest.approx(1e-5)

    saved_inner = model.inner_optimizer_config
    saved_ivp = model.ivp_solver_config
    try:
        # Subtest 1: Temporary WP-1C-style tightening via dataclasses.replace() must refresh
        # compiled 0th/1st-order solvers, inner optimizer kwargs, and bypass stale cached fit aux.
        model.inner_optimizer_config = replace(saved_inner, gtol=1e-7, maxiter=120)
        model.ivp_solver_config = replace(saved_ivp, atol=1e-8, rtol=1e-8)

        loss_val, _ = model.evaluate_objective(return_aux=True, use_cached_aux=True)
        assert np.isfinite(float(loss_val))
        assert model.loss_static_kwargs_["optimizer_inner_tol"] == pytest.approx(1e-7)
        assert model.loss_static_kwargs_["inner_optimizer_maxiter"] == 120
        assert model.loss_static_kwargs_["compiled_ivp_solver_novmap_arr"][0].keywords["diffrax_step_ctrl"].atol == pytest.approx(1e-8)
        assert model.loss_static_kwargs_["compiled_augdyn_ivp_solver_novmap_arr"][0].keywords["diffrax_step_ctrl"].atol == pytest.approx(1e-8)

        # Subtest 2: Post-fit Hessian evaluation with estimate_b_i=True runs with the tightened settings.
        hess = model.compute_outer_hessian(estimate_b_i=True)
        assert hess.shape[0] == len(model.fit_result_.x)
    finally:
        model.inner_optimizer_config = saved_inner
        model.ivp_solver_config = saved_ivp

    # Subtest 3: Restoring the original configs in `finally` invalidates tightened closures and
    # restores original loss_static_kwargs_ tolerances on the next evaluation.
    restored_loss = model.evaluate_objective(return_aux=False, use_cached_aux=False)
    assert np.isfinite(restored_loss)
    assert model.loss_static_kwargs_["optimizer_inner_tol"] == pytest.approx(5e-4)
    assert model.loss_static_kwargs_["inner_optimizer_maxiter"] == 40
    assert model.loss_static_kwargs_["compiled_ivp_solver_novmap_arr"][0].keywords["diffrax_step_ctrl"].atol == pytest.approx(1e-5)


def test_post_init_config_setter_dict_coercion_and_mlflow_refresh():
    """Post-__init__ config setters coerce dicts cleanly, reject bad types, and refresh mlflow_logging_spec."""
    model = _build_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(method="scipy-trust-constr", gtol=1e-2),
        inner_optimizer_config=InnerOptimizerConfig(gtol=5e-4, maxiter=50),
        ivp_solver_config=IVPSolverConfig(atol=1e-5, rtol=1e-5),
    )
    # Build mlflow_logging_spec beforehand so we verify setter assignments refresh it live
    df = pd.DataFrame(
        {
            "ID": [1, 1, 2, 2],
            "TIME": [0.0, 1.0, 0.0, 1.0],
            "AMT": [100.0, 0.0, 100.0, 0.0],
            "DV": [np.nan, 4.5, np.nan, 4.6],
        }
    )
    model.fit2(df, perform_fit=False)
    assert model.mlflow_logging_spec["pre_fit_params"]["inner_optimizer_gtol"] == pytest.approx(5e-4)

    # Subtest 1: Assigning plain dicts to all three setters coerces into live dataclass instances
    # without mutating the caller's dict, and keeps MLflow pre_fit_params synchronized.
    caller_outer_dict = {"method": "optimistix-bfgs", "gtol": 1e-4, "maxiter": 333}
    model.outer_optimizer_config = caller_outer_dict
    assert isinstance(model.outer_optimizer_config, OuterOptimizerConfig)
    assert model.outer_optimizer == "optimistix-bfgs"
    assert model.mlflow_logging_spec["pre_fit_params"]["outer_optimizer"] == "optimistix-bfgs"
    assert model.mlflow_logging_spec["pre_fit_params"]["outer_optimizer_maxiter"] == 333

    model.inner_optimizer_config = {"gtol": 1e-6, "maxiter": 90}
    assert isinstance(model.inner_optimizer_config, InnerOptimizerConfig)
    assert model.inner_optimizer_gtol == pytest.approx(1e-6)
    assert model.mlflow_logging_spec["pre_fit_params"]["inner_optimizer_gtol"] == pytest.approx(1e-6)

    model.ivp_solver_config = {"atol": 1e-7, "rtol": 1e-7, "ode_max_steps": 15000}
    assert isinstance(model.ivp_solver_config, IVPSolverConfig)
    assert model.ode_max_steps == 15000
    assert model.mlflow_logging_spec["pre_fit_params"]["ODE_solver_atol"] == pytest.approx(1e-7)

    # Subtest 2: Invalid setter types fail loudly with TypeError
    with pytest.raises(TypeError, match="outer_optimizer_config must be OuterOptimizerConfig or dict"):
        model.outer_optimizer_config = "invalid"  # type: ignore[assignment]
    with pytest.raises(TypeError, match="inner_optimizer_config must be InnerOptimizerConfig or dict"):
        model.inner_optimizer_config = 123  # type: ignore[assignment]
    with pytest.raises(TypeError, match="ivp_solver_config must be IVPSolverConfig or dict"):
        model.ivp_solver_config = [1, 2, 3]  # type: ignore[assignment]
