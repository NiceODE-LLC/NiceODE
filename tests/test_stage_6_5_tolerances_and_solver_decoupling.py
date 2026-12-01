"""Test Suite for Stage 6.5: Tolerance Stack Rework, Backend Translation, and IVP Decoupling.

Verification Gate:
1. Translation Parity: ToleranceConfig produces valid, non-empty options for trust-constr, L-BFGS-B, and BFGS.
2. Matched Precision Invariant: CompartmentalModel maintains ode_solver_atol == augdyn_ode_solver_atol.
3. Coordinated Presets Invariant: configure_optimization_phase updates IVP and optimizer tolerances in unison.
4. Noise Floor Clamping: Setting outer gtol below ODE noise floor triggers UserWarning and clamps effective_gtol.
5. Log-Scale Relative Step Callback: Halts trust-constr when log-scale parameters plateau below relative_step_tol.
6. Dual Optimizer Parity: Parameter estimation on 1-compartment model matches between trust-constr and L-BFGS-B.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Optional
import warnings
import numpy as np
import pandas as pd
import pytest

from niceode.diffeqs import OneCompartmentBolus_CL
from niceode.tolerances import (
    IVPSolverConfig,
    InnerOptimizerConfig,
    LogScaleRelativeStepCallback,
    ODESolverConfig,
    OptimizerConfig,
    OptimizerTolConfig,
    OptimizerTolsConfig,
    OuterOptimizerConfig,
    PhasePresetBundle,
    PUBLICATION_INNER_OPTIMIZER_CONFIG,
    PUBLICATION_IVP_SOLVER_CONFIG,
    PUBLICATION_ODE_SOLVER_CONFIG,
    PUBLICATION_OPTIMIZER_CONFIG,
    PUBLICATION_OPTIMIZER_TOL_CONFIG,
    PUBLICATION_OUTER_OPTIMIZER_CONFIG,
    PUBLICATION_TOLERANCE_CONFIG,
    HYPERGRADIENT_PHASE_BUNDLE,
    HYPERGRADIENT_IVP_SOLVER_CONFIG,
    HYPERGRADIENT_OUTER_OPTIMIZER_CONFIG,
    HYPERGRADIENT_INNER_OPTIMIZER_CONFIG,
    ToleranceConfig,
    check_coupling_floor,
    compute_bilevel_fd_perturbation_scale,
    compute_effective_gradient_floor,
    get_phase_presets,
    make_adjoint_seminorm,
    make_componentwise_tolerances,
    make_block_partitioned_norm,
    make_hierarchical_order_norm,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ObjectiveFunctionColumn,
    PopulationCoefficient,
)


def _build_simple_bolus_model(
    outer_optimizer: Optional[str] = None,
    **kwargs,
) -> CompartmentalModel:
    """Helper to build a lightweight 1-compartment IV bolus model for verification."""
    if (
        outer_optimizer is None
        and "outer_optimizer_config" not in kwargs
        and "optimizer_tol_config" not in kwargs
        and "tolerance_config" not in kwargs
        and "optimizer_config" not in kwargs
        and "optimization_phase" not in kwargs
    ):
        kwargs["outer_optimizer_config"] = OuterOptimizerConfig(method="scipy-trust-constr")
    elif outer_optimizer is not None:
        kwargs["outer_optimizer"] = outer_optimizer

    model = CompartmentalModel(
        model_name="test_iv_bolus",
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
    return model


def _generate_synthetic_bolus_data(n_subjects: int = 4, seed: int = 42) -> pd.DataFrame:
    """Generate minimal synthetic PK bolus data for fast dual-optimizer parameter parity."""
    np.random.seed(seed)
    records = []
    times = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    true_cl = 2.5
    true_v = 25.0
    true_sigma = 0.2

    for subj_id in range(1, n_subjects + 1):
        eta_cl = np.random.normal(0, 0.15)
        eta_v = np.random.normal(0, 0.1)
        cl_i = true_cl * np.exp(eta_cl)
        v_i = true_v * np.exp(eta_v)
        dose = 100.0

        for t in times:
            conc = (dose / v_i) * np.exp(-(cl_i / v_i) * t)
            noisy_conc = max(0.01, conc + np.random.normal(0, true_sigma))
            records.append({
                "ID": subj_id,
                "TIME": t,
                "DV": noisy_conc,
                "AMT": dose if t == 0.0 else 0.0,
            })
    return pd.DataFrame(records)


# ==============================================================================
# Gate Criterion 1: Translation Parity & Legacy Synchronization
# ==============================================================================


def test_tolerance_config_translation_parity():
    """Verify that OptimizerTolConfig compiles declaratively to trust-constr, L-BFGS-B, and BFGS."""
    tc = OptimizerTolConfig(
        relative_step_tol=1e-3,
        linear_step_tol=1e-5,
        gradient_tol=1e-2,
        function_tol=1e-8,
        exploration_radius=0.1,
    )

    # 1. trust-constr
    tc_opts = tc.to_trust_constr_options()
    assert isinstance(tc_opts, dict) and len(tc_opts) > 0
    assert tc_opts["gtol"] == 1e-2
    assert tc_opts["xtol"] == 1e-5
    assert tc_opts["initial_tr_radius"] == 0.1
    assert tc_opts["verbose"] == 2

    # 2. L-BFGS-B
    lbfgs_opts = tc.to_lbfgsb_options()
    assert isinstance(lbfgs_opts, dict) and len(lbfgs_opts) > 0
    assert lbfgs_opts["gtol"] == 1e-3  # 0.1 * gradient_tol
    assert "pgtol" not in lbfgs_opts
    assert lbfgs_opts["ftol"] == 1e-8
    assert lbfgs_opts["maxcor"] == 10
    assert lbfgs_opts["maxls"] == 30

    # 3. BFGS
    bfgs_opts = tc.to_bfgs_options()
    assert isinstance(bfgs_opts, dict) and len(bfgs_opts) > 0
    assert bfgs_opts["gtol"] == 1e-2
    assert bfgs_opts["norm"] == float("inf")

    # 4. to_scipy_options dispatch
    assert tc.to_scipy_options("scipy-trust-constr") == tc_opts
    assert tc.to_scipy_options("trust-constr") == tc_opts
    assert tc.to_scipy_options("scipy-l-bfgs-b") == lbfgs_opts
    assert tc.to_scipy_options("l-bfgs-b") == lbfgs_opts
    assert tc.to_scipy_options("scipy-bfgs") == bfgs_opts

    # 5. OptimizerTolsConfig and OuterOptimizerConfig aliases
    assert OptimizerTolsConfig is OptimizerTolConfig
    assert OuterOptimizerConfig is OptimizerTolConfig
    assert OptimizerConfig is OptimizerTolConfig

    # 6. Backward compatibility synchronization
    tc_leg = OuterOptimizerConfig(
        optimizer_outer_gtol=5e-3,
        optimizer_outer_xtol=2e-6,
        initial_tr_radius=0.25,
    )
    assert tc_leg.gradient_tol == 5e-3
    assert tc_leg.linear_step_tol == 2e-6
    assert tc_leg.exploration_radius == 0.25
    assert tc_leg.gtol == 5e-3
    assert tc_leg.xtol == 2e-6
    assert tc_leg.initial_tr_radius == 0.25

    # 7. ToleranceConfig deprecation warning on direct instantiation
    with pytest.deprecated_call(match="`ToleranceConfig` is deprecated"):
        tc_dep = ToleranceConfig(gradient_tol=1e-2)
    assert isinstance(tc_dep, OuterOptimizerConfig)
    assert tc_dep.gradient_tol == 1e-2

    # 8. ODESolverConfig deprecation warning on direct instantiation
    with pytest.deprecated_call(match="`ODESolverConfig` is deprecated"):
        ode_dep = ODESolverConfig(atol=1e-5, rtol=1e-5)
    assert isinstance(ode_dep, IVPSolverConfig)
    assert ode_dep.atol == 1e-5


# ==============================================================================
# Gate Criterion 2: Matched Precision Invariant (No 0.5x Heuristic)
# ==============================================================================


def test_matched_precision_invariant():
    """Verify ode_solver_atol == augdyn_ode_solver_atol across CompartmentalModel initialization."""
    # 1. Default initialization
    model_default = _build_simple_bolus_model()
    assert model_default.ode_solver_atol == model_default.augdyn_ode_solver_atol
    assert model_default.ode_solver_rtol == model_default.augdyn_ode_solver_rtol

    # 2. Explicit OptimizerTolConfig (legacy API with deprecation warning)
    with pytest.deprecated_call():
        tc = OptimizerTolConfig(
            ode_solver_atol=1e-5,
            ode_solver_rtol=1e-5,
            augdyn_ode_solver_atol=1e-5,
            augdyn_ode_solver_rtol=1e-5,
        )
        model_tc = _build_simple_bolus_model(optimizer_tol_config=tc)
    assert model_tc.ode_solver_atol == 1e-5
    assert model_tc.augdyn_ode_solver_atol == 1e-5
    assert model_tc.ode_solver_atol == model_tc.augdyn_ode_solver_atol

    # 3. Explicit IVPSolverConfig
    ivp_cfg = IVPSolverConfig(atol=1e-6, rtol=1e-6)
    model_ivp = _build_simple_bolus_model(ivp_solver_config=ivp_cfg)
    assert model_ivp.ode_solver_atol == 1e-6
    assert model_ivp.augdyn_ode_solver_atol == 1e-6
    assert model_ivp.ode_solver_atol == model_ivp.augdyn_ode_solver_atol

    # 4. Tol mode cascade (asserting removal of 0.5x heuristic; legacy tol_mode deprecated)
    with pytest.deprecated_call():
        model_mode1 = _build_simple_bolus_model(tol_mode="1")
    assert model_mode1.ode_solver_atol == model_mode1.augdyn_ode_solver_atol
    assert model_mode1.ode_solver_rtol == model_mode1.augdyn_ode_solver_rtol


# ==============================================================================
# Gate Criterion 3: Coordinated Multi-Phase Presets Invariant & Inner Optimizer Control
# ==============================================================================


def test_coordinated_presets_invariant():
    """Verify multi-phase presets adjust IVP tolerances and optimizer tolerances in unison."""
    # 1. Inspect all presets via PhasePresetBundle and 3-tuple unpacking
    for phase in ("exploratory", "standard", "asymptotic", "verification", "hypergradient", "ard", "meta-learning"):
        preset = get_phase_presets(phase)
        assert isinstance(preset, PhasePresetBundle)
        assert isinstance(preset.ivp_config, IVPSolverConfig)
        assert isinstance(preset.optimizer_tol_config, OptimizerTolConfig)
        assert isinstance(preset.inner_optimizer_config, InnerOptimizerConfig)
        assert float(preset.inner_optimizer_config) == preset.inner_optimizer_config.gtol
        assert preset.tolerance_config is preset.optimizer_tol_config
        assert preset.inner_gtol == preset.inner_optimizer_config.gtol

        # Tuple unpacking test
        ivp_cfg, tol_cfg, inner_opt_cfg = preset
        assert ivp_cfg.atol <= 0.1 * float(inner_opt_cfg), f"Coupling floor failed for phase {phase}"
        assert check_coupling_floor(ivp_cfg.atol, inner_opt_cfg) is True

    # 2. Test configure_optimization_phase on model without warnings
    model = _build_simple_bolus_model()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model.configure_optimization_phase("exploratory")
        assert len(recorded) == 0, f"Expected 0 warnings, got: {[str(w.message) for w in recorded]}"

    assert model.ode_solver_atol == 1e-4
    assert model.augdyn_ode_solver_atol == 1e-4
    assert model.inner_optimizer_gtol == 2e-3
    assert model.optimizer_inner_gtol == 2e-3
    assert model.optimizer_outer_gtol == 2e-2
    assert model.inner_optimizer_config.maxiter == 200

    # Verify PIDControllers updated
    assert model.ode_stepsize_controller.atol == 1e-4
    assert model.augdyn_ode_stepsize_controller.atol == 1e-4

    # 3. Asymptotic phase
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model.configure_optimization_phase("asymptotic")
        assert len(recorded) == 0

    assert model.ode_solver_atol == 1e-9
    assert model.augdyn_ode_solver_atol == 1e-9
    assert model.inner_optimizer_gtol == 1e-5
    assert model.optimizer_outer_gtol == 1e-3
    assert model.inner_optimizer_config.maxiter == 200

    # 4. Verification phase
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model.configure_optimization_phase("verification")
        assert len(recorded) == 0

    assert model.ode_solver_atol == 1e-12
    assert model.augdyn_ode_solver_atol == 1e-12
    assert model.inner_optimizer_gtol == 1e-5
    assert model.optimizer_outer_gtol == 1e-4
    assert model.inner_optimizer_config.maxiter == 200

    # 5. Hypergradient / ARD phase
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model.configure_optimization_phase("hypergradient")
        assert len(recorded) == 0

    assert model.ode_solver_atol == 1e-7
    assert model.augdyn_ode_solver_atol == 1e-7
    assert model.inner_optimizer_gtol == 1e-6
    assert model.optimizer_outer_gtol == 1e-5
    assert model.optimizer_outer_xtol == 1e-8
    assert model.inner_optimizer_config.maxiter == 200
    assert model.outer_optimizer == "scipy-l-bfgs-b"
    assert model.scipy_maxiter == 3000
    assert model.ode_stepsize_controller.atol == 1e-7

    # 6. Model initialization directly with optimization_phase="hypergradient"
    model_hyper = _build_simple_bolus_model(optimization_phase="hypergradient")
    assert model_hyper.ode_solver_atol == 1e-7
    assert model_hyper.augdyn_ode_solver_atol == 1e-7
    assert model_hyper.inner_optimizer_gtol == 1e-6
    assert model_hyper.optimizer_outer_gtol == 1e-5
    assert model_hyper.optimizer_outer_xtol == 1e-8
    assert model_hyper.outer_optimizer == "scipy-l-bfgs-b"

    # 7. Model initialization directly with optimization_phase="exploratory"
    model_direct = _build_simple_bolus_model(optimization_phase="exploratory")
    assert model_direct.ode_solver_atol == 1e-4
    assert model_direct.augdyn_ode_solver_atol == 1e-4
    assert model_direct.inner_optimizer_gtol == 2e-3
    assert model_direct.optimizer_outer_gtol == 2e-2

    # 6. Explicit InnerOptimizerConfig control (coupled IVP tol avoids floor warning)
    inner_cfg = InnerOptimizerConfig(gtol=1e-4, maxiter=80)
    model_inner = _build_simple_bolus_model(
        inner_optimizer_config=inner_cfg,
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )
    assert model_inner.inner_optimizer_gtol == 1e-4
    assert model_inner.inner_optimizer_maxiter == 80

    # 7. Explicit inner_optimizer_gtol / inner_optimizer_maxiter kwargs
    model_inner_kw = _build_simple_bolus_model(inner_optimizer_gtol=3e-4, inner_optimizer_maxiter=65)
    assert model_inner_kw.inner_optimizer_gtol == 3e-4
    assert model_inner_kw.inner_optimizer_maxiter == 65

    # 8. Deprecation warning for passing tolerance_config directly
    with pytest.deprecated_call(match="`tolerance_config` is deprecated"):
        _build_simple_bolus_model(tolerance_config=OptimizerTolConfig(gradient_tol=1e-2))

    # 9. Deprecation warning for passing optimizer_inner_gtol directly
    with pytest.deprecated_call(match="Passing `optimizer_inner_gtol` directly to CompartmentalModel is deprecated"):
        _build_simple_bolus_model(
            optimizer_inner_gtol=1e-4,
            ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
        )

    # 10. Legacy tol_mode deprecation warning directs to optimization_phase
    with pytest.deprecated_call(match="Passing `tol_mode` directly to CompartmentalModel is deprecated; use `optimization_phase`"):
        _build_simple_bolus_model(tol_mode="1")


def test_hypergradient_phase_preset_and_ard_tolerances():
    """Verify hypergradient preset configurations, constants, and ARD tolerance alignment."""
    # 1. Verify bundle constants
    assert HYPERGRADIENT_PHASE_BUNDLE.ivp_solver_config.atol == 1e-7
    assert HYPERGRADIENT_PHASE_BUNDLE.ivp_solver_config.rtol == 1e-7
    assert HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config.method == "scipy-l-bfgs-b"
    assert HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config.gtol == 1e-5
    assert HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config.xtol == 1e-8
    assert HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config.ftol == 1e-10
    assert HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config.relative_step_tol == 1e-4
    assert HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config.maxiter == 3000
    assert HYPERGRADIENT_PHASE_BUNDLE.inner_optimizer_config.gtol == 1e-6
    assert HYPERGRADIENT_PHASE_BUNDLE.inner_optimizer_config.maxiter == 200

    assert HYPERGRADIENT_IVP_SOLVER_CONFIG is HYPERGRADIENT_PHASE_BUNDLE.ivp_solver_config
    assert HYPERGRADIENT_OUTER_OPTIMIZER_CONFIG is HYPERGRADIENT_PHASE_BUNDLE.outer_optimizer_config
    assert HYPERGRADIENT_INNER_OPTIMIZER_CONFIG is HYPERGRADIENT_PHASE_BUNDLE.inner_optimizer_config

    # 2. Verify aliases: "ard" and "meta-learning" produce identical presets
    preset_ard = get_phase_presets("ard")
    preset_meta = get_phase_presets("meta-learning")
    assert preset_ard.ivp_solver_config.atol == 1e-7
    assert preset_meta.outer_optimizer_config.gtol == 1e-5

    # 3. Verify coupling floor invariant holds
    assert check_coupling_floor(HYPERGRADIENT_IVP_SOLVER_CONFIG.atol, HYPERGRADIENT_INNER_OPTIMIZER_CONFIG) is True
    # 1e-7 <= 0.1 * 1e-5 = 1e-6 (10x safety factor)
    assert HYPERGRADIENT_IVP_SOLVER_CONFIG.atol <= 0.1 * HYPERGRADIENT_INNER_OPTIMIZER_CONFIG.gtol

    # 4. Verify model activation via configure_optimization_phase
    model = _build_simple_bolus_model()
    model.configure_optimization_phase("hypergradient")
    assert model.outer_optimizer == "scipy-l-bfgs-b"
    assert model.minimize_method == "l-bfgs-b"
    assert model.scipy_maxiter == 3000
    assert model.optimizer_outer_gtol == 1e-5
    assert model.optimizer_outer_xtol == 1e-8
    assert model.inner_optimizer_gtol == 1e-6
    assert model.ode_solver_atol == 1e-7
    assert model.ode_solver_rtol == 1e-7
    assert model.augdyn_ode_solver_atol == 1e-7
    assert model.augdyn_ode_solver_rtol == 1e-7

    # 5. Verify L-BFGS-B options compilation
    opts = model.outer_optimizer_config.to_lbfgsb_options()
    assert opts["gtol"] == pytest.approx(1e-6)  # proj_gtol = 0.1 * gtol
    assert opts["ftol"] == pytest.approx(1e-10)
    assert "pgtol" not in opts
    assert "maxiter" not in opts


# ==============================================================================
# Gate Criterion 4: Adjoint Seminorm & Componentwise Tolerances
# ==============================================================================


def test_adjoint_seminorm_and_componentwise_tolerances():
    """Verify make_adjoint_seminorm isolates physical states and make_componentwise_tolerances partitions correctly."""
    import jax.numpy as jnp

    # 1. Adjoint seminorm warning and evaluation: n_phys = 2 in a 6-state augmented vector
    with pytest.warns(UserWarning, match="Adjoint seminorms blind the ODE step controller"):
        seminorm_fn = make_adjoint_seminorm(n_physical_states=2)

    with pytest.warns(UserWarning, match="Adjoint seminorms blind the ODE step controller"):
        _ = IVPSolverConfig(use_adjoint_seminorm=True)

    # State with physical error = [3.0, 4.0], sensitivity error = [100.0, 200.0, 300.0, 400.0]
    err_vec1 = jnp.array([3.0, 4.0, 100.0, 200.0, 300.0, 400.0])
    norm1 = seminorm_fn(err_vec1)
    # Expected RMS on [3.0, 4.0]: sqrt((3^2 + 4^2) / 2) = sqrt(25 / 2) = 3.5355339
    expected_norm = np.sqrt((3.0**2 + 4.0**2) / 2.0)
    assert np.isclose(float(norm1), expected_norm)

    # Perturbing sensitivity states must NOT affect the adjoint seminorm!
    err_vec2 = jnp.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    norm2 = seminorm_fn(err_vec2)
    assert np.isclose(float(norm1), float(norm2))

    # 2. Componentwise tolerances: n_phys = 2, n_sens = 6
    atol_arr, rtol_arr = make_componentwise_tolerances(
        n_physical_states=2,
        n_sensitivity_states=6,
        atol_phys=1e-5,
        atol_sens=2.5e-5,
        rtol_phys=1e-5,
        rtol_sens=2.5e-5,
    )
    assert atol_arr.shape == (8,)
    assert rtol_arr.shape == (8,)
    np.testing.assert_allclose(atol_arr[:2], 1e-5)
    np.testing.assert_allclose(atol_arr[2:], 2.5e-5)
    np.testing.assert_allclose(rtol_arr[:2], 1e-5)
    np.testing.assert_allclose(rtol_arr[2:], 2.5e-5)


def test_block_partitioned_norm_and_vector_compilation():
    """Verify block-partitioned error norm prevents state dimension dilution (plans/componentwise_tolerances_and_block_norm_implementation_details.md)."""
    import jax.numpy as jnp

    # 1. build_tolerance_vectors with custom sensitivity tolerances
    cfg = IVPSolverConfig(atol=1e-5, rtol=1e-5, atol_sens=1e-4, rtol_sens=1e-4)
    atol_vec, rtol_vec = cfg.build_tolerance_vectors(n_phys=2, n_sens=60)
    assert atol_vec.shape == (62,)
    assert rtol_vec.shape == (62,)
    np.testing.assert_allclose(atol_vec[:2], 1e-5)
    np.testing.assert_allclose(atol_vec[2:], 1e-4)
    np.testing.assert_allclose(rtol_vec[:2], 1e-5)
    np.testing.assert_allclose(rtol_vec[2:], 1e-4)

    # 2. Block-partitioned norm factory
    norm_fn = make_block_partitioned_norm(n_physical_states=2)

    # Scenario A: Physical state violation (r_phys = 3.0), sensitivity states quiet (r_sens = 0.1)
    # Global RMS would be sqrt((2 * 9 + 60 * 0.01) / 62) = sqrt(18.6 / 62) = 0.547 <= 1.0 (erroneous accept!)
    r_phys = jnp.full((2,), 3.0)
    r_sens = jnp.full((60,), 0.1)
    err_ratio = jnp.concatenate([r_phys, r_sens])

    global_rms = float(jnp.sqrt(jnp.mean(jnp.square(err_ratio))))
    assert global_rms < 1.0, f"Unweighted global RMS falsely dilutes error to {global_rms} <= 1.0"

    block_err = float(norm_fn(err_ratio))
    assert block_err == 3.0, f"Block norm must detect the 3.0 physical violation, got {block_err}"
    assert block_err > 1.0, "Step must be rejected"

    # Scenario B: Sensitivity state violation (r_sens = 2.5), physical states quiet (r_phys = 0.2)
    r_phys_quiet = jnp.full((2,), 0.2)
    r_sens_violate = jnp.full((60,), 2.5)
    err_ratio_b = jnp.concatenate([r_phys_quiet, r_sens_violate])

    block_err_b = float(norm_fn(err_ratio_b))
    assert np.isclose(block_err_b, 2.5), f"Block norm must detect sensitivity violation, got {block_err_b}"
    assert block_err_b > 1.0, "Step must be rejected on sensitivity violation"

    # Scenario C: Both subspaces pass
    r_both_pass = jnp.concatenate([jnp.full((2,), 0.6), jnp.full((60,), 0.8)])
    block_err_c = float(norm_fn(r_both_pass))
    assert np.isclose(block_err_c, 0.8)
    assert block_err_c <= 1.0, "Step must be accepted when both subspaces pass"

    # Scenario D: PyTree input support (leaves containing tuples or dicts)
    tree_input = (r_phys, r_sens)
    block_err_d = float(norm_fn(tree_input))
    assert block_err_d == 3.0


def test_hierarchical_order_norm_and_cascade_ablation():
    """Verify hierarchical order-partitioned norm, geometric cascade, ablation toggle, and inversion warning."""
    import jax.numpy as jnp

    # 1. 4-tier state dimensions: 2 primal, 12 order 1, 42 order 2, 256 order 3 (total 312)
    order_dims = [2, 12, 42, 256]

    # A. Controlled Ablation Toggle: enable_ivp_tol_cascade=False (Default)
    # All states must receive identical primal base tolerances, but slice bounds partition by order
    cfg_ablation = IVPSolverConfig(atol=1e-5, rtol=1e-5, enable_ivp_tol_cascade=False)
    atol_abl, rtol_abl, slices_abl = cfg_ablation.build_hierarchical_tolerance_vectors(order_dims)
    assert atol_abl.shape == (312,)
    assert len(slices_abl) == 4
    assert slices_abl == [(0, 2), (2, 14), (14, 56), (56, 312)]
    np.testing.assert_allclose(atol_abl, 1e-5)
    np.testing.assert_allclose(rtol_abl, 1e-5)

    # B. Active Geometric Cascade: enable_ivp_tol_cascade=True (c = 3.0)
    cfg_cascade = IVPSolverConfig(atol=1e-5, rtol=1e-5, inter_order_relaxation_factor=3.0, enable_ivp_tol_cascade=True)
    atol_cas, rtol_cas, slices_cas = cfg_cascade.build_hierarchical_tolerance_vectors(order_dims)
    np.testing.assert_allclose(atol_cas[slices_cas[0][0]:slices_cas[0][1]], 1e-5)       # k=0: 1.0e-5
    np.testing.assert_allclose(atol_cas[slices_cas[1][0]:slices_cas[1][1]], 3e-5)       # k=1: 3.0e-5
    np.testing.assert_allclose(atol_cas[slices_cas[2][0]:slices_cas[2][1]], 9e-5)       # k=2: 9.0e-5
    np.testing.assert_allclose(atol_cas[slices_cas[3][0]:slices_cas[3][1]], 2.7e-4)     # k=3: 2.7e-4

    # C. Inversion Warning: looser primal tolerance triggers UserWarning
    with pytest.warns(UserWarning, match="Primal physical tolerance .* is looser than higher-order"):
        cfg_inverted = IVPSolverConfig(order_atols=[1e-3, 1e-5, 1e-5])
        cfg_inverted.build_hierarchical_tolerance_vectors([2, 12, 42])

    # 2. Hierarchical Order-Partitioned Norm Factory
    order_norm_fn = make_hierarchical_order_norm(slices_abl)

    # Scenario A: Intra-block dilution proof from plans/componentwise_tolerances_and_block_norm_implementation_details.md §3.2
    # Order 1 (Jacobian) has 300% error (r_1 = 3.0), while orders 0, 2, 3 are quiet (r = 0.1)
    # Naive lumped norm over all 310 sensitivity states gives sqrt((12*9 + 298*0.01)/310) = 0.598 <= 1.0 (false accept!)
    r_0 = jnp.full((2,), 0.1)
    r_1 = jnp.full((12,), 3.0)
    r_2 = jnp.full((42,), 0.1)
    r_3 = jnp.full((256,), 0.1)
    err_vec = jnp.concatenate([r_0, r_1, r_2, r_3])

    lumped_sens_err = float(jnp.sqrt(jnp.mean(jnp.square(err_vec[2:]))))
    assert lumped_sens_err < 1.0, f"Naive lumped sensitivity norm falsely accepts error with {lumped_sens_err} <= 1.0"

    hier_err = float(order_norm_fn(err_vec))
    assert hier_err == 3.0, f"Hierarchical order norm must detect order 1 violation, got {hier_err}"
    assert hier_err > 1.0, "Step must be rejected on order 1 gradient violation"

    # Scenario B: Isolated Order 2 violation (r_2 = 2.5), orders 0, 1, 3 quiet (r = 0.2)
    err_vec_b = jnp.concatenate([
        jnp.full((2,), 0.2),
        jnp.full((12,), 0.2),
        jnp.full((42,), 2.5),
        jnp.full((256,), 0.2),
    ])
    assert float(order_norm_fn(err_vec_b)) == 2.5, "Must detect order 2 curvature violation"

    # Scenario C: All orders pass
    err_vec_pass = jnp.concatenate([
        jnp.full((2,), 0.5),
        jnp.full((12,), 0.7),
        jnp.full((42,), 0.9),
        jnp.full((256,), 0.8),
    ])
    assert np.isclose(float(order_norm_fn(err_vec_pass)), 0.9)
    assert float(order_norm_fn(err_vec_pass)) <= 1.0


# ==============================================================================
# Gate Criterion 4: Dynamic Noise Floor Clamping & Coupling Warning
# ==============================================================================


def test_noise_floor_clamping_and_coupling_warning():
    """Verify noise floor clamping and coupling floor warning triggers."""
    ivp_cfg = IVPSolverConfig(atol=2.5e-5, rtol=2.5e-5)
    # ODE noise floor = 10 * (2.5e-5 + 2.5e-5) = 5e-4

    # 1. compute_effective_gradient_floor with target above noise floor -> unchanged
    eff_gtol = compute_effective_gradient_floor(ivp_cfg, inner_gtol=5e-4, target_gtol=1e-2)
    assert eff_gtol == 1e-2

    # 2. compute_effective_gradient_floor with target below noise floor -> clamped with warning
    with pytest.warns(UserWarning, match="propagated ODE truncation noise floor"):
        clamped_gtol = compute_effective_gradient_floor(ivp_cfg, inner_gtol=5e-4, target_gtol=1e-5)
    assert np.isclose(clamped_gtol, 5e-4)

    # 3. Coupling floor warning: atol > 0.1 * inner_gtol
    with pytest.warns(UserWarning, match="Coupling floor violation"):
        valid = check_coupling_floor(atol_ode=1e-4, inner_gtol=5e-4)
    assert valid is False


# ==============================================================================
# Gate Criterion 5: Log-Scale Relative Step Callback
# ==============================================================================


def test_log_scale_relative_step_callback():
    """Verify LogScaleRelativeStepCallback isolates log parameters, respects gradient_floor, and requests termination."""
    # Suppose parameters are [theta_cl, theta_v, beta_cov1, beta_cov2]
    # Log indices are [0, 1], linear ARD indices are [2, 3]
    cb = LogScaleRelativeStepCallback(
        log_param_indices=[0, 1],
        relative_step_tol=1e-3,
        gradient_floor=1e-2,
        min_iterations=1,
    )

    # Iteration 1: initial point
    assert cb([0.0, 0.0, 1.0, 1.0], state=SimpleNamespace(optimality=1.0)) is False
    assert cb.termination_requested is False

    # Iteration 2: log params move significantly (> 1e-3)
    assert cb([0.05, 0.02, 0.5, 0.5], state=SimpleNamespace(optimality=0.5)) is False
    assert cb.termination_requested is False

    # Iteration 3: log params plateau (< 1e-3), but state.optimality > gradient_floor -> must NOT halt!
    assert cb([0.0502, 0.0201, 0.2, 0.2], state=SimpleNamespace(optimality=0.5)) is False
    assert cb.termination_requested is False

    # Iteration 4: log params still plateau AND state.optimality <= gradient_floor,
    # even while linear ARD params continue shrinking -> MUST halt!
    terminated = cb([0.05025, 0.02012, 0.05, 0.05], state=SimpleNamespace(optimality=5e-3))
    assert terminated is True
    assert cb.termination_requested is True


def test_log_scale_relative_step_callback_fit2_trust_constr(monkeypatch):
    """Verify fit2(..., method='scipy-trust-constr') wires _get_opt_log_param_indices, LogScaleRelativeStepCallback, and state forwarding."""
    import niceode.utils as utils_mod

    recorded = []
    OrigCB = utils_mod.LogScaleRelativeStepCallback

    class SpyCallback(OrigCB):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = []
            recorded.append(self)

        def __call__(self, xk, *args, state=None, **kwargs):
            out = super().__call__(xk, *args, state=state, **kwargs)
            self.calls.append((np.asarray(xk, dtype=float), state, out))
            return out

    monkeypatch.setattr(utils_mod, "LogScaleRelativeStepCallback", SpyCallback)

    df = _generate_synthetic_bolus_data(n_subjects=4, seed=123)
    model = _build_simple_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(
            method="scipy-trust-constr",
            gtol=1e-4,
            xtol=1e-8,
            relative_step_tol=5e-2,
            maxiter=50,
        ),
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )
    fitted = model.fit2(df, post_fit=False)
    log_indices = model._get_opt_log_param_indices()
    assert len(log_indices) >= 2
    assert len(recorded) == 1
    spy = recorded[0]
    assert list(spy.log_param_indices) == list(log_indices)
    assert spy.relative_step_tol == pytest.approx(5e-2)
    assert len(spy.calls) > 0
    assert any(state is not None and hasattr(state, "optimality") for _, state, _ in spy.calls)
    assert np.isfinite(fitted.fit_result_.fun)


# ==============================================================================
# Gate Criterion 6: Dual Optimizer Parity (trust-constr vs. L-BFGS-B)
# ==============================================================================


def test_dual_optimizer_parity_one_compartment():
    """Verify that trust-constr and L-BFGS-B reach identical parameter and objective estimates."""
    df = _generate_synthetic_bolus_data(n_subjects=4, seed=123)

    # 1. Fit with trust-constr
    model_tc = _build_simple_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(
            method="scipy-trust-constr",
            gtol=1e-2,
            xtol=1e-5,
        ),
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )
    fitted_tc = model_tc.fit2(df, post_fit=False)
    assert fitted_tc.fit_result_.success is True
    params_tc = np.asarray(fitted_tc.fit_result_.x)

    # 2. Fit with L-BFGS-B
    model_lbfgs = _build_simple_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(
            method="scipy-l-bfgs-b",
            gtol=1e-2,
            xtol=1e-5,
        ),
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )
    fitted_lbfgs = model_lbfgs.fit2(df, post_fit=False)
    assert fitted_lbfgs.fit_result_.success is True
    params_lbfgs = np.asarray(fitted_lbfgs.fit_result_.x)

    # 3. Assert parameter estimates and objective value match closely
    np.testing.assert_allclose(
        params_tc,
        params_lbfgs,
        rtol=1e-2,
        atol=1e-2,
        err_msg="Dual optimizer estimates between trust-constr and L-BFGS-B diverged!",
    )
    np.testing.assert_allclose(
        float(fitted_tc.fit_result_.fun),
        float(fitted_lbfgs.fit_result_.fun),
        rtol=1e-3,
        atol=1e-3,
        err_msg="Dual optimizer objectives between trust-constr and L-BFGS-B diverged!",
    )


# ==============================================================================
# Gate Criterion 7: Decoupled Three-Object Configuration & Compatibility Properties
# ==============================================================================


def test_decoupled_three_object_configuration():
    """Verify clean instantiation with IVPSolverConfig, OuterOptimizerConfig, and InnerOptimizerConfig."""
    ivp_cfg = IVPSolverConfig(
        atol=1e-6,
        rtol=1e-6,
        ode_dt0=0.05,
        ode_max_steps=20000,
    )
    outer_cfg = OuterOptimizerConfig(
        method="trust-constr",
        gtol=1e-3,
        xtol=1e-7,
        maxiter=1500,
    )
    inner_cfg = InnerOptimizerConfig(
        gtol=1e-4,
        maxiter=75,
        method="lbfgsb",
    )

    # 1. Clean primary instantiation
    model = _build_simple_bolus_model(
        ivp_solver_config=ivp_cfg,
        outer_optimizer_config=outer_cfg,
        inner_optimizer_config=inner_cfg,
    )

    # Verify primary attributes
    assert model.ivp_solver_config.atol == 1e-6
    assert model.ivp_solver_config.rtol == 1e-6
    assert model.ivp_solver_config.ode_dt0 == 0.05
    assert model.ivp_solver_config.ode_max_steps == 20000

    assert model.outer_optimizer_config.gtol == 1e-3
    assert model.outer_optimizer_config.xtol == 1e-7
    assert model.outer_optimizer_config.maxiter == 1500
    assert model.outer_optimizer_config.method == "scipy-trust-constr"
    assert model.outer_optimizer_config.algorithm == "trust-constr"
    assert model.outer_optimizer_config.minimize_method == "trust-constr"

    assert model.inner_optimizer_config.gtol == 1e-4
    assert model.inner_optimizer_config.maxiter == 75

    # Verify backward compatibility properties
    assert model.ode_solver_config is model.ivp_solver_config
    assert model.optimizer_tol_config is model.outer_optimizer_config
    assert model.tolerance_config is model.outer_optimizer_config
    assert model.optimizer_config is model.outer_optimizer_config
    assert model.inner_optimizer_gtol == 1e-4
    assert model.optimizer_inner_gtol == 1e-4
    assert model.inner_optimizer_maxiter == 75

    # 2. Legacy kwargs instantiation issues appropriate deprecation warnings
    with pytest.deprecated_call(match="`tolerance_config` is deprecated"):
        model_leg = _build_simple_bolus_model(
            tolerance_config=ToleranceConfig(gradient_tol=1e-2),
        )
    assert model_leg.outer_optimizer_config.gtol == 1e-2


def test_conflict_detection_and_accumulator_validation():
    """Verify that conflicting parameter specifications across legacy and modern APIs raise descriptive ValueError."""
    from niceode.utils import _collect_and_validate_parameter

    # 1. Direct unit test of _collect_and_validate_parameter with agreeing values
    val = _collect_and_validate_parameter(
        "gtol",
        [("source_a", 1e-4), ("source_b", 1e-4)],
        "outer_optimizer_config=OuterOptimizerConfig(gtol=...)",
    )
    assert val == 1e-4

    # 2. Direct unit test of _collect_and_validate_parameter with conflicting values
    with pytest.raises(ValueError, match="Conflicting configuration values provided for `gtol`"):
        _collect_and_validate_parameter(
            "gtol",
            [("outer_optimizer_config.gtol", 1e-2), ("optimizer_outer_gtol", 1e-4)],
            "outer_optimizer_config=OuterOptimizerConfig(gtol=...)",
        )

    # 3. Model instantiation with conflicting inner optimizer tolerances
    with pytest.raises(ValueError, match="Conflicting configuration values provided for `inner_gtol`"):
        _build_simple_bolus_model(
            inner_optimizer_config=InnerOptimizerConfig(gtol=1e-3),
            inner_optimizer_gtol=1e-5,
        )

    # 4. Model instantiation with conflicting outer optimizer tolerances
    with pytest.raises(ValueError, match="Conflicting configuration values provided for `gtol`"):
        _build_simple_bolus_model(
            outer_optimizer_config=OuterOptimizerConfig(gtol=1e-2),
            optimizer_outer_gtol=1e-4,
        )

    # 5. Model instantiation with conflicting IVP solver tolerances
    with pytest.raises(ValueError, match="Conflicting configuration values provided for `ode_solver_atol`"):
        _build_simple_bolus_model(
            ivp_solver_config=IVPSolverConfig(atol=1e-6),
            ode_solver_atol=1e-3,
        )


# ==============================================================================
# Gate Criterion 8: Hierarchical Order Norms, Adjoint Seminorms & Controller Wiring
# ==============================================================================


def test_stepsize_controller_norms_and_cache_invalidation():
    """Verify hierarchical order norms, adjoint seminorms, Diffrax integration, and cache invalidation."""
    import diffrax
    import jax
    import jax.numpy as jnp

    # 1. make_adjoint_seminorm with n_physical_states=None on multi-leaf tuple (y, adj)
    seminorm_tuple = make_adjoint_seminorm(n_physical_states=None)
    val_tuple = seminorm_tuple((jnp.array([3.0, 4.0]), jnp.array([1000.0, 2000.0])))
    expected_y_rms = jnp.sqrt(jnp.mean(jnp.array([9.0, 16.0])))
    np.testing.assert_allclose(float(val_tuple), float(expected_y_rms), rtol=1e-6)

    # 1b. make_adjoint_seminorm with explicit n_physical_states on flat vector
    seminorm_flat = make_adjoint_seminorm(n_physical_states=2)
    val_flat = seminorm_flat(jnp.array([3.0, 4.0, 1000.0, 2000.0]))
    np.testing.assert_allclose(float(val_flat), float(expected_y_rms), rtol=1e-6)

    # 2. make_hierarchical_order_norm on 3-leaf local variational tuple (y, Phi, Psi) with leaf_orders=(0, 1, 1)
    # leaf_weights divide each order's RMS error ratio: w_k < 1 tightens, w_k > 1 relaxes.
    norm_tight = make_hierarchical_order_norm(leaf_weights=(1.0, 0.25), leaf_orders=(0, 1, 1))
    val_tight = norm_tight((jnp.array([1.0]), jnp.array([2.0]), jnp.array([2.0])))
    np.testing.assert_allclose(float(val_tight), 8.0, rtol=1e-6)

    norm_relaxed = make_hierarchical_order_norm(leaf_weights=(1.0, 10.0), leaf_orders=(0, 1, 1))
    val_relaxed = norm_relaxed((jnp.array([1.0]), jnp.array([2.0]), jnp.array([2.0])))
    np.testing.assert_allclose(float(val_relaxed), 1.0, rtol=1e-6)

    # 3. Non-proportional order_atols / order_rtols builds HierarchicalPIDController and runs diffrax.diffeqsolve
    cfg_hier = IVPSolverConfig(
        atol=1e-5,
        rtol=1e-5,
        order_atols=(1e-5, 1e-4, 1e-3),
        order_rtols=(1e-5, 3e-5, 9e-5),
        enable_ivp_tol_cascade=True,
        use_order_partitioned_norm=True,
    )
    ctrl_2 = cfg_hier.build_stepsize_controller(order=2)
    term = diffrax.ODETerm(
        lambda t, y, args: (-0.5 * y[0], -0.5 * y[1] - y[0], -0.5 * y[2] - 2.0 * y[1])
    )
    sol = jax.jit(
        lambda y0: diffrax.diffeqsolve(
            term,
            diffrax.Tsit5(),
            t0=0.0,
            t1=2.0,
            dt0=0.1,
            y0=y0,
            stepsize_controller=ctrl_2,
        )
    )((jnp.array([10.0]), jnp.array([0.0]), jnp.array([0.0])))
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in sol.ys)

    # 4. CompartmentalModel wires all 5 controllers and configure_optimization_phase invalidates cached solvers
    model = _build_simple_bolus_model(
        ivp_solver_config=IVPSolverConfig(
            atol=1e-6,
            rtol=1e-6,
            use_order_partitioned_norm=True,
            enable_ivp_tol_cascade=True,
            use_adjoint_seminorm=True,
        )
    )
    for attr in (
        "ode_stepsize_controller",
        "augdyn_ode_stepsize_controller",
        "augdyn_local_ode_stepsize_controller",
        "augdyn_2ndorder_ode_stepsize_controller",
        "augdyn_3rdorder_ode_stepsize_controller",
    ):
        assert hasattr(model, attr)
        assert getattr(model, attr) is not None

    # Populate ivp_solvers_ via a minimal fit2, then switch optimization phase
    df = _generate_synthetic_bolus_data(n_subjects=3, seed=7)
    model_short = _build_simple_bolus_model(
        outer_optimizer_config=OuterOptimizerConfig(method="scipy-trust-constr", maxiter=2),
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )
    model_short.fit2(df, post_fit=False)
    assert len(model_short.ivp_solvers_) > 0
    old_ctrl = model_short.ode_stepsize_controller

    model_short.configure_optimization_phase("hypergradient")
    assert model_short.ivp_solvers_ is None
    assert model_short.ode_stepsize_controller is not old_ctrl
    assert model_short.ivp_solver_config.atol == HYPERGRADIENT_IVP_SOLVER_CONFIG.atol


# ==============================================================================
# Gate Criterion 9: Bilevel FD Perturbation Scale Helper
# ==============================================================================


def test_compute_bilevel_fd_perturbation_scale():
    """Verify compute_bilevel_fd_perturbation_scale enforces floor, scales coarse gtol, and accepts configs."""
    # 1. Tight configs hit the 0.05 floor
    assert compute_bilevel_fd_perturbation_scale(1e-8) == pytest.approx(0.05)
    assert compute_bilevel_fd_perturbation_scale(InnerOptimizerConfig(gtol=1e-6)) == pytest.approx(0.05)
    assert compute_bilevel_fd_perturbation_scale(OuterOptimizerConfig(gtol=1e-6)) == pytest.approx(0.05)

    # 2. Coarse gtol scales strictly above 0.05 floor
    coarse_float = compute_bilevel_fd_perturbation_scale(1e-1)
    coarse_cfg = compute_bilevel_fd_perturbation_scale(OuterOptimizerConfig(gtol=1e-1))
    assert coarse_float > 0.05
    assert coarse_cfg == pytest.approx(coarse_float)

    # 3. param_norm guard increases perturbation scale for tiny/large param_norm? Check monotonicity w.r.t small param_norm
    assert compute_bilevel_fd_perturbation_scale(1e-2, param_norm=1e-2) >= 0.05


# ==============================================================================
# Gate Criterion 10: Meta-Learning Phase Guard & Optimistix Guard
# ==============================================================================


def test_fit_empirical_bayes_hypergradient_phase_and_optimistix_guard():
    """Verify fit_empirical_bayes enforces hypergradient warnings cleanly and rejects optimistix backends."""
    rng = np.random.default_rng(99)
    df = _generate_synthetic_bolus_data(n_subjects=4, seed=99)
    # Add standardized dummy covariate so ARD/meta-learning runs on a 1-compartment model
    sub_cov = {sid: float(rng.normal(0.0, 1.0)) for sid in df["ID"].unique()}
    df["WT_Z"] = df["ID"].map(sub_cov)

    def _build_cov_model(**extra_kwargs):
        dep_vars = {
            "cl": [
                ObjectiveFunctionColumn(
                    "cl",
                    "WT_Z",
                    model_method="linear",
                    optimization_init_val=0.0,
                )
            ]
        }
        return CompartmentalModel(
            model_name="test_eb_guard",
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
            dep_vars=dep_vars,
            model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
            log_to_mlflow=False,
            verbose=False,
            **extra_kwargs,
        )

    # 1. Optimistix backend raises explicit NotImplementedError in warm-started inner fit
    model_optx = _build_cov_model(
        outer_optimizer_config=OuterOptimizerConfig(method="optimistix-lbfgs", gtol=1e-5),
        ivp_solver_config=IVPSolverConfig(atol=1e-7, rtol=1e-7),
    )
    with pytest.raises(NotImplementedError, match="optimistix"):
        model_optx.fit_empirical_bayes(df, max_em_iters=1, run_post_fit=False, log_to_mlflow=False)

    # 2. Coarse gtol (> 1e-4) triggers UserWarning unless optimization_phase='hypergradient'
    model_coarse = _build_cov_model(
        outer_optimizer_config=OuterOptimizerConfig(method="scipy-trust-constr", gtol=1e-2, maxiter=10),
        ivp_solver_config=IVPSolverConfig(atol=1e-6, rtol=1e-6),
    )
    with pytest.warns(UserWarning, match="hypergradient"):
        res_coarse = model_coarse.fit_empirical_bayes(
            df, max_em_iters=1, run_post_fit=False, log_to_mlflow=False
        )
    assert isinstance(res_coarse, dict)

    # 3. optimization_phase='hypergradient' reconfigures cleanly without emitting the coarse gtol warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_hg = model_coarse.fit_empirical_bayes(
            df,
            optimization_phase="hypergradient",
            max_em_iters=1,
            run_post_fit=False,
            log_to_mlflow=False,
        )
    assert isinstance(res_hg, dict)
    coarse_msgs = [str(w.message) for w in caught if "1e-4" in str(w.message)]
    assert coarse_msgs == []


def test_ivp_solver_config_solver_type_dispatch():
    """Verify IVPSolverConfig resolves solver_type to the matching Diffrax solver class (Gate SC-1)."""
    import diffrax

    cfg_default = IVPSolverConfig()
    assert cfg_default.ode_solver is diffrax.Kvaerno5
    assert cfg_default.augdyn_ode_solver is diffrax.Kvaerno5

    cfg_tsit5 = IVPSolverConfig(solver_type="tsit5")
    assert cfg_tsit5.ode_solver is diffrax.Tsit5
    assert cfg_tsit5.augdyn_ode_solver is diffrax.Tsit5

    cfg_dopri5 = IVPSolverConfig(solver_type="dopri5")
    assert cfg_dopri5.ode_solver is diffrax.Dopri5
    assert cfg_dopri5.augdyn_ode_solver is diffrax.Dopri5

    cfg_kvaerno3 = IVPSolverConfig(solver_type="kvaerno3")
    assert cfg_kvaerno3.ode_solver is diffrax.Kvaerno3
    assert cfg_kvaerno3.augdyn_ode_solver is diffrax.Kvaerno3

    # Explicit ode_solver overrides solver_type without mutating augdyn_ode_solver default resolution
    cfg_override = IVPSolverConfig(solver_type="tsit5", ode_solver=diffrax.Dopri5)
    assert cfg_override.ode_solver is diffrax.Dopri5
    assert cfg_override.augdyn_ode_solver is diffrax.Tsit5

    with pytest.raises(ValueError, match="Unsupported IVPSolverConfig solver_type"):
        IVPSolverConfig(solver_type="nonexistent_solver")



