from __future__ import annotations

import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

jax.config.update("jax_enable_x64", True)

from niceode import SensitivityOrderSpec
from niceode.diffeqs import OneCompartmentAbsorption
from niceode.jax_utils import (
    _jittable_param_unpack,
    extract_3rdorder_sensitivity_jet_batch,
    extract_anchored_fd_3rdorder_sensitivity_jet_batch,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    IVPSolverConfig,
    InnerOptimizerConfig,
    ObjectiveFunctionColumn,
    OuterOptimizerConfig,
    PopulationCoefficient,
)


def _build_iov_df(n_subjects: int = 2) -> pd.DataFrame:
    """Construct a compact 2-subject, 2-occasion synthetic 1-comp PK dataset."""
    rows = []
    for subjid in range(1, n_subjects + 1):
        for occ_idx, occ in enumerate([1, 2]):
            t0 = occ_idx * 24.0
            wt = 70.0 + 5.0 * occ_idx + 3.0 * (subjid - 1)
            for tau in [0.0, 1.0, 2.0, 4.0, 8.0]:
                ka, cl, vd = 1.5, 3.0 * (wt / 70.0), 30.0
                ke = cl / vd
                conc = (300.0 / vd) * (ka / (ka - ke)) * (np.exp(-ke * tau) - np.exp(-ka * tau))
                rows.append(
                    {
                        "ID": subjid,
                        "OCC": occ,
                        "TIME": t0 + tau,
                        "DV": np.nan if tau == 0.0 else float(conc),
                        "AMT": 300.0 if tau == 0.0 else 0.0,
                        "IC_0": 0.0,
                        "WT": (wt - 70.0) / 10.0,
                    }
                )
    return pd.DataFrame(rows)


def _build_single_occ_df() -> pd.DataFrame:
    """Construct a compact 2-subject single-occasion 1-comp PK dataset."""
    df = _build_iov_df(n_subjects=2)
    return df[df["OCC"] == 1].drop(columns=["OCC"]).reset_index(drop=True)


def _make_iov_model(
    exact_focei: bool = False,
    true_laplace: bool = False,
    compositional_jet_mode: str = "analytic",
    include_cov: bool = False,
    outer_optimizer: str = "scipy-trust-constr",
) -> CompartmentalModel:
    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.1,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=30.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.2,
        ),
    ]
    dep_vars = None
    if include_cov:
        dep_vars = {
            "cl": [
                ObjectiveFunctionColumn(
                    coeff_name="cl_wt",
                    column_name="WT",
                    optimization_init_val=0.1,
                    fix_param_value=False,
                )
            ]
        }
    return CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        dep_vars=dep_vars,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8, atol_sens=1e-8, rtol_sens=1e-8),
        inner_optimizer_config=InnerOptimizerConfig(gtol=1e-8),
        outer_optimizer_config=OuterOptimizerConfig(method=outer_optimizer, maxiter=2),
        exact_focei=exact_focei,
        true_laplace=true_laplace,
        compositional_jet_mode=compositional_jet_mode,
        log_to_mlflow=False,
    )


@pytest.mark.parametrize(
    ("exact_focei", "true_laplace", "jet_mode", "exp_obj", "exp_req_ord", "exp_comp_ord"),
    [
        (False, False, "analytic", "safe_focei", 1, 1),
        (True, False, "analytic", "exact_focei", 2, 2),
        (True, False, "anchored_fd", "exact_focei", 2, 1),
        (True, True, "analytic", "true_laplace", 3, 3),
        (True, True, "anchored_fd", "true_laplace", 3, 2),
    ],
)
def test_sensitivity_order_spec_matrix_and_closure_skipping(
    exact_focei: bool,
    true_laplace: bool,
    jet_mode: str,
    exp_obj: str,
    exp_req_ord: int,
    exp_comp_ord: int,
):
    """Verify SensitivityOrderSpec accurately resolves orders, skips unused closures, and updates MLflow spec."""
    df = _build_iov_df()
    model = _make_iov_model(
        exact_focei=exact_focei,
        true_laplace=true_laplace,
        compositional_jet_mode=jet_mode,
    )
    # Pre-fit spec exists immediately after __init__
    assert isinstance(model.sensitivity_order_spec_, SensitivityOrderSpec)

    model.fit2(df, perform_fit=False, log_to_mlflow=False)
    spec = model.sensitivity_order_spec_
    opt = spec.optimization_spec

    assert opt.objective_type == exp_obj
    assert opt.required_tensor_order == exp_req_ord
    assert opt.compiled_ode_order == exp_comp_ord
    assert opt.jet_eval_mode == ("analytic" if exp_obj == "safe_focei" else jet_mode)
    assert opt.is_compositional_iov is True
    assert opt.p_dims == (5,)  # n_y=2 + n_p=3

    kw = model.loss_static_kwargs_
    assert isinstance(kw["compositional_solver_configs"], list) and len(kw["compositional_solver_configs"]) == 1
    cfg = kw["compositional_solver_configs"][0]

    if exp_obj == "safe_focei":
        assert kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"] is None
        assert kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"] is None
        assert cfg["comp_2nd_ode_func"] is None
        assert cfg["comp_3rd_ode_func"] is None
    elif not true_laplace:
        assert kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"] is None
        assert cfg["comp_3rd_ode_func"] is None
        if jet_mode == "anchored_fd":
            assert cfg["comp_2nd_ode_func"] is None
        else:
            assert cfg["comp_2nd_ode_func"] is not None
    else:
        if jet_mode == "anchored_fd":
            assert cfg["comp_2nd_ode_func"] is not None
            assert cfg["comp_3rd_ode_func"] is None
            s3_kw = kw["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0].keywords
            assert s3_kw["comp_3rd_ode_func"] is None
            assert s3_kw["aug_ode_func"] is None

    mlf_spec = model.mlflow_logging_spec
    assert mlf_spec["pre_fit_params"]["opt_objective_type"] == exp_obj
    assert mlf_spec["pre_fit_params"]["opt_compiled_ode_order"] == exp_comp_ord
    solver_cfg_json = json.loads(mlf_spec["pre_fit_artifacts"]["solver_configs.json"])
    assert solver_cfg_json["sensitivity_order_spec"]["optimization_spec"]["compiled_ode_order"] == exp_comp_ord


def test_wp1a_post_fit_jet_mode_decoupling_and_g4_fd_param_scale():
    """Verify post-fit Hessian methods decouple from compositional_jet_mode='anchored_fd' and forward fd_param_scale."""
    df = _build_iov_df()
    model = _make_iov_model(
        exact_focei=True,
        true_laplace=False,
        compositional_jet_mode="anchored_fd",
    )
    model.fit2(df, perform_fit=False, log_to_mlflow=False)

    kw = model.loss_static_kwargs_
    assert kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0].keywords["jet_mode"] == "anchored_fd"

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    b_zero = jnp.zeros((2, dyn["omega2"].shape[0]), dtype=jnp.float64)

    # 1. analytic_3rd must force jet_mode="analytic" in solver_3rd even though estimation used "anchored_fd"
    H_analytic = model.compute_outer_hessian(
        params=x0,
        b_i=b_zero,
        hessian_method="analytic_3rd",
    )
    assert model.sensitivity_order_spec_.ci_spec.ci_solver_jet_mode == "analytic"
    assert model.loss_static_kwargs_["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0].keywords["jet_mode"] == "analytic"

    # 2. hybrid_tangent_fd must force jet_mode="analytic" in solver_2nd (never FD-over-FD)
    H_method_b = model.compute_outer_hessian(
        params=x0,
        b_i=b_zero,
        hessian_method="hybrid_tangent_fd",
    )
    assert model.sensitivity_order_spec_.ci_spec.ci_solver_jet_mode == "analytic"
    assert model.loss_static_kwargs_["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0].keywords["jet_mode"] == "analytic"
    # Estimation solver cache remains preserved by mode
    assert "_2ndorder_by_jet_mode" in model.ivp_solvers_[0]
    assert "anchored_fd" in model.ivp_solvers_[0]["_2ndorder_by_jet_mode"]

    # 3. hybrid_ode_fd across both fd_param_scale='log' and 'true' via compositional_solver_configs (G4)
    H_method_a_log = model.compute_outer_hessian(
        params=x0,
        b_i=b_zero,
        hessian_method="hybrid_ode_fd",
        fd_param_scale="log",
    )
    H_method_a_true = model.compute_outer_hessian(
        params=x0,
        b_i=b_zero,
        hessian_method="hybrid_ode_fd",
        fd_param_scale="true",
    )

    np.testing.assert_allclose(H_method_b, H_analytic, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(H_method_a_log, H_analytic, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(H_method_a_true, H_analytic, rtol=5e-4, atol=5e-4)


def test_wp1a_g4_no_keywords_lookup_and_fd_param_scale_jet_parity():
    """Verify extract_anchored_fd_3rdorder_sensitivity_jet_batch uses compositional_solver_configs without .keywords."""
    df = _build_iov_df()
    model = _make_iov_model(exact_focei=True, compositional_jet_mode="analytic")
    model.fit2(df, perform_fit=False, log_to_mlflow=False)
    model._ensure_3rdorder_solvers_compiled(jet_mode="analytic")

    x0 = jnp.asarray(model.init_opt_params_jax_, dtype=jnp.float64)
    dyn = _jittable_param_unpack(x0, **model.unpacker_static_kwargs_)
    b_zero = jnp.zeros((2, dyn["omega2"].shape[0]), dtype=jnp.float64)
    # Shape (n_subj, n_ode, n_p) matching compute_analytic_outer_hessian when covariates are time-invariant
    subj_coeff_3d = jnp.broadcast_to(dyn["pop_coeff"][None, None, :], (2, 1, dyn["pop_coeff"].shape[0]))

    jet_analytic = extract_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff_3d,
        loss_static_kwargs=model.loss_static_kwargs_,
    )

    # Wrap compiled_2ndorder solver in a plain lambda that has NO .keywords attribute
    kw_no_partial_kw = dict(model.loss_static_kwargs_)
    orig_2nd = kw_no_partial_kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0]
    kw_no_partial_kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"] = [lambda *a, **k: orig_2nd(*a, **k)]

    jet_fd_log = extract_anchored_fd_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff_3d,
        loss_static_kwargs=kw_no_partial_kw,
        fd_eps=1e-5,
        fd_param_scale="log",
    )
    jet_fd_true = extract_anchored_fd_3rdorder_sensitivity_jet_batch(
        b_i=b_zero,
        subject_coeff_w_fe=subj_coeff_3d,
        loss_static_kwargs=kw_no_partial_kw,
        fd_eps=1e-5,
        fd_param_scale="true",
    )

    for key in ["T_conc_wrt_eta_masked", "T_conc_wrt_eta_eta_theta_masked", "T_conc_wrt_theta_masked"]:
        np.testing.assert_allclose(jet_fd_log[key][0], jet_analytic[key][0], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(jet_fd_true[key][0], jet_analytic[key][0], rtol=5e-4, atol=5e-4)


def test_wp1a_validation_warnings():
    """Verify informative warnings for inactive anchored_fd, Laplace surrogate Hessian, Safe FOCE-I mismatch, N3>250, and optimistix."""
    df_iov = _build_iov_df()
    df_single = _build_single_occ_df()

    # 1. anchored_fd inactive on Safe FOCE-I
    m_safe_fd = _make_iov_model(exact_focei=False, true_laplace=False, compositional_jet_mode="anchored_fd")
    with pytest.warns(UserWarning, match="anchored_fd.*has no effect"):
        m_safe_fd.fit2(df_iov, perform_fit=False, log_to_mlflow=False)

    # 2. Safe FOCE-I + analytic Exact Hessian mismatch warning
    with pytest.warns(UserWarning, match="Safe FOCE-I.*Detached-gradient truncation"):
        m_safe_fd.compute_outer_hessian(hessian_method="hybrid_tangent_fd")

    # 3. WP-5A: anchored_fd IS now active on non-IOV Exact FOCE-I and True Laplace (skips higher-order aug ODE)
    m_single_fd = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.2),
            PopulationCoefficient("vd", optimization_init_val=30.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.2),
        ],
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        ivp_solver_config=IVPSolverConfig(atol=1e-8, rtol=1e-8, atol_sens=1e-8, rtol_sens=1e-8),
        exact_focei=True,
        compositional_jet_mode="anchored_fd",
        compositional_fd_eps=1e-4,
        log_to_mlflow=False,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m_single_fd.fit2(df_single, perform_fit=False, log_to_mlflow=False)
    assert not any("is_comp_iov=False" in str(w.message) for w in rec)
    assert m_single_fd.sensitivity_order_spec_.optimization_spec.jet_eval_mode == "anchored_fd"
    assert m_single_fd.sensitivity_order_spec_.optimization_spec.compiled_ode_order == 1
    s2_kw = m_single_fd.loss_static_kwargs_["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0].keywords
    assert s2_kw["aug_ode_func"] is None
    assert s2_kw["aug_1st_ode_func"] is not None

    # 4. true_laplace=True + hessian_source="analytic" surrogate warning
    m_lap = _make_iov_model(exact_focei=True, true_laplace=True, compositional_jet_mode="analytic")
    m_lap.fit2(df_iov, perform_fit=False, log_to_mlflow=False)
    with pytest.warns(UserWarning, match="true_laplace=True.*hessian_source='fd_exactJ'"):
        m_lap.compute_outer_hessian(hessian_method="hybrid_ode_fd")

    # 5. optimistix mixed-geometry LogScaleRelativeStepCallback parity warning
    m_optx = _make_iov_model(
        exact_focei=False,
        include_cov=True,
        outer_optimizer="optimistix-lbfgs",
    )
    with pytest.warns(UserWarning, match="LogScaleRelativeStepCallback"):
        m_optx.fit2(df_iov, perform_fit=False, log_to_mlflow=False)

    # 6. Large N_3 > 250 state-dimension warning
    dims = CompartmentalModel._compute_aug_state_dims(n_y=2, p_dim=10, max_order=3)
    assert dims[3] == 572 > 250
    big_map = {f"p{i}": i for i in range(8)}
    m_lap.loss_static_kwargs_["ode_t0_vals"] = [jnp.zeros((2, 2, 2))]  # keep n_y=2
    m_lap.loss_static_kwargs_["ode_coeffs_idx_map"] = big_map  # n_p=8 => n_tilde_p = 10 => N3 = 572
    m_lap.ode_coeffs_idx_map_ = big_map
    m_lap._emitted_sensitivity_warnings_ = set()
    with pytest.warns(UserWarning, match="N_3=572"):
        m_lap._resolve_sensitivity_order_spec(
            hessian_source="analytic",
            hessian_method="analytic_3rd",
            emit_warnings=True,
            context="outer_hessian",
        )


@pytest.mark.parametrize("is_multi_occ", [False, True])
@pytest.mark.parametrize("true_laplace", [False, True])
def test_wp5a_non_iov_anchored_fd_loss_grad_and_postfit_parity(is_multi_occ: bool, true_laplace: bool):
    """Verify non-IOV anchored_fd matches monolithic analytic Exact FOCE-I and True Laplace objectives & gradients."""
    df = _build_iov_df(n_subjects=2) if is_multi_occ else _build_single_occ_df()
    # Add small realistic noise so b_i* != 0 at offset evaluation point
    rng = np.random.default_rng(123)
    obs_mask = df["DV"].notna()
    df.loc[obs_mask, "DV"] = df.loc[obs_mask, "DV"].to_numpy() * (1.0 + 0.05 * rng.standard_normal(int(obs_mask.sum())))

    def _build(jet_mode: str) -> CompartmentalModel:
        return CompartmentalModel(
            pk_model_class=OneCompartmentAbsorption,
            groupby_col="ID",
            occasion_col="OCC" if is_multi_occ else None,
            time_col="TIME",
            dep_var_cols="DV",
            dose_col="AMT",
            ode_t0_cols=["IC_0", "AMT"],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
                PopulationCoefficient(
                    "cl",
                    optimization_init_val=3.0,
                    subject_level_intercept=True,
                    subject_level_intercept_sd_init_val=0.2,
                ),
                PopulationCoefficient(
                    "vd",
                    optimization_init_val=30.0,
                    subject_level_intercept=True,
                    subject_level_intercept_sd_init_val=0.2,
                ),
            ],
            model_error_sigma=AdditiveError(optimization_init_val=0.3),
            ivp_solver_config=IVPSolverConfig(atol=1e-10, rtol=1e-10, atol_sens=1e-10, rtol_sens=1e-10),
            inner_optimizer_config=InnerOptimizerConfig(gtol=1e-11),
            exact_focei=True,
            true_laplace=true_laplace,
            compositional_jet_mode=jet_mode,
            compositional_fd_eps=1e-4,
            log_to_mlflow=False,
        )

    m_an = _build("analytic")
    m_fd = _build("anchored_fd")
    m_an.fit2(df, perform_fit=False, log_to_mlflow=False)
    m_fd.fit2(df, perform_fit=False, log_to_mlflow=False)

    opt_fd = m_fd.sensitivity_order_spec_.optimization_spec
    assert opt_fd.is_compositional_iov is False
    assert opt_fd.jet_eval_mode == "anchored_fd"
    assert opt_fd.compiled_ode_order == (2 if true_laplace else 1)

    if true_laplace:
        s3_kw = m_fd.loss_static_kwargs_["compiled_3rdorder_augdyn_ivp_solver_novmap_arr"][0].keywords
        assert s3_kw["aug_ode_func"] is None
        assert s3_kw["aug_2nd_ode_func"] is not None
    else:
        s2_kw = m_fd.loss_static_kwargs_["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"][0].keywords
        assert s2_kw["aug_ode_func"] is None
        assert s2_kw["aug_1st_ode_func"] is not None

    x_eval = np.asarray(m_an.init_opt_params_jax_, dtype=np.float64) + 0.12
    (val_an, _), grad_an = jax.jit(m_an._jax_obj_and_grad_)(x_eval)
    (val_fd, _), grad_fd = jax.jit(m_fd._jax_obj_and_grad_)(x_eval)

    np.testing.assert_allclose(float(val_fd), float(val_an), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(grad_fd), np.asarray(grad_an), rtol=2e-4, atol=2e-4)

    # Post-fit outer Hessian must decouple to analytic mode cleanly even after anchored_fd estimation
    H_an = m_an.compute_outer_hessian(params=x_eval, estimate_b_i=True, hessian_method="analytic_3rd")
    H_fd_post = m_fd.compute_outer_hessian(params=x_eval, estimate_b_i=True, hessian_method="analytic_3rd")
    assert m_fd.sensitivity_order_spec_.ci_spec.ci_solver_jet_mode == "analytic"
    np.testing.assert_allclose(np.asarray(H_fd_post), np.asarray(H_an), rtol=1e-6, atol=1e-6)

