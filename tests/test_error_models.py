import numpy as np
import jax
import jax.numpy as jnp
import pytest

from niceode.jax_utils import (
    propagate_sigma2_additive,
    propagate_sigma2_proportional,
    propagate_sigma2_combined,
    dR_df_additive,
    dR_df_proportional,
    dR_df_combined,
    dR_dsigma2_add_additive,
    dR_dsigma2_add_proportional,
    dR_dsigma2_add_combined,
    dR_dsigma_prop_additive,
    dR_dsigma_prop_proportional,
    dR_dsigma_prop_combined,
    d2R_df2_additive,
    d2R_df2_proportional,
    d2R_df2_combined,
    d2R_df_dsigma2_add_additive,
    d2R_df_dsigma2_add_proportional,
    d2R_df_dsigma2_add_combined,
    d2R_df_dsigma_prop_additive,
    d2R_df_dsigma_prop_proportional,
    d2R_df_dsigma_prop_combined,
    d3R_df3_additive,
    d3R_df3_proportional,
    d3R_df3_combined,
    d3R_df2_dsigma2_add_additive,
    d3R_df2_dsigma2_add_proportional,
    d3R_df2_dsigma2_add_combined,
    d3R_df2_dsigma_prop_additive,
    d3R_df2_dsigma_prop_proportional,
    d3R_df2_dsigma_prop_combined,
    d3R_df_dsigma_prop2_additive,
    d3R_df_dsigma_prop2_proportional,
    d3R_df_dsigma_prop2_combined,
    d2R_dsigma_prop2_additive,
    d2R_dsigma_prop2_proportional,
    d2R_dsigma_prop2_combined,
    get_error_model_functions,
    ERROR_MODEL_REGISTRY,
    estimate_b_i_vmapped_focei_ift,
    estimate_foce_curvature_penalty_chol,
    ensure_log_coeffs_are_safe,
)
from niceode.utils import (
    CompartmentalModel,
    AdditiveError,
    ProportionalError,
    PopulationCoefficient,
    OptimizerConfig,
)
from niceode.diffeqs import OneCompartmentAbsorption
from tests.regression.helpers import load_theoph_dataset


def test_analytical_derivatives_vs_autodiff():
    """Verify that analytical error model derivatives match exact JAX automatic differentiation."""
    pred_y = jnp.array([0.5, 1.2, 5.0, 10.0])
    s2_add = 0.25
    s_prop = 0.15

    # 1. Additive Model
    # dR/df
    def add_wrt_y(y):
        return jnp.sum(propagate_sigma2_additive(y, s2_add, s_prop))
    ad_dR_df = jax.grad(add_wrt_y)(pred_y)
    an_dR_df = dR_df_additive(pred_y, s2_add, s_prop)
    np.testing.assert_allclose(an_dR_df, ad_dR_df, atol=1e-12)
    np.testing.assert_allclose(an_dR_df, 0.0, atol=1e-12)

    # dR/ds2_add
    def add_wrt_s2(s2):
        return jnp.sum(propagate_sigma2_additive(pred_y, s2, s_prop))
    ad_dR_ds2 = jax.grad(add_wrt_s2)(s2_add)
    an_dR_ds2 = dR_dsigma2_add_additive(pred_y, s2_add, s_prop)
    assert np.isclose(an_dR_ds2 * len(pred_y), float(ad_dR_ds2))

    # dR/ds_prop
    an_dR_dsp = dR_dsigma_prop_additive(pred_y, s2_add, s_prop)
    assert an_dR_dsp == 0.0

    # 2. Proportional Model
    # dR/df
    def prop_wrt_y(y):
        return jnp.sum(propagate_sigma2_proportional(y, s2_add, s_prop))
    ad_dR_df_prop = jax.grad(prop_wrt_y)(pred_y)
    an_dR_df_prop = dR_df_proportional(pred_y, s2_add, s_prop)
    np.testing.assert_allclose(an_dR_df_prop, ad_dR_df_prop, atol=1e-10)

    # dR/ds_prop
    def prop_wrt_sp(sp):
        return propagate_sigma2_proportional(pred_y, s2_add, sp)
    ad_dR_dsp_prop = jax.jacobian(prop_wrt_sp)(s_prop)
    an_dR_dsp_prop = dR_dsigma_prop_proportional(pred_y, s2_add, s_prop)
    np.testing.assert_allclose(an_dR_dsp_prop, ad_dR_dsp_prop, atol=1e-10)

    # dR/ds2_add
    an_dR_ds2_prop = dR_dsigma2_add_proportional(pred_y, s2_add, s_prop)
    assert an_dR_ds2_prop == 0.0

    # 3. Combined Model
    # dR/df
    def comb_wrt_y(y):
        return jnp.sum(propagate_sigma2_combined(y, s2_add, s_prop))
    ad_dR_df_comb = jax.grad(comb_wrt_y)(pred_y)
    an_dR_df_comb = dR_df_combined(pred_y, s2_add, s_prop)
    np.testing.assert_allclose(an_dR_df_comb, ad_dR_df_comb, atol=1e-10)

    # dR/ds2_add
    def comb_wrt_s2(s2):
        return jnp.sum(propagate_sigma2_combined(pred_y, s2, s_prop))
    ad_dR_ds2_comb = jax.grad(comb_wrt_s2)(s2_add)
    an_dR_ds2_comb = dR_dsigma2_add_combined(pred_y, s2_add, s_prop)
    assert np.isclose(an_dR_ds2_comb * len(pred_y), float(ad_dR_ds2_comb))

    # dR/ds_prop
    def comb_wrt_sp(sp):
        return propagate_sigma2_combined(pred_y, s2_add, sp)
    ad_dR_dsp_comb = jax.jacobian(comb_wrt_sp)(s_prop)
    an_dR_dsp_comb = dR_dsigma_prop_combined(pred_y, s2_add, s_prop)
    np.testing.assert_allclose(an_dR_dsp_comb, ad_dR_dsp_comb, atol=1e-10)


def test_second_order_derivatives_vs_autodiff():
    """Verify that 2nd-order analytical error model derivatives match exact JAX automatic differentiation."""
    pred_y = jnp.array([0.5, 1.2, 5.0, 10.0])
    s2_add = 0.25
    s_prop = 0.15

    # 1. Additive Model
    # d2R_df2
    an_d2R_df2_add = d2R_df2_additive(pred_y, s2_add, s_prop)
    ad_d2R_df2_add = jax.jacobian(lambda y: dR_df_additive(y, s2_add, s_prop))(pred_y)
    np.testing.assert_allclose(an_d2R_df2_add, jnp.diag(ad_d2R_df2_add), atol=1e-12)

    # d2R_df_dsigma2_add
    an_d2R_ds2_add = d2R_df_dsigma2_add_additive(pred_y, s2_add, s_prop)
    ad_d2R_ds2_add = jax.jacobian(lambda s2: dR_df_additive(pred_y, s2, s_prop))(s2_add)
    np.testing.assert_allclose(an_d2R_ds2_add, ad_d2R_ds2_add, atol=1e-12)

    # d2R_df_dsigma_prop
    an_d2R_dsp_add = d2R_df_dsigma_prop_additive(pred_y, s2_add, s_prop)
    ad_d2R_dsp_add = jax.jacobian(lambda sp: dR_df_additive(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d2R_dsp_add, ad_d2R_dsp_add, atol=1e-12)

    # 2. Proportional Model
    # d2R_df2: d/dy (dR_df)
    an_d2R_df2_prop = d2R_df2_proportional(pred_y, s2_add, s_prop)
    ad_d2R_df2_prop = jax.jacobian(lambda y: dR_df_proportional(y, s2_add, s_prop))(pred_y)
    np.testing.assert_allclose(an_d2R_df2_prop, jnp.diag(ad_d2R_df2_prop), atol=1e-10)

    # d2R_df_dsigma2_add
    an_d2R_ds2_prop = d2R_df_dsigma2_add_proportional(pred_y, s2_add, s_prop)
    np.testing.assert_allclose(an_d2R_ds2_prop, 0.0, atol=1e-12)

    # d2R_df_dsigma_prop: d/dsp (dR_df) and d/dy (dR_dsigma_prop)
    an_d2R_dsp_prop = d2R_df_dsigma_prop_proportional(pred_y, s2_add, s_prop)
    ad_d2R_dsp_prop_from_df = jax.jacobian(lambda sp: dR_df_proportional(pred_y, s2_add, sp))(s_prop)
    ad_d2R_dsp_prop_from_dsp = jnp.diag(jax.jacobian(lambda y: dR_dsigma_prop_proportional(y, s2_add, s_prop))(pred_y))
    np.testing.assert_allclose(an_d2R_dsp_prop, ad_d2R_dsp_prop_from_df, atol=1e-10)
    np.testing.assert_allclose(an_d2R_dsp_prop, ad_d2R_dsp_prop_from_dsp, atol=1e-10)

    # 3. Combined Model
    # d2R_df2
    an_d2R_df2_comb = d2R_df2_combined(pred_y, s2_add, s_prop)
    ad_d2R_df2_comb = jax.jacobian(lambda y: dR_df_combined(y, s2_add, s_prop))(pred_y)
    np.testing.assert_allclose(an_d2R_df2_comb, jnp.diag(ad_d2R_df2_comb), atol=1e-10)

    # d2R_df_dsigma2_add
    an_d2R_ds2_comb = d2R_df_dsigma2_add_combined(pred_y, s2_add, s_prop)
    ad_d2R_ds2_comb = jax.jacobian(lambda s2: dR_df_combined(pred_y, s2, s_prop))(s2_add)
    np.testing.assert_allclose(an_d2R_ds2_comb, ad_d2R_ds2_comb, atol=1e-12)

    # d2R_df_dsigma_prop
    an_d2R_dsp_comb = d2R_df_dsigma_prop_combined(pred_y, s2_add, s_prop)
    ad_d2R_dsp_comb_from_df = jax.jacobian(lambda sp: dR_df_combined(pred_y, s2_add, sp))(s_prop)
    ad_d2R_dsp_comb_from_dsp = jnp.diag(jax.jacobian(lambda y: dR_dsigma_prop_combined(y, s2_add, s_prop))(pred_y))
    np.testing.assert_allclose(an_d2R_dsp_comb, ad_d2R_dsp_comb_from_df, atol=1e-10)
    np.testing.assert_allclose(an_d2R_dsp_comb, ad_d2R_dsp_comb_from_dsp, atol=1e-10)


def test_third_order_derivatives_vs_autodiff():
    """Verify that 3rd-order analytical error model derivatives match exact JAX automatic differentiation."""
    pred_y = jnp.array([0.5, 1.2, 5.0, 10.0])
    s2_add = 0.25
    s_prop = 0.15

    # 1. Additive Model
    an_d3R_df3_add = d3R_df3_additive(pred_y, s2_add, s_prop)
    ad_d3R_df3_add = jax.jacobian(lambda y: d2R_df2_additive(y, s2_add, s_prop))(pred_y)
    np.testing.assert_allclose(an_d3R_df3_add, jnp.diag(ad_d3R_df3_add), atol=1e-12)

    an_d3R_ds2_add = d3R_df2_dsigma2_add_additive(pred_y, s2_add, s_prop)
    ad_d3R_ds2_add = jax.jacobian(lambda s2: d2R_df2_additive(pred_y, s2, s_prop))(s2_add)
    np.testing.assert_allclose(an_d3R_ds2_add, ad_d3R_ds2_add, atol=1e-12)

    an_d3R_dsp_add = d3R_df2_dsigma_prop_additive(pred_y, s2_add, s_prop)
    ad_d3R_dsp_add = jax.jacobian(lambda sp: d2R_df2_additive(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d3R_dsp_add, ad_d3R_dsp_add, atol=1e-12)

    an_d3R_dsp2_add = d3R_df_dsigma_prop2_additive(pred_y, s2_add, s_prop)
    ad_d3R_dsp2_add = jax.jacobian(lambda sp: d2R_df_dsigma_prop_additive(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d3R_dsp2_add, ad_d3R_dsp2_add, atol=1e-12)

    an_d2R_dsp2_add = d2R_dsigma_prop2_additive(pred_y, s2_add, s_prop)
    ad_d2R_dsp2_add = jax.jacobian(lambda sp: dR_dsigma_prop_additive(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d2R_dsp2_add, ad_d2R_dsp2_add, atol=1e-12)

    # 2. Proportional Model
    an_d3R_df3_prop = d3R_df3_proportional(pred_y, s2_add, s_prop)
    ad_d3R_df3_prop = jax.jacobian(lambda y: d2R_df2_proportional(y, s2_add, s_prop))(pred_y)
    np.testing.assert_allclose(an_d3R_df3_prop, jnp.diag(ad_d3R_df3_prop), atol=1e-12)

    an_d3R_ds2_prop = d3R_df2_dsigma2_add_proportional(pred_y, s2_add, s_prop)
    ad_d3R_ds2_prop = jax.jacobian(lambda s2: d2R_df2_proportional(pred_y, s2, s_prop))(s2_add)
    np.testing.assert_allclose(an_d3R_ds2_prop, ad_d3R_ds2_prop, atol=1e-12)

    an_d3R_dsp_prop = d3R_df2_dsigma_prop_proportional(pred_y, s2_add, s_prop)
    ad_d3R_dsp_prop = jax.jacobian(lambda sp: d2R_df2_proportional(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d3R_dsp_prop, ad_d3R_dsp_prop, atol=1e-10)

    an_d3R_dsp2_prop = d3R_df_dsigma_prop2_proportional(pred_y, s2_add, s_prop)
    ad_d3R_dsp2_prop = jax.jacobian(lambda sp: d2R_df_dsigma_prop_proportional(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d3R_dsp2_prop, ad_d3R_dsp2_prop, atol=1e-10)

    an_d2R_dsp2_prop = d2R_dsigma_prop2_proportional(pred_y, s2_add, s_prop)
    ad_d2R_dsp2_prop = jax.jacobian(lambda sp: dR_dsigma_prop_proportional(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d2R_dsp2_prop, ad_d2R_dsp2_prop, atol=1e-10)

    # 3. Combined Model
    an_d3R_df3_comb = d3R_df3_combined(pred_y, s2_add, s_prop)
    ad_d3R_df3_comb = jax.jacobian(lambda y: d2R_df2_combined(y, s2_add, s_prop))(pred_y)
    np.testing.assert_allclose(an_d3R_df3_comb, jnp.diag(ad_d3R_df3_comb), atol=1e-12)

    an_d3R_ds2_comb = d3R_df2_dsigma2_add_combined(pred_y, s2_add, s_prop)
    ad_d3R_ds2_comb = jax.jacobian(lambda s2: d2R_df2_combined(pred_y, s2, s_prop))(s2_add)
    np.testing.assert_allclose(an_d3R_ds2_comb, ad_d3R_ds2_comb, atol=1e-12)

    an_d3R_dsp_comb = d3R_df2_dsigma_prop_combined(pred_y, s2_add, s_prop)
    ad_d3R_dsp_comb = jax.jacobian(lambda sp: d2R_df2_combined(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d3R_dsp_comb, ad_d3R_dsp_comb, atol=1e-10)

    an_d3R_dsp2_comb = d3R_df_dsigma_prop2_combined(pred_y, s2_add, s_prop)
    ad_d3R_dsp2_comb = jax.jacobian(lambda sp: d2R_df_dsigma_prop_combined(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d3R_dsp2_comb, ad_d3R_dsp2_comb, atol=1e-10)

    an_d2R_dsp2_comb = d2R_dsigma_prop2_combined(pred_y, s2_add, s_prop)
    ad_d2R_dsp2_comb = jax.jacobian(lambda sp: dR_dsigma_prop_combined(pred_y, s2_add, sp))(s_prop)
    np.testing.assert_allclose(an_d2R_dsp2_comb, ad_d2R_dsp2_comb, atol=1e-10)


def test_error_model_registry_and_variance_floor():
    """Verify registry dispatch and variance_floor customization."""
    p_fn, df_fn, ds2_fn, dsp_fn, *d2_fns = get_error_model_functions("proportional", variance_floor=1e-4)
    pred_y = jnp.array([0.0, 1.0])
    s_prop = 0.2
    # At y=0, R should be exactly variance_floor
    r_val = p_fn(pred_y, 0.0, s_prop)
    np.testing.assert_allclose(r_val, [(s_prop * 0.0)**2 + 1e-4, (s_prop * 1.0)**2 + 1e-4])


def test_compartmental_model_error_model_structures():
    """Verify that CompartmentalModel initializes and wires error model closures correctly."""
    # Additive only
    m_add = CompartmentalModel(
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        model_error_sigma_prop=[None],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=30.0),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
    )
    assert m_add.ode_error_models_ == ("additive",)
    assert len(m_add.propagate_sigma2_arr_) == 1

    # Proportional only with custom floor
    m_prop = CompartmentalModel(
        model_error_sigma=[None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2, variance_floor=1e-5)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=30.0),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
    )
    assert m_prop.ode_error_models_ == ("proportional",)
    # Check that floor is applied
    r_zero = m_prop.propagate_sigma2_arr_[0](jnp.array([0.0]), 0.0, 0.2)
    np.testing.assert_allclose(r_zero, [1e-5])

    # Combined error
    m_comb = CompartmentalModel(
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=30.0),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
    )
    assert m_comb.ode_error_models_ == ("combined",)
    assert len(m_comb.propagate_sigma2_arr_) == 1
    assert len(m_comb.d2R_df2_arr_) == 1
    assert len(m_comb.d2R_df_dsigma2_add_arr_) == 1
    assert len(m_comb.d2R_df_dsigma_prop_arr_) == 1


def test_inner_optimum_sigma_vjp_vs_finite_difference():
    """Verify that VJP with respect to sigma matches central finite differences of the re-solved inner optimum.

    Under publication_mode=False, the exact Almquist et al. (2015) cross-derivative
    matches numerical finite differences of the empirical Bayes optimum b_i*(sigma).
    Under publication_mode=True, the historical mixed approximation (term (b) expected,
    term (c) omitted) is preserved for backward compatibility.
    """
    df = load_theoph_dataset().copy()
    df_1subj = df[df["ID"] == 1].copy()

    # 1. Proportional Error Model
    model_prop = CompartmentalModel(
        model_error_sigma=[None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2)],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        publication_mode=False,
    )
    model_prop.fit2(df_1subj, perform_fit=False, log_to_mlflow=False)
    kw = model_prop.loss_static_kwargs_

    def solve_b_i(sp_scalar, pub_mode=False):
        sigma_prop = jnp.array([sp_scalar])
        sigma2_add = jnp.array([0.0])
        omega2 = jnp.array([[0.09]])
        n_subjects = kw["padded_y"][0].shape[0]
        n_eff = kw["pop_coeff_for_J_idx"].shape[0]
        b_i_init = jnp.zeros((n_subjects, n_eff))
        pop_coeff = jnp.array([np.log(1.5), np.log(3.0), np.log(30.0)])
        subj_coeff = pop_coeff[None, None, :]

        b_i, *_ = estimate_b_i_vmapped_focei_ift(
            initial_b_i_batch=b_i_init,
            padded_y_batch=kw["padded_y"],
            ode_t0_vals_batch=kw["ode_t0_vals"],
            time_mask_y_batch=kw["time_mask_y"],
            subject_coeff_w_fe=subj_coeff,
            sigma2_add=sigma2_add,
            sigma_prop=sigma_prop,
            omega2=omega2,
            n_random_effects=n_eff,
            compiled_ivp_solver=kw["compiled_ivp_solver_novmap_arr"],
            compiled_augdyn_ivp_solver=kw["compiled_augdyn_ivp_solver_novmap_arr"],
            compiled_2ndorder_augdyn_ivp_solver=kw["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"],
            pop_coeff_w_bi_idx=kw["pop_coeff_for_J_idx"],
            use_surrogate_neg2ll=kw["use_surrogate_neg2ll"],
            interaction_term_objective=estimate_foce_curvature_penalty_chol,
            optimizer_inner_tol=1e-8,
            use_full_omega=kw["use_full_omega"],
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe,
            log_ode_coeff_extreme_upper_clip_inner=kw["log_ode_coeff_extreme_upper_clip_inner"],
            log_ode_coeff_extreme_lower_clip_inner=kw["log_ode_coeff_extreme_lower_clip_inner"],
            eta_for_log_scale_coeff_upper_clip=kw["eta_for_log_scale_coeff_upper_clip"],
            eta_for_log_scale_coeff_lower_clip=kw["eta_for_log_scale_coeff_lower_clip"],
            subject_idx=kw["subject_idx"],
            use_jax_debug_print=False,
            subject_for_log_idx=0,
            use_additive_sigma=False,
            use_proportional_sigma=True,
            dose_mass_batch=kw["dose_mass"],
            subject_ode_active_status_batch=kw["subject_ode_active_status"],
            reuse_omega_inversion=True,
            next_occ_teval_idx=kw.get("next_occ_teval_idx"),
            subject_occ_active_status_per_ode=kw.get("subject_occ_active_status_per_ode"),
            propagate_sigma2_arr=kw["propagate_sigma2_arr"],
            dR_df_arr=kw["dR_df_arr"],
            dR_dsigma2_add_arr=kw["dR_dsigma2_add_arr"],
            dR_dsigma_prop_arr=kw["dR_dsigma_prop_arr"],
            publication_mode=pub_mode,
            d2R_df2_arr=kw.get("d2R_df2_arr"),
            d2R_df_dsigma2_add_arr=kw.get("d2R_df_dsigma2_add_arr"),
            d2R_df_dsigma_prop_arr=kw.get("d2R_df_dsigma_prop_arr"),
        )
        return b_i[0, 0]

    sp0 = 0.20
    eps = 1e-4
    b_plus = solve_b_i(sp0 + eps, pub_mode=False)
    b_minus = solve_b_i(sp0 - eps, pub_mode=False)
    fd_grad_prop = float((b_plus - b_minus) / (2 * eps))

    vjp_exact_prop = float(jax.grad(lambda s: solve_b_i(s, pub_mode=False))(sp0))
    vjp_pub_prop = float(jax.grad(lambda s: solve_b_i(s, pub_mode=True))(sp0))

    # Exact VJP matches FD within 10%, while publication mode error is > 100%
    np.testing.assert_allclose(vjp_exact_prop, fd_grad_prop, rtol=0.10)
    assert abs(vjp_pub_prop - fd_grad_prop) / abs(fd_grad_prop) > 1.0

    # 2. Additive Error Model
    model_add = CompartmentalModel(
        model_error_sigma=[AdditiveError(optimization_init_val=0.5)],
        model_error_sigma_prop=[None],
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
            PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=30.0, fix_param_value=True),
        ],
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
        publication_mode=False,
    )
    model_add.fit2(df_1subj, perform_fit=False, log_to_mlflow=False)
    kw_add = model_add.loss_static_kwargs_

    def solve_b_i_add(s2_scalar, pub_mode=False):
        sigma_prop = jnp.array([0.0])
        sigma2_add = jnp.array([s2_scalar])
        omega2 = jnp.array([[0.09]])
        n_subjects = kw_add["padded_y"][0].shape[0]
        n_eff = kw_add["pop_coeff_for_J_idx"].shape[0]
        b_i_init = jnp.zeros((n_subjects, n_eff))
        pop_coeff = jnp.array([np.log(1.5), np.log(3.0), np.log(30.0)])
        subj_coeff = pop_coeff[None, None, :]

        b_i, *_ = estimate_b_i_vmapped_focei_ift(
            initial_b_i_batch=b_i_init,
            padded_y_batch=kw_add["padded_y"],
            ode_t0_vals_batch=kw_add["ode_t0_vals"],
            time_mask_y_batch=kw_add["time_mask_y"],
            subject_coeff_w_fe=subj_coeff,
            sigma2_add=sigma2_add,
            sigma_prop=sigma_prop,
            omega2=omega2,
            n_random_effects=n_eff,
            compiled_ivp_solver=kw_add["compiled_ivp_solver_novmap_arr"],
            compiled_augdyn_ivp_solver=kw_add["compiled_augdyn_ivp_solver_novmap_arr"],
            compiled_2ndorder_augdyn_ivp_solver=kw_add["compiled_2ndorder_augdyn_ivp_solver_novmap_arr"],
            pop_coeff_w_bi_idx=kw_add["pop_coeff_for_J_idx"],
            use_surrogate_neg2ll=kw_add["use_surrogate_neg2ll"],
            interaction_term_objective=estimate_foce_curvature_penalty_chol,
            optimizer_inner_tol=1e-8,
            use_full_omega=kw_add["use_full_omega"],
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe,
            log_ode_coeff_extreme_upper_clip_inner=kw_add["log_ode_coeff_extreme_upper_clip_inner"],
            log_ode_coeff_extreme_lower_clip_inner=kw_add["log_ode_coeff_extreme_lower_clip_inner"],
            eta_for_log_scale_coeff_upper_clip=kw_add["eta_for_log_scale_coeff_upper_clip"],
            eta_for_log_scale_coeff_lower_clip=kw_add["eta_for_log_scale_coeff_lower_clip"],
            subject_idx=kw_add["subject_idx"],
            use_jax_debug_print=False,
            subject_for_log_idx=0,
            use_additive_sigma=True,
            use_proportional_sigma=False,
            dose_mass_batch=kw_add["dose_mass"],
            subject_ode_active_status_batch=kw_add["subject_ode_active_status"],
            reuse_omega_inversion=True,
            next_occ_teval_idx=kw_add.get("next_occ_teval_idx"),
            subject_occ_active_status_per_ode=kw_add.get("subject_occ_active_status_per_ode"),
            propagate_sigma2_arr=kw_add["propagate_sigma2_arr"],
            dR_df_arr=kw_add["dR_df_arr"],
            dR_dsigma2_add_arr=kw_add["dR_dsigma2_add_arr"],
            dR_dsigma_prop_arr=kw_add["dR_dsigma_prop_arr"],
            publication_mode=pub_mode,
            d2R_df2_arr=kw_add.get("d2R_df2_arr"),
            d2R_df_dsigma2_add_arr=kw_add.get("d2R_df_dsigma2_add_arr"),
            d2R_df_dsigma_prop_arr=kw_add.get("d2R_df_dsigma_prop_arr"),
        )
        return b_i[0, 0]

    s2_0 = 0.50
    b_plus_add = solve_b_i_add(s2_0 + eps, pub_mode=False)
    b_minus_add = solve_b_i_add(s2_0 - eps, pub_mode=False)
    fd_grad_add = float((b_plus_add - b_minus_add) / (2 * eps))

    vjp_exact_add = float(jax.grad(lambda s: solve_b_i_add(s, pub_mode=False))(s2_0))
    np.testing.assert_allclose(vjp_exact_add, fd_grad_add, rtol=0.05)


def test_fit_and_predict_error_models_1ode_coalesced():
    """Verify that 1-ODE models with additive, proportional, and combined errors fit and predict with coalesced DV."""
    df = load_theoph_dataset().copy()
    # Coalesce DV and DV_alt so all 12 subjects have complete observations in DV for 1-ODE
    df["DV"] = df["DV"].combine_first(df["DV_alt"])

    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]

    for err_setup in [
        # Additive only
        {"sigma_add": [AdditiveError(optimization_init_val=0.8, fix_param_value=True)], "sigma_prop": [None]},
        # Proportional only
        {"sigma_add": [None], "sigma_prop": [ProportionalError(optimization_init_val=0.2, fix_param_value=True)]},
        # Combined
        {"sigma_add": [AdditiveError(optimization_init_val=0.8, fix_param_value=True)], "sigma_prop": [ProportionalError(optimization_init_val=0.2, fix_param_value=True)]},
    ]:
        model = CompartmentalModel(
            model_error_sigma=err_setup["sigma_add"],
            model_error_sigma_prop=err_setup["sigma_prop"],
            population_coeff=base_pop,
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            ode_t0_cols=[["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            optimizer_config=OptimizerConfig(scipy_maxiter=1),  # Evaluate loss & post_fit
            log_to_mlflow=False,
        )
        fit_res = model.fit2(df, log_to_mlflow=False)
        assert fit_res is not None
        assert model.fit_result_ is not None
        assert len(model.fit_result_.pred_df) > 0
        df_ode = model.fit_result_.pred_df[0]
        assert "weighted_pop_pred_resid__WRES" in df_ode.columns
        assert "weighted_conditional_pred_resid__CWRES" in df_ode.columns
        assert not df_ode["weighted_pop_pred_resid__WRES"].isna().any()

        # Check predict(): when n_subj_effects == 0, predict() must provide matching WRES and IWRES
        preds_df = model.predict(df, return_type="dataframe")
        assert "weighted_pop_pred_resid__WRES" in preds_df.columns
        assert "weighted_indiv_pred_resid__IWRES" in preds_df.columns
        assert not preds_df["weighted_pop_pred_resid__WRES"].isna().any()
        assert not preds_df["weighted_indiv_pred_resid__IWRES"].isna().any()
        np.testing.assert_allclose(
            preds_df["weighted_indiv_pred_resid__IWRES"].to_numpy(),
            preds_df["weighted_pop_pred_resid__WRES"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )


def test_fit_and_predict_error_models_2ode_pk_pk_benchmark():
    """Verify that 2-ODE PK-PK benchmark models (DV & DV_alt) with additive, proportional, and combined errors fit and predict with random effects."""
    df = load_theoph_dataset()

    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]

    for err_setup in [
        # Additive only (shared across ODEs)
        {"sigma_add": [AdditiveError(optimization_init_val=0.8, fix_param_value=True), None], "sigma_prop": [None, None]},
        # Proportional only (shared across ODEs)
        {"sigma_add": [None, None], "sigma_prop": [ProportionalError(optimization_init_val=0.2, fix_param_value=True), None]},
        # Combined (shared across ODEs)
        {
            "sigma_add": [AdditiveError(optimization_init_val=0.8, fix_param_value=True), None],
            "sigma_prop": [ProportionalError(optimization_init_val=0.2, fix_param_value=True), None],
        },
    ]:
        model = CompartmentalModel(
            model_error_sigma=err_setup["sigma_add"],
            model_error_sigma_prop=err_setup["sigma_prop"],
            population_coeff=base_pop,
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV"],
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            optimizer_config=OptimizerConfig(scipy_maxiter=1),  # Evaluate loss & post_fit
            log_to_mlflow=False,
        )
        fit_res = model.fit2(df, log_to_mlflow=False)
        assert fit_res is not None
        assert model.fit_result_ is not None
        assert len(model.fit_result_.pred_df) == 2

        for ode_i in range(2):
            df_ode = model.fit_result_.pred_df[ode_i]
            assert "weighted_pop_pred_resid__WRES" in df_ode.columns
            assert "weighted_conditional_pred_resid__CWRES" in df_ode.columns
            assert "weighted_indiv_pred_resid__IWRES" in df_ode.columns
            assert not df_ode["weighted_pop_pred_resid__WRES"].isna().any()
            assert not df_ode["weighted_conditional_pred_resid__CWRES"].isna().any()
            assert not df_ode["weighted_indiv_pred_resid__IWRES"].isna().any()

        # Check predict()
        preds_list = model.predict(df, return_type="dataframe")
        assert isinstance(preds_list, list)
        assert len(preds_list) == 2
        for ode_i, preds_df in enumerate(preds_list):
            assert "weighted_pop_pred_resid__WRES" in preds_df.columns
            assert "weighted_indiv_pred_resid__IWRES" in preds_df.columns
            # For each ODE, observations matching that ODE's dep_var_col have valid residuals
            dv_col = model.dep_var_cols[ode_i]
            valid_mask = ~df[dv_col].isna()
            assert not preds_df.loc[valid_mask, "weighted_pop_pred_resid__WRES"].isna().any()
            assert not preds_df.loc[valid_mask, "weighted_indiv_pred_resid__IWRES"].isna().any()


def test_proportional_error_floor_protection_near_zero():
    """Verify that proportional error model functions are stable and non-singular near zero and negative values."""
    s_prop = 0.2
    eps_floor = 1e-6
    near_zero_y = jnp.array([-1e-8, 0.0, 1e-9, 1e-6])

    # Propagation must never fall below eps_floor
    var_vals = propagate_sigma2_proportional(near_zero_y, 0.0, s_prop, eps_floor=eps_floor)
    assert jnp.all(var_vals >= eps_floor)
    assert not jnp.isnan(var_vals).any()
    assert not jnp.isinf(var_vals).any()

    # Analytical derivative dR/df must be finite and well-behaved
    dR_df_vals = dR_df_proportional(near_zero_y, 0.0, s_prop)
    assert not jnp.isnan(dR_df_vals).any()
    assert not jnp.isinf(dR_df_vals).any()
    np.testing.assert_allclose(dR_df_vals[1], 0.0, atol=1e-12)


def test_grouped_sigma_input_validation():
    """Verify input validation rules and identifiability constraints for group-stratified residual error models."""
    # 1. List specification without explicit `levels` must raise ValueError
    with pytest.raises(ValueError, match="`levels` must be explicitly provided"):
        AdditiveError(group_by="SITE", optimization_init_val=[0.1, 0.2])

    with pytest.raises(ValueError, match="`levels` must be explicitly provided"):
        ProportionalError(group_by="SITE", fix_param_value=[False, True])

    with pytest.raises(ValueError, match="`levels` must be explicitly provided"):
        AdditiveError(group_by="SITE", prior=[(0.1, 0.02), (0.2, 0.05)])

    # 2. List length mismatch with `levels` must raise ValueError
    with pytest.raises(ValueError, match="Length of `optimization_init_val`"):
        AdditiveError(group_by="SITE", levels=["A", "B"], optimization_init_val=[0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="Length of `fix_param_value`"):
        AdditiveError(group_by="SITE", levels=["A", "B"], fix_param_value=[True])

    with pytest.raises(ValueError, match="Length of `prior`"):
        AdditiveError(group_by="SITE", levels=["A", "B"], prior=[(0.1, 0.02), (0.2, 0.05), (0.3, 0.05)])

    # 3. Dict key mismatch with `levels` must raise ValueError
    with pytest.raises(ValueError, match="does not match keys"):
        AdditiveError(group_by="SITE", levels=["A", "B"], optimization_init_val={"A": 0.1, "C": 0.2})

    # 4. List or dict without `group_by` must raise ValueError
    with pytest.raises(ValueError, match="requires `group_by`"):
        AdditiveError(optimization_init_val=[0.1, 0.2])

    # 5. Duplicate component on same ODE (simultaneously global and group-stratified) must raise ValueError
    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]
    with pytest.raises(ValueError, match="Cannot specify multiple additive error models"):
        CompartmentalModel(
            model_error_sigma=[[AdditiveError(optimization_init_val=0.5), AdditiveError(group_by="SITE", levels=["A", "B"], optimization_init_val=[0.1, 0.2])]],
            population_coeff=base_pop,
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            ode_t0_cols=[["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            log_to_mlflow=False,
        )

    # 6. Missing group_by column in data must raise ValueError on fit
    df = load_theoph_dataset()
    model_missing_col = CompartmentalModel(
        model_error_sigma=[AdditiveError(group_by="NONEXISTENT_COL", levels=["A", "B"], optimization_init_val=[0.1, 0.2])],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    with pytest.raises(ValueError, match="Residual error group_by column 'NONEXISTENT_COL' not found"):
        model_missing_col.fit2(df, log_to_mlflow=False)

    # 7. Unseen category in dataset must raise ValueError on fit
    df_site = df.copy()
    df_site["SITE"] = np.where(df_site["ID"] <= 6, "A", "C")  # 'C' is unseen if levels are ['A', 'B']
    model_unseen = CompartmentalModel(
        model_error_sigma=[AdditiveError(group_by="SITE", levels=["A", "B"], optimization_init_val=[0.1, 0.2])],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    with pytest.raises(ValueError, match="Data contains unexpected group levels"):
        model_unseen.fit2(df_site, log_to_mlflow=False)

    # 8. Stratum with zero active observations in ODE compartment must raise ValueError on fit
    df_zero_obs = df.copy()
    df_zero_obs["SITE"] = "A"  # All rows are 'A', zero observations for 'B'
    model_zero_obs = CompartmentalModel(
        model_error_sigma=[AdditiveError(group_by="SITE", levels=["A", "B"], optimization_init_val=[0.1, 0.2])],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    with pytest.raises(ValueError, match="have zero active observations"):
        model_zero_obs.fit2(df_zero_obs, log_to_mlflow=False)

    # 9. Duplicate log_name specified across parameters must raise ValueError on initialization
    with pytest.raises(ValueError, match="Duplicate log_name"):
        CompartmentalModel(
            population_coeff=[
                PopulationCoefficient("ka", log_name="duplicate_name"),
                PopulationCoefficient("cl", log_name="duplicate_name"),
                PopulationCoefficient("vd", optimization_init_val=32.0),
            ],
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            ode_t0_cols=[["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            log_to_mlflow=False,
        )


def test_grouped_sigma_list_and_dict_specs():
    """Verify that list and dict specifications for initial values, fix status, and priors correctly configure parameters."""
    # List specification
    err_list = AdditiveError(
        group_by="STUDY",
        levels=["S1", "S2"],
        optimization_init_val=[0.05, 0.08],
        fix_param_value=[False, True],
        prior=[(0.05, 0.01), (0.08, 0.02)],
    )
    assert err_list.levels == ["S1", "S2"]
    assert err_list.optimization_init_val == {"S1": 0.05, "S2": 0.08}
    assert err_list.fix_param_value == {"S1": False, "S2": True}
    assert err_list.parsed_priors_ is not None
    assert np.isclose(err_list.parsed_priors_["S1"].prior_mean, 0.05)
    assert np.isclose(err_list.parsed_priors_["S2"].prior_mean, 0.08)

    # Dict specification
    err_dict = ProportionalError(
        group_by="ASSAY",
        optimization_init_val={"LCMS": 0.1, "ELISA": 0.2},
        fix_param_value={"LCMS": False, "ELISA": True},
        prior={"LCMS": (0.1, 0.02), "ELISA": (0.2, 0.04)},
    )
    assert err_dict.levels == ["LCMS", "ELISA"]
    assert err_dict.optimization_init_val == {"LCMS": 0.1, "ELISA": 0.2}
    assert err_dict.fix_param_value == {"LCMS": False, "ELISA": True}
    assert err_dict.parsed_priors_ is not None
    assert np.isclose(err_dict.parsed_priors_["LCMS"].prior_mean, 0.1)
    assert np.isclose(err_dict.parsed_priors_["ELISA"].prior_mean, 0.2)

    # Check that model template assigns per-group parameter rows
    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]
    model = CompartmentalModel(
        model_error_sigma=[err_list],
        model_error_sigma_prop=[err_dict],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    template_coeffs = model.fit_result_summary_template["model_coeff"].tolist()
    assert "sigma_ode0_S1_const" in template_coeffs
    assert "sigma_ode0_S2_const" in template_coeffs
    assert "sigma_ode0_LCMS_prop" in template_coeffs
    assert "sigma_ode0_ELISA_prop" in template_coeffs


def test_grouped_sigma_gradients_vs_finite_difference():
    """Verify that exact analytical JAX gradients for grouped errors match numerical central finite differences."""
    df = load_theoph_dataset()
    df_grouped = df.copy()
    # Combine DV and DV_alt so all 12 subjects are active in this single-ODE test
    df_grouped["DV"] = df_grouped["DV"].combine_first(df_grouped["DV_alt"])
    # Add grouping columns with different number of levels: G_add=2, G_prop=3
    df_grouped["SITE"] = np.where(df_grouped["ID"] <= 6, "SiteA", "SiteB")
    occ_map = {1: "O1", 2: "O2", 3: "O3"}
    df_grouped["ASSAY"] = [occ_map[int(i) % 3 + 1] for i in df_grouped["ID"]]

    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=True,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]

    err_add = AdditiveError(group_by="SITE", levels=["SiteA", "SiteB"], optimization_init_val=[0.4, 0.8], fix_param_value=False)
    err_prop = ProportionalError(group_by="ASSAY", levels=["O1", "O2", "O3"], optimization_init_val=[0.1, 0.15, 0.2], fix_param_value=False)

    model = CompartmentalModel(
        model_error_sigma=[err_add],
        model_error_sigma_prop=[err_prop],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )

    fn_loss, x0, loss_static, _ = model.fit2(df_grouped, return_objective_bundle=True, log_to_mlflow=False)
    obj_and_grad = model._jax_obj_and_grad_

    x0 = np.asarray(x0, dtype=np.float64)
    loss_val, grad_val = obj_and_grad(x0)
    ad_grad = np.asarray(grad_val, dtype=np.float64)

    # Numerical central finite difference check for each parameter
    eps = 1e-6
    fd_grad = np.zeros_like(x0)
    for p_idx in range(len(x0)):
        x_plus = np.copy(x0)
        x_plus[p_idx] += eps
        loss_plus, _ = obj_and_grad(x_plus)
        lp = loss_plus[0] if isinstance(loss_plus, tuple) else loss_plus

        x_minus = np.copy(x0)
        x_minus[p_idx] -= eps
        loss_minus, _ = obj_and_grad(x_minus)
        lm = loss_minus[0] if isinstance(loss_minus, tuple) else loss_minus

        fd_grad[p_idx] = float(lp - lm) / (2 * eps)

    # Check finite difference match for grouped error components
    # Opt parameters: omega_cl (1), sigma_add (2), sigma_prop (3) = 6 params
    # Note: Outer FD approximates the total derivative of the full Laplace objective, whereas
    # AD computes FOCE-I with Gauss-Newton Hessian curvature, so tolerances reflect that approximation.
    np.testing.assert_allclose(ad_grad, fd_grad, rtol=0.05, atol=0.1)


def test_fit_and_predict_grouped_error_models():
    """Verify end-to-end fit2, summary tables, residual metrics, and predict behavior for grouped error models."""
    df = load_theoph_dataset()
    df_site = df.copy()
    df_site["DV"] = df_site["DV"].combine_first(df_site["DV_alt"])
    df_site["SITE"] = np.where(df_site["ID"] <= 6, "SiteA", "SiteB")

    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]

    err_add = AdditiveError(group_by="SITE", levels=["SiteA", "SiteB"], optimization_init_val=[0.5, 0.8], fix_param_value=False)

    model = CompartmentalModel(
        model_error_sigma=[err_add],
        model_error_sigma_prop=[None],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        optimizer_config=OptimizerConfig(scipy_maxiter=2),
        log_to_mlflow=False,
    )

    fit_res = model.fit2(df_site, log_to_mlflow=False)
    assert fit_res is not None
    assert model.fit_result_summary_ is not None

    # Verify summary table contains separate rows for each site
    summary_names = model.fit_result_summary_["model_coeff"].tolist()
    assert "sigma_ode0_SiteA_const" in summary_names
    assert "sigma_ode0_SiteB_const" in summary_names

    # Verify residual diagnostics exist and are finite
    assert len(model.fit_result_.pred_df) == 1
    df_pred = model.fit_result_.pred_df[0]
    assert "weighted_pop_pred_resid__WRES" in df_pred.columns
    assert "weighted_conditional_pred_resid__CWRES" in df_pred.columns
    assert "weighted_indiv_pred_resid__IWRES" in df_pred.columns
    assert not df_pred["weighted_pop_pred_resid__WRES"].isna().any()
    assert not df_pred["weighted_conditional_pred_resid__CWRES"].isna().any()
    assert not df_pred["weighted_indiv_pred_resid__IWRES"].isna().any()

    # Verify predict(): unseen category with DV raises ValueError
    df_unseen = df_site.copy()
    df_unseen["SITE"] = "SiteC"
    with pytest.raises(ValueError, match="Prediction data contains unseen error group levels"):
        model.predict(df_unseen)

    # Verify predict() without DV succeeds (pure simulation)
    df_sim = df_unseen.drop(columns=["DV"])
    sim_res = model.predict(df_sim, return_type="dataframe")
    assert "pop_pred_DV__PRED" in sim_res.columns
    assert not sim_res["pop_pred_DV__PRED"].isna().any()


def test_multiode_and_grouped_sigma_equivalence():
    """Verify mathematical equivalence between 1-ODE with grouped sigma and 2-ODE with separate DVs.

    A physical process observed via two determination methods (e.g. LCMS vs ELISA) can be formulated as:
      - Setup A: 1 ODE observing `DV` stratified by `group_by='METHOD'` (levels `['LCMS', 'ELISA']`)
      - Setup B: 2 ODEs with separate DVs `DV_LCMS` and `DV_ELISA`, each with its own scalar AdditiveError.

    Both setups must produce identical objective function values and parameter gradients within solver tolerance.
    """
    df = load_theoph_dataset()
    df["DV"] = df["DV"].combine_first(df["DV_alt"])
    df["METHOD"] = np.where(df["TIME"] <= 3.0, "LCMS", "ELISA")

    # --- Setup A: 1 ODE with grouped error on METHOD ---
    base_pop_A = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]
    err_A = AdditiveError(
        coeff_name="sigma",
        group_by="METHOD",
        levels=["LCMS", "ELISA"],
        optimization_init_val=[0.5, 0.8],
        fix_param_value=False,
    )

    model_A = CompartmentalModel(
        model_error_sigma=[err_A],
        population_coeff=base_pop_A,
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        ode_t0_cols=[["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    fn_loss_A, x0_A, _, _ = model_A.fit2(df, return_objective_bundle=True, log_to_mlflow=False)
    res_A, grad_A = model_A._jax_obj_and_grad_(np.asarray(x0_A, dtype=np.float64))
    loss_A = res_A[0] if isinstance(res_A, tuple) else res_A

    # --- Setup B: 2 ODEs with separate DVs for LCMS and ELISA ---
    df_B = df.copy()
    df_B["DV_LCMS"] = np.where(df_B["METHOD"] == "LCMS", df_B["DV"], np.nan)
    df_B["DV_ELISA"] = np.where(df_B["METHOD"] == "ELISA", df_B["DV"], np.nan)

    base_pop_B = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]
    err_B0 = AdditiveError(coeff_name="sigma_lcms", optimization_init_val=0.5, fix_param_value=False)
    err_B1 = AdditiveError(coeff_name="sigma_elisa", optimization_init_val=0.8, fix_param_value=False)

    model_B = CompartmentalModel(
        model_error_sigma=[err_B0, err_B1],
        population_coeff=base_pop_B,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        dep_var_cols=["DV_LCMS", "DV_ELISA"],
        dep_var_cols_src=["DV_LCMS", "DV_ELISA"],
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    fn_loss_B, x0_B, _, _ = model_B.fit2(df_B, return_objective_bundle=True, log_to_mlflow=False)
    res_B, grad_B = model_B._jax_obj_and_grad_(np.asarray(x0_B, dtype=np.float64))
    loss_B = res_B[0] if isinstance(res_B, tuple) else res_B

    # Verify objective value equivalence
    np.testing.assert_allclose(float(loss_A), float(loss_B), rtol=1e-4, atol=1e-3)

    # Verify gradient equivalence across all parameters [cl, cl_sd, sigma_LCMS, sigma_ELISA]
    grad_A_arr = np.asarray(grad_A, dtype=np.float64)
    grad_B_arr = np.asarray(grad_B, dtype=np.float64)
    np.testing.assert_allclose(grad_A_arr, grad_B_arr, rtol=1e-3, atol=1e-3)


def test_multiode_shared_dv_error_propagation_and_warning():
    """Verify that multiple ODEs sharing a source DV propagate the first error model and warn on conflicts."""
    df = load_theoph_dataset()
    df["SITE"] = np.where(df["ID"] <= 6, "SiteA", "SiteB")

    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]
    err_add1 = AdditiveError(group_by="SITE", levels=["SiteA", "SiteB"], optimization_init_val=[0.5, 0.8])

    # 1. Propagation when second ODE is None: inherits ODE 0 error model and slices
    model_shared = CompartmentalModel(
        model_error_sigma=[err_add1, None],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    assert model_shared.model_error_sigma[0] is model_shared.model_error_sigma[1]
    assert model_shared.sigma_add_ode_slices_ == ((0, 2), (0, 2))
    assert model_shared.n_error_groups_add_ == (2, 2)

    # 2. Warning and overwrite when second ODE specifies a conflicting error model
    err_conflicting = AdditiveError(coeff_name="sigma_conflict", optimization_init_val=0.4)
    with pytest.warns(UserWarning, match="Multiple additive error models were specified for source DV 'DV'"):
        model_conflict = CompartmentalModel(
            model_error_sigma=[err_add1, err_conflicting],
            population_coeff=base_pop,
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV"],
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            groupby_col="ID",
            time_col="TIME",
            log_to_mlflow=False,
        )
    # The conflicting error model is overwritten with the first specified error model
    assert model_conflict.model_error_sigma[0] is model_conflict.model_error_sigma[1]
    assert model_conflict.model_error_sigma[1].group_by == "SITE"
    assert model_conflict.sigma_add_ode_slices_ == ((0, 2), (0, 2))


def test_multiode_distinct_dvs_independent_grouped_errors():
    """Verify that multiple ODEs with distinct source DVs maintain completely independent grouped errors."""
    df = load_theoph_dataset()
    df["DV_PK"] = df["DV"]
    df["DV_PD"] = df["DV_alt"].combine_first(df["DV"] * 0.5)
    df["ASSAY"] = np.where(df["ID"] <= 6, "Assay1", "Assay2")
    df["COHORT"] = np.where(df["ID"] % 2 == 0, "CohortA", "CohortB")

    base_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True),
        PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]

    err_pk = AdditiveError(coeff_name="sigma_pk", group_by="ASSAY", levels=["Assay1", "Assay2"], optimization_init_val=[0.3, 0.6])
    err_pd = AdditiveError(coeff_name="sigma_pd", group_by="COHORT", levels=["CohortA", "CohortB"], optimization_init_val=[0.4, 0.9])

    model = CompartmentalModel(
        model_error_sigma=[err_pk, err_pd],
        population_coeff=base_pop,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        dep_var_cols=["DV_PK", "DV_PD"],
        dep_var_cols_src=["DV_PK", "DV_PD"],
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        groupby_col="ID",
        time_col="TIME",
        log_to_mlflow=False,
    )
    fn_loss, x0, _, _ = model.fit2(df, return_objective_bundle=True, log_to_mlflow=False)

    # 4 distinct sigma parameters: 2 for PK assay, 2 for PD cohort
    assert model.sigma_add_ode_slices_ == ((0, 2), (2, 4))
    assert model.n_error_groups_add_ == (2, 2)
    assert len(model.init_params_jax_) == 3 + 4  # 3 pop coeffs + 4 sigmas (no omegas since all pop fixed)

    res, grad = model._jax_obj_and_grad_(np.asarray(x0, dtype=np.float64))
    assert np.isfinite(res[0] if isinstance(res, tuple) else res)
    assert np.all(np.isfinite(grad))
    assert len(grad) == 4  # Only the 4 unfixed sigma parameters are optimized




