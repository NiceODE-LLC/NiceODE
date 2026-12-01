from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from niceode.diffeqs import (
    NimotuzumabTMDD,
    NimotuzumabTMDDLogPred,
    OneCompartmentAbsorption,
    OneCompartmentAbsorption2,
    OneCompartmentBolus_CL,
    OneCompartmentBolus_Ke,
    OneCompartmentBolusMM,
    OneCompartmentConc,
    OneCompartmentInfusion,
    PKBaseODE,
    TwoCompartmentAbsorption,
    TwoCompartmentBolus,
)
from niceode.experimental.regularization import build_physiological_l2_regularization
from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    _jittable_param_unpack,
    objective_l2_passthrough,
)
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ExtremeBoundsConfig,
    ObjectiveFunctionColumn,
    OmegaUnpackMap,
    PopCoeffUnpackMap,
    PopulationCoeffcient,
    PopulationCoefficient,
    ProportionalError,
    SigmaAddUnpackMap,
    SigmaPropUnpackMap,
    ThetaUnpackMap,
    safe_signed_log,
)
from tests.regression.helpers import load_theoph_dataset


class OneCompartmentAbsorptionAltCL(OneCompartmentAbsorption):
    """Variant of OneCompartmentAbsorption using 'cl_ode1' instead of 'cl'."""

    def __init__(self):
        super().__init__()
        self.ordered_str_params = ["ka", "cl_ode1", "vd"]

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        ka = args_tuple[args_unpack_dict["ka"]]
        cl = args_tuple[args_unpack_dict["cl_ode1"]]
        vd = args_tuple[args_unpack_dict["vd"]]
        central_mass, gut_mass = y[0], y[1]
        dCMdt = ka * gut_mass - (cl / vd) * central_mass
        dGdt = -ka * gut_mass
        return jnp.array([dCMdt, dGdt])


class OneCompartmentIVBolusGeneric(PKBaseODE):
    """Generic 1-compartment IV bolus model (1 state: central_mass; 2 params: cl, vd)."""

    def __init__(self):
        super().__init__()
        self.ordered_str_params = ["cl", "vd"]
        self.ode_output_names = ["central_mass"]

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        return {}

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        cl = args_tuple[args_unpack_dict["cl"]]
        vd = args_tuple[args_unpack_dict["vd"]]
        central_mass = y[0]
        dCMdt = -(cl / vd) * central_mass
        return jnp.array([dCMdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict["vd"]]
        central_mass = y_out[..., 0]
        return central_mass / vd


def _base_pop_coeffs():
    return [
        PopulationCoefficient(
            "ka",
            optimization_init_val=1.6,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.6,
        ),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=35.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.1,
        ),
    ]


def test_pop_coeff_input_order_invariance():
    """Verify population_coeff input order is canonicalized to alphabetized pk_args_diffeq."""
    df = load_theoph_dataset()

    coeffs_order_a = [
        PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
        PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
        PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
    ]
    coeffs_order_b = [
        PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
        PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
        PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
    ]

    common_kwargs = dict(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    model_a = CompartmentalModel(population_coeff=coeffs_order_a, **common_kwargs)
    model_b = CompartmentalModel(population_coeff=coeffs_order_b, **common_kwargs)

    assert model_a.pk_args_diffeq == ["cl", "ka", "vd"]
    assert model_b.pk_args_diffeq == ["cl", "ka", "vd"]
    pd.testing.assert_frame_equal(model_a.init_vals_pd, model_b.init_vals_pd)

    _, opt_params_a, loss_kw_a, _ = model_a.fit2(df, return_objective_bundle=True)
    _, opt_params_b, loss_kw_b, _ = model_b.fit2(df, return_objective_bundle=True)

    np.testing.assert_allclose(opt_params_a, opt_params_b)
    np.testing.assert_allclose(model_a._init_params_for_scaling, model_b._init_params_for_scaling)
    assert loss_kw_a["ode_coeffs_idx_map"] == {"cl": 0, "ka": 1, "vd": 2}
    assert loss_kw_b["ode_coeffs_idx_map"] == {"cl": 0, "ka": 1, "vd": 2}

    unpacked_a = _jittable_param_unpack(jnp.asarray(opt_params_a), **model_a.unpacker_static_kwargs_)
    unpacked_b = _jittable_param_unpack(jnp.asarray(opt_params_b), **model_b.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_a["pop_coeff"], unpacked_b["pop_coeff"])
    np.testing.assert_allclose(unpacked_a["pop_coeff"], np.log([3.0, 1.6, 35.0]))


def test_fixed_params_and_partial_omega_indexing():
    """Verify fixed parameter slicing and partial random-effect Jacobian indexing."""
    df = load_theoph_dataset()

    # Fix 'ka' pop coeff, fix 'cl' omega, and disable random effect on 'vd'
    pop_coeffs = [
        PopulationCoefficient(
            "ka",
            optimization_init_val=1.6,
            fix_param_value=True,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.6,
            fix_subject_level_effect=False,
        ),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
            fix_subject_level_effect=True,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=35.0,
            fix_param_value=False,
            subject_level_intercept=False,
        ),
    ]

    model = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=pop_coeffs,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[
            AdditiveError(optimization_init_val=0.7, fix_param_value=False),
            None,
        ],
        model_error_sigma_prop=[
            ProportionalError(optimization_init_val=0.5, fix_param_value=True),
            None,
        ],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    _, opt_params, loss_kw, _ = model.fit2(df, return_objective_bundle=True)

    # Full parameter order:
    # 0: cl_pop (opt)
    # 1: ka_pop (FIXED)
    # 2: vd_pop (opt)
    # 3: sigma_ode0_ode1_const (opt)
    # 4: sigma_ode0_ode1_prop (FIXED)
    # 5: omega2_cl (FIXED)
    # 6: omega2_ka (opt)
    assert model._total_n_params == 7
    np.testing.assert_array_equal(model._fixed_params_combined_params_idx, [1, 4, 5])
    np.testing.assert_array_equal(model._opt_params_combined_params_idx, [0, 2, 3, 6])
    assert len(opt_params) == 4

    # Only 'cl' (idx 0) and 'ka' (idx 1) have random effects; 'vd' (idx 2) does not
    np.testing.assert_array_equal(loss_kw["pop_coeff_for_J_idx"], [0, 1])
    assert loss_kw["time_mask_J"][0].shape == (12, loss_kw["time_mask_y"][0].shape[1], 2)

    # Perturb opt_params and verify fixed parameters remain locked after unpacking
    perturbed_opt = jnp.asarray(opt_params + np.array([0.1, -0.2, 0.05, 0.15]))
    unpacked = _jittable_param_unpack(perturbed_opt, **model.unpacker_static_kwargs_)

    # cl_pop and vd_pop changed; ka_pop stayed at log(1.6)
    np.testing.assert_allclose(unpacked["pop_coeff"][0], np.log(3.0) + 0.1)
    np.testing.assert_allclose(unpacked["pop_coeff"][1], np.log(1.6))
    np.testing.assert_allclose(unpacked["pop_coeff"][2], np.log(35.0) - 0.2)

    # sigma2_add changed; sigma_prop stayed fixed at 0.5
    np.testing.assert_allclose(unpacked["sigma2_add"], [np.exp(np.log(0.7) + 0.05) ** 2] * 2)
    np.testing.assert_allclose(unpacked["sigma_prop"], [0.5, 0.5])

    # omega2_cl stayed fixed at 0.3**2; omega2_ka changed
    np.testing.assert_allclose(np.diag(unpacked["omega2"]), [0.3**2, np.exp(np.log(0.6) + 0.15) ** 2])


def test_full_omega_lower_cholesky_expansion():
    """Verify full-Omega lower-Cholesky expansion, index mapping, and covariance reconstruction."""
    df = load_theoph_dataset()

    model = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=_base_pop_coeffs(),
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=True,
        use_surrogate_neg2ll=True,
    )

    _, opt_params, loss_kw, _ = model.fit2(df, return_objective_bundle=True)

    # 3 pop + 2 sigma + 6 lower-chol omega = 11 total parameters
    assert model._total_n_params == 11
    assert model.n_lower_omega_lower_chol == 6
    assert model.omega_lower_chol_idx == [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    assert model.cb_omega_diag_names == ["omega_cl", "omega_ka", "omega_vd"]
    assert model.cb_omega_ltri_nodiag_names == [
        "cor_omegaka_omegacl",
        "cor_omegavd_omegacl",
        "cor_omegavd_omegaka",
    ]
    np.testing.assert_array_equal(loss_kw["pop_coeff_for_J_idx"], [0, 1, 2])

    # At initial values, off-diagonals are 0.0 and diagonals are log([0.3, 0.6, 0.1])
    unpacked_init = _jittable_param_unpack(jnp.asarray(opt_params), **model.unpacker_static_kwargs_)
    expected_init_omega2 = np.diag([0.3**2, 0.6**2, 0.1**2])
    np.testing.assert_allclose(unpacked_init["omega2"], expected_init_omega2, atol=1e-12)

    # Set non-zero off-diagonal Cholesky elements (indices 1, 3, 4 within the 6 omega elements,
    # which are global indices 5+1=6, 5+3=8, 5+4=9)
    custom_opt = np.array(opt_params, copy=True)
    custom_opt[6] = 0.12  # L[1, 0]
    custom_opt[8] = -0.05  # L[2, 0]
    custom_opt[9] = 0.08  # L[2, 1]
    unpacked_cov = _jittable_param_unpack(jnp.asarray(custom_opt), **model.unpacker_static_kwargs_)

    L_expected = np.array(
        [
            [0.3, 0.0, 0.0],
            [0.12, 0.6, 0.0],
            [-0.05, 0.08, 0.1],
        ]
    )
    np.testing.assert_allclose(unpacked_cov["omega2"], L_expected @ L_expected.T, rtol=1e-12, atol=1e-12)


def test_parameter_centering_invariance():
    """Verify center_log_scale_params=True vs False yields identical unpacked parameters and step-0 loss."""
    df = load_theoph_dataset()

    common_kwargs = dict(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    model_centered = CompartmentalModel(
        population_coeff=_base_pop_coeffs(), center_log_scale_params=True, **common_kwargs
    )
    model_uncentered = CompartmentalModel(
        population_coeff=_base_pop_coeffs(), center_log_scale_params=False, **common_kwargs
    )

    obj_c, opt_c, _, _ = model_centered.fit2(df, return_objective_bundle=True)
    obj_u, opt_u, _, _ = model_uncentered.fit2(df, return_objective_bundle=True)

    np.testing.assert_allclose(opt_c, np.zeros_like(opt_c))
    np.testing.assert_allclose(opt_u, model_centered._init_params_for_scaling)
    np.testing.assert_allclose(model_uncentered._init_params_for_scaling, np.zeros_like(opt_u))

    unpacked_c = _jittable_param_unpack(jnp.asarray(opt_c), **model_centered.unpacker_static_kwargs_)
    unpacked_u = _jittable_param_unpack(jnp.asarray(opt_u), **model_uncentered.unpacker_static_kwargs_)
    for k in ("pop_coeff", "sigma2_add", "sigma_prop", "omega2", "theta"):
        np.testing.assert_allclose(unpacked_c[k], unpacked_u[k])

    loss_c, _ = obj_c(jnp.asarray(opt_c))
    loss_u, _ = obj_u(jnp.asarray(opt_u))
    np.testing.assert_allclose(float(loss_c), float(loss_u), rtol=1e-12, atol=1e-12)


def test_theta_data_and_td_tensor_shapes_and_values():
    """Verify covariate unpacking, zero-feature padding in td_tensor, and theta @ td_tensor contraction."""
    df = load_theoph_dataset().copy()
    # Add a synthetic subject-level covariate column COV_B = ID * 0.5
    df["COV_B"] = df["ID"].astype(float) * 0.5

    common_kwargs = dict(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    # Case A: No covariates -> empty theta_data (0, n_ode, n_pop, n_pop) and theta.shape == (0,),
    # which triggers `if theta.shape[0] == 0: data_contribution = jnp.zeros(...)` in jax_utils.py
    model_no_cov = CompartmentalModel(population_coeff=_base_pop_coeffs(), dep_vars=None, **common_kwargs)
    _, opt_no_cov, loss_kw_no_cov, _ = model_no_cov.fit2(df, return_objective_bundle=True)
    td_no_cov = loss_kw_no_cov["theta_data"]
    assert td_no_cov.shape == (0, 2, 3, 3)
    assert td_no_cov.size == 0
    assert model_no_cov.unpacker_static_kwargs_["theta_total_len"] == 0
    assert len(model_no_cov.unpacker_static_kwargs_["theta_update_to_indices"]) == 0
    unpacked_no_cov = _jittable_param_unpack(jnp.asarray(opt_no_cov), **model_no_cov.unpacker_static_kwargs_)
    assert unpacked_no_cov["theta"].shape == (0,)

    # Case B: Multiple covariates on 'cl' (allometric WT + linear COV_B), allometric WT on 'vd', none on 'ka'
    # Pass dep_vars keys in non-alphabetical order ('vd' before 'cl') to test key sorting
    dep_vars = {
        "vd": [
            ObjectiveFunctionColumn(
                coeff_name="vd",
                column_name="WT",
                model_method="allometric",
                allometric_norm_value=70.0,
                optimization_init_val=1.0,
            )
        ],
        "cl": [
            ObjectiveFunctionColumn(
                coeff_name="cl",
                column_name="WT",
                model_method="allometric",
                allometric_norm_value=70.0,
                optimization_init_val=0.75,
            ),
            ObjectiveFunctionColumn(
                coeff_name="cl",
                column_name="COV_B",
                model_method="linear",
                optimization_init_val=-0.05,
            ),
        ],
    }

    model_cov = CompartmentalModel(population_coeff=_base_pop_coeffs(), dep_vars=dep_vars, **common_kwargs)
    _, opt_cov, loss_kw_cov, _ = model_cov.fit2(df, return_objective_bundle=True)

    # 3 pop ('cl', 'ka', 'vd') -> 'cl' has 2 cols, 'ka' gets 1 zero_feature col, 'vd' has 1 col => theta_total_len = 4
    td_cov = loss_kw_cov["theta_data"]
    assert td_cov.shape == (12, 2, 4, 3)
    assert model_cov.unpacker_static_kwargs_["theta_total_len"] == 4
    np.testing.assert_array_equal(model_cov.unpacker_static_kwargs_["theta_update_to_indices"], [0, 1, 3])
    np.testing.assert_array_equal(model_cov.unpacker_static_kwargs_["theta_update_from_indices"], [0, 1, 2])

    unpacked_cov = _jittable_param_unpack(jnp.asarray(opt_cov), **model_cov.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_cov["theta"], [0.75, -0.05, 0.0, 1.0])

    # Contract theta @ td_tensor -> shape (12, 2, 3)
    data_contrib = np.asarray(unpacked_cov["theta"] @ td_cov)
    assert data_contrib.shape == (12, 2, 3)

    # Verify exact values for active subjects in ODE 0 (odd IDs) and ODE 1 (even IDs)
    unique_ids = model_cov._subject_data_lookup["unique_subjects"].flatten()
    subj_first_by_id = df.drop_duplicates(subset="ID", keep="first").set_index("ID")
    for subj_idx, subj_id in enumerate(unique_ids):
        row = subj_first_by_id.loc[subj_id]
        ode_idx = 0 if int(subj_id) % 2 != 0 else 1
        expected_cl_contrib = 0.75 * safe_signed_log(row["WT"] / 70.0) + (-0.05) * row["COV_B"]
        expected_ka_contrib = 0.0
        expected_vd_contrib = 1.0 * safe_signed_log(row["WT"] / 70.0)
        np.testing.assert_allclose(
            data_contrib[subj_idx, ode_idx, :],
            [expected_cl_contrib, expected_ka_contrib, expected_vd_contrib],
            rtol=1e-12,
            atol=1e-12,
        )


def test_error_model_combinations():
    """Verify additive-only, proportional-only, and combined residual error setups."""
    df = load_theoph_dataset()

    base_kwargs = dict(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=_base_pop_coeffs(),
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    # 1. Additive only
    model_add = CompartmentalModel(
        model_error_sigma=[AdditiveError(optimization_init_val=0.8), None],
        model_error_sigma_prop=[None, None],
        **base_kwargs,
    )
    _, opt_add, _, _ = model_add.fit2(df, return_objective_bundle=True)
    assert model_add.sigma_types == ["add"]
    unpacked_add = _jittable_param_unpack(jnp.asarray(opt_add), **model_add.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_add["sigma2_add"], [0.8**2, 0.8**2])
    np.testing.assert_allclose(unpacked_add["sigma_prop"], [0.0, 0.0])

    # 2. Proportional only
    model_prop = CompartmentalModel(
        model_error_sigma=[None, None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.25), None],
        **base_kwargs,
    )
    _, opt_prop, _, _ = model_prop.fit2(df, return_objective_bundle=True)
    assert model_prop.sigma_types == ["prop"]
    unpacked_prop = _jittable_param_unpack(jnp.asarray(opt_prop), **model_prop.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_prop["sigma2_add"], [0.0, 0.0])
    np.testing.assert_allclose(unpacked_prop["sigma_prop"], [0.25, 0.25])

    # 3. Combined additive + proportional
    model_comb = CompartmentalModel(
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        **base_kwargs,
    )
    _, opt_comb, _, _ = model_comb.fit2(df, return_objective_bundle=True)
    assert model_comb.sigma_types == ["add", "prop"]
    unpacked_comb = _jittable_param_unpack(jnp.asarray(opt_comb), **model_comb.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_comb["sigma2_add"], [0.7**2, 0.7**2])
    np.testing.assert_allclose(unpacked_comb["sigma_prop"], [0.5, 0.5])


def test_single_ode_vs_split_multi_ode_equivalence():
    """Verify a 2-ODE split model sharing all parameters matches a 1-ODE unsplit model up to teval grid solver tolerance."""
    df_split = load_theoph_dataset()
    df_single = df_split.copy()
    df_single["DV"] = df_single["DV"].combine_first(df_single["DV_alt"])

    model_single = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=_base_pop_coeffs(),
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.7),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.5),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    model_split = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=_base_pop_coeffs(),
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    obj_single, opt_single, loss_kw_single, _ = model_single.fit2(df_single, return_objective_bundle=True)
    obj_split, opt_split, loss_kw_split, _ = model_split.fit2(df_split, return_objective_bundle=True)

    # Check active status mask for split model: odd IDs active in ODE 0, even IDs active in ODE 1
    active_status = np.asarray(loss_kw_split["subject_ode_active_status"])
    assert active_status.shape == (12, 2)
    unique_ids = model_split._subject_data_lookup["unique_subjects"].flatten().astype(int)
    for idx, subj_id in enumerate(unique_ids):
        if subj_id % 2 != 0:
            np.testing.assert_array_equal(active_status[idx], [True, False])
        else:
            np.testing.assert_array_equal(active_status[idx], [False, True])

    loss_1, bundle_1 = obj_single(jnp.asarray(opt_single))
    loss_2, bundle_2 = obj_split(jnp.asarray(opt_split))

    # Note: global_tp_eval is homogenized per ODE, so splitting subjects across 2 ODEs slightly alters
    # the SaveAt(ts=teval) grid and t1 passed to Diffrax PIDController (~5e-8 rel / 1e-5 abs difference).
    np.testing.assert_allclose(float(loss_1), float(loss_2), rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(float(bundle_1["outer_neg2ll"]), float(bundle_2["outer_neg2ll"]), rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(bundle_1["per_subject_loss"]["loss_i"], bundle_2["per_subject_loss"]["loss_i"], rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(bundle_1["b_i"], bundle_2["b_i"], rtol=1e-6, atol=1e-5)


def test_multi_ode_shared_vs_separate_error_models():
    """Verify dep_var_cols_src controls shared vs ODE-specific residual error parameters."""
    df = load_theoph_dataset()

    # Separate residual errors per ODE by specifying distinct dep_var_cols_src=["DV", "DV_alt"]
    model_sep = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV_alt"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=_base_pop_coeffs(),
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[
            AdditiveError(optimization_init_val=0.7),
            AdditiveError(optimization_init_val=0.9),
        ],
        model_error_sigma_prop=[
            ProportionalError(optimization_init_val=0.5),
            ProportionalError(optimization_init_val=0.25),
        ],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    _, opt_sep, _, _ = model_sep.fit2(df, return_objective_bundle=True)

    # 3 pop + 2 sigma_add + 2 sigma_prop + 3 omega = 10 parameters
    assert model_sep._total_n_params == 10
    error_rows = model_sep.init_vals_pd.loc[model_sep.init_vals_pd["model_error"], "log_name"].tolist()
    assert error_rows == [
        "sigma_ode0_const",
        "sigma_ode1_const",
        "sigma_ode0_prop",
        "sigma_ode1_prop",
    ]
    assert model_sep.sigma_add_unpack_map == {
        0: {"local": 0, "global": 3},
        1: {"local": 1, "global": 4},
    }
    assert model_sep.sigma_prop_unpack_map == {
        0: {"local": 0, "global": 5},
        1: {"local": 1, "global": 6},
    }

    unpacked = _jittable_param_unpack(jnp.asarray(opt_sep), **model_sep.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked["sigma2_add"], [0.7**2, 0.9**2])
    np.testing.assert_allclose(unpacked["sigma_prop"], [0.5, 0.25])


def test_multi_ode_partially_shared_pop_coeffs():
    """Verify multi-ODE setup where ODE 0 and ODE 1 share 'ka' and 'vd' but have distinct 'cl' vs 'cl_ode1'."""
    df = load_theoph_dataset()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
        PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
        PopulationCoefficient("cl_ode1", optimization_init_val=3.0, subject_level_intercept=False),
        PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
    ]

    model = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=pop_coeffs,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorptionAltCL],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    assert model.pk_args_diffeq == ["cl", "cl_ode1", "ka", "vd"]
    obj_fn, opt_params, loss_kw, _ = model.fit2(df, return_objective_bundle=True)
    assert loss_kw["ode_coeffs_idx_map"] == {"cl": 0, "cl_ode1": 1, "ka": 2, "vd": 3}
    # cl (0), ka (2), vd (3) have random effects; cl_ode1 (1) does not
    np.testing.assert_array_equal(loss_kw["pop_coeff_for_J_idx"], [0, 2, 3])

    _, bundle_base = obj_fn(jnp.asarray(opt_params))

    # Perturb only 'cl_ode1' (index 1 in opt_params): only even subjects (active in ODE 1) should change!
    perturbed_opt = np.array(opt_params, copy=True)
    perturbed_opt[1] += 0.4
    _, bundle_pert = obj_fn(jnp.asarray(perturbed_opt))

    loss_i_base = np.asarray(bundle_base["per_subject_loss"]["loss_i"])
    loss_i_pert = np.asarray(bundle_pert["per_subject_loss"]["loss_i"])
    active_status = np.asarray(loss_kw["subject_ode_active_status"])

    ode0_subjects = active_status[:, 0]
    ode1_subjects = active_status[:, 1]
    np.testing.assert_allclose(loss_i_base[ode0_subjects], loss_i_pert[ode0_subjects], rtol=1e-12, atol=1e-12)
    assert not np.allclose(loss_i_base[ode1_subjects], loss_i_pert[ode1_subjects])


def test_multi_ode_heterogeneous_route_oral_and_iv_bolus():
    """Verify multi-route ODE setup: Oral (2 states, [ka, cl, vd]) + IV Bolus (1 state, [cl, vd])."""
    df = load_theoph_dataset()

    model = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=False),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
        ],
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentIVBolusGeneric],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
        use_surrogate_neg2ll=True,
    )

    assert model.pk_args_diffeq == ["cl", "ka", "vd"]
    obj_fn, opt_params, loss_kw, _ = model.fit2(df, return_objective_bundle=True)

    # ODE 0 (Oral) has 2 initial condition columns ['IC_0', 'AMT']; ODE 1 (IV Bolus) has 1 ['AMT']
    assert loss_kw["ode_t0_vals"][0].shape == (12, 2)
    assert loss_kw["ode_t0_vals"][1].shape == (12, 1)

    loss_base, bundle_base = obj_fn(jnp.asarray(opt_params))
    assert np.isfinite(float(loss_base))

    # Perturb 'ka' (index 1 in opt_params): only Oral subjects (ODE 0) should be affected;
    # IV Bolus subjects (ODE 1) do not depend on 'ka' at all!
    perturbed_ka = np.array(opt_params, copy=True)
    perturbed_ka[1] += 0.5
    _, bundle_pert = obj_fn(jnp.asarray(perturbed_ka))

    loss_i_base = np.asarray(bundle_base["per_subject_loss"]["loss_i"])
    loss_i_pert = np.asarray(bundle_pert["per_subject_loss"]["loss_i"])
    active_status = np.asarray(loss_kw["subject_ode_active_status"])

    oral_subjects = active_status[:, 0]
    iv_subjects = active_status[:, 1]
    assert not np.allclose(loss_i_base[oral_subjects], loss_i_pert[oral_subjects])
    np.testing.assert_allclose(loss_i_base[iv_subjects], loss_i_pert[iv_subjects], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "ode_class",
    [
        NimotuzumabTMDD,
        NimotuzumabTMDDLogPred,
        OneCompartmentConc,
        OneCompartmentAbsorption,
        OneCompartmentAbsorption2,
        OneCompartmentBolus_CL,
        OneCompartmentBolus_Ke,
        TwoCompartmentBolus,
        TwoCompartmentAbsorption,
        OneCompartmentInfusion,
        OneCompartmentBolusMM,
    ],
)
def test_all_11_diffeqs_generic_contract(ode_class):
    """Verify that all 11 PKBaseODE concrete subclasses satisfy the generic contract."""
    inst = ode_class()
    assert hasattr(inst, "ordered_str_params")
    assert isinstance(inst.ordered_str_params, list)
    assert len(inst.ordered_str_params) > 0
    assert hasattr(inst, "ode_output_names")
    assert isinstance(inst.ode_output_names, list)
    assert len(inst.ode_output_names) > 0

    args_unpack_dict = {name: idx for idx, name in enumerate(inst.ordered_str_params)}
    args_tuple = jnp.ones(len(inst.ordered_str_params), dtype=jnp.float64) * 2.0
    y0 = jnp.ones(len(inst.ode_output_names), dtype=jnp.float64)

    y_init = inst.get_generic_init_state(args_tuple, dose_amt=100.0, y0=y0, args_unpack_dict=args_unpack_dict)
    assert y_init.shape == y0.shape

    dydt = inst.diffrax_ode_generic(0.0, y_init, args_tuple, args_unpack_dict=args_unpack_dict)
    assert dydt.shape == y0.shape

    obs = inst.calc_observable_dv(y_init, args_tuple, args_unpack_dict=args_unpack_dict)
    assert obs.shape == () or obs.shape == (1,)

    summary = inst.summary_calculations(args_tuple, args_unpack_dict=args_unpack_dict)
    assert isinstance(summary, dict)


def test_optimistix_solver_pathway():
    """Verify that fit_with_optimistix=True in fit2 runs the pure JAX Optimistix optimizer and converges."""
    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    model = CompartmentalModel(
        model_name="test_optx_model",
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        conc_at_time_col="DV",
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
        ],
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
    )

    fitted = model.fit2(df_small, ci_level=None, fit_with_optimistix=True)
    assert fitted.fit_result_.fit_method == "optimistix"
    assert fitted.fit_result_.success is True
    assert np.isfinite(fitted.fit_result_.fun)
    assert fitted.fit_result_.nit > 0
    assert fitted.fit_result_.pred_y is not None


def test_additive_and_proportional_error_classes():
    """Verify AdditiveError and ProportionalError defaults, constraints, and type checking in CompartmentalModel."""
    add_err = AdditiveError(optimization_init_val=0.5)
    assert add_err.coeff_name == "sigma"
    assert add_err.log_transform_init_val is False
    assert add_err.subject_level_intercept is False
    assert add_err.optimization_init_val == 0.5

    prop_err = ProportionalError(optimization_init_val=0.15)
    assert prop_err.coeff_name == "sigma"
    assert prop_err.log_transform_init_val is False
    assert prop_err.subject_level_intercept is False
    assert prop_err.optimization_init_val == 0.15

    with pytest.raises(ValueError, match="does not support subject_level_intercept"):
        AdditiveError(optimization_init_val=0.5, subject_level_intercept=True)

    with pytest.raises(ValueError, match="does not support subject_level_intercept"):
        ProportionalError(optimization_init_val=0.15, subject_level_intercept=True)

    # Alias check
    assert PopulationCoeffcient is PopulationCoefficient

    # CompartmentalModel type guard checks
    with pytest.raises(TypeError, match="model_error_sigma cannot be a ProportionalError"):
        CompartmentalModel(
            ode_t0_cols=["IC_0", "AMT"],
            conc_at_time_col="DV",
            dep_var_cols="DV",
            dep_var_cols_src="DV",
            dep_var_cols_ode_output_idx=0,
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=OneCompartmentAbsorption,
            model_error_sigma=ProportionalError(optimization_init_val=0.2),
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )

    with pytest.raises(TypeError, match="model_error_sigma_prop cannot be an AdditiveError"):
        CompartmentalModel(
            ode_t0_cols=["IC_0", "AMT"],
            conc_at_time_col="DV",
            dep_var_cols="DV",
            dep_var_cols_src="DV",
            dep_var_cols_ode_output_idx=0,
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=OneCompartmentAbsorption,
            model_error_sigma_prop=AdditiveError(optimization_init_val=0.2),
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )


def test_bounds_removal():
    """Verify optimization lower/upper bounds have been removed from parameter classes and init_vals_pd."""
    obj_col = ObjectiveFunctionColumn(coeff_name="cl", column_name="WT", optimization_init_val=0.75)
    assert not hasattr(obj_col, "optimization_lower_bound")
    assert not hasattr(obj_col, "optimization_upper_bound")

    pop_coeff = PopulationCoefficient("cl", optimization_init_val=3.0)
    assert not hasattr(pop_coeff, "optimization_lower_bound")
    assert not hasattr(pop_coeff, "optimization_upper_bound")
    assert not hasattr(pop_coeff, "subject_level_intercept_sd_lower_bound")
    assert not hasattr(pop_coeff, "subject_level_intercept_sd_upper_bound")

    model = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.7),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.2),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )
    cols = model.init_vals_pd.columns
    assert "model_coeff_lower_bound" not in cols
    assert "model_coeff_upper_bound" not in cols
    assert "subject_level_intercect_sd_lower_bound" not in cols
    assert "subject_level_intercect_sd_upper_bound" not in cols


def test_unpacking_maps_and_auto_priors():
    """Verify pop_coeff, omega, sigma_add, sigma_prop, and theta unpacking maps and auto-prior generation."""
    model = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, prior=(1.6, 0.2)),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, subject_level_intercept_sd_prior=(0.3, 0.1)),
            PopulationCoefficient("vd", optimization_init_val=35.0, prior=(35.0, 5.0)),
        ],
        dep_vars={"cl": [ObjectiveFunctionColumn(coeff_name="cl", column_name="WT", optimization_init_val=0.75, prior=(0.75, 0.2))]},
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.7, prior=(0.7, 0.15)),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.2, prior=(0.2, 0.05)),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    # Verify all unpacking maps exist
    assert hasattr(model, "pop_coeff_unpack_map_")
    assert model.pop_coeff_unpack_map_["cl"] == 0
    assert model.pop_coeff_unpack_map_["ka"] == 1
    assert model.pop_coeff_unpack_map_["vd"] == 2

    assert hasattr(model, "omega_unpack_map_")
    assert model.omega_unpack_map_["cl"] == 0

    assert hasattr(model, "sigma_add_idx_map_")
    assert model.sigma_add_idx_map_[0] == 0
    assert model.sigma_add_idx_map_["sigma"] == 0

    assert hasattr(model, "sigma_prop_idx_map_")
    assert model.sigma_prop_idx_map_[0] == 0
    assert model.sigma_prop_idx_map_["sigma"] == 0

    assert hasattr(model, "theta_unpack_map_")
    assert "cl__WT" in model.theta_unpack_map_
    assert "WT" in model.theta_unpack_map_

    # Verify auto-priors
    assert hasattr(model, "auto_prior_regularization_func_")
    assert model.objective_regularization_func is model.auto_prior_regularization_func_

    # Verify user custom regularization replacement warning
    def custom_reg(total_loss, *args, **kwargs):
        return total_loss

    with pytest.warns(UserWarning, match="The custom `objective_regularization_func` will replace"):
        model_warn = CompartmentalModel(
            ode_t0_cols=["IC_0", "AMT"],
            conc_at_time_col="DV",
            dep_var_cols="DV",
            dep_var_cols_src="DV",
            dep_var_cols_ode_output_idx=0,
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, prior=(1.6, 0.2)),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=OneCompartmentAbsorption,
            model_error_sigma=AdditiveError(optimization_init_val=0.7),
            objective_regularization_func=custom_reg,
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )
        assert model_warn.objective_regularization_func is custom_reg


def test_pymc_dist_declarations_and_conversions():
    """Verify PyMC .dist declarations, asymptotic conversions, and frequentist guards."""
    import pymc as pm

    # Normal dist
    norm_coeff = PopulationCoefficient("ka", prior=pm.Normal.dist(mu=1.5, sigma=0.3))
    assert norm_coeff.parsed_prior_.frequentist_compatible is True
    assert np.isclose(norm_coeff.parsed_prior_.prior_mean, 1.5)
    assert np.isclose(norm_coeff.parsed_prior_.prior_sd, 0.3)

    # LogNormal dist conversion
    with pytest.warns(UserWarning, match="converted to exact log-space Normal"):
        lognorm_coeff = PopulationCoefficient("cl", prior=pm.LogNormal.dist(mu=1.0, sigma=0.2), log_transform_init_val=True)
        assert lognorm_coeff.parsed_prior_.frequentist_compatible is True
        assert np.isclose(lognorm_coeff.parsed_prior_.prior_mean, 1.0)

    # StudentT dist conversion
    with pytest.warns(UserWarning, match="converted via asymptotic Normal approximation"):
        t_coeff = PopulationCoefficient("vd", prior=pm.StudentT.dist(nu=6, mu=30.0, sigma=3.0))
        assert t_coeff.parsed_prior_.frequentist_compatible is True
        assert np.isclose(t_coeff.parsed_prior_.prior_mean, 30.0)
        # Var = 3.0^2 * 6 / 4 = 13.5 -> SD = sqrt(13.5) approx 3.6742
        expected_sd = 3.0 * np.sqrt(6.0 / 4.0)
        assert np.isclose(t_coeff.parsed_prior_.prior_sd, expected_sd)

    # Gamma dist conversion
    with pytest.warns(UserWarning, match="converted via asymptotic Central Limit Theorem approximation"):
        gamma_coeff = PopulationCoefficient("cl", prior=pm.Gamma.dist(alpha=4.0, beta=2.0))
        assert gamma_coeff.parsed_prior_.frequentist_compatible is True
        # alpha=4, beta=2 -> scale=0.5 -> mean = 4*0.5=2.0, sd = sqrt(4)*0.5 = 1.0
        assert np.isclose(gamma_coeff.parsed_prior_.prior_mean, 2.0)
        assert np.isclose(gamma_coeff.parsed_prior_.prior_sd, 1.0)

    # Non-normal prior (HalfNormal) emits warning at init, raises on fit2(perform_fit=True), succeeds on perform_fit=False
    with pytest.warns(UserWarning, match="is non-Normal and not compatible with frequentist"):
        half_coeff = PopulationCoefficient("cl", prior=pm.HalfNormal.dist(sigma=2.0))
        assert half_coeff.parsed_prior_.frequentist_compatible is False

    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    with pytest.warns(UserWarning, match="is non-Normal and not compatible with frequentist"):
        incomp_model = CompartmentalModel(
            ode_t0_cols=["IC_0", "AMT"],
            conc_at_time_col="DV",
            dep_var_cols="DV",
            dep_var_cols_src="DV",
            dep_var_cols_ode_output_idx=0,
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", prior=pm.HalfNormal.dist(sigma=2.0)),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=OneCompartmentAbsorption,
            model_error_sigma=AdditiveError(optimization_init_val=0.7),
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )

    with pytest.raises(ValueError, match="Cannot perform frequentist optimization with non-Normal priors"):
        incomp_model.fit2(df_small, ci_level=None, perform_fit=True)

    # perform_fit=False succeeds
    incomp_model.fit2(df_small, ci_level=None, perform_fit=False)


def test_optimizer_and_ode_exposure():
    """Verify decoupled optimizer/IVP configs, live derived properties, and extreme bounds config."""
    import diffrax

    from niceode.tolerances import (
        IVPSolverConfig,
        InnerOptimizerConfig,
        OuterOptimizerConfig,
    )

    ext_bounds = ExtremeBoundsConfig(
        omega2_extreme_lower_clip=1e-4,
        log_ode_coeff_extreme_upper_clip_outer=15.0,
    )
    outer_cfg = OuterOptimizerConfig(
        method="L-BFGS-B",
        gtol=1e-3,
        maxiter=500,
        scipy_options={"maxcor": 20},
    )
    inner_cfg = InnerOptimizerConfig(gtol=1e-4)
    ivp_cfg = IVPSolverConfig(
        ode_solver=diffrax.Tsit5(),
        ode_max_steps=5000,
        atol=5e-6,
        rtol=5e-6,
    )

    model = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"]],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        groupby_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.7),
        outer_optimizer_config=outer_cfg,
        inner_optimizer_config=inner_cfg,
        ivp_solver_config=ivp_cfg,
        extreme_bounds=ext_bounds,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    assert model.optimizer_outer_gtol == pytest.approx(1e-3)
    assert model.optimizer_inner_gtol == pytest.approx(1e-4)
    assert model.ode_solver_atol == pytest.approx(5e-6)
    assert model.augdyn_ode_solver_atol == pytest.approx(5e-6)
    assert model.minimize_method == "l-bfgs-b"
    assert model.outer_optimizer == "scipy-l-bfgs-b"
    assert model.scipy_maxiter == 500
    assert model.scipy_options["maxcor"] == 20
    assert isinstance(model.ode_solver, diffrax.Tsit5)
    assert model.ode_max_steps == 5000
    assert model.extreme_bounds_config.omega2_extreme_lower_clip == 1e-4
    assert model.extreme_bounds_config.log_ode_coeff_extreme_upper_clip_outer == 15.0


def test_regularization_full_length_deterministic_array():
    """Verify that regularization functions always return deterministic full-length penalty arrays."""
    # Case 1: Single-ODE without covariates
    model_single = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, prior=(1.6, 0.2)),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, subject_level_intercept_sd_prior=(0.3, 0.1)),
            PopulationCoefficient("vd", optimization_init_val=35.0, prior=(35.0, 5.0)),
        ],
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.7, prior=(0.7, 0.15)),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.2, prior=(0.2, 0.05)),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    reg_fn = model_single.objective_regularization_func
    dummy_log_pop = jnp.array([jnp.log(3.0), jnp.log(1.6), jnp.log(35.0)])  # cl=0, ka=1, vd=2
    dummy_omega2 = jnp.array([[0.3**2]])
    dummy_sigma2_add = jnp.array([0.7**2])
    dummy_sigma_prop = jnp.array([0.2])
    dummy_theta = jnp.zeros((0,))

    # Expected length: 3 (pop) + 1 (omega) + 1 (sigma_add) + 1 (sigma_prop) + 0 (theta) = 6
    loss_out, (penalty, full_penalty) = reg_fn(
        100.0,
        log_pop_coeff=dummy_log_pop,
        pop_coeff_unpack_map=model_single.pop_coeff_unpack_map_,
        omega2=dummy_omega2,
        omega_unpack_map=model_single.omega_unpack_map_,
        sigma2_add=dummy_sigma2_add,
        sigma_add_unpack_map=model_single.sigma_add_idx_map_,
        sigma_prop=dummy_sigma_prop,
        sigma_prop_unpack_map=model_single.sigma_prop_idx_map_,
        theta=dummy_theta,
        theta_unpack_map=model_single.theta_unpack_map_,
    )
    assert full_penalty.shape == (6,)
    assert jnp.isclose(loss_out, 100.0 + penalty)
    assert jnp.isclose(jnp.sum(full_penalty), penalty)
    # At exact prior means, penalty must be 0.0 everywhere
    assert jnp.allclose(full_penalty, 0.0)

    # Passthrough also returns full deterministic zero array of length 6
    pass_loss, (pass_pen, pass_zeros) = objective_l2_passthrough(
        100.0,
        log_pop_coeff=dummy_log_pop,
        omega2=dummy_omega2,
        sigma2_add=dummy_sigma2_add,
        sigma_prop=dummy_sigma_prop,
        theta=dummy_theta,
    )
    assert pass_zeros.shape == (6,)
    assert jnp.allclose(pass_zeros, 0.0)
    assert pass_pen == 0.0
    assert pass_loss == 100.0

    # Case 2: Single-ODE WITH covariates (fixed effects theta)
    model_cov = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, prior=(1.6, 0.2)),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        dep_vars={
            "cl": [
                ObjectiveFunctionColumn(coeff_name="cl", column_name="WT", optimization_init_val=0.75, prior=(0.75, 0.2)),
                ObjectiveFunctionColumn(coeff_name="cl", column_name="AGE", optimization_init_val=0.1, prior=(0.1, 0.05)),
            ]
        },
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.7),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.2),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    reg_fn_cov = model_cov.objective_regularization_func
    dummy_theta_cov = jnp.array([0.75, 0.1])
    # Length: 3 (pop) + 1 (omega) + 1 (sigma_add) + 1 (sigma_prop) + 2 (theta) = 8
    loss_out_cov, (pen_cov, full_pen_cov) = reg_fn_cov(
        50.0,
        log_pop_coeff=dummy_log_pop,
        pop_coeff_unpack_map=model_cov.pop_coeff_unpack_map_,
        omega2=dummy_omega2,
        omega_unpack_map=model_cov.omega_unpack_map_,
        sigma2_add=dummy_sigma2_add,
        sigma_add_unpack_map=model_cov.sigma_add_idx_map_,
        sigma_prop=dummy_sigma_prop,
        sigma_prop_unpack_map=model_cov.sigma_prop_idx_map_,
        theta=dummy_theta_cov,
        theta_unpack_map=model_cov.theta_unpack_map_,
    )
    assert full_pen_cov.shape == (8,)
    assert jnp.isclose(jnp.sum(full_pen_cov), pen_cov)
    assert jnp.allclose(full_pen_cov, 0.0)

    pass_loss_cov, (pass_pen_cov, pass_zeros_cov) = objective_l2_passthrough(
        50.0,
        log_pop_coeff=dummy_log_pop,
        omega2=dummy_omega2,
        sigma2_add=dummy_sigma2_add,
        sigma_prop=dummy_sigma_prop,
        theta=dummy_theta_cov,
    )
    assert pass_zeros_cov.shape == (8,)
    assert jnp.allclose(pass_zeros_cov, 0.0)

    # Case 3: Multi-ODE (2 ODEs)
    model_multi = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        conc_at_time_col="DV",
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV_alt"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, prior=(1.6, 0.2)),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, subject_level_intercept_sd_prior=(0.3, 0.1)),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[
            AdditiveError(optimization_init_val=0.7, prior=(0.7, 0.15)),
            AdditiveError(optimization_init_val=0.8, prior=(0.8, 0.2)),
        ],
        model_error_sigma_prop=[
            ProportionalError(optimization_init_val=0.2),
            ProportionalError(optimization_init_val=0.25, prior=(0.25, 0.05)),
        ],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    reg_fn_multi = model_multi.objective_regularization_func
    dummy_sigma2_add_multi = jnp.array([0.7**2, 0.8**2])
    dummy_sigma_prop_multi = jnp.array([0.2, 0.25])
    # Length: 3 (pop) + 1 (omega) + 2 (sigma_add) + 2 (sigma_prop) + 0 (theta) = 8
    loss_out_m, (pen_m, full_pen_m) = reg_fn_multi(
        0.0,
        log_pop_coeff=dummy_log_pop,
        pop_coeff_unpack_map=model_multi.pop_coeff_unpack_map_,
        omega2=dummy_omega2,
        omega_unpack_map=model_multi.omega_unpack_map_,
        sigma2_add=dummy_sigma2_add_multi,
        sigma_add_unpack_map=model_multi.sigma_add_idx_map_,
        sigma_prop=dummy_sigma_prop_multi,
        sigma_prop_unpack_map=model_multi.sigma_prop_idx_map_,
        theta=dummy_theta,
        theta_unpack_map=model_multi.theta_unpack_map_,
    )
    assert full_pen_m.shape == (8,)
    assert jnp.allclose(full_pen_m, 0.0)


def test_regularization_dummy_evaluation_and_sensitivity():
    """Verify regularization penalty sensitivity to perturbations across all parameter components."""
    reg_fn = build_physiological_l2_regularization(
        theta_priors={
            "ka": (1.6, 0.2),
            "cl": (jnp.log(3.0), 0.1, True),
        },
        omega_priors={
            "cl": (0.30, 0.10),
        },
        sigma_add_priors={
            0: (0.70, 0.15),
        },
        sigma_prop_priors={
            0: (0.20, 0.05),
        },
        fe_theta_priors={
            "WT": (0.75, 0.20),
        },
    )

    pop_map = PopCoeffUnpackMap({"cl": 0, "ka": 1, "vd": 2})
    omega_map = OmegaUnpackMap({"cl": 0})
    sigma_add_map = SigmaAddUnpackMap({0: 0, "ode_0": 0})
    sigma_prop_map = SigmaPropUnpackMap({0: 0, "ode_0": 0})
    theta_map = ThetaUnpackMap({"WT": 0})

    base_pop = jnp.array([jnp.log(3.0), jnp.log(1.6), jnp.log(35.0)])
    base_omega2 = jnp.array([[0.30**2]])
    base_sigma2_add = jnp.array([0.70**2])
    base_sigma_prop = jnp.array([0.20])
    base_theta = jnp.array([0.75])

    # 1. Base evaluation at prior means: exactly 0.0 penalty
    _, (base_pen, base_full) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(base_pen, 0.0)
    assert jnp.allclose(base_full, 0.0)
    assert base_full.shape == (3 + 1 + 1 + 1 + 1,)  # 7

    # 2. Perturb ka (index 1 in pop) by +0.5
    delta = 0.5
    pert_pop = base_pop.at[1].set(base_pop[1] + delta)
    expected_ka_pen = 1.0 / (2.0 * (0.2**2)) * (delta**2)  # 0.5 / 0.08 = 3.125
    _, (pen_ka, full_ka) = reg_fn(
        0.0,
        log_pop_coeff=pert_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_ka, expected_ka_pen)
    assert jnp.isclose(full_ka[1], expected_ka_pen)
    # Check that unperturbed parameter slots remain zero
    assert full_ka[0] == 0.0  # cl
    assert full_ka[2] == 0.0  # vd (unregularized)
    assert full_ka[3] == 0.0  # omega
    assert full_ka[4] == 0.0  # sigma_add
    assert full_ka[5] == 0.0  # sigma_prop
    assert full_ka[6] == 0.0  # theta

    # 3. Perturb cl omega (index 3 in full array) by +0.1 (sd becomes 0.40)
    delta_om = 0.1
    pert_omega2 = jnp.array([[(0.30 + delta_om)**2]])
    expected_om_pen = 1.0 / (2.0 * (0.10**2)) * (delta_om**2)  # 0.5
    _, (pen_om, full_om) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=pert_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_om, expected_om_pen)
    assert jnp.isclose(full_om[3], expected_om_pen)

    # 4. Perturb sigma_add (index 4 in full array) by +0.15 (sd becomes 0.85)
    delta_add = 0.15
    pert_sigma2_add = jnp.array([(0.70 + delta_add)**2])
    expected_add_pen = 1.0 / (2.0 * (0.15**2)) * (delta_add**2)  # 0.5
    _, (pen_add, full_add) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=pert_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_add, expected_add_pen)
    assert jnp.isclose(full_add[4], expected_add_pen)

    # 5. Perturb theta WT (index 6 in full array) by +0.20
    delta_theta = 0.20
    pert_theta = base_theta.at[0].set(base_theta[0] + delta_theta)
    expected_theta_pen = 1.0 / (2.0 * (0.20**2)) * (delta_theta**2)  # 0.5
    _, (pen_th, full_th) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=pert_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_th, expected_theta_pen)
    assert jnp.isclose(full_th[6], expected_theta_pen)


def test_unpacking_map_pytree_registration_and_types():
    """Verify that unpacking map classes are registered JAX PyTrees and retain types and docstrings."""
    map_classes = [
        (PopCoeffUnpackMap, {"ka": 0, "cl": 1, "vd": 2}),
        (OmegaUnpackMap, {"ka": 0, "cl": 1}),
        (SigmaAddUnpackMap, {0: 0, "ode_0": 0, "DV": 0}),
        (SigmaPropUnpackMap, {0: 0, "ode_0": 0, "DV": 0}),
        (ThetaUnpackMap, {"cl__WT": 0, "WT": 0}),
    ]

    for cls, init_dict in map_classes:
        instance = cls(init_dict)
        # Verify dict inheritance
        assert isinstance(instance, dict)
        assert isinstance(instance, cls)
        assert dict(instance) == init_dict

        # Verify docstring exists and provides guidance
        doc = cls.__doc__
        assert doc is not None and len(doc) > 50
        assert "Keys:" in doc or "Example:" in doc

        # Verify JAX PyTree flattening and unflattening
        leaves, treedef = jax.tree_util.tree_flatten(instance)
        assert leaves == []  # Aux data contains the dictionary items
        reconstructed = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(reconstructed, cls)
        assert reconstructed == instance

        # Verify JAX JIT compatibility with static argnums or auxiliary pytree
        @jax.jit
        def dummy_jit_fn(arr, m):
            return arr + len(m)

        res = dummy_jit_fn(jnp.array(5.0), instance)
        assert res == 5.0 + len(init_dict)


def test_parameterization_validation_errors():
    """Verify that CompartmentalModel._validate_parameterization raises descriptive ValueError on mismatch."""
    # Test mismatch in model_error_sigma length (1 item provided for 2 ODEs)
    with pytest.raises(ValueError, match="Parameterization validation failed for 2-ODE CompartmentalModel") as exc_info:
        CompartmentalModel(
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            conc_at_time_col="DV",
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV_alt"],
            dep_var_cols_ode_output_idx=[0, 0],
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],  # Length 1 instead of 2!
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )
    assert "`model_error_sigma` length (1) does not match the number of ODEs (2)" in str(exc_info.value)

    # Test mismatch in dep_var_cols length
    with pytest.raises(ValueError, match="`dep_var_cols` length \\(1\\) does not match the number of ODEs \\(2\\)"):
        CompartmentalModel(
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            conc_at_time_col="DV",
            dep_var_cols=["DV"],  # Length 1 instead of 2!
            dep_var_cols_src=["DV", "DV_alt"],
            dep_var_cols_ode_output_idx=[0, 0],
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), AdditiveError(optimization_init_val=0.8)],
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )

    # Test mismatch in model_error_sigma_prop length
    with pytest.raises(ValueError, match="`model_error_sigma_prop` length \\(1\\) does not match the number of ODEs \\(2\\)"):
        CompartmentalModel(
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            conc_at_time_col="DV",
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV_alt"],
            dep_var_cols_ode_output_idx=[0, 0],
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), AdditiveError(optimization_init_val=0.8)],
            model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2)],  # Length 1 instead of 2!
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )

    # Test simultaneous multiple mismatches aggregated in exception message
    with pytest.raises(ValueError) as exc_multi:
        CompartmentalModel(
            ode_t0_cols=["IC_0", "AMT"],  # Length 1 instead of 2
            conc_at_time_col="DV",
            dep_var_cols=["DV"],  # Length 1 instead of 2
            dep_var_cols_src=["DV"],  # Length 1 instead of 2
            dep_var_cols_ode_output_idx=[0],  # Length 1 instead of 2
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],  # Length 1 instead of 2
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        )
    err_msg = str(exc_multi.value)
    assert "`model_error_sigma` length (1) does not match the number of ODEs (2)" in err_msg
    assert "`dep_var_cols` length (1) does not match the number of ODEs (2)" in err_msg
    assert "`dep_var_cols_src` length (1) does not match the number of ODEs (2)" in err_msg
    assert "`ode_t0_cols` length (1) does not match the number of ODEs (2)" in err_msg


def test_regularization_prior_naming_variants():
    """Verify that build_physiological_l2_regularization behaves identically across all prior naming variants."""
    pop_map = PopCoeffUnpackMap({"ka": 0, "cl": 1, "vd": 2, "ka_pop": 0, "cl_pop": 1, "vd_pop": 2})
    omega_map = OmegaUnpackMap({"cl": 0, "omega2_cl": 0})
    sigma_add_map = SigmaAddUnpackMap({0: 0, "ode_0": 0, "sigma": 0, "DV": 0})
    sigma_prop_map = SigmaPropUnpackMap({0: 0, "ode_0": 0, "sigma": 0, "DV": 0})
    theta_map = ThetaUnpackMap({"cl__WT": 0, "WT": 0, ("cl", "WT"): 0})

    dummy_pop = jnp.array([jnp.log(1.6), jnp.log(3.0), jnp.log(35.0)])
    dummy_omega2 = jnp.array([[0.30**2]])
    dummy_sigma2_add = jnp.array([0.70**2])
    dummy_sigma_prop = jnp.array([0.20])
    dummy_theta = jnp.array([0.75])

    # Reference baseline specification
    ref_fn = build_physiological_l2_regularization(
        theta_priors={"ka": (1.6, 0.2), "cl": (3.0, 0.1)},
        omega_priors={"cl": (0.30, 0.10)},
        sigma_add_priors={0: (0.70, 0.15)},
        sigma_prop_priors={0: (0.20, 0.05)},
        fe_theta_priors={"cl__WT": (0.75, 0.20)},
    )
    ref_loss, (ref_pen, ref_full) = ref_fn(
        10.0,
        log_pop_coeff=dummy_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=dummy_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=dummy_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=dummy_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=dummy_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(ref_pen, 0.0)
    assert jnp.allclose(ref_full, 0.0)

    # Perturbed inputs
    pert_pop = dummy_pop.at[0].set(dummy_pop[0] + 0.3)
    pert_omega2 = jnp.array([[(0.30 + 0.1)**2]])
    pert_sigma2_add = jnp.array([(0.70 + 0.15)**2])
    pert_sigma_prop = jnp.array([0.20 + 0.05])
    pert_theta = dummy_theta.at[0].set(dummy_theta[0] + 0.2)

    pert_ref_loss, (pert_ref_pen, pert_ref_full) = ref_fn(
        10.0,
        log_pop_coeff=pert_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=pert_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=pert_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=pert_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=pert_theta,
        theta_unpack_map=theta_map,
    )

    # Test all naming combinations
    naming_variants = [
        # Variant 1: Log names for theta, omega logging name, string ODE name for sigmas, column name for theta
        {
            "theta_priors": {"ka_pop": (1.6, 0.2), "cl_pop": (3.0, 0.1)},
            "omega_priors": {"omega2_cl": (0.30, 0.10)},
            "sigma_add_priors": {"ode_0": (0.70, 0.15)},
            "sigma_prop_priors": {"ode_0": (0.20, 0.05)},
            "fe_theta_priors": {"WT": (0.75, 0.20)},
        },
        # Variant 2: Integer index for omega, sigma log names, tuple for theta
        {
            "theta_priors": {"ka": (1.6, 0.2), "cl": (3.0, 0.1)},
            "omega_priors": {0: (0.30, 0.10)},
            "sigma_add_priors": {"sigma": (0.70, 0.15)},
            "sigma_prop_priors": {"sigma": (0.20, 0.05)},
            "fe_theta_priors": {("cl", "WT"): (0.75, 0.20)},
        },
        # Variant 3: Positional list for omega, DV names for sigmas, integer index for theta
        {
            "theta_priors": {"ka": (1.6, 0.2), "cl": (3.0, 0.1)},
            "omega_priors": [(0.30, 0.10)],
            "sigma_add_priors": {"DV": (0.70, 0.15)},
            "sigma_prop_priors": {"DV": (0.20, 0.05)},
            "fe_theta_priors": {0: (0.75, 0.20)},
        },
        # Variant 4: Legacy sigma_priors list
        {
            "theta_priors": {"ka": (1.6, 0.2), "cl": (3.0, 0.1)},
            "omega_priors": {"cl": (0.30, 0.10)},
            "sigma_priors": [(0.70, 0.15), (0.20, 0.05)],
            "fe_theta_priors": {"WT": (0.75, 0.20)},
        },
    ]

    for i, var_kwargs in enumerate(naming_variants):
        var_fn = build_physiological_l2_regularization(**var_kwargs)
        # Evaluate on baseline
        _, (var_pen, var_full) = var_fn(
            10.0,
            log_pop_coeff=dummy_pop,
            pop_coeff_unpack_map=pop_map,
            omega2=dummy_omega2,
            omega_unpack_map=omega_map,
            sigma2_add=dummy_sigma2_add,
            sigma_add_unpack_map=sigma_add_map,
            sigma_prop=dummy_sigma_prop,
            sigma_prop_unpack_map=sigma_prop_map,
            theta=dummy_theta,
            theta_unpack_map=theta_map,
        )
        assert jnp.isclose(var_pen, 0.0), f"Variant {i} baseline penalty mismatch"
        assert jnp.allclose(var_full, 0.0), f"Variant {i} baseline array mismatch"

        # Evaluate on perturbed
        pert_loss, (pert_pen, pert_full) = var_fn(
            10.0,
            log_pop_coeff=pert_pop,
            pop_coeff_unpack_map=pop_map,
            omega2=pert_omega2,
            omega_unpack_map=omega_map,
            sigma2_add=pert_sigma2_add,
            sigma_add_unpack_map=sigma_add_map,
            sigma_prop=pert_sigma_prop,
            sigma_prop_unpack_map=sigma_prop_map,
            theta=pert_theta,
            theta_unpack_map=theta_map,
        )
        assert jnp.isclose(pert_loss, pert_ref_loss), f"Variant {i} perturbed loss mismatch"
        assert jnp.isclose(pert_pen, pert_ref_pen), f"Variant {i} perturbed penalty mismatch"
        assert jnp.allclose(pert_full, pert_ref_full), f"Variant {i} perturbed full array mismatch"


def test_user_defined_custom_regularization_pathway():
    """Verify that user-defined custom regularization functions integrate cleanly through CompartmentalModel."""
    # 1. Custom built regularization function
    custom_built_reg = build_physiological_l2_regularization(
        theta_priors={"ka": (1.6, 0.2), "cl": (3.0, 0.1)},
        omega_priors={"cl": (0.30, 0.10)},
        sigma_add_priors={"DV": (0.70, 0.15)},
        sigma_prop_priors={"DV": (0.20, 0.05)},
        fe_theta_priors={"WT": (0.75, 0.20)},
    )

    # 1b. Custom regularization function written literally from scratch (without helper builder)
    def custom_scratch_reg(
        total_loss,
        log_pop_coeff,
        pop_coeff_unpack_map,
        omega2,
        sigma2_add,
        sigma_prop,
        omega_unpack_map=None,
        sigma_add_unpack_map=None,
        sigma_prop_unpack_map=None,
        theta=None,
        theta_unpack_map=None,
        **kwargs,
    ):
        penalty = 0.0
        pop_pen = jnp.zeros_like(log_pop_coeff)
        # ka prior (mean=1.6, sd=0.2)
        ka_idx = pop_coeff_unpack_map["ka"]
        ka_pen = (1.0 / (2.0 * 0.2**2)) * (log_pop_coeff[ka_idx] - jnp.log(1.6))**2
        penalty = penalty + ka_pen
        pop_pen = pop_pen.at[ka_idx].set(ka_pen)

        # cl prior (mean=3.0, sd=0.1)
        cl_idx = pop_coeff_unpack_map["cl"]
        cl_pen = (1.0 / (2.0 * 0.1**2)) * (log_pop_coeff[cl_idx] - jnp.log(3.0))**2
        penalty = penalty + cl_pen
        pop_pen = pop_pen.at[cl_idx].set(cl_pen)

        # omega prior on cl (mean_sd=0.30, sd=0.10)
        omega = jnp.sqrt(jnp.diag(omega2))
        om_pen = jnp.zeros(omega.shape[0])
        cl_om_idx = omega_unpack_map["cl"]
        cl_om_pen = (1.0 / (2.0 * 0.10**2)) * (omega[cl_om_idx] - 0.30)**2
        penalty = penalty + cl_om_pen
        om_pen = om_pen.at[cl_om_idx].set(cl_om_pen)

        # sigma_add prior (mean=0.70, sd=0.15)
        add_pen = jnp.zeros_like(sigma2_add)
        add_idx = sigma_add_unpack_map["DV"]
        sigma_add_val = jnp.sqrt(sigma2_add[add_idx])
        s_add_pen = (1.0 / (2.0 * 0.15**2)) * (sigma_add_val - 0.70)**2
        penalty = penalty + s_add_pen
        add_pen = add_pen.at[add_idx].set(s_add_pen)

        # sigma_prop prior (mean=0.20, sd=0.05)
        prop_pen = jnp.zeros_like(sigma_prop)
        prop_idx = sigma_prop_unpack_map["DV"]
        s_prop_pen = (1.0 / (2.0 * 0.05**2)) * (sigma_prop[prop_idx] - 0.20)**2
        penalty = penalty + s_prop_pen
        prop_pen = prop_pen.at[prop_idx].set(s_prop_pen)

        # fe_theta prior (mean=0.75, sd=0.20) - unpack WT directly as custom function knows key
        th_pen = jnp.zeros_like(theta) if theta is not None and hasattr(theta, "shape") else jnp.zeros((0,))
        th_idx = theta_unpack_map["WT"]
        t_pen = (1.0 / (2.0 * 0.20**2)) * (theta[th_idx] - 0.75)**2
        penalty = penalty + t_pen
        th_pen = th_pen.at[th_idx].set(t_pen)

        full_pen = jnp.concatenate([pop_pen, om_pen, add_pen, prop_pen, th_pen])
        return total_loss + penalty, (penalty, full_pen)

    model_kwargs = dict(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.30),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        dep_vars={"cl": [ObjectiveFunctionColumn("cl", "WT", optimization_init_val=0.75)]},
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.70),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.20),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    model_built = CompartmentalModel(objective_regularization_func=custom_built_reg, **model_kwargs)
    model_scratch = CompartmentalModel(objective_regularization_func=custom_scratch_reg, **model_kwargs)

    # Extract organized functions and unpack maps from both models
    org_built = model_built.objective_regularization_func
    org_scratch = model_scratch.objective_regularization_func
    pop_map = model_built.pop_coeff_unpack_map_
    omega_map = model_built.omega_unpack_map_
    sigma_add_map = model_built.sigma_add_idx_map_
    sigma_prop_map = model_built.sigma_prop_idx_map_
    theta_map = model_built.theta_unpack_map_

    base_pop = jnp.array([jnp.log(3.0), jnp.log(1.6), jnp.log(35.0)])  # cl=0, ka=1, vd=2
    base_omega2 = jnp.array([[0.30**2]])
    base_sigma2_add = jnp.array([0.70**2])
    base_sigma_prop = jnp.array([0.20])
    base_theta = jnp.array([0.75])

    # Direct comparison 1: baseline evaluation at prior means
    loss_built, (pen_built, full_built) = org_built(
        100.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    loss_scratch, (pen_scratch, full_scratch) = org_scratch(
        100.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_built, 0.0)
    assert jnp.isclose(pen_scratch, 0.0)
    assert jnp.isclose(loss_built, loss_scratch)
    assert full_scratch.shape == (7,)
    assert jnp.allclose(full_built, full_scratch)

    # Direct comparison 2: multi-parameter perturbation
    pert_pop = base_pop.at[pop_map["ka"]].set(base_pop[pop_map["ka"]] + 0.5)
    pert_omega2 = jnp.array([[(0.30 + 0.10)**2]])
    pert_sigma2_add = jnp.array([(0.70 + 0.15)**2])
    pert_sigma_prop = jnp.array([0.20 + 0.05])
    pert_theta = base_theta.at[theta_map["WT"]].set(base_theta[theta_map["WT"]] + 0.20)

    loss_p_built, (pen_p_built, full_p_built) = org_built(
        100.0,
        log_pop_coeff=pert_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=pert_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=pert_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=pert_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=pert_theta,
        theta_unpack_map=theta_map,
    )
    loss_p_scratch, (pen_p_scratch, full_p_scratch) = org_scratch(
        100.0,
        log_pop_coeff=pert_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=pert_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=pert_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=pert_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=pert_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_p_built, pen_p_scratch)
    assert jnp.isclose(loss_p_built, loss_p_scratch)
    assert jnp.allclose(full_p_built, full_p_scratch)

    # Analytical sensitivity check on scratch function output
    exp_ka_pen = 1.0 / (2.0 * (0.2**2)) * (0.5**2)  # 3.125
    assert jnp.isclose(full_p_scratch[pop_map["ka"]], exp_ka_pen)

    # 2. Pure custom user function (arbitrary signature / logic)
    def custom_shrinkage(total_loss, log_pop_coeff, omega2, sigma2_add, sigma_prop, theta=None, **kwargs):
        shrink_pen = 0.5 * jnp.sum(log_pop_coeff**2)
        n_th = theta.shape[0] if theta is not None and hasattr(theta, "shape") else 0
        zeros = jnp.zeros(len(log_pop_coeff) + omega2.shape[0] + len(sigma2_add) + len(sigma_prop) + n_th)
        full_p = zeros.at[:len(log_pop_coeff)].set(0.5 * (log_pop_coeff**2))
        return total_loss + shrink_pen, (shrink_pen, full_p)

    model_shrink = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.70),
        objective_regularization_func=custom_shrinkage,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )
    org_shrink = model_shrink.objective_regularization_func
    res_loss, (res_pen, res_full) = org_shrink(
        50.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    expected_shrink = 0.5 * float(jnp.sum(base_pop**2))
    assert jnp.isclose(res_pen, expected_shrink)
    assert jnp.isclose(res_loss, 50.0 + expected_shrink)


def test_auto_constructed_prior_regularization_pathway():
    """Verify that CompartmentalModel auto-constructed prior regularization produces exact evaluation and sensitivity results."""
    model = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, prior=(1.6, 0.2)),
            PopulationCoefficient(
                "cl",
                optimization_init_val=3.0,
                prior=(jnp.log(3.0), 0.1, True),
                subject_level_intercept=True,
                subject_level_intercept_sd_init_val=0.30,
                subject_level_intercept_sd_prior=(0.30, 0.10),
            ),
            PopulationCoefficient("vd", optimization_init_val=35.0),  # unregularized
        ],
        dep_vars={
            "cl": [
                ObjectiveFunctionColumn("cl", "WT", optimization_init_val=0.75, prior=(0.75, 0.20)),
            ]
        },
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.70, prior=(0.70, 0.15)),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.20, prior=(0.20, 0.05)),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    # Verify auto-prior function and unpack maps
    assert hasattr(model, "auto_prior_regularization_func_")
    assert model.objective_regularization_func is model.auto_prior_regularization_func_

    pop_map = model.pop_coeff_unpack_map_
    omega_map = model.omega_unpack_map_
    sigma_add_map = model.sigma_add_idx_map_
    sigma_prop_map = model.sigma_prop_idx_map_
    theta_map = model.theta_unpack_map_

    # Verify unpack map contents
    assert pop_map["cl"] == 0 and pop_map["ka"] == 1 and pop_map["vd"] == 2
    assert pop_map["cl_pop"] == 0 and pop_map["ka_pop"] == 1 and pop_map["vd_pop"] == 2
    assert omega_map["cl"] == 0 and omega_map["omega2_cl"] == 0
    assert sigma_add_map[0] == 0 and sigma_add_map["ode_0"] == 0 and sigma_add_map["sigma"] == 0 and sigma_add_map["DV"] == 0
    assert sigma_prop_map[0] == 0 and sigma_prop_map["ode_0"] == 0 and sigma_prop_map["sigma"] == 0 and sigma_prop_map["DV"] == 0
    assert theta_map["cl__WT"] == 0 and theta_map["WT"] == 0 and theta_map[("cl", "WT")] == 0

    reg_fn = model.objective_regularization_func
    base_pop = jnp.array([jnp.log(3.0), jnp.log(1.6), jnp.log(35.0)])  # cl=0, ka=1, vd=2
    base_omega2 = jnp.array([[0.30**2]])
    base_sigma2_add = jnp.array([0.70**2])
    base_sigma_prop = jnp.array([0.20])
    base_theta = jnp.array([0.75])

    # 1. Base evaluation at prior means: penalty must be exactly 0.0
    _, (pen_base, full_base) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_base, 0.0)
    assert jnp.allclose(full_base, 0.0)
    assert full_base.shape == (7,)

    # 2. Perturb ka (+0.5)
    pert_pop_ka = base_pop.at[pop_map["ka"]].set(base_pop[pop_map["ka"]] + 0.5)
    exp_ka = 1.0 / (2.0 * (0.2**2)) * (0.5**2)  # 3.125
    _, (pen_ka, full_ka) = reg_fn(
        0.0,
        log_pop_coeff=pert_pop_ka,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_ka, exp_ka)
    assert jnp.isclose(full_ka[pop_map["ka"]], exp_ka)
    assert jnp.isclose(jnp.sum(full_ka), exp_ka)

    # 3. Perturb cl on log-scale (+0.2)
    pert_pop_cl = base_pop.at[pop_map["cl"]].set(base_pop[pop_map["cl"]] + 0.2)
    exp_cl = 1.0 / (2.0 * (0.1**2)) * (0.2**2)  # 2.0
    _, (pen_cl, full_cl) = reg_fn(
        0.0,
        log_pop_coeff=pert_pop_cl,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_cl, exp_cl)
    assert jnp.isclose(full_cl[pop_map["cl"]], exp_cl)
    assert jnp.isclose(jnp.sum(full_cl), exp_cl)

    # 4. Perturb omega (+0.1)
    pert_omega2 = jnp.array([[(0.30 + 0.1)**2]])
    exp_om = 1.0 / (2.0 * (0.10**2)) * (0.1**2)  # 0.5
    _, (pen_om, full_om) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=pert_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    omega_idx = 3 + omega_map["cl"]
    assert jnp.isclose(pen_om, exp_om)
    assert jnp.isclose(full_om[omega_idx], exp_om)
    assert jnp.isclose(jnp.sum(full_om), exp_om)

    # 5. Perturb sigma_add (+0.15)
    pert_sigma2_add = jnp.array([(0.70 + 0.15)**2])
    exp_add = 1.0 / (2.0 * (0.15**2)) * (0.15**2)  # 0.5
    _, (pen_add, full_add) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=pert_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    add_idx = 3 + 1 + sigma_add_map[0]
    assert jnp.isclose(pen_add, exp_add)
    assert jnp.isclose(full_add[add_idx], exp_add)
    assert jnp.isclose(jnp.sum(full_add), exp_add)

    # 6. Perturb sigma_prop (+0.05)
    pert_sigma_prop = jnp.array([0.20 + 0.05])
    exp_prop = 1.0 / (2.0 * (0.05**2)) * (0.05**2)  # 0.5
    _, (pen_prop, full_prop) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=pert_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    prop_idx = 3 + 1 + 1 + sigma_prop_map[0]
    assert jnp.isclose(pen_prop, exp_prop)
    assert jnp.isclose(full_prop[prop_idx], exp_prop)
    assert jnp.isclose(jnp.sum(full_prop), exp_prop)

    # 7. Perturb theta WT (+0.20)
    pert_theta = base_theta.at[theta_map["WT"]].set(base_theta[theta_map["WT"]] + 0.20)
    exp_theta = 1.0 / (2.0 * (0.20**2)) * (0.20**2)  # 0.5
    _, (pen_theta, full_theta) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=pert_theta,
        theta_unpack_map=theta_map,
    )
    theta_idx = 3 + 1 + 1 + 1 + theta_map["WT"]
    assert jnp.isclose(pen_theta, exp_theta)
    assert jnp.isclose(full_theta[theta_idx], exp_theta)
    assert jnp.isclose(jnp.sum(full_theta), exp_theta)

    # 8. Test with PyMC Normal dist declaration
    import pymc as pm
    model_pymc = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6, prior=pm.Normal.dist(mu=1.6, sigma=0.2)),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.70),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )
    pymc_reg_fn = model_pymc.objective_regularization_func
    _, (pen_pymc, full_pymc) = pymc_reg_fn(
        0.0,
        log_pop_coeff=pert_pop_ka,
        pop_coeff_unpack_map=model_pymc.pop_coeff_unpack_map_,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_pymc, exp_ka)


def test_user_defined_non_automatic_coupled_regularization():
    """Verify user-defined non-automatic coupled regularization (e.g. physiological sum of two compartment parameters)."""
    # Couple ka and cl on true scale: sum = exp(log_ka) + exp(log_cl)
    # Target: mean = 4.6 (1.6 + 3.0), sd = 0.5
    target_sum_mean = 4.6
    target_sum_sd = 0.5
    lambda_weight = 1.0 / (2.0 * target_sum_sd**2)  # 2.0

    def coupled_compartments_regularization(
        total_loss,
        log_pop_coeff,
        pop_coeff_unpack_map,
        omega2,
        sigma2_add,
        sigma_prop,
        theta=None,
        **kwargs,
    ):
        ka_idx = pop_coeff_unpack_map["ka"]
        cl_idx = pop_coeff_unpack_map["cl"]
        true_ka = jnp.exp(log_pop_coeff[ka_idx])
        true_cl = jnp.exp(log_pop_coeff[cl_idx])
        coupled_sum = true_ka + true_cl

        pen = lambda_weight * (coupled_sum - target_sum_mean) ** 2

        # Construct deterministic full penalty array
        pop_pen = jnp.zeros_like(log_pop_coeff)
        # Allocate half the coupled penalty to each participating parameter
        pop_pen = pop_pen.at[ka_idx].set(0.5 * pen)
        pop_pen = pop_pen.at[cl_idx].set(0.5 * pen)

        om_pen = jnp.zeros(omega2.shape[0])
        add_pen = jnp.zeros_like(sigma2_add)
        prop_pen = jnp.zeros_like(sigma_prop)
        th_pen = jnp.zeros(theta.shape[0] if theta is not None and hasattr(theta, "shape") else 0)

        full_pen = jnp.concatenate([pop_pen, om_pen, add_pen, prop_pen, th_pen])
        return total_loss + pen, (pen, full_pen)

    model = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6),
            PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.30),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.70),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.20),
        objective_regularization_func=coupled_compartments_regularization,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    organized_fn = model.objective_regularization_func
    pop_map = model.pop_coeff_unpack_map_
    omega_map = model.omega_unpack_map_
    sigma_add_map = model.sigma_add_idx_map_
    sigma_prop_map = model.sigma_prop_idx_map_

    base_pop = jnp.array([jnp.log(3.0), jnp.log(1.6), jnp.log(35.0)])  # cl=0, ka=1, vd=2
    base_omega2 = jnp.array([[0.30**2]])
    base_sigma2_add = jnp.array([0.70**2])
    base_sigma_prop = jnp.array([0.20])

    # 1. Base evaluation: true_ka (1.6) + true_cl (3.0) = 4.6 == target_sum_mean -> penalty is 0.0!
    loss_val, (pen, full_pen) = organized_fn(
        100.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
    )
    assert jnp.isclose(pen, 0.0)
    assert jnp.isclose(loss_val, 100.0)
    assert jnp.allclose(full_pen, 0.0)
    assert full_pen.shape == (3 + 1 + 1 + 1 + 0,)  # 6

    # 2. Perturb ka so that true_ka becomes 2.0 (sum becomes 5.0, diff = +0.4)
    pert_log_ka = jnp.log(2.0)
    pert_pop = base_pop.at[pop_map["ka"]].set(pert_log_ka)
    diff = (2.0 + 3.0) - 4.6  # 0.4
    expected_pen = lambda_weight * (diff**2)  # 2.0 * 0.16 = 0.32

    loss_pert, (pen_pert, full_pert) = organized_fn(
        100.0,
        log_pop_coeff=pert_pop,
        pop_coeff_unpack_map=pop_map,
        omega2=base_omega2,
        omega_unpack_map=omega_map,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=sigma_add_map,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=sigma_prop_map,
    )
    assert jnp.isclose(pen_pert, expected_pen)
    assert jnp.isclose(loss_pert, 100.0 + expected_pen)
    assert jnp.isclose(jnp.sum(full_pert), expected_pen)
    assert jnp.isclose(full_pert[pop_map["ka"]], 0.5 * expected_pen)
    assert jnp.isclose(full_pert[pop_map["cl"]], 0.5 * expected_pen)
    assert full_pert[pop_map["vd"]] == 0.0


def test_multi_ode_sigma_unpacking_index_combinations():
    """Verify sigma unpacking indices for multi-ODE setups across distinct, fully shared, and partially shared configurations."""
    common_pop = [
        PopulationCoefficient("ka", optimization_init_val=1.6),
        PopulationCoefficient("cl", optimization_init_val=3.0),
        PopulationCoefficient("vd", optimization_init_val=35.0),
    ]

    df = load_theoph_dataset().copy()
    df["DV_1"] = df["DV"]
    df["DV_2"] = df["DV_alt"]

    # Configuration 1: Each ODE has distinct sigma_add and sigma_prop
    model_distinct = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV_1", "DV_2"],
        dep_var_cols_src=["DV_1", "DV_2"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=common_pop,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), AdditiveError(optimization_init_val=0.9)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2), ProportionalError(optimization_init_val=0.3)],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
    )

    # 3 pop + 2 sigma_add + 2 sigma_prop = 7 params
    assert model_distinct._total_n_params == 7
    assert model_distinct.sigma_add_unpack_map == {0: {"local": 0, "global": 3}, 1: {"local": 1, "global": 4}}
    assert model_distinct.sigma_prop_unpack_map == {0: {"local": 0, "global": 5}, 1: {"local": 1, "global": 6}}
    assert model_distinct.sigma_add_idx_map_[0] == 0
    assert model_distinct.sigma_add_idx_map_[1] == 1
    assert model_distinct.sigma_add_idx_map_["DV_1"] == 0
    assert model_distinct.sigma_add_idx_map_["DV_2"] == 1
    assert model_distinct.sigma_prop_idx_map_[0] == 0
    assert model_distinct.sigma_prop_idx_map_[1] == 1
    assert model_distinct.sigma_prop_idx_map_["DV_1"] == 0
    assert model_distinct.sigma_prop_idx_map_["DV_2"] == 1

    _, opt_distinct, _, _ = model_distinct.fit2(df, return_objective_bundle=True)
    unpacked_distinct = _jittable_param_unpack(jnp.asarray(opt_distinct), **model_distinct.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_distinct["sigma2_add"], [0.7**2, 0.9**2])
    np.testing.assert_allclose(unpacked_distinct["sigma_prop"], [0.2, 0.3])

    # Configuration 2: ODEs share BOTH sigma_add and sigma_prop
    model_shared_both = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],  # Shared source
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=common_pop,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
    )

    # 3 pop + 1 shared sigma_add + 1 shared sigma_prop = 5 params
    assert model_shared_both._total_n_params == 5
    assert model_shared_both.sigma_add_unpack_map == {0: {"local": 0, "global": 3}, 1: {"local": 0, "global": 3}}
    assert model_shared_both.sigma_prop_unpack_map == {0: {"local": 0, "global": 4}, 1: {"local": 0, "global": 4}}
    assert model_shared_both.sigma_add_idx_map_[0] == 0
    assert model_shared_both.sigma_add_idx_map_[1] == 1
    assert model_shared_both.sigma_prop_idx_map_[0] == 0
    assert model_shared_both.sigma_prop_idx_map_[1] == 1

    _, opt_shared, _, _ = model_shared_both.fit2(df, return_objective_bundle=True)
    unpacked_shared = _jittable_param_unpack(jnp.asarray(opt_shared), **model_shared_both.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_shared["sigma2_add"], [0.7**2, 0.7**2])
    np.testing.assert_allclose(unpacked_shared["sigma_prop"], [0.2, 0.2])

    # Configuration 3a: Shared sigma_add, no sigma_prop (use_additive_sigma=True, use_proportional_sigma=False)
    model_shared_add_only = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=common_pop,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
        model_error_sigma_prop=None,
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
    )
    assert model_shared_add_only._total_n_params == 4
    assert model_shared_add_only.sigma_add_unpack_map == {0: {"local": 0, "global": 3}, 1: {"local": 0, "global": 3}}
    _, opt_add_only, _, _ = model_shared_add_only.fit2(df, return_objective_bundle=True)
    unpacked_add_only = _jittable_param_unpack(jnp.asarray(opt_add_only), **model_shared_add_only.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_add_only["sigma2_add"], [0.7**2, 0.7**2])
    np.testing.assert_allclose(unpacked_add_only["sigma_prop"], [0.0, 0.0])

    # Configuration 3b: Shared sigma_prop, no sigma_add (use_proportional_sigma=True, use_additive_sigma=False)
    model_shared_prop_only = CompartmentalModel(
        ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
        dep_var_cols=["DV", "DV_alt"],
        dep_var_cols_src=["DV", "DV"],
        dep_var_cols_ode_output_idx=[0, 0],
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=common_pop,
        pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
        model_error_sigma=None,
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2), None],
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
        use_full_omega=False,
    )
    assert model_shared_prop_only._total_n_params == 4
    assert model_shared_prop_only.sigma_prop_unpack_map == {0: {"local": 0, "global": 3}, 1: {"local": 0, "global": 3}}
    _, opt_prop_only, _, _ = model_shared_prop_only.fit2(df, return_objective_bundle=True)
    unpacked_prop_only = _jittable_param_unpack(jnp.asarray(opt_prop_only), **model_shared_prop_only.unpacker_static_kwargs_)
    np.testing.assert_allclose(unpacked_prop_only["sigma_prop"], [0.2, 0.2])
    np.testing.assert_allclose(unpacked_prop_only["sigma2_add"], [0.0, 0.0])


def test_shared_covariate_column_multiple_coefficients_unpacking():
    """Verify covariate unpacking when a data fixed effect column (e.g. WT) is utilized by multiple coefficients."""
    dep_vars = {
        "cl": [ObjectiveFunctionColumn("cl", "WT", optimization_init_val=0.75, prior=(0.75, 0.20))],
        "vd": [ObjectiveFunctionColumn("vd", "WT", optimization_init_val=1.00, prior=(1.00, 0.15))],
    }

    model = CompartmentalModel(
        ode_t0_cols=["IC_0", "AMT"],
        conc_at_time_col="DV",
        dep_var_cols="DV",
        dep_var_cols_src="DV",
        dep_var_cols_ode_output_idx=0,
        subject_id_col="ID",
        time_col="TIME",
        population_coeff=[
            PopulationCoefficient("ka", optimization_init_val=1.6),
            PopulationCoefficient("cl", optimization_init_val=3.0),
            PopulationCoefficient("vd", optimization_init_val=35.0),
        ],
        dep_vars=dep_vars,
        pk_model_class=OneCompartmentAbsorption,
        model_error_sigma=AdditiveError(optimization_init_val=0.70),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    )

    theta_map = model.theta_unpack_map_

    # Verify qualified keys exist and map to distinct tensor indices
    assert "cl__WT" in theta_map
    assert "vd__WT" in theta_map
    assert ("cl", "WT") in theta_map
    assert ("vd", "WT") in theta_map
    assert theta_map["cl__WT"] == theta_map[("cl", "WT")]
    assert theta_map["vd__WT"] == theta_map[("vd", "WT")]
    assert theta_map["cl__WT"] != theta_map["vd__WT"]

    # CRITICAL: Verify that calling just "WT" fails with KeyError because it is ambiguous
    assert "WT" not in theta_map
    with pytest.raises(KeyError, match="WT"):
        _ = theta_map["WT"]

    # Verify auto-constructed regularization function with shared WT column
    reg_fn = model.objective_regularization_func
    base_pop = jnp.array([jnp.log(3.0), jnp.log(1.6), jnp.log(35.0)])  # cl=0, ka=1, vd=2
    base_omega2 = jnp.zeros((0, 0))
    base_sigma2_add = jnp.array([0.70**2])
    base_sigma_prop = jnp.array([0.0])
    base_theta = jnp.zeros(max(theta_map.values()) + 1)
    base_theta = base_theta.at[theta_map["cl__WT"]].set(0.75)
    base_theta = base_theta.at[theta_map["vd__WT"]].set(1.00)

    # 1. Base evaluation at prior means: 0.0 penalty
    # Verify ode_coeffs_idx_map_ and pop_coeff_unpack_map_ properties
    assert model.ode_coeffs_idx_map_ == {"cl": 0, "ka": 1, "vd": 2}
    assert model.pop_coeff_unpack_map_["cl"] == 0
    assert model.pop_coeff_unpack_map_["cl_pop"] == 0
    _, (pen_base, full_base) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=model.ode_coeffs_idx_map_,
        omega2=base_omega2,
        omega_unpack_map=model.omega_unpack_map_,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=model.sigma_add_idx_map_,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=model.sigma_prop_idx_map_,
        theta=base_theta,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_base, 0.0)
    assert jnp.allclose(full_base, 0.0)

    # 2. Perturb only cl__WT (+0.20)
    pert_theta_cl = base_theta.at[theta_map["cl__WT"]].set(base_theta[theta_map["cl__WT"]] + 0.20)
    exp_cl_pen = 1.0 / (2.0 * 0.20**2) * (0.20**2)  # 0.5
    _, (pen_cl, full_cl) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=model.pop_coeff_unpack_map_,
        omega2=base_omega2,
        omega_unpack_map=model.omega_unpack_map_,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=model.sigma_add_idx_map_,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=model.sigma_prop_idx_map_,
        theta=pert_theta_cl,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_cl, exp_cl_pen)
    cl_slot = 3 + 0 + 1 + 1 + theta_map["cl__WT"]
    vd_slot = 3 + 0 + 1 + 1 + theta_map["vd__WT"]
    assert jnp.isclose(full_cl[cl_slot], exp_cl_pen)
    assert full_cl[vd_slot] == 0.0

    # 3. Perturb only vd__WT (+0.15)
    pert_theta_vd = base_theta.at[theta_map["vd__WT"]].set(base_theta[theta_map["vd__WT"]] + 0.15)
    exp_vd_pen = 1.0 / (2.0 * 0.15**2) * (0.15**2)  # 0.5
    _, (pen_vd, full_vd) = reg_fn(
        0.0,
        log_pop_coeff=base_pop,
        pop_coeff_unpack_map=model.pop_coeff_unpack_map_,
        omega2=base_omega2,
        omega_unpack_map=model.omega_unpack_map_,
        sigma2_add=base_sigma2_add,
        sigma_add_unpack_map=model.sigma_add_idx_map_,
        sigma_prop=base_sigma_prop,
        sigma_prop_unpack_map=model.sigma_prop_idx_map_,
        theta=pert_theta_vd,
        theta_unpack_map=theta_map,
    )
    assert jnp.isclose(pen_vd, exp_vd_pen)
    assert jnp.isclose(full_vd[vd_slot], exp_vd_pen)
    assert full_vd[cl_slot] == 0.0


def test_fit2_without_post_fit_and_deferred_post_fit():
    """Verify that fit2(..., post_fit=False) performs optimization without diagnostics, and deferred post_fit() populates all outputs."""
    df = load_theoph_dataset()
    two_subjects = df["ID"].unique()[:2]
    df_small = df.loc[df["ID"].isin(two_subjects), :].copy()

    def build_model():
        return CompartmentalModel(
            model_name="test_post_fit_decoupling",
            ode_t0_cols=[["IC_0", "AMT"]],
            conc_at_time_col="DV",
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            dep_var_cols_ode_output_idx=[0],
            subject_id_col="ID",
            time_col="TIME",
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
            ],
            pk_model_class=[OneCompartmentAbsorption],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            model_error_sigma_prop=[ProportionalError(optimization_init_val=0.5)],
            jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
            use_full_omega=False,
        )

    # 1. Fit with post_fit=False
    model_deferred = build_model()
    fitted_deferred = model_deferred.fit2(df_small, ci_level=None, post_fit=False)

    # Check optimizer outputs are populated
    assert fitted_deferred.fit_result_ is not None
    assert fitted_deferred.fit_result_.post_fit_completed is False
    assert fitted_deferred.fit_result_.x is not None
    assert np.isfinite(fitted_deferred.fit_result_.fun)
    assert fitted_deferred.fit_result_.nit > 0
    assert repr(fitted_deferred.fit_result_)  # repr must not raise AttributeError

    # Check post-fit outputs are None
    assert fitted_deferred.fit_result_.pred_df is None
    assert fitted_deferred.fit_result_.param_summary is None
    assert fitted_deferred.fit_result_.aic is None
    assert fitted_deferred.fit_result_.bic is None
    assert fitted_deferred.fit_result_.metrics is None
    assert fitted_deferred.fit_result_.subject_ode_params_PRED is None
    assert fitted_deferred.fit_result_.subject_ode_params_IPRED is None
    assert fitted_deferred.fit_result_summary_ is None
    assert fitted_deferred.fit_result_subject_ode_params_ is None

    # 2. Call post_fit() manually
    fitted_deferred = fitted_deferred.post_fit(ci_level=None)
    assert fitted_deferred.fit_result_.post_fit_completed is True
    assert fitted_deferred.fit_result_.pred_df is not None
    assert len(fitted_deferred.fit_result_.pred_df) == 1
    assert isinstance(fitted_deferred.fit_result_.param_summary, pd.DataFrame)
    assert fitted_deferred.fit_result_.neg2ll is not None
    assert fitted_deferred.fit_result_.aic is not None
    assert fitted_deferred.fit_result_.bic is not None
    assert fitted_deferred.fit_result_.metrics is not None
    assert isinstance(fitted_deferred.fit_result_.subject_ode_params_PRED, pd.DataFrame)
    assert isinstance(fitted_deferred.fit_result_.subject_ode_params_IPRED, pd.DataFrame)
    assert fitted_deferred.fit_result_summary_ is not None
    assert fitted_deferred.fit_result_subject_ode_params_ is not None

    # 3. Fit with post_fit=True (default) and compare results
    model_direct = build_model()
    fitted_direct = model_direct.fit2(df_small, ci_level=None, post_fit=True)
    assert fitted_direct.fit_result_.post_fit_completed is True

    np.testing.assert_allclose(fitted_deferred.fit_result_.x, fitted_direct.fit_result_.x, rtol=1e-5)
    assert np.isclose(fitted_deferred.fit_result_.fun, fitted_direct.fit_result_.fun)
    assert np.isclose(fitted_deferred.fit_result_.neg2ll, fitted_direct.fit_result_.neg2ll)
    assert np.isclose(fitted_deferred.fit_result_.aic, fitted_direct.fit_result_.aic)
    assert np.isclose(fitted_deferred.fit_result_.bic, fitted_direct.fit_result_.bic)



