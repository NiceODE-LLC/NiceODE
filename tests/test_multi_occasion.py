from __future__ import annotations

import warnings
import jax
import numpy as np
import pandas as pd
import pytest
import jax.numpy as jnp

from niceode.diffeqs import OneCompartmentAbsorption, NimotuzumabTMDD
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ObjectiveFunctionColumn,
    OptimizerConfig,
    PopulationCoefficient,
    ProportionalError,
    calculate_cwres_cpred,
)
from tests.regression.helpers import load_theo_md_dataset


def test_multi_occasion_initialization_and_validation():
    """Verify occasion_col initialization, legacy aliases (occ_col, within_subj_dose_occ_col), and validation."""
    # 1. Alias deprecation warnings
    with pytest.deprecated_call(match="`occ_col` is deprecated"):
        model_alias1 = CompartmentalModel(
            pk_model_class=OneCompartmentAbsorption,
            occ_col="OCC",
            ode_t0_cols=["IC_0", "AMT"],
            model_error_sigma=AdditiveError(optimization_init_val=0.5),
        )
        assert model_alias1.occasion_col == "OCC"
        assert model_alias1.occ_col == "OCC"
        assert model_alias1.within_subj_dose_occ_col == "OCC"

    with pytest.deprecated_call(match="`within_subj_dose_occ_col` is deprecated"):
        model_alias2 = CompartmentalModel(
            pk_model_class=OneCompartmentAbsorption,
            within_subj_dose_occ_col="OCC",
            ode_t0_cols=["IC_0", "AMT"],
            model_error_sigma=AdditiveError(optimization_init_val=0.5),
        )
        assert model_alias2.occasion_col == "OCC"

    # Property setters
    model_alias1.occ_col = "NEW_OCC"
    assert model_alias1.occasion_col == "NEW_OCC"
    model_alias1.within_subj_dose_occ_col = "FINAL_OCC"
    assert model_alias1.occasion_col == "FINAL_OCC"

    # 2. Chronology validation errors
    # Missing occasion column
    df_missing_occ = pd.DataFrame({
        "SUBJID": [1, 1],
        "TIME": [0.0, 1.0],
        "DV": [0.0, 1.0],
        "AMT": [100.0, 0.0],
        "IC_0": [0.0, 0.0],
    })
    model_val = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="SUBJID",
        occasion_col="OCC",
        ode_t0_cols=["IC_0", "AMT"],
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )
    with pytest.raises(ValueError, match="occasion_col 'OCC' not found in data columns"):
        model_val._validate_data_chronology(df_missing_occ)

    # Non-monotonic occasion start times
    df_non_monotonic_occ = pd.DataFrame({
        "SUBJID": [1, 1, 1, 1],
        "OCC": [1, 1, 2, 2],
        "TIME": [10.0, 12.0, 5.0, 8.0],  # OCC 2 starts at t=5.0 < t=10.0
        "DV": [np.nan, 2.0, np.nan, 3.0],
        "AMT": [100.0, 0.0, 100.0, 0.0],
        "IC_0": [0.0, 0.0, 0.0, 0.0],
    })
    with pytest.raises(ValueError, match="Occasion start times must be monotonically non-decreasing"):
        model_val._validate_data_chronology(df_non_monotonic_occ, update_data_chronology=False)


def test_multi_occasion_analytical_zero_dose_chaining():
    """Verify that an OCC 1 + OCC 2 solve where OCC 2 has dose=0 exactly matches a continuous single-occasion solve."""
    # Parameter values: ka=1.5, cl=0.04, vd=0.5
    # Dose = 320.0 at t=0
    # OCC 1: t in [0.0, 2.0, 4.0, 8.0, 12.0]
    # OCC 2: t in [12.0, 14.0, 16.0, 20.0, 24.0] with dose = 0.0 at t=12.0

    # 1. Multi-occasion dataset
    df_multi = pd.DataFrame({
        "ID": [1] * 10,
        "OCC": [1] * 5 + [2] * 5,
        "TIME": [0.0, 2.0, 4.0, 8.0, 12.0, 12.0, 14.0, 16.0, 20.0, 24.0],
        "DV": [np.nan, 5.0, 8.0, 6.0, 4.0, np.nan, 3.0, 2.0, 1.0, 0.5],
        "AMT": [320.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # OCC 2 dose is 0
        "IC_0": [0.0] * 10,
    })

    model_multi = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )
    model_multi.fit2(df_multi, perform_fit=False, log_to_mlflow=False)

    # 2. Continuous single-occasion dataset
    df_single = pd.DataFrame({
        "ID": [1] * 9,
        "TIME": [0.0, 2.0, 4.0, 8.0, 12.0, 14.0, 16.0, 20.0, 24.0],
        "DV": [np.nan, 5.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 0.5],
        "AMT": [320.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "IC_0": [0.0] * 9,
    })

    model_single = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )
    model_single.fit2(df_single, perform_fit=False, log_to_mlflow=False)

    # Solve forward using 0th order worker
    # Unpack map: {'ka': 0, 'cl': 1, 'vd': 2}
    args_true = jnp.array([1.5, 0.04, 0.5], dtype=jnp.float64)

    # Single occasion solve
    solver_single = model_single.loss_static_kwargs_["compiled_ivp_solver_arr"][0]
    single_full, single_conc = solver_single(
        model_single.loss_static_kwargs_["ode_t0_vals"][0],
        args_true[None, :],
        model_single.loss_static_kwargs_["dose_mass"][0],
    )

    # Multi occasion solve
    solver_multi = model_multi.loss_static_kwargs_["compiled_ivp_solver_arr"][0]
    multi_full, multi_conc = solver_multi(
        model_multi.loss_static_kwargs_["ode_t0_vals"][0],
        args_true[None, :],
        model_multi.loss_static_kwargs_["dose_mass"][0],
        model_multi.loss_static_kwargs_["next_occ_teval_idx"][0],
        model_multi.loss_static_kwargs_["subject_occ_active_status_per_ode"][0],
    )

    # Extract observed predictions via masks
    single_obs_preds = np.asarray(single_conc[0][model_single.loss_static_kwargs_["time_mask_y"][0][0]])
    multi_obs_preds = np.asarray(multi_conc[0][model_multi.loss_static_kwargs_["time_mask_y"][0][0]])

    # Because OCC 2 at t=12.0 has AMT=0.0 and carries forward the exact state from OCC 1 at t=12.0,
    # the predictions for the observations on [14, 16, 20, 24] must match the continuous single-occasion solve
    np.testing.assert_allclose(multi_obs_preds, single_obs_preds, rtol=1e-4, atol=1e-4)


def test_multi_occasion_superposition_with_dose():
    """Verify that multiple doses across occasions accumulate state carryover plus new dose."""
    df_superposition = pd.DataFrame({
        "ID": [1] * 8,
        "OCC": [1] * 4 + [2] * 4,
        "TIME": [0.0, 2.0, 6.0, 12.0, 12.0, 14.0, 18.0, 24.0],
        "DV": [np.nan, 5.0, 6.0, 3.0, np.nan, 7.0, 8.0, 4.0],
        "AMT": [320.0, 0.0, 0.0, 0.0, 320.0, 0.0, 0.0, 0.0],
        "IC_0": [0.0] * 8,
    })

    model = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )
    model.fit2(df_superposition, perform_fit=False, log_to_mlflow=False)

    args_true = jnp.array([1.5, 0.04, 0.5], dtype=jnp.float64)
    solver = model.loss_static_kwargs_["compiled_ivp_solver_arr"][0]

    multi_full, multi_conc = solver(
        model.loss_static_kwargs_["ode_t0_vals"][0],
        args_true[None, :],
        model.loss_static_kwargs_["dose_mass"][0],
        model.loss_static_kwargs_["next_occ_teval_idx"][0],
        model.loss_static_kwargs_["subject_occ_active_status_per_ode"][0],
    )

    # In OCC 2 (relative time tau=2.0, i.e., TIME=14.0):
    # Concentration should be higher than in OCC 1 (tau=2.0, TIME=2.0) due to accumulation of carryover mass
    n_tau = len(model.global_tp_eval[0])
    c_occ1_t2 = float(multi_conc[0, 1])  # tau=2.0 in OCC 1
    c_occ2_t2 = float(multi_conc[0, n_tau + 1])  # tau=2.0 in OCC 2
    assert c_occ2_t2 > c_occ1_t2


def test_multi_occasion_unequal_occasions_masking():
    """Verify that subjects with unequal occasion counts are handled and masked properly without NaNs."""
    df_unequal = pd.DataFrame({
        "ID": [1, 1, 1, 1, 2, 2],
        "OCC": [1, 1, 2, 2, 1, 1],  # Subject 1 has OCC 1 & 2; Subject 2 has OCC 1 only
        "TIME": [0.0, 2.0, 12.0, 14.0, 0.0, 2.0],
        "DV": [np.nan, 5.0, np.nan, 4.0, np.nan, 6.0],
        "AMT": [320.0, 0.0, 320.0, 0.0, 320.0, 0.0],
        "IC_0": [0.0] * 6,
    })

    model = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )
    model.fit2(df_unequal, perform_fit=False, log_to_mlflow=False)

    assert model.n_occ == 2
    active_status = model.subject_occ_active_status_per_ode[0]
    # Subject 1 active in OCC 1 and 2; Subject 2 active in OCC 1, inactive in OCC 2
    assert active_status[0, 0] == True
    assert active_status[0, 1] == True
    assert active_status[1, 0] == True
    assert active_status[1, 1] == False

    args_true = jnp.array([[1.5, 0.04, 0.5], [1.5, 0.04, 0.5]], dtype=jnp.float64)
    solver = model.loss_static_kwargs_["compiled_ivp_solver_arr"][0]

    multi_full, multi_conc = solver(
        model.loss_static_kwargs_["ode_t0_vals"][0],
        args_true,
        model.loss_static_kwargs_["dose_mass"][0],
        model.loss_static_kwargs_["next_occ_teval_idx"][0],
        model.loss_static_kwargs_["subject_occ_active_status_per_ode"][0],
    )

    # Subject 2 OCC 2 output should be zeros (due to inactive branch)
    n_tau = len(model.global_tp_eval[0])
    subj2_occ2_conc = np.asarray(multi_conc[1, n_tau:])
    assert np.all(subj2_occ2_conc == 0.0)
    assert not np.any(np.isnan(multi_conc))


def test_multi_occasion_theo_md_fit_and_prediction():
    """Integration test fitting OneCompartmentAbsorption on the 12-subject 7-occasion theo_md dataset."""
    df_theo_md = load_theo_md_dataset()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.6),
        PopulationCoefficient("cl", optimization_init_val=3.0),
        PopulationCoefficient("vd", optimization_init_val=32.0),
    ]

    model = CompartmentalModel(
        model_name="Theo_MD_OneCmpt",
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="dosing_occasion__OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )

    model.fit2(df_theo_md, log_to_mlflow=False)

    assert model.fit_result_ is not None
    assert np.isfinite(model.fit_result_.neg2ll)
    assert model.fit_result_.neg2ll > 0.0

    # Verify canonical dosing_occasion__OCC column in pred_df
    pred_df = model.fit_result_.pred_df[0]
    assert "dosing_occasion__OCC" in pred_df.columns
    assert np.array_equal(pred_df["dosing_occasion__OCC"].values, df_theo_md.dropna(subset=["DV"])["dosing_occasion__OCC"].values)
    assert "pop_pred_DV__PRED" in pred_df.columns
    assert "indiv_pred_DV__IPRED" in pred_df.columns

    # Verify get_diagnostic_df()
    diag_df = model.get_diagnostic_df()
    assert "dosing_occasion__OCC" in diag_df.columns

    # Verify predict() produces PRED, IPRED, and dosing_occasion__OCC
    pred_out = model.predict()
    assert isinstance(pred_out, pd.DataFrame)
    assert "pop_pred_DV__PRED" in pred_out.columns
    assert "indiv_pred_DV__IPRED" in pred_out.columns
    assert "dosing_occasion__OCC" in pred_out.columns


def test_multi_occasion_tmdd_receptor_carryover():
    """Verify that nonlinear target-mediated drug disposition (TMDD) preserves receptor carryover across occasions."""
    df_tmdd = pd.DataFrame({
        "ID": [1] * 8,
        "OCC": [1] * 4 + [2] * 4,
        "TIME": [0.0, 1.0, 7.0, 14.0, 14.0, 15.0, 21.0, 28.0],
        "DV": [np.nan, 20.0, 5.0, 0.5, np.nan, 22.0, 6.0, 0.8],
        "AMT": [100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
        "IC_1": [0.0] * 8,
        "IC_2": [0.0] * 8,
    })

    model = CompartmentalModel(
        pk_model_class=NimotuzumabTMDD,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["AMT", "IC_1", "IC_2"],
        model_error_sigma=AdditiveError(optimization_init_val=0.5),
    )
    model.fit2(df_tmdd, perform_fit=False, log_to_mlflow=False)

    param_dict = {'cl': 0.05, 'v1': 3.0, 'Q': 0.02, 'v2': 2.0, 'kss': 0.1, 'kint': 0.2, 'ksyn': 0.1, 'kdeg': 0.1}
    idx_map = model.ode_coeffs_idx_map_
    args_true = jnp.zeros(len(idx_map), dtype=jnp.float64)
    for k, v in param_dict.items():
        args_true = args_true.at[idx_map[k]].set(v)
    solver = model.loss_static_kwargs_["compiled_ivp_solver_arr"][0]

    multi_full, multi_conc = solver(
        model.loss_static_kwargs_["ode_t0_vals"][0],
        args_true[None, :],
        model.loss_static_kwargs_["dose_mass"][0],
        model.loss_static_kwargs_["next_occ_teval_idx"][0],
        model.loss_static_kwargs_["subject_occ_active_status_per_ode"][0],
    )

    n_tau = len(model.global_tp_eval[0])
    # multi_full has shape (1, 2 * n_tau, 3) where state index 2 is receptor eff
    r_initial_occ1 = float(multi_full[0, 0, 2])
    # Baseline receptor is ksyn / kdeg = 1.0
    assert np.isclose(r_initial_occ1, 1.0, atol=1e-3)

    # At end of OCC 1 (tau = 14.0), receptor has depleted
    idx_tau14 = int(np.searchsorted(model.global_tp_eval[0], 14.0))
    r_end_occ1 = float(multi_full[0, idx_tau14, 2])
    assert r_end_occ1 < 1.0

    # At start of OCC 2 (tau = 0.0, flat index n_tau), receptor should carry over r_end_occ1
    r_start_occ2 = float(multi_full[0, n_tau, 2])
    assert np.isclose(r_start_occ2, r_end_occ1, atol=1e-4)
    assert r_start_occ2 < 1.0

    # Central drug concentration at start of OCC 2 carries over previous conc + new dose / v1
    c_end_occ1 = float(multi_full[0, idx_tau14, 0])
    c_start_occ2 = float(multi_full[0, n_tau, 0])
    expected_c_start2 = c_end_occ1 + 100.0 / 3.0  # dose 100.0 / v1 3.0
    assert np.isclose(c_start_occ2, expected_c_start2, atol=1e-5)


def _make_synthetic_iov_df() -> pd.DataFrame:
    """Create a 3-subject, 2-occasion synthetic PK dataset with unequal occasions for Subject 3."""
    rows = []
    # Subject 1: OCC 1 and OCC 2
    for occ, t0, cl_true, vd_true in [(1, 0.0, 3.2, 30.0), (2, 24.0, 2.5, 34.0)]:
        for tau in [0.0, 1.0, 2.0, 4.0, 8.0]:
            t = t0 + tau
            amt = 300.0 if tau == 0.0 else 0.0
            ka = 1.5
            ke = cl_true / vd_true
            conc = (300.0 / vd_true) * (ka / (ka - ke)) * (np.exp(-ke * tau) - np.exp(-ka * tau))
            dv = np.nan if tau == 0.0 else float(conc)
            rows.append({"ID": 1, "OCC": occ, "TIME": t, "DV": dv, "AMT": amt, "IC_0": 0.0, "WT": 70.0})

    # Subject 2: OCC 1 and OCC 2
    for occ, t0, cl_true, vd_true in [(1, 0.0, 2.6, 28.0), (2, 24.0, 3.6, 31.0)]:
        for tau in [0.0, 1.0, 2.0, 4.0, 8.0]:
            t = t0 + tau
            amt = 300.0 if tau == 0.0 else 0.0
            ka = 1.5
            ke = cl_true / vd_true
            conc = (300.0 / vd_true) * (ka / (ka - ke)) * (np.exp(-ke * tau) - np.exp(-ka * tau))
            dv = np.nan if tau == 0.0 else float(conc)
            rows.append({"ID": 2, "OCC": occ, "TIME": t, "DV": dv, "AMT": amt, "IC_0": 0.0, "WT": 80.0})

    # Subject 3: OCC 1 only (K_3 = 1 < K_max = 2)
    for occ, t0, cl_true, vd_true in [(1, 0.0, 3.0, 32.0)]:
        for tau in [0.0, 1.0, 2.0, 4.0, 8.0]:
            t = t0 + tau
            amt = 300.0 if tau == 0.0 else 0.0
            ka = 1.5
            ke = cl_true / vd_true
            conc = (300.0 / vd_true) * (ka / (ka - ke)) * (np.exp(-ke * tau) - np.exp(-ka * tau))
            dv = np.nan if tau == 0.0 else float(conc)
            rows.append({"ID": 3, "OCC": occ, "TIME": t, "DV": dv, "AMT": amt, "IC_0": 0.0, "WT": 65.0})

    return pd.DataFrame(rows)


def test_iov_collinearity_preflight_validation():
    """Verify that max_i K_i <= 1 with both IIV and IOV on the same parameter raises ValueError, while mixed K_i succeeds."""
    df_mixed = _make_synthetic_iov_df()
    df_single_occ_only = df_mixed[df_mixed["OCC"] == 1].copy()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.15,
        ),
        PopulationCoefficient("vd", optimization_init_val=32.0, fix_param_value=True),
    ]

    model_bad = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        log_to_mlflow=False,
    )
    with pytest.raises(ValueError, match="Structural identifiability error"):
        model_bad.fit2(df_single_occ_only, perform_fit=False, log_to_mlflow=False)

    # Mixed K_i (Subjects 1 & 2 have K=2, Subject 3 has K=1 -> max_i K_i = 2 > 1) must succeed
    model_ok = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        log_to_mlflow=False,
    )
    model_ok.fit2(df_mixed, perform_fit=False, log_to_mlflow=False)
    assert model_ok.n_occ == 2


def test_iov_padded_occasion_invariance():
    """Verify that appending an inactive padded occasion leaves the OFV and outer gradients unchanged to machine precision."""
    df_base = _make_synthetic_iov_df()
    # Keep only OCC 1 and OCC 2 for Subjects 1 and 2 (both active in OCC 1 & 2)
    df_two_occ = df_base[df_base["ID"].isin([1, 2])].copy()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.15,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=31.0,
            subject_level_intercept=False,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.12,
        ),
    ]

    model_k2 = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.3),
        log_to_mlflow=False,
    )
    _, x0_k2, loss_kw_k2, _ = model_k2.fit2(df_two_occ, return_objective_bundle=True, log_to_mlflow=False)
    unpack_kw_k2 = model_k2.unpacker_static_kwargs_
    x_eval = np.asarray(x0_k2, dtype=np.float64) + np.array([0.05, -0.03, 0.04, 0.02, -0.04, 0.03, -0.02])
    loss_k2, grad_k2 = model_k2._jax_obj_and_grad_(x_eval)

    # Now construct a manually padded K=3 version of the exact same 2-subject problem
    # by appending an all-inactive 3rd occasion slice to the static tensors
    from niceode.jax_utils import create_jax_objective, LossStaticKwargs, UnpackerStaticKwargs

    n_subj = 2
    n_tau = len(model_k2.global_tp_eval[0])

    # Pad ode_t0_vals: (n_subj, 2, 2) -> (n_subj, 3, 2)
    t0_k2 = np.asarray(loss_kw_k2["ode_t0_vals"][0])
    t0_k3 = np.pad(t0_k2, ((0, 0), (0, 1), (0, 0)), mode="constant", constant_values=0.0)

    # Pad dose_mass: (n_subj, 2) -> (n_subj, 3)
    dose_k2 = np.asarray(loss_kw_k2["dose_mass"][0])
    dose_k3 = np.pad(dose_k2, ((0, 0), (0, 1)), mode="constant", constant_values=0.0)

    # Pad next_occ_teval_idx: (n_subj, 2) -> (n_subj, 3)
    nxt_k2 = np.asarray(loss_kw_k2["next_occ_teval_idx"][0])
    nxt_k3 = np.pad(nxt_k2, ((0, 0), (0, 1)), mode="constant", constant_values=0)

    # Pad subject_occ_active_status_per_ode: (n_subj, 2) -> (n_subj, 3) with False in slot k=2
    act_k2 = np.asarray(loss_kw_k2["subject_occ_active_status_per_ode"][0])
    act_k3 = np.pad(act_k2, ((0, 0), (0, 1)), mode="constant", constant_values=False)

    # Pad padded_y and time_mask_y: (n_subj, 2 * n_tau) -> (n_subj, 3 * n_tau)
    py_k2 = np.asarray(loss_kw_k2["padded_y"][0])
    py_k3 = np.pad(py_k2, ((0, 0), (0, n_tau)), mode="constant", constant_values=0.0)

    tm_k2 = np.asarray(loss_kw_k2["time_mask_y"][0])
    tm_k3 = np.pad(tm_k2, ((0, 0), (0, n_tau)), mode="constant", constant_values=False)

    # Pad time_mask_J: (n_subj, 3 * n_tau, n_iiv + 3 * n_iov) where n_iiv=1, n_iov=2 -> n_b = 1 + 6 = 7
    tm_J_k3 = np.repeat(tm_k3[:, :, None], 1 + 3 * 2, axis=2)

    # Pad obs_error_group_idx_add_arr and obs_error_group_idx_prop_arr: (n_subj, 2 * n_tau) -> (n_subj, 3 * n_tau) with -1
    grp_add_k2 = np.asarray(loss_kw_k2["obs_error_group_idx_add_arr"][0])
    grp_add_k3 = np.pad(grp_add_k2, ((0, 0), (0, n_tau)), mode="constant", constant_values=-1)
    grp_prop_k2 = np.asarray(loss_kw_k2["obs_error_group_idx_prop_arr"][0])
    grp_prop_k3 = np.pad(grp_prop_k2, ((0, 0), (0, n_tau)), mode="constant", constant_values=-1)

    loss_kw_k3 = dict(loss_kw_k2)
    loss_kw_k3.update({
        "ode_t0_vals": [jnp.asarray(t0_k3)],
        "dose_mass": [jnp.asarray(dose_k3)],
        "next_occ_teval_idx": [jnp.asarray(nxt_k3)],
        "subject_occ_active_status_per_ode": [jnp.asarray(act_k3)],
        "padded_y": [jnp.asarray(py_k3)],
        "time_mask_y": [jnp.asarray(tm_k3)],
        "time_mask_J": [jnp.asarray(tm_J_k3)],
        "obs_error_group_idx_add_arr": [jnp.asarray(grp_add_k3, dtype=jnp.int32)],
        "obs_error_group_idx_prop_arr": [jnp.asarray(grp_prop_k3, dtype=jnp.int32)],
        "n_occ": 3,
    })
    unpack_kw_k3 = dict(unpack_kw_k2)
    unpack_kw_k3["n_occ"] = 3
    unpack_kw_k3["padded_y_len"] = [3 * n_tau]

    (_, _, obj_and_grad_k3), _ = create_jax_objective(
        unpacker_static_kwargs=UnpackerStaticKwargs(**unpack_kw_k3),
        loss_static_kwargs=LossStaticKwargs(**loss_kw_k3),
        jittable_loss=model_k2.jax_loss,
        jit_returns=True,
    )
    loss_k3, grad_k3 = obj_and_grad_k3(jnp.asarray(x_eval))
    loss_k2_val = loss_k2[0] if isinstance(loss_k2, tuple) else loss_k2
    loss_k3_val = loss_k3[0] if isinstance(loss_k3, tuple) else loss_k3

    np.testing.assert_allclose(float(loss_k3_val), float(loss_k2_val), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(np.asarray(grad_k3), np.asarray(grad_k2), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("reset_state", [False, True])
def test_iov_gradients_vs_finite_difference(reset_state: bool):
    """Verify IOV outer gradients (including omega_IOV, fixed effects via J_conc_wrt_theta, and kappa on Vd) against central finite differences."""
    from niceode.jax_utils import FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE

    df = _make_synthetic_iov_df()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=False),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            fix_param_value=False,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.18,
        ),
        PopulationCoefficient(
            "vd",
            optimization_init_val=31.0,
            fix_param_value=False,
            subject_level_intercept=False,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.15,
        ),
    ]

    # Use `FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE` (`use_unsafe_curvature_grad=True`)
    # so the outer AD graph differentiates through J_b in ln|0.5 H_GN + Omega^-1|, matching the
    # exact total derivative measured by forward central finite differences on fixed effects as well.
    model = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        reset_state_on_occasion=reset_state,
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.4),
        model_error_sigma_prop=ProportionalError(optimization_init_val=0.1),
        jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
        log_to_mlflow=False,
    )

    _, x0, _, _ = model.fit2(df, return_objective_bundle=True, log_to_mlflow=False)
    obj_and_grad = jax.jit(model._jax_obj_and_grad_)

    x0 = np.asarray(x0, dtype=np.float64)
    _, grad_val = obj_and_grad(x0)
    ad_grad = np.asarray(grad_val, dtype=np.float64)

    eps = 1e-6
    fd_grad = np.zeros_like(x0)
    for p_idx in range(len(x0)):
        x_plus = np.copy(x0)
        x_plus[p_idx] += eps
        lp, _ = obj_and_grad(x_plus)
        lp = lp[0] if isinstance(lp, tuple) else lp

        x_minus = np.copy(x0)
        x_minus[p_idx] -= eps
        lm, _ = obj_and_grad(x_minus)
        lm = lm[0] if isinstance(lm, tuple) else lm

        fd_grad[p_idx] = float(lp - lm) / (2.0 * eps)

    assert np.all(np.isfinite(ad_grad))
    np.testing.assert_allclose(ad_grad, fd_grad, rtol=0.05, atol=0.3)


def test_iov_covariate_nan_validation_and_occasion_varying_covariates():
    """Verify ValueError on NaN covariates, 4D slicing for static covariates, and 5D tensor + finite gradients for occasion-varying covariates."""
    df = _make_synthetic_iov_df()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.15,
        ),
        PopulationCoefficient("vd", optimization_init_val=31.0, fix_param_value=True),
    ]
    dep_vars = {
        "cl": [
            ObjectiveFunctionColumn(
                coeff_name="cl",
                column_name="WT",
                model_method="allometric",
                allometric_norm_value=70.0,
                optimization_init_val=0.75,
            )
        ]
    }

    # 1. NaN in covariate column must raise ValueError (no behind-the-scenes imputation)
    df_nan = df.copy()
    df_nan.loc[df_nan.index[2], "WT"] = np.nan
    model_nan = CompartmentalModel(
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
        log_to_mlflow=False,
    )
    with pytest.raises(ValueError, match="contain missing \\(NaN\\) values"):
        model_nan.fit2(df_nan, perform_fit=False, log_to_mlflow=False)

    # 2. Time-invariant WT across occasions -> post-prep sliced to 4D (n_subjects, n_odes, n_features, n_pop)
    model_static_cov = CompartmentalModel(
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
        log_to_mlflow=False,
    )
    _, _, loss_kw_static, _ = model_static_cov.fit2(df, return_objective_bundle=True, log_to_mlflow=False)
    assert loss_kw_static["theta_data"].shape == (3, 1, 3, 3)

    # 3. Occasion-varying WT -> keeps 5D (n_subjects, n_occ, n_odes, n_features, n_pop) with 0.0 in inactive slot (Subj 3, OCC 2)
    df_occ_cov = df.copy()
    df_occ_cov.loc[(df_occ_cov["ID"] == 1) & (df_occ_cov["OCC"] == 2), "WT"] = 78.0
    model_occ_cov = CompartmentalModel(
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
        log_to_mlflow=False,
    )
    _, x0_occ, loss_kw_occ, _ = model_occ_cov.fit2(df_occ_cov, return_objective_bundle=True, log_to_mlflow=False)
    td_occ = np.asarray(loss_kw_occ["theta_data"])
    assert td_occ.shape == (3, 2, 1, 3, 3)
    # Subject 3 (index 2) is inactive on OCC 2 (index 1) -> structural padding slice must be strictly 0.0
    assert np.all(td_occ[2, 1, :, :, :] == 0.0)

    loss_val, grad_val = model_occ_cov._jax_obj_and_grad_(np.asarray(x0_occ, dtype=np.float64))
    assert np.isfinite(float(loss_val[0] if isinstance(loss_val, tuple) else loss_val))
    assert np.all(np.isfinite(np.asarray(grad_val)))


def test_iov_fit_post_fit_shrinkage_and_predict_semantics():
    """Verify end-to-end IOV fit2, post_fit kappa-shrinkage (ignoring inactive occasions), and predict() semantics."""
    df = _make_synthetic_iov_df()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.18,
        ),
        PopulationCoefficient("vd", optimization_init_val=31.0, fix_param_value=True),
    ]

    model = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.25),
        optimizer_config=OptimizerConfig(scipy_maxiter=15),
        log_to_mlflow=False,
    )
    model.fit2(df, post_fit=True, log_to_mlflow=False)

    # 1. Verify omega_iov row in fit_result_summary_ and shrinkage computation
    summary = model.fit_result_summary_
    iov_rows = summary[summary["occasion_level_intercept"] == True]
    assert len(iov_rows) == 1
    assert "iov_cl" in model.fit_result_.shrinkage.index

    # Verify kappa-shrinkage is computed strictly over active occasions (5 active out of 6 total slots)
    b_i_arr = np.asarray(model.fit_result_.b_i, dtype=np.float64)
    assert b_i_arr.shape == (3, 1 + 2 * 1)  # 1 eta + 2 kappas
    # Subject 3 (index 2) is inactive in OCC 2 -> kappa_{2, 1} must be 0.0
    assert np.isclose(b_i_arr[2, 2], 0.0, atol=1e-12)

    active_mask = np.asarray(model.subject_occ_active_status_per_ode[0], dtype=bool)
    kappas_2d = b_i_arr[:, 1:].reshape(3, 2)
    active_kappas = kappas_2d[active_mask]
    assert len(active_kappas) == 5
    omega_iov_cl = float(np.asarray(model.fit_result_predict_input_params_["omega_iov"])[0])
    expected_kappa_shrinkage = (1.0 - (float(np.std(active_kappas, ddof=0)) / omega_iov_cl)) * 100.0
    np.testing.assert_allclose(model.fit_result_.shrinkage["iov_cl"], expected_kappa_shrinkage, rtol=1e-10)

    # 2. Verify predict(include_iov_effects=True) vs predict(include_iov_effects=False)
    pred_with_iov = model.predict(include_iov_effects=True)
    pred_no_iov = model.predict(include_iov_effects=False)
    assert not np.allclose(
        pred_with_iov["indiv_pred_DV__IPRED"].to_numpy(),
        pred_no_iov["indiv_pred_DV__IPRED"].to_numpy(),
    )

    # 3. Verify predict() for a known subject (ID=1) on a new unseen occasion (OCC=3)
    # uses fitted eta_1* with kappa_{1, new} = 0 (matching include_iov_effects=False on the same profile)
    df_new_occ = df[(df["ID"] == 1) & (df["OCC"] == 1)].copy()
    df_new_occ["OCC"] = 3
    pred_new_occ = model.predict(data=df_new_occ, include_iov_effects=True)
    pred_occ1_no_iov = model.predict(
        data=df[(df["ID"] == 1) & (df["OCC"] == 1)].copy(),
        include_iov_effects=False,
    )
    np.testing.assert_allclose(
        pred_new_occ["indiv_pred_DV__IPRED"].to_numpy(),
        pred_occ1_no_iov["indiv_pred_DV__IPRED"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_iov_cwres_and_iwres_diagnostics_unequal_occasions():
    """Verify that CWRES and IWRES diagnostics succeed under IOV with unequal occasions (K_3 < K_max).

    Ensures:
    1. get_diagnostic_df() returns finite CWRES and IWRES for all observed rows.
    2. Inactive occasion slots in cpred_padded_list and cwres_padded_list are strictly 0.0 (no NaNs).
    3. Empirical CWRES standard deviation across active observations is finite and reasonably scaled.
    """
    df = _make_synthetic_iov_df()

    pop_coeffs = [
        PopulationCoefficient("ka", optimization_init_val=1.5, fix_param_value=True),
        PopulationCoefficient(
            "cl",
            optimization_init_val=3.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.25,
            occasion_level_intercept=True,
            occasion_level_intercept_sd_init_val=0.18,
        ),
        PopulationCoefficient("vd", optimization_init_val=31.0, fix_param_value=True),
    ]

    model = CompartmentalModel(
        pk_model_class=OneCompartmentAbsorption,
        groupby_col="ID",
        occasion_col="OCC",
        time_col="TIME",
        dep_var_cols="DV",
        dose_col="AMT",
        ode_t0_cols=["IC_0", "AMT"],
        population_coeff=pop_coeffs,
        model_error_sigma=AdditiveError(optimization_init_val=0.25),
        optimizer_config=OptimizerConfig(scipy_maxiter=15),
        log_to_mlflow=False,
    )
    model.fit2(df, post_fit=True, log_to_mlflow=False)

    # 1. Extract diagnostic DataFrame
    diag_df = model.get_diagnostic_df()
    assert "CWRES" in diag_df.columns
    assert "IWRES" in diag_df.columns

    # Active observations: all observed rows must have finite CWRES and IWRES
    assert len(diag_df) > 0
    assert np.all(np.isfinite(diag_df["CWRES"].to_numpy(dtype=np.float64)))
    assert np.all(np.isfinite(diag_df["IWRES"].to_numpy(dtype=np.float64)))

    # 2. Check padded residual arrays for inactive occasion masking
    loss_payload = (
        model.fit_result_._loss_bundle[1]
        if hasattr(model.fit_result_, "_loss_bundle") and model.fit_result_._loss_bundle is not None
        else model.evaluate_objective(return_aux=True)[1]
    )
    cpred_padded, cwres_padded = calculate_cwres_cpred(loss_payload, model.loss_static_kwargs_)

    # Shape: (n_subj=3, n_occ * n_tau)
    n_tau = len(model.global_tp_eval[0])
    # Entire padded arrays must have no NaNs
    assert not np.any(np.isnan(cpred_padded[0]))
    assert not np.any(np.isnan(cwres_padded[0]))

    # Subject 3 (index 2) is inactive in OCC 2 (slice n_tau to 2*n_tau)
    assert np.all(cpred_padded[0][2, n_tau : 2 * n_tau] == 0.0)
    assert np.all(cwres_padded[0][2, n_tau : 2 * n_tau] == 0.0)

    # 3. Empirical CWRES standard deviation across active observations is finite and reasonably scaled
    cwres_std = float(np.std(diag_df["CWRES"].to_numpy(dtype=np.float64)))
    assert np.isfinite(cwres_std)
    assert 0.5 <= cwres_std <= 2.0
    iwres_std = float(np.std(diag_df["IWRES"].to_numpy(dtype=np.float64)))
    assert np.isfinite(iwres_std)



