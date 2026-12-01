"""Combinatorial parameterization test suite for CompartmentalModel.

Covers Protocols A through E:
- Protocol A: Parameter Fixity & Variance Indexing Matrix (A.1 to A.7)
- Protocol B: Random Effects & Empirical Bayes Hierarchy (B.1 to B.5)
- Protocol C: Multi-ODE Topology & Heterogeneous Error Models (C.1 to C.4)
- Protocol D: Dependent Variable Partitioning & Coalescing Integrity (D.1 to D.3)
- Protocol E: Prediction Scope & Cohort Generalization (E.1 to E.6)
"""

from __future__ import annotations

import warnings
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from niceode.diffeqs import OneCompartmentAbsorption, OneCompartmentAbsorption2
from niceode.eval_utils import extract_diagnostic_df
from niceode.jax_utils import _jittable_param_unpack
from niceode.utils import (
    AdditiveError,
    CompartmentalModel,
    ObjectiveFunctionColumn,
    OptimizerConfig,
    PopulationCoefficient,
    ProportionalError,
    ToleranceConfig,
)
from tests.regression.helpers import extract_publication_tolerances, load_theoph_dataset


# ==============================================================================
# Shared Lightweight Fixtures
# ==============================================================================


@pytest.fixture(scope="module")
def theoph_3subj() -> pd.DataFrame:
    """3-subject Theophylline dataset (IDs 1, 2, 3) with coalesced DV."""
    df = load_theoph_dataset().copy()
    df["DV"] = df["DV"].combine_first(df["DV_alt"])
    return df[df["ID"].isin([1, 2, 3])].copy()


@pytest.fixture(scope="module")
def theoph_2ode_3subj() -> pd.DataFrame:
    """3-subject Theophylline dataset partitioned across DV and DV_alt."""
    df = load_theoph_dataset().copy()
    return df[df["ID"].isin([1, 2, 3])].copy()


@pytest.fixture(scope="module")
def fitted_theoph_1ode(theoph_3subj: pd.DataFrame) -> CompartmentalModel:
    """Single-ODE model fitted once on 3 subjects with 3 random effects."""
    tol_cfg = extract_publication_tolerances()
    model = CompartmentalModel(
        model_name="theoph_1ode_fixture",
        pk_model_class=[OneCompartmentAbsorption],
        dep_var_cols=["DV"],
        dep_var_cols_src=["DV"],
        groupby_col="ID",
        time_col="TIME",
        dose_col="AMT",
        ode_t0_cols=[["IC_0", "AMT"]],
        population_coeff=[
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
        ],
        model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
        model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2)],
        use_full_omega=False,
        use_surrogate_neg2ll=True,
        tolerance_config=tol_cfg,
        optimizer_config=OptimizerConfig(scipy_maxiter=2),
        log_to_mlflow=False,
    )
    model.fit2(theoph_3subj, post_fit=True, log_to_mlflow=False)
    return model


# ==============================================================================
# Protocol A: Parameter Fixity & Variance Indexing Matrix
# ==============================================================================


class TestProtocolAParameterFixity:
    """Tests for parameter fixity combinations across population coeffs, omegas, and sigmas."""

    @pytest.mark.parametrize(
        "case_name,pop_coeffs,error_sigma,expected_n_opt",
        [
            (
                "A.1_all_free",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                    PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                    PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=False)],
                7,  # 3 pop + 1 sigma + 3 omega
            ),
            (
                "A.2_partially_fixed_pop",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                    PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=False, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                    PopulationCoefficient("vd", optimization_init_val=35.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=False)],
                5,  # 1 pop (cl) + 1 sigma + 3 omega
            ),
            (
                "A.3_all_pop_fixed_error_free",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6, fix_subject_level_effect=True),
                    PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, fix_subject_level_effect=True),
                    PopulationCoefficient("vd", optimization_init_val=35.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1, fix_subject_level_effect=True),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=False)],
                1,  # 0 pop + 1 sigma + 0 omega
            ),
            (
                "A.4_all_pop_fixed_omega_free",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                    PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                    PopulationCoefficient("vd", optimization_init_val=35.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=True)],
                3,  # 0 pop + 0 sigma + 3 omega
            ),
            (
                "A.5_error_fixed_pop_free",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                    PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                    PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=True)],
                6,  # 3 pop + 0 sigma + 3 omega
            ),
            (
                "A.6_fixed_omega_variances",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6, fix_subject_level_effect=True),
                    PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, fix_subject_level_effect=False),
                    PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1, fix_subject_level_effect=True),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=False)],
                5,  # 3 pop + 1 sigma + 1 omega (cl)
            ),
            (
                "A.7_fully_fixed",
                [
                    PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6, fix_subject_level_effect=True),
                    PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, fix_subject_level_effect=True),
                    PopulationCoefficient("vd", optimization_init_val=35.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1, fix_subject_level_effect=True),
                ],
                [AdditiveError(optimization_init_val=0.7, fix_param_value=True)],
                0,  # 0 optimized parameters
            ),
        ],
    )
    def test_protocol_a_tier1_fast_evaluation(
        self,
        theoph_3subj: pd.DataFrame,
        case_name: str,
        pop_coeffs: list[PopulationCoefficient],
        error_sigma: list[AdditiveError],
        expected_n_opt: int,
    ):
        """Tier 1: Verify parameter unpacking, indexing, and loss evaluation in <0.05s."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name=f"proto_a_{case_name}",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=pop_coeffs,
            model_error_sigma=error_sigma,
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            log_to_mlflow=False,
        )
        obj_fn, opt_params, static_kwargs, mdl = model.fit2(
            theoph_3subj, return_objective_bundle=True, log_to_mlflow=False
        )

        assert len(opt_params) == expected_n_opt, f"Expected {expected_n_opt} opt params, got {len(opt_params)}"

        # Evaluate objective loss at initial parameters
        res = obj_fn(jnp.asarray(opt_params, dtype=jnp.float64))
        loss_val = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss_val), f"Loss is not finite: {loss_val}"

        # Verify parameter unpacking
        unpacked = _jittable_param_unpack(jnp.asarray(opt_params, dtype=jnp.float64), **mdl.unpacker_static_kwargs_)
        assert "pop_coeff" in unpacked
        assert "omega2" in unpacked
        assert "sigma2_add" in unpacked

    def test_protocol_a6_tier2_partially_fixed_omega_e2e(self, theoph_3subj: pd.DataFrame):
        """Tier 2: End-to-end fit with fixed omega variances verifying SE=NaN for fixed params."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_a6_e2e",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6, fix_subject_level_effect=True),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, fix_subject_level_effect=False),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1, fix_subject_level_effect=True),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )
        model.fit2(theoph_3subj, post_fit=True, log_to_mlflow=False)
        summary = model.fit_result_summary_.set_index("log_name")

        assert summary is not None
        # Fixed omega standard deviations must have NaN standard error
        assert pd.isna(summary.loc["omega_ka", "fitted_param_sd"])
        assert pd.isna(summary.loc["omega_vd", "fitted_param_sd"])
        # Unfixed omega standard deviation must have numeric standard error
        assert not pd.isna(summary.loc["omega_cl", "fitted_param_sd"])
        # Pop coefficients were all free, so they must have numeric standard errors
        assert not pd.isna(summary.loc["ka_pop", "fitted_param_sd"])
        assert not pd.isna(summary.loc["cl_pop", "fitted_param_sd"])
        assert not pd.isna(summary.loc["vd_pop", "fitted_param_sd"])

    def test_protocol_a7_tier2_fully_fixed_e2e(self, theoph_3subj: pd.DataFrame):
        """Tier 2: End-to-end fit on fully fixed model verifying zero-param optimizer bypass."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_a7_e2e",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6, fix_subject_level_effect=True),
                PopulationCoefficient("cl", optimization_init_val=3.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3, fix_subject_level_effect=True),
                PopulationCoefficient("vd", optimization_init_val=35.0, fix_param_value=True, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1, fix_subject_level_effect=True),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7, fix_param_value=True)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            log_to_mlflow=False,
        )
        model.fit2(theoph_3subj, post_fit=True, log_to_mlflow=False)

        assert model.fit_result_.success is True
        assert model.fit_result_.nit == 0
        assert model.fit_result_.nfev == 1

        summary = model.fit_result_summary_.set_index("log_name")
        assert summary is not None
        # All standard errors and CIs must be NaN
        assert summary["fitted_param_sd"].isna().all()
        assert summary["fitted_params_lower_ci95"].isna().all()
        assert summary["fitted_params_upper_ci95"].isna().all()

        # Pop coefficients in summary must exactly equal initial values (back-transformed to natural scale)
        assert np.isclose(summary.loc["ka_pop", "back_transformed_param_val"], 1.6)
        assert np.isclose(summary.loc["cl_pop", "back_transformed_param_val"], 3.0)
        assert np.isclose(summary.loc["vd_pop", "back_transformed_param_val"], 35.0)

        # Predictions must be valid
        assert len(model.fit_result_.pred_df) > 0
        pred_df = model.fit_result_.pred_df[0]
        assert not pred_df["pop_pred_DV__PRED"].isna().any()


# ==============================================================================
# Protocol B: Random Effects & Empirical Bayes Hierarchy
# ==============================================================================


class TestProtocolBRandomEffects:
    """Tests for random effect hierarchies from zero random effects up to full covariance."""

    def test_protocol_b1_zero_random_effects(self, theoph_3subj: pd.DataFrame):
        """B.1: Pure fixed effects (no random effects) verifying IPRED == PRED and IWRES == WRES."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_b1_zero_re",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=False),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=False),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=False),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )

        # Tier 1
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        assert mdl.unpacker_static_kwargs_["omega_diag_size"] == 0
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

        # Tier 2
        model.fit2(theoph_3subj, post_fit=True, log_to_mlflow=False)
        preds = model.predict(theoph_3subj, return_type="dataframe")

        np.testing.assert_allclose(
            preds["indiv_pred_DV__IPRED"].to_numpy(),
            preds["pop_pred_DV__PRED"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
            err_msg="IPRED must equal PRED when zero random effects are modeled",
        )
        np.testing.assert_allclose(
            preds["weighted_indiv_pred_resid__IWRES"].to_numpy(),
            preds["weighted_pop_pred_resid__WRES"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
            err_msg="IWRES must equal WRES when zero random effects are modeled",
        )

    def test_protocol_b2_subset_random_effects(self, theoph_3subj: pd.DataFrame):
        """B.2: Subset random effects (only Cl has random effect)."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_b2_subset_re",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=False),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=False),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )

        # Tier 1
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        assert mdl.unpacker_static_kwargs_["omega_diag_size"] == 1
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

        # Tier 2
        model.fit2(theoph_3subj, post_fit=True, log_to_mlflow=False)
        assert model.fit_result_.b_i.shape == (3, 1)
        pred_df = model.fit_result_.pred_df[0]
        # With random effects on Cl, IPRED and PRED should not be identical for all subjects
        assert not np.allclose(
            pred_df["indiv_pred_DV__IPRED"].to_numpy(),
            pred_df["pop_pred_DV__PRED"].to_numpy(),
        )

    def test_protocol_b3_diagonal_omega(self, theoph_3subj: pd.DataFrame):
        """B.3: Diagonal Omega structure with independent random effects."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_b3_diag_omega",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            log_to_mlflow=False,
        )
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        omega_slice = mdl.params_idx_struct_.omega
        assert (omega_slice[1] - omega_slice[0]) == 3
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

    def test_protocol_b4_full_covariance_omega(self, theoph_3subj: pd.DataFrame):
        """B.4: Full covariance Omega matrix verifying Bug 2 fix (prior curvature padding)."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_b4_full_omega",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=True,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )

        # Tier 1: 3 random effects -> 3*(3+1)/2 = 6 lower-Cholesky terms
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        omega_slice = mdl.params_idx_struct_.omega
        assert (omega_slice[1] - omega_slice[0]) == 6
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

        # Tier 2: End-to-end fit with post_fit(ci_level=0.95) must execute without shape broadcast error
        model.fit2(theoph_3subj, post_fit=True, ci_level=0.95, log_to_mlflow=False)
        summary = model.fit_result_summary_
        assert summary is not None
        # All 6 omega terms must be present in summary
        omega_rows = summary[summary["log_name"].str.contains("omega", case=False)]
        assert len(omega_rows) == 6

    def test_protocol_b5_near_zero_omega_floor(self, theoph_3subj: pd.DataFrame):
        """B.5: Near-zero Omega floor (1e-5) verifying numerical stability in inner solver."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_b5_near_zero_omega",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=1e-5),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=1e-5),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=1e-5),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            log_to_mlflow=False,
        )
        obj_fn, opt_params, _, _ = model.fit2(
            theoph_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss), f"Near-zero omega produced non-finite loss: {loss}"


# ==============================================================================
# Protocol C: Multi-ODE Topology & Heterogeneous Error Models
# ==============================================================================


class TestProtocolCMultiODE:
    """Tests for multi-ODE setups, heterogeneous error models, and shared covariates."""

    def test_protocol_c1_heterogeneous_errors(self, theoph_2ode_3subj: pd.DataFrame):
        """C.1: Heterogeneous error models across ODEs (ODE 0: Additive, ODE 1: Proportional)."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_c1_hetero_errors",
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV_alt"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
            model_error_sigma_prop=[None, ProportionalError(optimization_init_val=0.2)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )

        # Tier 1
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_2ode_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        assert np.array_equal(np.asarray(mdl.unpacker_static_kwargs_["sigma_add_ode_indices"]), np.array([0]))
        assert np.array_equal(np.asarray(mdl.unpacker_static_kwargs_["sigma_prop_ode_indices"]), np.array([1]))
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

        # Tier 2: End-to-end fit and post-fit
        model.fit2(theoph_2ode_3subj, post_fit=True, log_to_mlflow=False)
        summary = model.fit_result_summary_
        assert summary is not None
        # Must have exactly 1 AdditiveError and 1 ProportionalError in summary
        add_rows = summary[summary["model_error_additive"] == True]
        prop_rows = summary[summary["model_error_proportional"] == True]
        assert len(add_rows) == 1
        assert len(prop_rows) == 1

        # Both ODEs must have pred_dfs with valid values
        assert len(model.fit_result_.pred_df) == 2
        for ode_df in model.fit_result_.pred_df:
            assert len(ode_df) > 0

    def test_protocol_c2_asymmetric_error_complexity(self, theoph_2ode_3subj: pd.DataFrame):
        """C.2: Asymmetric error complexity (ODE 0: Additive, ODE 1: Combined Additive+Prop)."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_c2_asymmetric_errors",
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV_alt"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), AdditiveError(optimization_init_val=0.5)],
            model_error_sigma_prop=[None, ProportionalError(optimization_init_val=0.2)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_2ode_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

        model.fit2(theoph_2ode_3subj, post_fit=True, log_to_mlflow=False)
        summary = model.fit_result_summary_
        add_rows = summary[summary["model_error_additive"] == True]
        prop_rows = summary[summary["model_error_proportional"] == True]
        assert len(add_rows) == 2
        assert len(prop_rows) == 1

    def test_protocol_c3_disjoint_population_parameters(self, theoph_2ode_3subj: pd.DataFrame):
        """C.3: Multi-ODE model with disjoint population parameters across ODEs."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_c3_disjoint_pop",
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption2],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV_alt"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=False),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=False),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=False),
                PopulationCoefficient("ke", optimization_init_val=0.08, subject_level_intercept=False),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), AdditiveError(optimization_init_val=0.5)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            log_to_mlflow=False,
        )
        obj_fn, opt_params, _, mdl = model.fit2(
            theoph_2ode_3subj, return_objective_bundle=True, log_to_mlflow=False
        )
        assert len(mdl.population_coeff) == 4
        res = obj_fn(jnp.asarray(opt_params))
        loss = res[0] if isinstance(res, tuple) else res
        assert jnp.isfinite(loss)

    def test_protocol_c4_shared_covariate_across_odes(self, theoph_2ode_3subj: pd.DataFrame):
        """C.4: Multi-ODE with shared covariate verifying Bug 4 fix (summary dimension match)."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_c4_shared_covariate",
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV_alt"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=False),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=False),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=False),
            ],
            dep_vars={
                "cl": [ObjectiveFunctionColumn("cl", "WT", optimization_init_val=0.01)],
            },
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), AdditiveError(optimization_init_val=0.5)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=2),
            log_to_mlflow=False,
        )
        # End-to-end fit: previously raised ValueError: Length of values (X) does not match length of index (Y)
        model.fit2(theoph_2ode_3subj, post_fit=True, log_to_mlflow=False)
        summary = model.fit_result_summary_
        assert summary is not None
        assert "cl__WT" in summary["log_name"].values


# ==============================================================================
# Protocol D: Dependent Variable Partitioning & Coalescing Integrity
# ==============================================================================


class TestProtocolDDVPartitioning:
    """Tests for DV coalescing and warning emissions on all-NaN observation subjects."""

    def test_protocol_d1_extract_diagnostic_df_coalescing(self, theoph_2ode_3subj: pd.DataFrame):
        """D.1: Multi-ODE diagnostic coalescing via extract_diagnostic_df."""
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_d1_coalesce",
            pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
            dep_var_cols=["DV", "DV_alt"],
            dep_var_cols_src=["DV", "DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"], ["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.6),
                PopulationCoefficient("cl", optimization_init_val=3.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.3),
                PopulationCoefficient("vd", optimization_init_val=35.0, subject_level_intercept=True, subject_level_intercept_sd_init_val=0.1),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7), None],
            model_error_sigma_prop=[ProportionalError(optimization_init_val=0.2), None],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=1),
            log_to_mlflow=False,
        )
        model.fit2(theoph_2ode_3subj, post_fit=True, log_to_mlflow=False)
        diag_df = extract_diagnostic_df(model)

        assert isinstance(diag_df, pd.DataFrame)
        assert len(diag_df) == len(theoph_2ode_3subj)
        for col in ["DV", "pop_pred_DV__PRED", "indiv_pred_DV__IPRED"]:
            assert col in diag_df.columns
            # Non-null across both odd (ODE 0) and even (ODE 1) subjects
            assert not diag_df[col].isna().any()

    def test_protocol_d2_single_ode_partition_warning(self):
        """D.2: Supplying partitioned data to single-ODE model emits UserWarning about dropped subjects."""
        df_uncoalesced = load_theoph_dataset()  # Even subjects have only NaNs in DV
        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_d2_warning",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            log_to_mlflow=False,
        )

        with pytest.warns(UserWarning, match=r"have no non-null observations in any modeled dependent variable columns"):
            model.fit2(df_uncoalesced, return_objective_bundle=True, log_to_mlflow=False)

    def test_protocol_d3_all_nan_subject_warning_and_fit(self, theoph_3subj: pd.DataFrame):
        """D.3: An explicitly all-NaN subject emits warning and remaining subjects fit cleanly."""
        data = theoph_3subj.copy()
        # Set all observations for subject 1 to NaN
        data.loc[data["ID"] == 1, "DV"] = np.nan

        tol_cfg = extract_publication_tolerances()
        model = CompartmentalModel(
            model_name="proto_d3_dropped_subj",
            pk_model_class=[OneCompartmentAbsorption],
            dep_var_cols=["DV"],
            dep_var_cols_src=["DV"],
            groupby_col="ID",
            time_col="TIME",
            dose_col="AMT",
            ode_t0_cols=[["IC_0", "AMT"]],
            population_coeff=[
                PopulationCoefficient("ka", optimization_init_val=1.6),
                PopulationCoefficient("cl", optimization_init_val=3.0),
                PopulationCoefficient("vd", optimization_init_val=35.0),
            ],
            model_error_sigma=[AdditiveError(optimization_init_val=0.7)],
            use_full_omega=False,
            use_surrogate_neg2ll=True,
            tolerance_config=tol_cfg,
            optimizer_config=OptimizerConfig(scipy_maxiter=1),
            log_to_mlflow=False,
        )

        with pytest.warns(UserWarning, match=r"have no non-null observations in any modeled dependent variable columns"):
            model.fit2(data, post_fit=True, log_to_mlflow=False)

        # Subjects 2 and 3 must be fitted cleanly
        assert model.fit_result_ is not None
        pred_df = model.fit_result_.pred_df[0]
        assert set(pred_df["ID"].unique()) == {2, 3}


# ==============================================================================
# Protocol E: Prediction Scope & Cohort Generalization
# ==============================================================================


class TestProtocolEPredictionCohorts:
    """Tests for predict() across in-sample, out-of-sample, mixed, and continuous grids."""

    def test_protocol_e1_in_sample_exact_reproduction(
        self, fitted_theoph_1ode: CompartmentalModel, theoph_3subj: pd.DataFrame
    ):
        """E.1: In-sample predict() exactly matches post_fit pred_df to machine precision."""
        preds = fitted_theoph_1ode.predict(return_type="dataframe")
        expected = fitted_theoph_1ode.fit_result_.pred_df[0]

        np.testing.assert_allclose(
            preds["pop_pred_DV__PRED"].to_numpy(),
            expected["pop_pred_DV__PRED"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            preds["indiv_pred_DV__IPRED"].to_numpy(),
            expected["indiv_pred_DV__IPRED"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_protocol_e2_dense_continuous_grid(self, fitted_theoph_1ode: CompartmentalModel):
        """E.2: Simulation on arbitrary dense continuous timepoints."""
        dense_times = np.linspace(0.0, 24.0, 25)
        preds = fitted_theoph_1ode.predict(timepoints=dense_times, return_type="dataframe")

        assert len(preds) == 3 * 25
        assert "TIME" in preds.columns
        assert "ID" in preds.columns
        assert (preds["pop_pred_DV__PRED"] >= 0.0).all()
        assert (preds["indiv_pred_DV__IPRED"] >= 0.0).all()

    def test_protocol_e3_completely_unseen_patients(
        self, fitted_theoph_1ode: CompartmentalModel, theoph_3subj: pd.DataFrame
    ):
        """E.3: Completely unseen patients have valid PRED but NaN IPRED."""
        unseen_df = theoph_3subj.loc[theoph_3subj["ID"] == 1].copy()
        unseen_df["ID"] = 99  # Unseen patient ID

        preds = fitted_theoph_1ode.predict(unseen_df, return_type="dataframe")
        assert not preds["pop_pred_DV__PRED"].isna().any()
        assert preds["indiv_pred_DV__IPRED"].isna().all()

    def test_protocol_e4_mixed_cohort(
        self, fitted_theoph_1ode: CompartmentalModel, theoph_3subj: pd.DataFrame
    ):
        """E.4: Mixed cohort (known + new patients) partitions individual estimates correctly."""
        known_df = theoph_3subj.loc[theoph_3subj["ID"] == 1].copy()
        new_df = known_df.copy()
        new_df["ID"] = 101

        mixed_df = pd.concat([known_df, new_df], ignore_index=True)
        preds = fitted_theoph_1ode.predict(mixed_df, return_type="dataframe")

        known_preds = preds.loc[preds["ID"] == 1]
        new_preds = preds.loc[preds["ID"] == 101]

        # Known patient: valid PRED and IPRED
        assert not known_preds["pop_pred_DV__PRED"].isna().any()
        assert not known_preds["indiv_pred_DV__IPRED"].isna().any()

        # New patient: valid PRED, NaN IPRED
        assert not new_preds["pop_pred_DV__PRED"].isna().any()
        assert new_preds["indiv_pred_DV__IPRED"].isna().all()

    def test_protocol_e5_array_output_mode(self, fitted_theoph_1ode: CompartmentalModel):
        """E.5: return_type='array' returns numpy array matching PRED."""
        arr = fitted_theoph_1ode.predict(return_type="array")
        assert isinstance(arr, np.ndarray)
        assert arr.ndim == 1
        expected = fitted_theoph_1ode.fit_result_.pred_df[0]["pop_pred_DV__PRED"].to_numpy()
        np.testing.assert_allclose(arr, expected)

        arr_list = fitted_theoph_1ode.predict(return_type="array", return_list=True)
        assert isinstance(arr_list, list)
        assert len(arr_list) == 1
        assert isinstance(arr_list[0], np.ndarray)

    def test_protocol_e6_selective_prediction_types(self, fitted_theoph_1ode: CompartmentalModel):
        """E.6: predict_type filtering ('population', 'individual', 'both')."""
        pop_only = fitted_theoph_1ode.predict(predict_type="population", return_type="dataframe")
        assert "pop_pred_DV__PRED" in pop_only.columns
        # When population only is requested, IPRED is NaN or not computed
        assert pop_only["indiv_pred_DV__IPRED"].isna().all()

        both = fitted_theoph_1ode.predict(predict_type="both", return_type="dataframe")
        assert not both["pop_pred_DV__PRED"].isna().any()
        assert not both["indiv_pred_DV__IPRED"].isna().any()
