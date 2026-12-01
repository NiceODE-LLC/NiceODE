"""Experimental profile likelihood confidence interval estimation for niceode models."""

from __future__ import annotations

from copy import deepcopy
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import chi2
import jax.numpy as jnp


def construct_profile_ci(
    model_obj,
    df,
    param_index,
    init_bounds_factor=1.01,
    profile_bounds=None,
    profile_bounds_factor=2.0,
    ci_level=0.95,
    result_list=None,
):
    """Construct profile likelihood confidence interval for a specific parameter index."""
    print(f"Starting profiling CI construction for parameter {param_index}")
    if result_list is None:
        result_list = []

    fit_result = model_obj.fit_result_
    best_fit_params = fit_result.x.copy()
    target_loss = model_obj.fit_result_.fun
    _, _, _, theta_data = model_obj._assemble_pred_matrices(df)
    best_fit_neg2_log_likelihood = fit_result.fun
    param_range = [
        np.log((1 / init_bounds_factor) * np.exp(best_fit_params[param_index])),
        np.log(init_bounds_factor * np.exp(best_fit_params[param_index])),
    ]
    chi2_quantile = chi2.ppf(ci_level, 1)

    def objective_for_profiling(other_params, fixed_param_index, fixed_param_val):
        profiled_params = np.insert(other_params, fixed_param_index, fixed_param_val)
        loss = model_obj._objective_function2(profiled_params, theta_data)
        return loss

    lower_bound = find_profile_bound(
        objective_func=objective_for_profiling,
        param_index=param_index,
        best_fit_params=best_fit_params,
        best_nll=best_fit_neg2_log_likelihood,
        chi2_quantile=chi2_quantile,
        start=param_range[0],
        end=best_fit_params[param_index],
        profile_bounds=profile_bounds,
        profile_bounds_factor=profile_bounds_factor,
        lower=True,
    )

    upper_bound = find_profile_bound(
        objective_func=objective_for_profiling,
        param_index=param_index,
        best_fit_params=best_fit_params,
        best_nll=best_fit_neg2_log_likelihood,
        chi2_quantile=chi2_quantile,
        start=best_fit_params[param_index],
        end=param_range[1],
        profile_bounds=profile_bounds,
        profile_bounds_factor=profile_bounds_factor,
        lower=False,
    )
    ci_label = int(ci_level * 100)
    result_list.append(
        {f"ci{ci_label}_lower": lower_bound, f"ci{ci_label}_upper": upper_bound}
    )

    print(f"Completed profiling CI construction for parameter {param_index}")
    return result_list


def find_profile_bound(
    objective_func,
    param_index,
    best_fit_params,
    best_nll,
    chi2_quantile,
    start,
    end,
    profile_bounds=None,
    profile_bounds_factor=2.0,
    lower=True,
):
    """Find the lower or upper bound of the profile likelihood confidence interval."""
    other_params = np.delete(best_fit_params, param_index)
    initial_tr_radius = np.min([np.exp(np.max(np.abs(other_params))) * 0.07, 1.0])
    if profile_bounds is not None:
        other_p_bounds = profile_bounds
    else:
        other_p_bounds = [
            (np.log((1 / profile_bounds_factor) * i), np.log(profile_bounds_factor * i))
            for i in np.exp(other_params)
        ]

    def root_function(param_value):
        try:
            result = minimize(
                objective_func,
                other_params,
                args=(param_index, param_value),
                bounds=other_p_bounds,
                method="COBYQA",
                options={
                    "disp": False,
                    "initial_tr_radius": initial_tr_radius,
                    "final_tr_radius": 1e-2,
                },
            )

            if not result.success or not np.isfinite(result.fun):
                print(f"Optimizer failed or produced invalid NLL for {param_value=}")
                return 1e12

            val_to_root = (result.fun - best_nll) - chi2_quantile
            if not np.isfinite(val_to_root):
                print(f"Non-finite value for root function at {param_value=}")
                return 1e12
            return val_to_root

        except Exception as e:
            print(f"Exception in root_function for {param_value=}: {e}")
            return 1e12

    bound = None
    if lower:
        a = start
        decrement = 0.05 * end
        while root_function(a) < 0:
            a -= decrement
            if a < start - 10:
                bound = None
                break
        a, b = a, end
    else:
        b = end
        increment = 0.05 * start
        while root_function(b) < 0:
            b += increment
            if b > end + 10:
                bound = None
                break
        a, b = start, b

    use_brentq = True
    if use_brentq and bound is not None:
        try:
            bound = brentq(root_function, a, b)
        except Exception:
            pass
    return bound


def estimate_per_subject_loss(
    params_jax,
    use_surrogate_neg2ll=True,
    _jax_objective_function_predict_=None,
    loss_bundle=None,
):
    """Estimate per-subject loss contributions."""
    if loss_bundle is None:
        loss_bundle = _jax_objective_function_predict_(params_jax)
    per_subject_loss_components = loss_bundle[1]["per_subject_loss"]
    log_det_i = per_subject_loss_components[0][0]
    quadratic_i = per_subject_loss_components[0][1]
    inner_loss_i = per_subject_loss_components[1]
    n_t_i = per_subject_loss_components[2]
    if use_surrogate_neg2ll:
        n_t_scaler_i = 0.0
    else:
        n_t_scaler_i = n_t_i.reshape(-1, 1) @ jnp.array([jnp.log(2 * jnp.pi)])
    per_subject_loss = log_det_i + quadratic_i + n_t_scaler_i + inner_loss_i
    return per_subject_loss
