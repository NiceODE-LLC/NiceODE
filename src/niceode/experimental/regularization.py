"""Experimental regularization builders and helpers for niceode models."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple, Union
import jax.numpy as jnp


def build_physiological_l2_regularization(
    theta_priors: Optional[Dict[str, Union[Tuple[float, float], Tuple[float, float, bool]]]] = None,
    omega_priors: Optional[Union[List[Tuple[float, float]], Dict[Union[int, str], Tuple[float, float]]]] = None,
    sigma_priors: Optional[List[Tuple[float, float]]] = None,
    sigma_add_priors: Optional[Dict[Union[int, str], Tuple[float, float]]] = None,
    sigma_prop_priors: Optional[Dict[Union[int, str], Tuple[float, float]]] = None,
    fe_theta_priors: Optional[Dict[Union[int, str], Tuple[float, float]]] = None,
) -> Callable:
    """Build a physiological L2 prior regularization function for CompartmentalModel.

    Args:
        theta_priors: Dict mapping parameter name to (mean, sd) or (mean, sd, is_log_scale_mean).
            The penalty applied is lambda * (log(param) - prior_log_mean)^2
            where lambda = 1 / (2 * sd^2).
        omega_priors: List or Dict mapping diagonal omega index or name to (prior_mean_sd, prior_sd).
            Penalizes standard deviation sqrt(diag(omega2)) around prior_mean_sd with
            lambda = 1 / (2 * prior_sd^2).
        sigma_priors: List of (prior_mean, prior_sd) for residual error standard deviations
            (e.g., [additive_sd, proportional]).
        sigma_add_priors: Dict mapping ODE index or name to (prior_mean_sd, prior_sd) for additive error.
        sigma_prop_priors: Dict mapping ODE index or name to (prior_mean_sd, prior_sd) for proportional error.
        fe_theta_priors: Dict mapping covariate parameter name or index to (prior_mean, prior_sd).

    Returns:
        Callable with signature:
        (total_loss, log_pop_coeff, pop_coeff_unpack_map, omega2, sigma2_add, sigma_prop,
         omega_unpack_map, sigma_add_unpack_map, sigma_prop_unpack_map, theta, theta_unpack_map)
        -> (regularized_loss, (penalty, full_penalty_array))
    """
    theta_priors = theta_priors or {}
    sigma_add_priors = dict(sigma_add_priors) if sigma_add_priors else {}
    sigma_prop_priors = dict(sigma_prop_priors) if sigma_prop_priors else {}
    fe_theta_priors = fe_theta_priors or {}

    # Backward compatibility: map generic legacy sigma_priors into sigma_add_priors and sigma_prop_priors
    if sigma_priors:
        if len(sigma_priors) > 0 and 0 not in sigma_add_priors and "ode_0" not in sigma_add_priors:
            sigma_add_priors[0] = sigma_priors[0]
        if len(sigma_priors) > 1 and 0 not in sigma_prop_priors and "ode_0" not in sigma_prop_priors:
            sigma_prop_priors[0] = sigma_priors[1]

    def regularization_func(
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

        # 1. Population fixed effects (theta) priors
        pop_coeff_penalty_array = jnp.zeros_like(log_pop_coeff)
        for param_name, spec in theta_priors.items():
            if param_name in pop_coeff_unpack_map:
                idx = pop_coeff_unpack_map[param_name]
                current_log_val = log_pop_coeff[idx]
                if len(spec) >= 3 and spec[2]:
                    prior_log_mean = float(spec[0])
                else:
                    prior_log_mean = jnp.log(spec[0])
                log_sd = float(spec[1])
                lambda_weight = 1.0 / (2.0 * (log_sd**2))
                _penalty = lambda_weight * (current_log_val - prior_log_mean) ** 2
                penalty = penalty + _penalty
                pop_coeff_penalty_array = pop_coeff_penalty_array.at[idx].set(_penalty)

        # 2. Between-subject variability (omega) priors
        omega = jnp.sqrt(jnp.diag(omega2))
        n_omega = omega.shape[0]
        omega_penalty_array = jnp.zeros(n_omega)

        if omega_priors is not None:
            if isinstance(omega_priors, dict):
                for key, (prior_mean, prior_sd) in omega_priors.items():
                    if isinstance(key, str) and omega_unpack_map is not None and key in omega_unpack_map:
                        idx = omega_unpack_map[key]
                    elif isinstance(key, int):
                        idx = key
                    else:
                        continue
                    if idx < n_omega:
                        lambda_weight = 1.0 / (2.0 * (prior_sd**2))
                        _penalty = lambda_weight * (omega[idx] - prior_mean) ** 2
                        penalty = penalty + _penalty
                        omega_penalty_array = omega_penalty_array.at[idx].set(_penalty)
            else:
                for idx, (prior_mean, prior_sd) in enumerate(omega_priors):
                    if idx < n_omega:
                        lambda_weight = 1.0 / (2.0 * (prior_sd**2))
                        _penalty = lambda_weight * (omega[idx] - prior_mean) ** 2
                        penalty = penalty + _penalty
                        omega_penalty_array = omega_penalty_array.at[idx].set(_penalty)

        # 3. Residual error (sigma) priors
        # 3a. Additive sigma priors
        sigma_add_penalty_array = jnp.zeros_like(sigma2_add)
        if len(sigma_add_priors) > 0:
            for key, (prior_mean, prior_sd) in sigma_add_priors.items():
                if isinstance(key, str) and sigma_add_unpack_map is not None and key in sigma_add_unpack_map:
                    idx = sigma_add_unpack_map[key]
                elif isinstance(key, int):
                    idx = key
                else:
                    continue
                if idx < sigma2_add.shape[0]:
                    curr_sigma_add = jnp.sqrt(sigma2_add[idx])
                    lambda_weight = 1.0 / (2.0 * (prior_sd**2))
                    _penalty = lambda_weight * (curr_sigma_add - prior_mean) ** 2
                    penalty = penalty + _penalty
                    sigma_add_penalty_array = sigma_add_penalty_array.at[idx].set(
                        sigma_add_penalty_array[idx] + _penalty
                    )

        # 3b. Proportional sigma priors
        sigma_prop_penalty_array = jnp.zeros_like(sigma_prop)
        if len(sigma_prop_priors) > 0:
            for key, (prior_mean, prior_sd) in sigma_prop_priors.items():
                if isinstance(key, str) and sigma_prop_unpack_map is not None and key in sigma_prop_unpack_map:
                    idx = sigma_prop_unpack_map[key]
                elif isinstance(key, int):
                    idx = key
                else:
                    continue
                if idx < sigma_prop.shape[0]:
                    curr_sigma_prop = sigma_prop[idx]
                    lambda_weight = 1.0 / (2.0 * (prior_sd**2))
                    _penalty = lambda_weight * (curr_sigma_prop - prior_mean) ** 2
                    penalty = penalty + _penalty
                    sigma_prop_penalty_array = sigma_prop_penalty_array.at[idx].set(
                        sigma_prop_penalty_array[idx] + _penalty
                    )

        # 4. Covariate fixed effects (theta) priors
        if theta is not None and hasattr(theta, "shape") and theta.shape[0] > 0:
            theta_penalty_array = jnp.zeros_like(theta)
            if len(fe_theta_priors) > 0:
                for key, (prior_mean, prior_sd) in fe_theta_priors.items():
                    if isinstance(key, (str, tuple)) and theta_unpack_map is not None and key in theta_unpack_map:
                        idx = theta_unpack_map[key]
                    elif isinstance(key, int):
                        idx = key
                    else:
                        continue
                    if idx < theta.shape[0]:
                        lambda_weight = 1.0 / (2.0 * (prior_sd**2))
                        _penalty = lambda_weight * (theta[idx] - prior_mean) ** 2
                        penalty = penalty + _penalty
                        theta_penalty_array = theta_penalty_array.at[idx].set(
                            theta_penalty_array[idx] + _penalty
                        )
        else:
            theta_penalty_array = jnp.zeros((0,))

        full_penalty_array = jnp.concatenate(
            [
                pop_coeff_penalty_array,
                omega_penalty_array,
                sigma_add_penalty_array,
                sigma_prop_penalty_array,
                theta_penalty_array,
            ]
        )

        return total_loss + penalty, (penalty, full_penalty_array)

    return regularization_func


# Reference Nimotuzumab physiological L2 regularization function
nimo_objective_regularization_func = build_physiological_l2_regularization(
    theta_priors={
        "v1": (3.0, 0.1),
        "v2": (2.75, 0.2),
        "cl": (0.008, 0.1),
        "Q": (0.03, 0.2),
        "kss": (0.5, 0.5),
        "kint": (0.35, 0.2),
        "ksyn": (0.1, 0.5),
        "kdeg": (0.06, 0.2),
    },
    omega_priors=[
        (0.30, 0.15),
        (0.50, 0.20),
        (0.60, 0.30),
        (0.10, 0.05),
    ],
    sigma_priors=[
        (0.20, 1.0),
    ],
)
