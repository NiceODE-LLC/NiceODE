"""FitResult and asymptotic inference facade module for NiceODE (Blueprint Section 6.2 & Section 11 WP-4.1)."""

from .meta_learning import (
    HyperparameterGroupSpec,
    MetaRegularizationSpec,
    build_meta_regularization_spec,
    compute_outer_ift_hypergradient,
    evaluate_validation_nll_and_grad,
    fit_empirical_bayes,
    mackay_empirical_bayes_step,
    optimize_hyperparameters_bilevel,
    prepare_super_subject_columns,
)
from .model_assesment import (
    build_asymptotic_inference_summary_df,
    compute_asymptotic_inference_from_hessian_bundle,
    compute_correlation_matrix,
    compute_hessian_conditioning,
    compute_reparameterization_derivatives,
    decompose_prior_spectral_shift,
    get_robust_ci_foce_jax,
    invert_hessian_robust,
    transform_hessian_beta_to_phi,
    transform_hessian_phi_to_beta,
    unpack_natural_param_vector_jax,
)
from .utils import FitResult

__all__ = [
    "FitResult",
    "compute_asymptotic_inference_from_hessian_bundle",
    "unpack_natural_param_vector_jax",
    "compute_reparameterization_derivatives",
    "transform_hessian_beta_to_phi",
    "transform_hessian_phi_to_beta",
    "compute_correlation_matrix",
    "compute_hessian_conditioning",
    "decompose_prior_spectral_shift",
    "build_asymptotic_inference_summary_df",
    "get_robust_ci_foce_jax",
    "invert_hessian_robust",
    "HyperparameterGroupSpec",
    "MetaRegularizationSpec",
    "build_meta_regularization_spec",
    "compute_outer_ift_hypergradient",
    "evaluate_validation_nll_and_grad",
    "optimize_hyperparameters_bilevel",
    "mackay_empirical_bayes_step",
    "fit_empirical_bayes",
    "prepare_super_subject_columns",
]
