from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, is_dataclass
import functools
import hashlib
import inspect
import json
import sys
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import mlflow
from mlflow.data.pandas_dataset import from_pandas
import numpy as np
import pandas as pd
import scipy


class _DocstringRemover(ast.NodeTransformer):
    """An AST transformer that removes docstrings from ClassDef, FunctionDef,

    and AsyncFunctionDef nodes.
    """

    def _process_node_with_docstring(
        self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    ):
        if ast.get_docstring(node, clean=False) is not None:
            if node.body and isinstance(node.body[0], ast.Expr):
                node.body = node.body[1:]
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        return self._process_node_with_docstring(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._process_node_with_docstring(node)

    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> ast.AsyncFunctionDef:
        return self._process_node_with_docstring(node)


def get_object_source_without_docstrings_or_comments(obj: Any) -> str:
    """Retrieves the clean source code text of a Python class, function, method,

    partial, or sequence thereof, excluding docstrings and comments.
    """
    if obj is None:
        return "# None"

    if isinstance(obj, (list, tuple)):
        sources = []
        for i, item in enumerate(obj):
            item_name = getattr(item, "__name__", f"element_{i}")
            src = get_object_source_without_docstrings_or_comments(item)
            sources.append(f"# --- Element {i}: {item_name} ---\n{src}")
        return "\n\n".join(sources)

    if isinstance(obj, functools.partial):
        base_src = get_object_source_without_docstrings_or_comments(obj.func)
        bound_info = (
            f"# functools.partial({getattr(obj.func, '__name__', str(obj.func))})\n"
            f"# args: {obj.args}\n# keywords: {obj.keywords}\n"
        )
        return f"{bound_info}{base_src}"

    # For objects that are callable instances (not classes or functions directly)
    target = obj
    if not (inspect.isclass(obj) or inspect.isroutine(obj)):
        if hasattr(obj, "__class__") and not isinstance(obj, (int, float, str, dict, list)):
            target = obj.__class__

    try:
        source_text = inspect.getsource(target)
    except (TypeError, OSError) as e:
        obj_name = getattr(target, "__name__", str(target))
        return f"# Could not retrieve source for '{obj_name}'. Reason: {e}"

    try:
        parsed_tree = ast.parse(source_text)
        transformer = _DocstringRemover()
        transformed_tree = transformer.visit(parsed_tree)
        ast.fix_missing_locations(transformed_tree)
        return ast.unparse(transformed_tree)
    except Exception as e:
        obj_name = getattr(target, "__name__", str(target))
        return f"# Error parsing AST for '{obj_name}': {e}\n{source_text}"


def get_class_source_without_docstrings(cls_obj: type) -> str:
    """Backwards-compatible wrapper retrieving class source without docstrings."""
    return get_object_source_without_docstrings_or_comments(cls_obj)


def get_function_source_without_docstrings_or_comments(func_obj: Any) -> str:
    """Backwards-compatible wrapper retrieving function source without docstrings."""
    return get_object_source_without_docstrings_or_comments(func_obj)


def generate_contents_hash(content: str) -> str:
    """Generate SHA-256 hex digest for a string content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


generate_class_contents_hash = generate_contents_hash


def build_parameterized_loss_provenance(model: Any) -> dict:
    """Extract clean source and cryptographic hashes for loss, regularization,

    parameterized loss configuration, and ODE classes.
    """
    provenance = {}

    # 1. Loss function / class provenance
    jax_loss = getattr(model, "jax_loss", None)
    if jax_loss is not None:
        loss_src = get_object_source_without_docstrings_or_comments(jax_loss)
        loss_name = getattr(jax_loss, "__name__", str(jax_loss))
        loss_hash = generate_contents_hash(loss_src)
    else:
        loss_src = "# No JAX loss specified"
        loss_name = "none"
        loss_hash = generate_contents_hash(loss_src)

    provenance["loss_definition_py"] = loss_src
    provenance["loss_definition_name"] = loss_name
    provenance["loss_definition_hash"] = loss_hash

    # 2. Objective regularization function provenance
    reg_func = getattr(model, "objective_regularization_func", None)
    if reg_func is not None:
        reg_src = get_object_source_without_docstrings_or_comments(reg_func)
        reg_name = getattr(reg_func, "__name__", str(reg_func))
        reg_hash = generate_contents_hash(reg_src)
    else:
        reg_src = "# No regularization function"
        reg_name = "none"
        reg_hash = generate_contents_hash(reg_src)

    provenance["regularization_definition_py"] = reg_src
    provenance["regularization_definition_name"] = reg_name
    provenance["regularization_definition_hash"] = reg_hash

    # 3. Parameterized loss hash: deterministic combination of loss and configuration
    use_surrogate = getattr(model, "use_surrogate_neg2ll", False)
    use_full_omega = getattr(model, "use_full_omega", True)
    sigma_types = getattr(model, "sigma_types", [])
    use_add_sigma = "add" in sigma_types
    use_prop_sigma = "prop" in sigma_types
    inner_gtol = getattr(
        model, "optimizer_inner_gtol", getattr(model, "inner_optimizer_gtol", None)
    )

    param_loss_repr = (
        f"loss_hash={loss_hash}|reg_hash={reg_hash}|surrogate={use_surrogate}|"
        f"full_omega={use_full_omega}|"
        f"add_sigma={use_add_sigma}|prop_sigma={use_prop_sigma}|inner_gtol={inner_gtol}"
    )
    provenance["parameterized_loss_hash"] = generate_contents_hash(param_loss_repr)

    # 4. ODE class provenance
    pk_model_class = getattr(
        model, "_pk_model_class", getattr(model, "pk_model_class", None)
    )
    if pk_model_class is not None:
        ode_src = get_object_source_without_docstrings_or_comments(pk_model_class)
        ode_hash = generate_contents_hash(ode_src)
        provenance["ode_definition_py"] = ode_src
        provenance["ode_definition_hash"] = ode_hash
        if isinstance(pk_model_class, (list, tuple)):
            for idx, cls_i in enumerate(pk_model_class):
                cls_name = getattr(cls_i, "__name__", str(cls_i))
                cls_src = get_object_source_without_docstrings_or_comments(cls_i)
                provenance[f"ode{idx}_class_name"] = cls_name
                provenance[f"ode{idx}_definition_hash"] = generate_contents_hash(
                    cls_src
                )
        else:
            cls_name = getattr(pk_model_class, "__name__", str(pk_model_class))
            provenance["ode0_class_name"] = cls_name
            provenance["ode0_definition_hash"] = ode_hash

    return provenance


@dataclass
class StepLoggingContext:
    """Context object passed to per-iteration MLflow logging instructions."""

    step: int
    opt_params: jnp.ndarray
    combined_params: jnp.ndarray
    uncentered_params: jnp.ndarray
    fun_val: float
    loss_bundle: Optional[dict] = None
    param_values_by_name: Optional[dict[str, float]] = None


@dataclass
class PostFitLoggingContext:
    """Context object passed to post-fit MLflow logging instructions."""

    model: Any
    fit_result: Any
    loss_bundle: Optional[dict] = None
    fit_result_summary: Optional[pd.DataFrame] = None


@dataclass
class LoggingInstruction:
    """Declarative specification for an individual MLflow logging operation."""

    name: str
    phase: Literal["pre_fit", "step", "post_fit"]
    log_type: Literal["metric", "param", "text", "table", "dataset"]
    source: Literal[
        "context_attr",
        "uncentered_param",
        "transformed_param",
        "omega_reconstructed",
        "loss_bundle",
        "fit_result",
        "custom_fn",
    ]
    access_key: Union[str, int, tuple, None] = None
    transform: Union[
        Literal["identity", "exp", "bool_float"],
        Callable,
        None,
    ] = None
    fn: Optional[
        Callable[[Union[StepLoggingContext, PostFitLoggingContext]], Any]
    ] = None
    description: Optional[str] = None


@dataclass
class CustomMLflowLogger:
    """User-defined custom MLflow metric/artifact logger."""

    name: str
    fn: Callable[[Union[StepLoggingContext, PostFitLoggingContext]], Any]
    phase: Union[Literal["step", "post_fit"], Tuple[str, ...]] = "step"
    log_type: Literal["metric", "param", "text", "table"] = "metric"
    description: Optional[str] = None


def _serialize_config_for_mlflow(cfg: Any) -> dict[str, Any]:
    """Serialize a config dataclass or dict into JSON-compatible primitives."""
    if cfg is None:
        return {}
    raw = asdict(cfg) if is_dataclass(cfg) else (dict(cfg) if isinstance(cfg, dict) else {})
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [
                x if isinstance(x, (bool, int, float, str)) else (getattr(x, "__name__", None) or str(x))
                for x in v
            ]
        elif isinstance(v, dict):
            out[k] = {
                str(dk): (dv if isinstance(dv, (bool, int, float, str, list)) else (getattr(dv, "__name__", None) or str(dv)))
                for dk, dv in v.items()
            }
        else:
            out[k] = getattr(v, "__name__", None) or str(v)
    return out


def build_mlflow_logging_spec(model: Any) -> dict:
    """Build inspectable declarative logging specification for CompartmentalModel."""
    provenance = build_parameterized_loss_provenance(model)

    outer_cfg = getattr(model, "outer_optimizer_config", None) or getattr(model, "optimizer_config", None)
    inner_cfg = getattr(model, "inner_optimizer_config", None)
    ivp_cfg = getattr(model, "ivp_solver_config", None) or getattr(model, "ode_solver_config", None)

    outer_dict = _serialize_config_for_mlflow(outer_cfg)
    inner_dict = _serialize_config_for_mlflow(inner_cfg)
    ivp_dict = _serialize_config_for_mlflow(ivp_cfg)

    raw_scipy_method = getattr(model, "minimize_method", "trust-constr")
    order_spec = getattr(model, "sensitivity_order_spec_", None)
    opt_spec = getattr(order_spec, "optimization_spec", None)
    ci_spec = getattr(order_spec, "ci_spec", None)
    pre_fit_params: dict[str, Any] = {
        "outer_optimizer_gtol": getattr(model, "optimizer_outer_gtol", None),
        "outer_optimizer_xtol": getattr(model, "optimizer_outer_xtol", None),
        "initial_tr_radius": getattr(model, "initial_tr_radius", None),
        "inner_optimizer_gtol": getattr(model, "optimizer_inner_gtol", None),
        "ODE_solver_atol": getattr(model, "ode_solver_atol", None),
        "ODE_solver_rtol": getattr(model, "ode_solver_rtol", None),
        "ODE_augdyn_solver_atol": getattr(model, "augdyn_ode_solver_atol", None),
        "ODE_augdyn_solver_rtol": getattr(model, "augdyn_ode_solver_rtol", None),
        "n_optimized_params": getattr(model, "n_optimized_coeff", None),
        "scipy_minimize_method": raw_scipy_method,
        "outer_optimizer": getattr(model, "outer_optimizer", getattr(model, "minimize_method", "scipy-trust-constr")),
        "publication_mode": getattr(model, "publication_mode", False),
        "exact_focei": getattr(model, "exact_focei", False),
        "true_laplace": getattr(model, "true_laplace", False),
        "compositional_jet_mode": getattr(model, "compositional_jet_mode", "analytic"),
        "opt_objective_type": getattr(opt_spec, "objective_type", None),
        "opt_required_tensor_order": getattr(opt_spec, "required_tensor_order", None),
        "opt_compiled_ode_order": getattr(opt_spec, "compiled_ode_order", None),
        "opt_jet_eval_mode": getattr(opt_spec, "jet_eval_mode", None),
        "ci_hessian_source": getattr(ci_spec, "hessian_source", None),
        "ci_resolved_hessian_method": getattr(ci_spec, "resolved_hessian_method", None),
        "ci_compiled_ode_order": getattr(ci_spec, "compiled_ode_order_ci", None),
        "ci_solver_jet_mode": getattr(ci_spec, "ci_solver_jet_mode", None),
        "max_compiled_ode_order": getattr(order_spec, "max_compiled_ode_order", None),
        # Outer optimizer config highlights
        "outer_optimizer_method": outer_dict.get("method"),
        "outer_optimizer_maxiter": outer_dict.get("maxiter"),
        "outer_optimizer_ftol": outer_dict.get("ftol"),
        "outer_optimizer_relative_step_tol": outer_dict.get("relative_step_tol"),
        "outer_optimizer_tol_mode": outer_dict.get("tol_mode"),
        "outer_optimizer_scale_params_by_grad": outer_dict.get("scale_params_by_grad"),
        # Inner optimizer config highlights
        "inner_optimizer_method": inner_dict.get("method"),
        "inner_optimizer_maxiter": inner_dict.get("maxiter"),
        "inner_optimizer_ftol": inner_dict.get("ftol"),
        "inner_optimizer_relative_step_tol": inner_dict.get("relative_step_tol"),
        # IVP solver config highlights
        "ivp_ode_solver": ivp_dict.get("ode_solver"),
        "ivp_augdyn_ode_solver": ivp_dict.get("augdyn_ode_solver"),
        "ivp_use_order_partitioned_norm": ivp_dict.get("use_order_partitioned_norm"),
        "ivp_use_adjoint_seminorm": ivp_dict.get("use_adjoint_seminorm"),
        "ivp_enable_tol_cascade": ivp_dict.get("enable_ivp_tol_cascade"),
        "ivp_inter_order_relaxation_factor": ivp_dict.get("inter_order_relaxation_factor"),
        "ivp_order_atols": str(ivp_dict["order_atols"])[:500] if "order_atols" in ivp_dict else None,
        "ivp_order_rtols": str(ivp_dict["order_rtols"])[:500] if "order_rtols" in ivp_dict else None,
        "ivp_ode_max_steps": ivp_dict.get("ode_max_steps"),
        "ivp_augdyn_ode_max_steps": ivp_dict.get("augdyn_ode_max_steps"),
        "ode_definition_hash": provenance.get("ode_definition_hash"),
        "loss_definition_name": provenance.get("loss_definition_name"),
        "loss_definition_hash": provenance.get("loss_definition_hash"),
        "regularization_definition_name": provenance.get(
            "regularization_definition_name"
        ),
        "regularization_definition_hash": provenance.get(
            "regularization_definition_hash"
        ),
        "parameterized_loss_hash": provenance.get("parameterized_loss_hash"),
    }

    # Add ODE class names
    for k, v in provenance.items():
        if k.startswith("ode") and (k.endswith("_class_name") or k.endswith("_definition_hash")):
            pre_fit_params[k] = v

    # Add initial parameter names and classifications from init_vals_pd
    if hasattr(model, "init_vals_pd") and model.init_vals_pd is not None:
        iv = model.init_vals_pd
        ode_coeffs = iv.loc[iv["population_coeff"], "log_name"].tolist()
        fixed_effects = iv.loc[iv["model_coeff_dep_var"].notna(), "log_name"].tolist()
        mixed_effects = iv.loc[
            iv["subject_level_intercept"], "subject_level_intercept_name"
        ].tolist()
        pre_fit_params["ode_parameters"] = ode_coeffs
        pre_fit_params["fixed_effects"] = fixed_effects
        pre_fit_params["mixed_effects"] = mixed_effects

    scipy_method = getattr(outer_cfg, "minimize_method", None) or str(raw_scipy_method)
    if isinstance(scipy_method, str) and scipy_method.startswith("scipy-"):
        scipy_method = scipy_method[len("scipy-"):]
    scipy_method_lower = str(scipy_method).lower() if scipy_method else ""
    if scipy_method_lower in scipy.optimize._minimize.MINIMIZE_METHODS_NEW_CB or scipy_method_lower in ["trust-constr", "l-bfgs-b", "bfgs"]:
        minimize_opts_text = scipy.optimize.show_options("minimize", scipy_method_lower, False)
    else:
        minimize_opts_text = ""

    solver_configs_payload = {
        "model_flags": {
            "publication_mode": getattr(model, "publication_mode", False),
            "exact_focei": getattr(model, "exact_focei", False),
            "true_laplace": getattr(model, "true_laplace", False),
            "reuse_inner_sensitivities": getattr(model, "reuse_inner_sensitivities", True),
            "reuse_omega_inversion": getattr(model, "reuse_omega_inversion", True),
            "compositional_jet_mode": getattr(model, "compositional_jet_mode", "analytic"),
            "compositional_fd_eps": getattr(model, "compositional_fd_eps", None),
            "compositional_scale_fd_step": getattr(model, "compositional_scale_fd_step", None),
        },
        "outer_optimizer_config": outer_dict,
        "inner_optimizer_config": inner_dict,
        "ivp_solver_config": ivp_dict,
        "sensitivity_order_spec": order_spec.to_dict() if hasattr(order_spec, "to_dict") else None,
    }

    pre_fit_artifacts: dict[str, Any] = {
        "ode_definition.py": provenance.get("ode_definition_py", ""),
        "loss_definition.py": provenance.get("loss_definition_py", ""),
        "regularization_definition.py": provenance.get(
            "regularization_definition_py", ""
        ),
        "minimize_options.txt": minimize_opts_text,
        "solver_configs.json": json.dumps(solver_configs_payload, indent=2),
    }

    step_metrics: list[LoggingInstruction] = []

    # 1. Primary objective
    obj_name = getattr(model, "fit_objective_name_", "objective_value")
    step_metrics.append(
        LoggingInstruction(
            name=obj_name,
            phase="step",
            log_type="metric",
            source="context_attr",
            access_key="fun_val",
            description="Outer objective value",
        )
    )

    # 2. Parameters from fit_result_summary_template
    frs_template = getattr(model, "fit_result_summary_template", None)
    if frs_template is not None and len(frs_template) > 0:
        for idx, row in frs_template.iterrows():
            param_name = row["log_name"]
            step_metrics.append(
                LoggingInstruction(
                    name=f"param_{param_name}_value",
                    phase="step",
                    log_type="metric",
                    source="uncentered_param",
                    access_key=idx,
                    description=f"Uncentered value for {param_name}",
                )
            )

            # Transformed values
            if row.get("population_coeff", False):
                step_metrics.append(
                    LoggingInstruction(
                        name=f"exp_param_{param_name}_value",
                        phase="step",
                        log_type="metric",
                        source="transformed_param",
                        access_key=idx,
                        transform="exp",
                        description=f"Natural scale exponentiated population coefficient {param_name}",
                    )
                )
            elif row.get("model_error", False):
                step_metrics.append(
                    LoggingInstruction(
                        name=f"exp_param_{param_name}_value",
                        phase="step",
                        log_type="metric",
                        source="transformed_param",
                        access_key=idx,
                        transform="exp",
                        description=f"Natural scale residual error {param_name}",
                    )
                )

    # 3. Custom loggers registered on model
    custom_loggers = getattr(model, "_custom_mlflow_loggers_normalized", [])
    post_fit_metrics: list[LoggingInstruction] = []

    # Standard post-fit metrics
    post_fit_metrics.append(
        LoggingInstruction(
            name=f"final_{obj_name}",
            phase="post_fit",
            log_type="metric",
            source="fit_result",
            access_key="fun",
            description="Final objective value",
        )
    )
    loss_sum_name = getattr(model, "loss_summary_name", "neg2_loglikelihood")
    post_fit_metrics.append(
        LoggingInstruction(
            name=f"final_{loss_sum_name}",
            phase="post_fit",
            log_type="metric",
            source="fit_result",
            access_key="neg2ll",
            description="Final -2 log-likelihood",
        )
    )
    for stat in ("nfev", "nit", "success"):
        post_fit_metrics.append(
            LoggingInstruction(
                name=f"final_{stat}",
                phase="post_fit",
                log_type="metric",
                source="fit_result",
                access_key=stat,
                description=f"Final optimizer {stat}",
            )
        )

    for custom in custom_loggers:
        phases = (
            custom.phase
            if isinstance(custom.phase, (tuple, list))
            else (custom.phase,)
        )
        if "step" in phases:
            step_metrics.append(
                LoggingInstruction(
                    name=custom.name,
                    phase="step",
                    log_type=custom.log_type,
                    source="custom_fn",
                    fn=custom.fn,
                    description=custom.description or f"Custom step logger {custom.name}",
                )
            )
        if "post_fit" in phases:
            post_fit_metrics.append(
                LoggingInstruction(
                    name=f"final_{custom.name}"
                    if not custom.name.startswith("final_")
                    else custom.name,
                    phase="post_fit",
                    log_type=custom.log_type,
                    source="custom_fn",
                    fn=custom.fn,
                    description=custom.description
                    or f"Custom post-fit logger {custom.name}",
                )
            )

    post_fit_artifacts: list[dict[str, str]] = [
        {"name": "OptimizeResult.txt", "type": "text"},
        {"name": "fit_result_summary.json", "type": "table"},
    ]

    return {
        "pre_fit_params": pre_fit_params,
        "pre_fit_artifacts": pre_fit_artifacts,
        "step_metrics": step_metrics,
        "post_fit_metrics": post_fit_metrics,
        "post_fit_artifacts": post_fit_artifacts,
    }


def build_subject_trajectories_dashboard(
    step_history: List[Dict[str, Any]],
    subject_ids: Optional[List[str]] = None,
    omega_names: Optional[List[str]] = None,
    ode_coeff_names: Optional[List[str]] = None,
) -> Optional[Any]:
    """Build interactive Plotly dashboard plotting all subjects' b_i, individual parameters, and loss trajectories together."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return None

    if not step_history or len(step_history) < 2:
        return None

    has_bi = any("b_i" in s for s in step_history)
    has_mc = any("model_coeffs_i" in s for s in step_history)
    has_loss = any("loss_i" in s for s in step_history)
    has_curv = any("curvature_penalty_i" in s for s in step_history)
    has_prior_b = any("prior_penalty_i" in s for s in step_history)
    has_ldo = any("log_det_omega_i" in s for s in step_history)
    if not (has_bi or has_mc or has_loss):
        return None

    steps = [s["step"] for s in step_history]

    panels = []
    panel_types = []
    first_bi = next((s["b_i"] for s in step_history if "b_i" in s and s["b_i"] is not None), None)
    n_etas = first_bi.shape[1] if (first_bi is not None and first_bi.ndim == 2) else 0

    first_mc = next((s["model_coeffs_i"] for s in step_history if "model_coeffs_i" in s and s["model_coeffs_i"] is not None), None)
    n_subjs = 0
    if first_bi is not None and first_bi.ndim == 2:
        n_subjs = first_bi.shape[0]
    elif first_mc is not None:
        n_subjs = first_mc.shape[0]

    if subject_ids is None or len(subject_ids) != n_subjs:
        subj_labels = [f"Subj_{i+1}" for i in range(n_subjs)]
    else:
        subj_labels = [str(s) for s in subject_ids]

    clean_coeff_names = []
    for k in range(n_etas):
        cname = (
            omega_names[k]
            if (omega_names and k < len(omega_names))
            else f"eta_{k+1}"
        )
        if cname.startswith("omega2_"):
            cname = cname[7:]
        elif cname.startswith("omega_"):
            cname = cname[6:]
        clean_coeff_names.append(cname)
        panels.append(f"Random Effect: b_i ({cname})")
        panel_types.append(("bi", k))

    # Individual structural parameters from model_coeffs_i (natural scale)
    if has_mc and first_mc is not None:
        n_indiv = first_mc.shape[-1]
        for p in range(n_indiv):
            if ode_coeff_names and p < len(ode_coeff_names):
                pname = ode_coeff_names[p]
            elif p < len(clean_coeff_names):
                pname = clean_coeff_names[p]
            else:
                pname = f"coeff_{p+1}"
            panels.append(f"Individual Parameter: {pname} (natural scale)")
            panel_types.append(("indiv_param", p))

    if has_loss:
        panels.append("Individual Subject Loss (loss_i)")
        panel_types.append(("loss", None))

    if has_curv:
        panels.append("Laplace Curvature Penalty: ln|H_i + Ω⁻¹| (curvature_penalty_i)")
        panel_types.append(("curv", None))

    if has_prior_b:
        panels.append("Random Effect Penalty: b_iᵀ Ω⁻¹ b_i (prior_penalty_i)")
        panel_types.append(("prior_b", None))

    if has_ldo:
        panels.append("Log Determinant of Omega: ln|Ω| (log_det_omega_i)")
        panel_types.append(("log_det_omega", None))

    if not panels:
        return None

    fig = make_subplots(
        rows=len(panels),
        cols=1,
        subplot_titles=panels,
        vertical_spacing=max(0.03, 0.4 / len(panels)),
        shared_xaxes=True,
    )

    for p_idx, (ptype, meta) in enumerate(panel_types):
        row = p_idx + 1
        show_legend = (p_idx == 0)
        for subj_idx in range(n_subjs):
            y_vals = []
            for s in step_history:
                val = None
                if ptype == "bi" and "b_i" in s and s["b_i"] is not None:
                    if s["b_i"].shape[0] > subj_idx and s["b_i"].shape[1] > meta:
                        val = float(s["b_i"][subj_idx, meta])
                elif ptype == "indiv_param" and "model_coeffs_i" in s and s["model_coeffs_i"] is not None:
                    mc = s["model_coeffs_i"]
                    if mc.ndim == 3 and mc.shape[0] > subj_idx and mc.shape[2] > meta:
                        val = float(np.exp(mc[subj_idx, 0, meta]))
                    elif mc.ndim == 2 and mc.shape[0] > subj_idx and mc.shape[1] > meta:
                        val = float(np.exp(mc[subj_idx, meta]))
                elif ptype == "loss" and "loss_i" in s and s["loss_i"] is not None:
                    if len(s["loss_i"]) > subj_idx:
                        val = float(s["loss_i"][subj_idx])
                elif ptype == "curv" and "curvature_penalty_i" in s and s["curvature_penalty_i"] is not None:
                    if len(s["curvature_penalty_i"]) > subj_idx:
                        val = float(s["curvature_penalty_i"][subj_idx])
                elif ptype == "prior_b" and "prior_penalty_i" in s and s["prior_penalty_i"] is not None:
                    if len(s["prior_penalty_i"]) > subj_idx:
                        val = float(s["prior_penalty_i"][subj_idx])
                elif ptype == "log_det_omega" and "log_det_omega_i" in s and s["log_det_omega_i"] is not None:
                    if len(s["log_det_omega_i"]) > subj_idx:
                        val = float(s["log_det_omega_i"][subj_idx])
                y_vals.append(val)

            subj_label = subj_labels[subj_idx]
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=y_vals,
                    mode="lines+markers",
                    name=f"ID {subj_label}",
                    legendgroup=f"subj_{subj_idx}",
                    showlegend=show_legend,
                    hovertemplate=f"<b>ID {subj_label}</b><br>Step: %{{x}}<br>Val: %{{y:.4f}}<extra></extra>",
                ),
                row=row,
                col=1,
            )

    fig.update_layout(
        title_text="Per-Subject Trajectories Across Optimization Iterations",
        height=max(600, 240 * len(panels)),
        hovermode="x unified",
        template="plotly_white",
        legend_title="Subjects",
    )
    for p_idx in range(len(panels)):
        fig.update_xaxes(title_text="Iteration", row=p_idx + 1, col=1)

    return fig


class JaxMLflowCallbackFactory:
    _registered_class = None

    @classmethod
    def get_class(cls):
        """Defines, registers, and returns the JaxMLflowCallback class."""
        if cls._registered_class:
            return cls._registered_class

        class _JaxMLflowCallback:
            """Per-step optimization callback tracking parameter progression and metrics in MLflow."""

            def __init__(
                self,
                objective_fn: Optional[Callable] = None,
                logging_spec: Optional[Dict[str, Any]] = None,
                **kwargs: Any,
            ) -> None:
                """Initialize the per-step MLflow logging callback."""
                self.objective_fn = objective_fn
                self.logging_spec = logging_spec
                self.iteration = 0
                self.step_history: List[Dict[str, Any]] = []
                self.__dict__.update(kwargs)

            def __call__(
                self,
                params: Union[jnp.ndarray, np.ndarray],
                fun_value: Optional[float] = None,
                aux: Optional[Dict[str, Any]] = None,
            ) -> None:
                """Execute logging for an accepted optimizer iteration."""
                self.iteration += 1

                # Reconstruct full parameter vector
                combined_params = jnp.zeros(self.total_n_params)
                combined_params = combined_params.at[
                    self.opt_params_combined_params_idx
                ].set(params)
                combined_params = combined_params.at[
                    self.fixed_params_combined_params_idx
                ].set(self.fixed_params)

                # Uncentered intermediate result
                scaling_factor = getattr(self, "scaling_factor", 1.0)
                init_scaling = getattr(self, "init_params_for_scaling", 0.0)
                uncentered_intermd_result = (
                    combined_params * scaling_factor
                ) + init_scaling

                # Objective value and aux bundle
                loss_bundle = aux
                if fun_value is not None:
                    current_fun_val = fun_value
                elif self.objective_fn is not None:
                    if getattr(self, "return_bundle_during_fit", True):
                        current_fun_val, loss_bundle = self.objective_fn(params)
                    else:
                        current_fun_val = self.objective_fn(params)
                else:
                    raise ValueError(
                        "The optimization method must provide the current objective value "
                        "or the callback should be provided the objective function."
                    )

                # Build convenient name-to-value map
                param_names = getattr(self, "parameter_names", [])
                uncentered_np = np.asarray(uncentered_intermd_result)
                param_values_by_name = {}
                for idx, name in enumerate(param_names):
                    if idx < len(uncentered_np):
                        val = float(uncentered_np[idx])
                        param_values_by_name[name] = val
                        param_values_by_name[f"exp_{name}"] = float(np.exp(val))

                # Primary objective log
                obj_name = getattr(self, "objective_name", "objective_value")
                mlflow.log_metric(
                    obj_name, float(current_fun_val), step=self.iteration
                )

                # Parameter values by index
                for idx, val in enumerate(uncentered_np):
                    mlflow.log_metric(
                        f"param_{param_names[idx]}_value",
                        val,
                        step=self.iteration,
                    )

                # Population exp values
                pop_idx = getattr(getattr(self, "params_idx", None), "pop", None)
                if pop_idx is not None:
                    if loss_bundle is not None and "pop_coeff" in loss_bundle:
                        pop_arr = np.asarray(loss_bundle["pop_coeff"])
                        for p_i, idx in enumerate(range(pop_idx[0], pop_idx[-1])):
                            if p_i < len(pop_arr):
                                exp_val = float(np.exp(pop_arr[p_i]))
                            else:
                                exp_val = float(np.exp(uncentered_np[idx]))
                            mlflow.log_metric(
                                f"exp_param_{param_names[idx]}_value",
                                exp_val,
                                step=self.iteration,
                            )
                    else:
                        for idx in range(pop_idx[0], pop_idx[-1]):
                            exp_val = float(np.exp(uncentered_np[idx]))
                            mlflow.log_metric(
                                f"exp_param_{param_names[idx]}_value",
                                exp_val,
                                step=self.iteration,
                            )

                # Omega reconstruction (utilizing aux['omega2'] with graceful fallback)
                omega_diag = None
                if loss_bundle is not None and "omega2" in loss_bundle and loss_bundle["omega2"] is not None:
                    omega2_mat = np.asarray(loss_bundle["omega2"])
                    omega_diag = np.sqrt(np.maximum(np.diag(omega2_mat), 0.0))
                    if getattr(self, "use_full_omega", True):
                        if hasattr(self, "omega_diag_names") and self.omega_diag_names:
                            self.log_vals_names(omega_diag, self.omega_diag_names)
                        sd_matrix = np.outer(omega_diag, omega_diag)
                        corr_matrix = omega2_mat / (sd_matrix + 1e-9)
                        corr_log_idx = np.tril_indices_from(corr_matrix, k=-1)
                        log_corr = corr_matrix[corr_log_idx]
                        if hasattr(self, "omega_ltri_nodiag_names") and self.omega_ltri_nodiag_names:
                            self.log_vals_names(log_corr, self.omega_ltri_nodiag_names)
                    else:
                        omega_idx = getattr(
                            getattr(self, "params_idx", None), "omega", None
                        )
                        if omega_idx is not None:
                            for k, idx in enumerate(range(omega_idx[0], omega_idx[-1])):
                                if k < len(omega_diag):
                                    omega_val = float(omega_diag[k])
                                else:
                                    omega_val = float(np.exp(uncentered_np[idx]))
                                mlflow.log_metric(
                                    f"exp_param_{param_names[idx]}_value",
                                    omega_val,
                                    step=self.iteration,
                                )
                else:
                    if getattr(self, "use_full_omega", True):
                        omg, cor = self.reconstruct_omega_jax(uncentered_intermd_result)
                        self.log_vals_names(omg[0].flatten(), omg[1])
                        self.log_vals_names(cor[0].flatten(), cor[1])
                        omega_diag = omg[0].flatten()
                    else:
                        omega_idx = getattr(
                            getattr(self, "params_idx", None), "omega", None
                        )
                        if omega_idx is not None:
                            omega_diag_list = []
                            for idx in range(omega_idx[0], omega_idx[-1]):
                                omega_val = float(np.exp(uncentered_np[idx]))
                                omega_diag_list.append(omega_val)
                                mlflow.log_metric(
                                    f"exp_param_{param_names[idx]}_value",
                                    omega_val,
                                    step=self.iteration,
                                )
                            omega_diag = np.array(omega_diag_list)

                # Residual error sigmas
                sigma_add_idx = getattr(
                    getattr(self, "params_idx", None), "sigma_add", None
                )
                if sigma_add_idx is not None:
                    for idx in np.unique(sigma_add_idx):
                        sigma_val = float(np.exp(uncentered_np[idx]))
                        mlflow.log_metric(
                            f"exp_param_{param_names[idx]}_value",
                            sigma_val,
                            step=self.iteration,
                        )

                sigma_prop_idx = getattr(
                    getattr(self, "params_idx", None), "sigma_prop", None
                )
                if sigma_prop_idx is not None:
                    for idx in np.unique(sigma_prop_idx):
                        sigma_val = float(np.exp(uncentered_np[idx]))
                        mlflow.log_metric(
                            f"exp_param_{param_names[idx]}_value",
                            sigma_val,
                            step=self.iteration,
                        )

                # Covariate fixed effects (theta)
                theta_idx = getattr(
                    getattr(self, "params_idx", None), "theta", None
                )
                if theta_idx is not None and theta_idx[-1] > theta_idx[0]:
                    for idx in range(theta_idx[0], theta_idx[-1]):
                        p_name = (
                            param_names[idx]
                            if idx < len(param_names)
                            else f"theta_{idx}"
                        )
                        t_val = float(uncentered_np[idx])
                        mlflow.log_metric(
                            f"theta_{p_name}_value",
                            t_val,
                            step=self.iteration,
                        )
                        mlflow.log_metric(
                            f"exp_param_{p_name}_value",
                            float(np.exp(t_val)),
                            step=self.iteration,
                        )

                # Extended iteration diagnostics from aux
                if getattr(self, "log_advanced_mlflow", True) and loss_bundle is not None:
                    # A. Likelihood and invariant tracking
                    if "outer_neg2ll" in loss_bundle and loss_bundle["outer_neg2ll"] is not None:
                        n2ll_val = float(loss_bundle["outer_neg2ll"])
                        mlflow.log_metric("step_neg2_loglikelihood", n2ll_val, step=self.iteration)
                        mlflow.log_metric("diff_neg2ll_objf", n2ll_val - float(current_fun_val), step=self.iteration)

                    if "regularization_penalty" in loss_bundle and loss_bundle["regularization_penalty"] is not None:
                        reg_p = float(loss_bundle["regularization_penalty"])
                        if reg_p > 0.0:
                            mlflow.log_metric("step_regularization_penalty", reg_p, step=self.iteration)

                    # B. Empirical Bayes random effects (b_i) and shrinkage
                    if "b_i" in loss_bundle and loss_bundle["b_i"] is not None:
                        b_mat = np.asarray(loss_bundle["b_i"])
                        if b_mat.ndim == 2 and b_mat.shape[1] > 0 and b_mat.shape[0] > 0:
                            for k in range(b_mat.shape[1]):
                                coeff_label = (
                                    self.omega_diag_names[k]
                                    if (hasattr(self, "omega_diag_names") and self.omega_diag_names and k < len(self.omega_diag_names))
                                    else f"omega_{k}"
                                )
                                eta_sd_k = float(np.std(b_mat[:, k]))
                                omega_k = float(omega_diag[k]) if (omega_diag is not None and k < len(omega_diag)) else 1.0
                                shk_pct = float((1.0 - (eta_sd_k / (omega_k + 1e-12))) * 100.0)
                                mlflow.log_metric(f"shrinkage_pct_{coeff_label}", shk_pct, step=self.iteration)
                                mlflow.log_metric(f"b_i_mean_{coeff_label}", float(np.mean(b_mat[:, k])), step=self.iteration)

                    # C. Fit residuals (RMSE & Max Absolute)
                    if "masked_residuals" in loss_bundle and loss_bundle["masked_residuals"] is not None:
                        m_res = loss_bundle["masked_residuals"]
                        if isinstance(m_res, (list, tuple)):
                            res_list = [np.asarray(r).ravel() for r in m_res if r is not None]
                        else:
                            res_list = [np.asarray(m_res).ravel()]
                        if res_list:
                            all_res = np.concatenate(res_list)
                            nonzeros = all_res[all_res != 0.0]
                            if len(nonzeros) > 0:
                                mlflow.log_metric("residual_rmse", float(np.sqrt(np.mean(nonzeros**2))), step=self.iteration)
                                mlflow.log_metric("residual_max_abs", float(np.max(np.abs(nonzeros))), step=self.iteration)

                    # D. Per-subject metrics logging (b_i and losses)
                    s_ids = getattr(self, "subject_ids", None)
                    if "b_i" in loss_bundle and loss_bundle["b_i"] is not None:
                        b_mat = np.asarray(loss_bundle["b_i"])
                        if b_mat.ndim == 2:
                            for k in range(b_mat.shape[1]):
                                coeff_name = (
                                    self.omega_diag_names[k]
                                    if (hasattr(self, "omega_diag_names") and self.omega_diag_names and k < len(self.omega_diag_names))
                                    else f"eta_{k}"
                                )
                                clean_c = coeff_name[6:] if coeff_name.startswith("omega_") else (coeff_name[7:] if coeff_name.startswith("omega2_") else coeff_name)
                                for i in range(b_mat.shape[0]):
                                    sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                    mlflow.log_metric(f"b_i_{clean_c}__subj_{sid}", float(b_mat[i, k]), step=self.iteration)

                    if "per_subject_loss" in loss_bundle and loss_bundle["per_subject_loss"] is not None:
                        psl = loss_bundle["per_subject_loss"]
                        s_len = len(s_ids) if s_ids else (len(psl["loss_i"]) if "loss_i" in psl and psl["loss_i"] is not None else 0)

                        # 1. Data loss
                        if "data_loss_i" in psl and psl["data_loss_i"] is not None:
                            dloss_arr = np.asarray(psl["data_loss_i"])
                            mlflow.log_metric("loss_summand_data_loss", float(np.sum(dloss_arr)), step=self.iteration)
                            for i in range(len(dloss_arr)):
                                sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                mlflow.log_metric(f"loss_summand_data_loss__subj_{sid}", float(dloss_arr[i]), step=self.iteration)
                                mlflow.log_metric(f"data_loss__subj_{sid}", float(dloss_arr[i]), step=self.iteration)

                        # 2. Log determinant of Omega
                        if "log_det_omega_i" in psl and psl["log_det_omega_i"] is not None:
                            ldo_arr = np.asarray(psl["log_det_omega_i"])
                            mlflow.log_metric("loss_summand_log_det_omega", float(np.sum(ldo_arr)), step=self.iteration)
                            for i in range(len(ldo_arr)):
                                sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                mlflow.log_metric(f"loss_summand_log_det_omega__subj_{sid}", float(ldo_arr[i]), step=self.iteration)

                        # 3. Random effects prior penalty b_iᵀ Ω⁻¹ b_i
                        if "prior_penalty_i" in psl and psl["prior_penalty_i"] is not None:
                            prior_arr = np.asarray(psl["prior_penalty_i"])
                            prior_tot = float(np.sum(prior_arr))
                            mlflow.log_metric("loss_summand_prior_penalty_b_i", prior_tot, step=self.iteration)
                            mlflow.log_metric("step_prior_penalty_b_i", prior_tot, step=self.iteration)
                            for i in range(len(prior_arr)):
                                sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                mlflow.log_metric(f"loss_summand_prior_penalty_b_i__subj_{sid}", float(prior_arr[i]), step=self.iteration)
                                mlflow.log_metric(f"prior_penalty_b_i__subj_{sid}", float(prior_arr[i]), step=self.iteration)

                        # 4. Laplace curvature penalty ln|H_i + Ω⁻¹|
                        if "curvature_penalty_i" in psl and psl["curvature_penalty_i"] is not None:
                            curv_arr = np.asarray(psl["curvature_penalty_i"])
                            curv_tot = float(np.sum(curv_arr))
                            mlflow.log_metric("loss_summand_curvature_penalty", curv_tot, step=self.iteration)
                            mlflow.log_metric("step_curvature_penalty", curv_tot, step=self.iteration)
                            for i in range(len(curv_arr)):
                                sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                mlflow.log_metric(f"loss_summand_curvature_penalty__subj_{sid}", float(curv_arr[i]), step=self.iteration)
                                mlflow.log_metric(f"curvature_penalty__subj_{sid}", float(curv_arr[i]), step=self.iteration)

                        # 5. Total subject loss (unregularized) and neg2ll (the resulting sums)
                        if "loss_i" in psl and psl["loss_i"] is not None:
                            loss_arr = np.asarray(psl["loss_i"])
                            for i in range(len(loss_arr)):
                                sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                mlflow.log_metric(f"loss__subj_{sid}", float(loss_arr[i]), step=self.iteration)

                        if "neg2ll_i" in psl and psl["neg2ll_i"] is not None:
                            neg2ll_arr = np.asarray(psl["neg2ll_i"])
                            for i in range(len(neg2ll_arr)):
                                sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                mlflow.log_metric(f"neg2ll__subj_{sid}", float(neg2ll_arr[i]), step=self.iteration)

                        # 6. Regularization penalty summand (prior penalty on pop, omega, sigma, theta)
                        reg_val = float(loss_bundle.get("regularization_penalty", 0.0) or 0.0)
                        mlflow.log_metric("loss_summand_regularization_penalty", reg_val, step=self.iteration)

                    if "regularization_bundle" in loss_bundle and loss_bundle["regularization_bundle"] is not None:
                        reg_b = loss_bundle["regularization_bundle"]
                        if isinstance(reg_b, (tuple, list)) and len(reg_b) > 1:
                            penalties_arr = np.asarray(reg_b[1])
                            if penalties_arr.ndim == 1 and s_ids and len(penalties_arr) == len(s_ids):
                                for i in range(len(penalties_arr)):
                                    sid = s_ids[i]
                                    mlflow.log_metric(f"reg_penalty__subj_{sid}", float(penalties_arr[i]), step=self.iteration)
                            elif penalties_arr.ndim == 1 and len(penalties_arr) > 0:
                                for p_idx, p_val in enumerate(penalties_arr):
                                    if p_val > 0.0:
                                        p_name = param_names[p_idx] if (p_idx < len(param_names)) else f"param_{p_idx}"
                                        mlflow.log_metric(f"prior_penalty_{p_name}", float(p_val), step=self.iteration)

                    # E. Individual structural parameters from model_coeffs_i (natural scale)
                    if "model_coeffs_i" in loss_bundle and loss_bundle["model_coeffs_i"] is not None:
                        mc_arr = np.asarray(loss_bundle["model_coeffs_i"])
                        if mc_arr.ndim == 3:
                            indiv_matrix = np.exp(mc_arr[:, 0, :])
                        elif mc_arr.ndim == 2:
                            indiv_matrix = np.exp(mc_arr)
                        else:
                            indiv_matrix = None

                        if indiv_matrix is not None and indiv_matrix.ndim == 2:
                            n_c = indiv_matrix.shape[1]
                            c_names = getattr(self, "ode_coeff_names", None)
                            for k in range(n_c):
                                if c_names and k < len(c_names):
                                    c_lbl = c_names[k]
                                elif hasattr(self, "omega_diag_names") and self.omega_diag_names and k < len(self.omega_diag_names):
                                    raw = self.omega_diag_names[k]
                                    c_lbl = raw[6:] if raw.startswith("omega_") else (raw[7:] if raw.startswith("omega2_") else raw)
                                else:
                                    c_lbl = f"param_{k+1}"

                                k_vals = indiv_matrix[:, k]
                                mean_k = float(np.mean(k_vals))
                                std_k = float(np.std(k_vals))
                                cv_k = float((std_k / (mean_k + 1e-12)) * 100.0)
                                mlflow.log_metric(f"mean_indiv_{c_lbl}", mean_k, step=self.iteration)
                                mlflow.log_metric(f"std_indiv_{c_lbl}", std_k, step=self.iteration)
                                mlflow.log_metric(f"cv_pct_indiv_{c_lbl}", cv_k, step=self.iteration)

                                for i in range(indiv_matrix.shape[0]):
                                    sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                    mlflow.log_metric(f"indiv_{c_lbl}__subj_{sid}", float(indiv_matrix[i, k]), step=self.iteration)

                    # F. Covariate contributions (data_contribution_i)
                    if "data_contribution_i" in loss_bundle and loss_bundle["data_contribution_i"] is not None:
                        dc_arr = np.asarray(loss_bundle["data_contribution_i"])
                        if dc_arr.ndim == 3:
                            dc_matrix = dc_arr[:, 0, :]
                        elif dc_arr.ndim == 2:
                            dc_matrix = dc_arr
                        else:
                            dc_matrix = None

                        if dc_matrix is not None and dc_matrix.ndim == 2 and np.any(dc_matrix != 0.0):
                            n_c = dc_matrix.shape[1]
                            c_names = getattr(self, "ode_coeff_names", None)
                            for k in range(n_c):
                                c_lbl = (
                                    c_names[k]
                                    if (c_names and k < len(c_names))
                                    else f"param_{k+1}"
                                )
                                k_shifts = dc_matrix[:, k]
                                if np.any(k_shifts != 0.0):
                                    mlflow.log_metric(f"mean_cov_shift_{c_lbl}", float(np.mean(k_shifts)), step=self.iteration)
                                    for i in range(dc_matrix.shape[0]):
                                        sid = s_ids[i] if (s_ids and i < len(s_ids)) else str(i + 1)
                                        mlflow.log_metric(f"cov_shift_{c_lbl}__subj_{sid}", float(k_shifts[i]), step=self.iteration)

                # Record step history for multi-subject trajectories dashboard
                if not hasattr(self, "step_history"):
                    self.step_history = []
                hist_entry = {
                    "step": self.iteration,
                    "fun_val": float(current_fun_val),
                }
                if loss_bundle is not None:
                    if "b_i" in loss_bundle and loss_bundle["b_i"] is not None:
                        hist_entry["b_i"] = np.asarray(loss_bundle["b_i"])
                    if "model_coeffs_i" in loss_bundle and loss_bundle["model_coeffs_i"] is not None:
                        hist_entry["model_coeffs_i"] = np.asarray(loss_bundle["model_coeffs_i"])
                    if "per_subject_loss" in loss_bundle and loss_bundle["per_subject_loss"] is not None:
                        psl = loss_bundle["per_subject_loss"]
                        for k in ["loss_i", "neg2ll_i", "curvature_penalty_i", "prior_penalty_i", "data_loss_i", "log_det_omega_i"]:
                            if k in psl and psl[k] is not None:
                                hist_entry[k] = np.asarray(psl[k])
                self.step_history.append(hist_entry)

                # Execute any custom step logging instructions from logging_spec
                if self.logging_spec and "step_metrics" in self.logging_spec:
                    ctx = StepLoggingContext(
                        step=self.iteration,
                        opt_params=params,
                        combined_params=combined_params,
                        uncentered_params=uncentered_intermd_result,
                        fun_val=float(current_fun_val),
                        loss_bundle=loss_bundle,
                        param_values_by_name=param_values_by_name,
                    )
                    for instr in self.logging_spec["step_metrics"]:
                        if instr.source == "custom_fn" and instr.fn is not None:
                            try:
                                res = instr.fn(ctx)
                                if isinstance(res, dict):
                                    for k, v in res.items():
                                        mlflow.log_metric(
                                            k, float(v), step=self.iteration
                                        )
                                elif res is not None:
                                    mlflow.log_metric(
                                        instr.name,
                                        float(res),
                                        step=self.iteration,
                                    )
                            except Exception as e:
                                print(
                                    f"Warning: Custom logger '{instr.name}' failed: {e}"
                                )

            def reconstruct_omega_jax(
                self, uncentered_intermd_result: Union[jnp.ndarray, np.ndarray]
            ) -> Tuple[Tuple[jnp.ndarray, Sequence[str]], Tuple[jnp.ndarray, Sequence[str]]]:
                r"""Reconstruct random effect standard deviations and correlations from Cholesky vector."""
                rows, cols = self.omega_unpack_idx
                omegas_idx = self.params_idx.omega
                omegas = uncentered_intermd_result[omegas_idx[0] : omegas_idx[-1]]

                omegas_lchol = jnp.zeros(
                    (self.omega_diag_size, self.omega_diag_size)
                )
                omegas_lchol = omegas_lchol.at[rows, cols].set(omegas)

                omegas_diag = jnp.exp(jnp.diag(omegas_lchol))
                omegas_lchol = omegas_lchol.at[
                    jnp.diag_indices_from(omegas_lchol)
                ].set(omegas_diag)

                omegas2 = omegas_lchol @ omegas_lchol.T
                omegas1_diag = jnp.sqrt(jnp.diag(omegas2))
                sd_matrix = jnp.outer(omegas1_diag, omegas1_diag)
                corr_matrix = omegas2 / (sd_matrix + 1e-9)
                corr_log_idx = jnp.tril_indices_from(corr_matrix, k=-1)

                log_omegas = omegas1_diag
                log_corr = corr_matrix[corr_log_idx]
                return (log_omegas, self.omega_diag_names), (
                    log_corr,
                    self.omega_ltri_nodiag_names,
                )

            def log_vals_names(
                self, vals: Union[Sequence[float], np.ndarray], names: Sequence[str]
            ) -> None:
                """Log named numerical metrics to MLflow at the current iteration step."""
                for val, name in zip(np.asarray(vals), names):
                    mlflow.log_metric(name, float(val), step=self.iteration)

            def _tree_flatten(self):
                return (), self.__dict__

            @classmethod
            def _tree_unflatten(cls_local, aux_data, children):
                instance = cls_local.__new__(cls_local)
                instance.__dict__.update(aux_data)
                return instance

        jax.tree_util.register_pytree_node(
            _JaxMLflowCallback,
            _JaxMLflowCallback._tree_flatten,
            _JaxMLflowCallback._tree_unflatten,
        )

        cls._registered_class = _JaxMLflowCallback
        return _JaxMLflowCallback


class MLflowRunManager:
    """Manages pre-fit, step-callback, and post-fit MLflow logging for CompartmentalModel."""

    def __init__(self, model: Any):
        self.model = model
        self.spec = getattr(model, "mlflow_logging_spec", None)

    def log_pre_fit(self, theta_data: Sequence[pd.DataFrame], fit_result_summary: pd.DataFrame):
        """Log datasets, parameters, solver tolerances, and code provenance prior to optimization."""
        # 1. Log training datasets
        for ode_idx, ode_i_theta_data in enumerate(theta_data):
            try:
                ds = from_pandas(df=ode_i_theta_data)
                mlflow.log_input(dataset=ds, context=f"training_ode_{ode_idx}")
            except Exception:
                pass

        try:
            init_mlf = from_pandas(df=fit_result_summary)
            mlflow.log_input(dataset=init_mlf, context="init_parms")
        except Exception:
            pass

        for idx, row in fit_result_summary.iterrows():
            param_name = row["log_name"]
            mlflow.log_param(f"{param_name}__idx", idx)

        if hasattr(self.model, "init_vals_pd") and self.model.init_vals_pd is not None:
            try:
                init_mlf_alt = from_pandas(df=self.model.init_vals_pd)
                mlflow.log_input(dataset=init_mlf_alt, context="init_parms_alt")
                mlflow.log_table(
                    data=self.model.init_vals_pd, artifact_file="init_vals_pd.json"
                )
            except Exception:
                pass

            non_subj_cols = [
                "init_val",
            ]
            dep_var_cols = ["allometric", "allometric_norm_value"]
            subj_eff_cols = [
                "subject_level_intercept_name",
                "subject_level_intercept_sd_init_val",
                "subject_level_intercept_init_vals_column_name",
            ]

            ode_coeffs = []
            dep_vars = []
            subject_level_eff = []
            for idx, row in self.model.init_vals_pd.iterrows():
                mlflow.log_param(f"opt_param_full_{idx}", row.to_dict())
                if row.get("model_coeff_dep_var") is not None and not pd.isna(
                    row.get("model_coeff_dep_var")
                ):
                    param_name = row["log_name"]
                    for c in non_subj_cols + dep_var_cols:
                        if c in row:
                            mlflow.log_param(f"{param_name}__{c}", row[c])
                    dep_vars.append(param_name)
                if row.get("population_coeff", False):
                    param_name = row["log_name"]
                    for c in non_subj_cols:
                        if c in row:
                            mlflow.log_param(f"{param_name}__{c}", row[c])
                    ode_coeffs.append(param_name)
                if row.get("model_error", False):
                    param_name = row["log_name"]
                    for c in non_subj_cols:
                        if c in row:
                            mlflow.log_param(f"{param_name}__{c}", row[c])
                if row.get("subject_level_intercept", False):
                    param_name = row.get("subject_level_intercept_name")
                    for c in subj_eff_cols:
                        if c in row:
                            mlflow.log_param(f"{param_name}__{c}", row[c])
                    subject_level_eff.append(param_name)

            mlflow.log_param("ode_parameters", ode_coeffs)
            mlflow.log_param("fixed_effects", dep_vars)
            mlflow.log_param("mixed_effects", subject_level_eff)

        # 2. Log pre-fit params from spec
        if self.spec and "pre_fit_params" in self.spec:
            for k, v in self.spec["pre_fit_params"].items():
                if v is not None and k not in (
                    "ode_parameters",
                    "fixed_effects",
                    "mixed_effects",
                ):
                    mlflow.log_param(k, v)

        # 3. Log pre-fit text artifacts
        if self.spec and "pre_fit_artifacts" in self.spec:
            for artifact_name, content in self.spec["pre_fit_artifacts"].items():
                if content:
                    mlflow.log_text(str(content), artifact_name)

        mlflow.log_param("scipy_version", scipy.__version__)
        mlflow.log_param(
            "scipy_minimize_method",
            getattr(self.model, "minimize_method", "trust-constr"),
        )
        mlflow.log_param(
            "n_optimized_params",
            getattr(self.model, "n_optimized_coeff", None),
        )
        mlflow.log_param(
            "model_has_subj_effects",
            getattr(self.model, "model_has_subj_level_effects", True),
        )

    def create_step_callback(
        self, objective_fn: Callable, params_idx_struct: Any, unpacker_static_kwargs: Any = None
    ) -> Any:
        """Create and configure the step callback."""
        JaxCallback = JaxMLflowCallbackFactory.get_class()
        obj_name = getattr(self.model, "fit_objective_name_", "objective_value")
        template = getattr(self.model, "fit_result_summary_template", None)
        parameter_names = (
            template["log_name"].values
            if template is not None
            else getattr(self.model, "parameter_names_", [])
        )

        subj_lookup = getattr(self.model, "_subject_data_lookup", None)
        subject_ids = None
        if subj_lookup is not None and "unique_subjects" in subj_lookup:
            subject_ids = [str(s) for s in np.asarray(subj_lookup["unique_subjects"]).flatten()]
        elif hasattr(self.model, "unique_subjects_"):
            subject_ids = [str(s) for s in self.model.unique_subjects_]

        ode_coeffs_map = getattr(self.model, "ode_coeffs_idx_map_", None)
        if ode_coeffs_map:
            ode_coeff_names = sorted(ode_coeffs_map.keys(), key=lambda k: ode_coeffs_map[k])
        elif hasattr(self.model, "population_coeff"):
            ode_coeff_names = [c.coeff_name for c in self.model.population_coeff]
        else:
            ode_coeff_names = []

        callback_instance = JaxCallback(
            objective_fn=objective_fn,
            logging_spec=self.spec,
            objective_name=obj_name,
            parameter_names=parameter_names,
            params_idx=params_idx_struct,
            subject_ids=subject_ids,
            ode_coeff_names=ode_coeff_names,
            omega_unpack_idx=list(zip(*self.model.omega_lower_chol_idx)),
            omega_diag_size=self.model.n_subject_level_intercept_sds,
            omega_diag_names=self.model.cb_omega_diag_names,
            omega_ltri_nodiag_names=self.model.cb_omega_ltri_nodiag_names,
            optimize_sigma_on_log_scale=self.model.optimize_sigma_on_log_scale,
            optimize_omega_on_log_scale=self.model.optimize_omega_on_log_scale,
            use_full_omega=self.model.use_full_omega,
            init_params_for_scaling=self.model._init_params_for_scaling,
            fixed_params=self.model._fixed_params,
            fixed_params_combined_params_idx=self.model._fixed_params_combined_params_idx,
            opt_params_combined_params_idx=self.model._opt_params_combined_params_idx,
            total_n_params=self.model._total_n_params,
            return_bundle_during_fit=True,
            scaling_factor=1.0,
            log_advanced_mlflow=getattr(self.model, "log_advanced_mlflow", True),
        )
        self.step_callback = callback_instance
        return callback_instance

    def log_initial_step(self, step_callback: Any, init_opt_params: Any, solver: Any):
        """Evaluate and log step 0 metrics for initial parameters."""
        print("\nStarting Loss Estimation w/ initial params")
        step_callback.iteration = -1
        iter0_aux = None
        if hasattr(solver, "_raw_value_and_grad_with_aux") and solver._raw_value_and_grad_with_aux is not None:
            try:
                (iter0_fun, iter0_aux), _ = solver._raw_value_and_grad_with_aux(jnp.array(init_opt_params, dtype=jnp.float64))
            except Exception:
                iter0_fun = solver.fun(jnp.array(init_opt_params, dtype=jnp.float64))
        else:
            iter0_fun = solver.fun(jnp.array(init_opt_params, dtype=jnp.float64))
        step_callback(jnp.array(init_opt_params), iter0_fun, aux=iter0_aux)
        print("Completed Loss Estimation w/ initial params")

    def log_fit_completion(self, fit_result: Any):
        """Log basic optimizer completion metrics and OptimizeResult text immediately after optimization."""
        obj_name = getattr(self.model, "fit_objective_name_", "objective_value")
        mlflow.log_metric(f"final_{obj_name}", float(fit_result.fun))
        if fit_result.nfev is not None:
            mlflow.log_metric("final_nfev", int(fit_result.nfev))
        if fit_result.nit is not None:
            mlflow.log_metric("final_nit", int(fit_result.nit))
        mlflow.log_metric("final_success", 1.0 if fit_result.success else 0.0)
        mlflow.log_text(str(fit_result.state), "OptimizeResult.txt")

    def log_post_fit(
        self,
        fit_result: Any,
        fit_result_summary: Optional[pd.DataFrame] = None,
        loss_bundle: Optional[dict] = None,
        log_advanced_metrics: bool = True,
    ):
        """Log post-fit likelihood metrics, summary tables, advanced diagnostics, and custom post-fit loggers."""
        # Ensure basic metrics are also present if log_post_fit is called standalone
        self.log_fit_completion(fit_result)

        loss_sum_name = getattr(self.model, "loss_summary_name", "neg2_loglikelihood")
        if hasattr(fit_result, "neg2ll") and fit_result.neg2ll is not None:
            mlflow.log_metric(f"final_{loss_sum_name}", float(fit_result.neg2ll))

        if fit_result_summary is not None:
            mlflow.log_table(fit_result_summary, "fit_result_summary.json")

        if log_advanced_metrics:
            if getattr(fit_result, "aic", None) is not None:
                mlflow.log_metric("final_aic", float(fit_result.aic))
            if getattr(fit_result, "bic", None) is not None:
                mlflow.log_metric("final_bic", float(fit_result.bic))
            if getattr(fit_result, "neg2ll", None) is not None:
                mlflow.log_metric("final_log_likelihood", float(fit_result.neg2ll) / -2.0)

            if getattr(fit_result, "pred_df", None) is not None:
                for ode_idx, df_ode in enumerate(fit_result.pred_df):
                    if isinstance(df_ode, pd.DataFrame):
                        mlflow.log_table(df_ode, f"pred_df_ode_{ode_idx}.json")

            if isinstance(getattr(fit_result, "subject_ode_params_PRED", None), pd.DataFrame):
                mlflow.log_table(fit_result.subject_ode_params_PRED, "subject_ode_params_PRED.json")
            if isinstance(getattr(fit_result, "subject_ode_params_IPRED", None), pd.DataFrame):
                mlflow.log_table(fit_result.subject_ode_params_IPRED, "subject_ode_params_IPRED.json")

            if isinstance(getattr(fit_result, "subject_pk_params_PRED", None), pd.DataFrame):
                mlflow.log_table(fit_result.subject_pk_params_PRED, "subject_pk_params_PRED.json")
            if isinstance(getattr(fit_result, "subject_pk_params_IPRED", None), pd.DataFrame):
                mlflow.log_table(fit_result.subject_pk_params_IPRED, "subject_pk_params_IPRED.json")

            meta_res = getattr(fit_result, "meta_learning", None)
            if isinstance(meta_res, dict):
                ard_df = meta_res.get("ard_summary_df")
                if isinstance(ard_df, pd.DataFrame) and len(ard_df) > 0:
                    mlflow.log_table(ard_df, "meta_learning_ard_summary.json")
                    if "selected" in ard_df.columns:
                        mlflow.log_metric("meta_n_ard_selected", float(ard_df["selected"].sum()))
                    if "pruned" in ard_df.columns:
                        mlflow.log_metric("meta_n_ard_pruned", float(ard_df["pruned"].sum()))

                pool_df = meta_res.get("pooling_summary_df")
                if isinstance(pool_df, pd.DataFrame) and len(pool_df) > 0:
                    mlflow.log_table(pool_df, "meta_learning_pooling_summary.json")

                em_hist = meta_res.get("em_history")
                if isinstance(em_hist, list) and len(em_hist) > 0:
                    last_hist = em_hist[-1]
                    if isinstance(last_hist, dict) and last_hist.get("neg_log_evidence") is not None:
                        mlflow.log_metric("meta_neg_log_evidence", float(last_hist["neg_log_evidence"]))
                if meta_res.get("best_val_nll") is not None:
                    mlflow.log_metric("meta_best_val_nll", float(meta_res["best_val_nll"]))

            # Generate and log interactive multi-subject trajectories dashboard
            step_cb = getattr(self, "step_callback", None)
            step_hist = getattr(step_cb, "step_history", None) if step_cb else None
            if step_hist and len(step_hist) >= 2:
                try:
                    s_ids = getattr(step_cb, "subject_ids", None)
                    o_names = getattr(step_cb, "omega_diag_names", None)
                    o_coeff_names = getattr(step_cb, "ode_coeff_names", None)
                    fig = build_subject_trajectories_dashboard(
                        step_hist,
                        subject_ids=s_ids,
                        omega_names=o_names,
                        ode_coeff_names=o_coeff_names,
                    )
                    if fig is not None:
                        import os, shutil, tempfile
                        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
                            tmp_path = tmp.name
                        fig.write_html(tmp_path, include_plotlyjs="cdn")
                        root_html = os.path.join(
                            os.path.dirname(tmp_path), "subject_trajectories_dashboard.html"
                        )
                        shutil.copyfile(tmp_path, root_html)
                        mlflow.log_artifact(root_html)
                        try:
                            os.remove(tmp_path)
                            os.remove(root_html)
                        except OSError:
                            pass
                except Exception as e:
                    print(f"Warning: Failed to generate subject trajectories dashboard: {e}")

        # Execute custom post-fit loggers
        if self.spec and "post_fit_metrics" in self.spec:
            ctx = PostFitLoggingContext(
                model=self.model,
                fit_result=fit_result,
                loss_bundle=loss_bundle,
                fit_result_summary=fit_result_summary,
            )
            for instr in self.spec["post_fit_metrics"]:
                if instr.source == "custom_fn" and instr.fn is not None:
                    try:
                        res = instr.fn(ctx)
                        if isinstance(res, dict):
                            for k, v in res.items():
                                mlflow.log_metric(k, float(v))
                        elif res is not None:
                            mlflow.log_metric(instr.name, float(res))
                    except Exception as e:
                        print(f"Warning: Custom post-fit logger '{instr.name}' failed: {e}")
