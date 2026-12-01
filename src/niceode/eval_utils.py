from __future__ import annotations

import os
import re
import textwrap
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.odr as odr
from scipy import stats
from scipy.stats import pearsonr
import seaborn as sns

if TYPE_CHECKING:
    from niceode.utils import CompartmentalModel


def pitman_morgan_test(
    x: Sequence[float], y: Sequence[float]
) -> Tuple[float, float]:
    """
    Performs the Pitman-Morgan test for the equality of variances in paired samples.

    Args:
        x (array-like): First set of paired observations.
        y (array-like): Second set of paired observations.

    Returns:
        tuple: (Pearson correlation coefficient r, p-value)
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if len(x_arr) != len(y_arr):
        raise ValueError("Paired arrays must be of exactly the same length.")

    u = x_arr + y_arr
    v = x_arr - y_arr

    # Protect against flat lines crashing the Pearson correlation
    if np.var(u) == 0 or np.var(v) == 0:
        return np.nan, np.nan

    r, p_value = stats.pearsonr(u, v)
    return float(r), float(p_value)


def extract_diagnostic_df(
    model_or_df: Union[CompartmentalModel, pd.DataFrame],
    ode_idx: int = 0,
    coalesce_odes: Optional[bool] = None,
    label: Optional[str] = None,
) -> pd.DataFrame:
    """
    Extracts a standardized diagnostic DataFrame containing observed data, predictions,
    and residuals from a fitted CompartmentalModel or passes through an existing DataFrame.

    Parameters
    ----------
    model_or_df : Union[CompartmentalModel, pd.DataFrame]
        Fitted model or diagnostic DataFrame.
    ode_idx : int, default 0
        Index of the ODE system to extract predictions from (ignored if coalesce_odes=True).
    coalesce_odes : Optional[bool], default None
        Whether to concatenate and coalesce predictions across all ODE systems.
        If None, automatically coalesces when multiple ODE systems share the same
        source dependent variable (`dep_var_cols_src`).
    label : Optional[str], default None
        Framework or model label stored in the 'origin' column.

    Returns
    -------
    pd.DataFrame
        Cleaned diagnostic DataFrame with standard prediction and residual columns.
    """
    if isinstance(model_or_df, pd.DataFrame):
        df = model_or_df.copy()
        if label is not None:
            df["origin"] = label
        elif "origin" not in df.columns:
            df["origin"] = "Model"
        return df

    # Model instance handling
    fr = getattr(model_or_df, "fit_result_", None)
    if fr is None or getattr(fr, "pred_df", None) is None:
        raise ValueError("Model must be fitted with post_fit() completed before extracting diagnostics.")

    model_label = label or getattr(model_or_df, "model_name", "NiceODE-JAX")

    should_coalesce = coalesce_odes
    if should_coalesce is None:
        dep_var_src = getattr(model_or_df, "dep_var_cols_src", None)
        if dep_var_src is not None and len(dep_var_src) > 1 and len(set(dep_var_src)) < len(dep_var_src):
            should_coalesce = True
        else:
            should_coalesce = False

    if should_coalesce and len(fr.pred_df) > 1:
        raw_df = pd.concat(fr.pred_df, ignore_index=True).copy()
        df = raw_df.copy()
        dep_var_cols = getattr(model_or_df, "dep_var_cols", ["DV"])
        base_dv = dep_var_cols[0]
        # Coalesce DV and prediction columns across ODEs
        for extra_dv in dep_var_cols[1:]:
            if extra_dv in df.columns and base_dv in df.columns:
                df[base_dv] = df[base_dv].fillna(df[extra_dv])
            for key in ["IPRED", "PRED", "CPRED", "IWRES", "CWRES", "CRES", "RES", "WRES", "IRES"]:
                cols_extra = [c for c in df.columns if extra_dv in c and c.endswith(f"__{key}")]
                cols_base = [c for c in df.columns if base_dv in c and c.endswith(f"__{key}")]
                if cols_extra and cols_base:
                    df[cols_base[0]] = df[cols_base[0]].fillna(df[cols_extra[0]])

        # Fallback regex coalescing for any remaining duplicated keys
        for key in ["DV", "IPRED", "PRED", "CPRED", "IWRES", "CWRES", "CRES", "RES", "WRES", "IRES"]:
            pattern = rf"(?:^{key}$|__{key}$)"
            matching_cols = [c for c in df.columns if re.search(pattern, c)]
            if len(matching_cols) > 1:
                base_col = matching_cols[0]
                for extra_col in matching_cols[1:]:
                    df[base_col] = df[base_col].fillna(df[extra_col])
    else:
        df = fr.pred_df[ode_idx].copy()

    # Ensure canonical aliases 'DV', 'PRED', 'IPRED', 'CPRED' exist if not already present
    if "DV" not in df.columns:
        dv_matches = [c for c in df.columns if c == "DV" or c.endswith("__DV")]
        if not dv_matches and hasattr(model_or_df, "dep_var_cols"):
            dv_matches = [c for c in df.columns if c == model_or_df.dep_var_cols[0]]
        if dv_matches:
            df["DV"] = df[dv_matches[0]]

    for p_alias in ["PRED", "IPRED", "CPRED", "RES", "WRES", "CRES", "CWRES", "IRES", "IWRES"]:
        if p_alias not in df.columns:
            pattern = rf"(?:^{p_alias}$|__{p_alias}$)"
            p_matches = [c for c in df.columns if re.search(pattern, c)]
            if p_matches:
                df[p_alias] = df[p_matches[0]]

    df["origin"] = model_label
    return df


def _find_column(df: pd.DataFrame, pattern: str) -> str:
    """Helper to find unique column matching regex pattern."""
    clean_key = pattern.split("(?")[0] if "(?" in pattern else pattern
    if clean_key in df.columns:
        return clean_key
    if pattern in df.columns:
        return pattern
    regex = rf"{pattern}$"
    cols = [c for c in df.columns if re.search(regex, c)]
    if len(cols) == 1:
        return cols[0]
    # Check if exact match exists among matched columns
    exact = [c for c in cols if c == clean_key or c == pattern]
    if len(exact) == 1:
        return exact[0]
    # Check if base __key matches
    base_exact = [c for c in cols if c.endswith(f"__{clean_key}")]
    if len(base_exact) == 1:
        return base_exact[0]
    if not cols:
        raise ValueError(
            f"Could not find any column matching '{pattern}' in {list(df.columns)}"
        )
    raise ValueError(
        f"Could not uniquely identify column matching '{pattern}'. Found: {cols} in {list(df.columns)}"
    )


def format_parameter_table(
    models_or_dfs: Union[
        CompartmentalModel,
        pd.DataFrame,
        Sequence[Union[CompartmentalModel, pd.DataFrame]],
        Dict[str, Union[CompartmentalModel, pd.DataFrame]],
    ],
    labels: Optional[Sequence[str]] = None,
    table_type: Literal["publication", "analytical"] = "publication",
    digits: int = 3,
    param_order: Optional[Sequence[str]] = None,
    scale: Literal["natural", "log"] = "natural",
    ci_digits: Optional[int] = None,
) -> pd.DataFrame:
    """
    Constructs standardized publication or analytical parameter comparison tables
    across one or more fitted models or pre-formatted summary DataFrames.

    Parameters
    ----------
    models_or_dfs : Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]
        Single model/DataFrame, list of models/DataFrames, or dictionary of {label: model/df}.
    labels : Optional[Sequence[str]], default None
        Column labels for each model in the comparison table.
    table_type : Literal["publication", "analytical"], default "publication"
        - 'publication': MultiIndex (Parameter, Metric) table formatted with strings
          e.g. 'Est (%RSE)', 'BSV (Shrink%)', '95% CI'.
        - 'analytical': MultiIndex (Framework, Metric) table with numeric values
          e.g. Estimate, %RSE, BSV(CV%), Shrink(SD)%.
    digits : int, default 3
        Number of decimal digits for rounding estimates.
    param_order : Optional[Sequence[str]], default None
        Explicit order of parameter names. If None, preserves natural model ordering.
    scale : Literal["natural", "log"], default "natural"
        Scale of structural parameter estimates ('natural' for back-transformed, 'log' for log scale).
    ci_digits : Optional[int], default None
        Number of decimal digits for CI intervals. If None, defaults to max(2, digits).

    Returns
    -------
    pd.DataFrame
        Formatted parameter comparison table.
    """
    if isinstance(models_or_dfs, dict):
        labels_list = list(models_or_dfs.keys())
        items_list = list(models_or_dfs.values())
    elif isinstance(models_or_dfs, (list, tuple)):
        items_list = list(models_or_dfs)
        labels_list = list(labels) if labels is not None else None
    else:
        items_list = [models_or_dfs]
        labels_list = [labels[0]] if labels is not None else None

    if labels_list is None:
        labels_list = []
        for i, item in enumerate(items_list):
            if hasattr(item, "model_name"):
                labels_list.append(item.model_name)
            elif isinstance(item, pd.DataFrame) and "Framework" in item.columns:
                labels_list.append(str(item["Framework"].iloc[0]))
            elif isinstance(item, pd.DataFrame) and "origin" in item.columns:
                labels_list.append(str(item["origin"].iloc[0]))
            else:
                labels_list.append(f"Model_{i + 1}")

    ci_fmt_digits = ci_digits if ci_digits is not None else max(2, digits)

    standardized_dfs = []
    canonical_param_order = []

    for item, framework_label in zip(items_list, labels_list):
        if hasattr(item, "fit_result_"):
            raw_summary = item.fit_result_.param_summary.copy()
            use_full_omega = getattr(item, "use_full_omega", False)
        elif isinstance(item, pd.DataFrame) and "population_coeff" in item.columns:
            raw_summary = item.copy()
            use_full_omega = False
        else:
            # External or pre-formatted DataFrame
            df_ext = item.copy()
            if "Framework" not in df_ext.columns:
                df_ext["Framework"] = framework_label
            standardized_dfs.append(df_ext)
            for p in df_ext["Parameter"].tolist():
                if p not in canonical_param_order:
                    canonical_param_order.append(p)
            continue

        rows = []
        # Find CI column names
        ci_lower_col = next(
            (c for c in raw_summary.columns if "back_transformed_lower_ci" in c),
            next((c for c in raw_summary.columns if "lower_ci" in c), None),
        )
        ci_upper_col = next(
            (c for c in raw_summary.columns if "back_transformed_upper_ci" in c),
            next((c for c in raw_summary.columns if "upper_ci" in c), None),
        )

        for _, row in raw_summary.iterrows():
            is_pop = bool(row.get("population_coeff", False))
            is_omega = bool(row.get("subject_level_intercept", False))
            is_error = bool(row.get("model_error", False))
            coeff_name = str(row.get("model_coeff", ""))
            summary_name = str(row.get("fit_result_summary_name", coeff_name))

            if is_pop:
                param_name = coeff_name
                estimate = (
                    row.get("back_transformed_param_val", np.nan)
                    if scale == "natural"
                    else row.get("fitted_param_val", np.nan)
                )
                se = row.get("fitted_param_sd", np.nan)
                rse = row.get("fitted_param_rse", np.nan)
                bsv = row.get("bsv_cv_pct", np.nan)
                shrink = row.get("shrinkage_sd_pct", np.nan)
                ci_l = row.get(ci_lower_col, np.nan) if ci_lower_col else np.nan
                ci_u = row.get(ci_upper_col, np.nan) if ci_upper_col else np.nan
            elif is_omega:
                if use_full_omega and summary_name.startswith("corr_"):
                    param_name = summary_name
                else:
                    param_name = f"omega_{coeff_name}"
                estimate = row.get("fitted_param_val", np.nan)
                se = np.nan
                rse = np.nan
                bsv = np.nan
                shrink = np.nan
                ci_l = np.nan
                ci_u = np.nan
            elif is_error:
                if row.get("model_error_additive", False):
                    param_name = "add_sd"
                elif row.get("model_error_proportional", False):
                    param_name = "prop_err"
                else:
                    param_name = summary_name
                estimate = row.get("fitted_param_val", np.nan)
                se = np.nan
                rse = np.nan
                bsv = np.nan
                shrink = np.nan
                ci_l = np.nan
                ci_u = np.nan
            else:
                # Other parameter (e.g. theta or covariate)
                param_name = summary_name
                estimate = row.get("fitted_param_val", np.nan)
                se = row.get("fitted_param_sd", np.nan)
                rse = row.get("fitted_param_rse", np.nan)
                bsv = np.nan
                shrink = np.nan
                ci_l = np.nan
                ci_u = np.nan

            if param_name not in canonical_param_order:
                canonical_param_order.append(param_name)

            rows.append({
                "Parameter": param_name,
                "Estimate": estimate,
                "SE": se,
                "%RSE": rse,
                "BSV(CV%)": bsv,
                "Shrink(SD)%": shrink,
                "CI Lower": ci_l,
                "CI Upper": ci_u,
                "Framework": framework_label,
            })

        standardized_dfs.append(pd.DataFrame(rows))

    merged = pd.concat(standardized_dfs, ignore_index=True)

    order = list(param_order) if param_order is not None else canonical_param_order
    # Filter order to only present parameters while preserving sequence
    valid_order = [p for p in order if p in merged["Parameter"].unique()]
    # Append any remaining parameters not in explicit order
    for p in merged["Parameter"].unique():
        if p not in valid_order:
            valid_order.append(p)

    merged["Parameter"] = pd.Categorical(merged["Parameter"], categories=valid_order, ordered=True)

    if table_type == "analytical":
        metrics = ["Estimate", "%RSE", "BSV(CV%)", "Shrink(SD)%"]
        analytical = merged.pivot(
            index="Parameter", columns="Framework", values=metrics
        )
        analytical = analytical.swaplevel(0, 1, axis=1).sort_index(axis=1)
        analytical = analytical.sort_index()
        return analytical.round(digits)

    # Publication table format
    def fmt_est_rse(row: pd.Series) -> str:
        est = row.get("Estimate")
        rse = row.get("%RSE")
        if pd.isna(est):
            return "-"
        if pd.notnull(rse) and not np.isnan(rse):
            return f"{est:.{digits}f} ({rse:.1f}%)"
        return f"{est:.{digits}f}"

    def fmt_bsv_shrink(row: pd.Series) -> str:
        bsv = row.get("BSV(CV%)")
        shrink = row.get("Shrink(SD)%")
        if pd.notnull(bsv) and not np.isnan(bsv):
            if pd.notnull(shrink) and not np.isnan(shrink):
                return f"{bsv:.1f}% ({shrink:.1f}%)"
            return f"{bsv:.1f}%"
        return "-"

    def fmt_ci(row: pd.Series) -> str:
        l = row.get("CI Lower")
        u = row.get("CI Upper")
        if pd.notnull(l) and not np.isnan(l) and pd.notnull(u) and not np.isnan(u):
            return f"[{l:.{ci_fmt_digits}f} - {u:.{ci_fmt_digits}f}]"
        return "-"

    df_fmt = merged.copy()
    df_fmt["Est (%RSE)"] = df_fmt.apply(fmt_est_rse, axis=1)
    df_fmt["BSV (Shrink%)"] = df_fmt.apply(fmt_bsv_shrink, axis=1)
    df_fmt["95% CI"] = df_fmt.apply(fmt_ci, axis=1)

    melted = df_fmt[["Parameter", "Framework", "Est (%RSE)", "BSV (Shrink%)", "95% CI"]].melt(
        id_vars=["Parameter", "Framework"], var_name="Metric", value_name="Value"
    )

    pub_table = melted.pivot_table(
        index=["Parameter", "Metric"],
        columns="Framework",
        values="Value",
        aggfunc="first",
        observed=False,
    )
    # Ensure frameworks are ordered in column dimension
    pub_table = pub_table.reindex(columns=labels_list)
    return pub_table.sort_index(level=0)


def compare_residual_statistics(
    reference: Union[CompartmentalModel, pd.DataFrame],
    comparisons: Optional[
        Union[
            CompartmentalModel,
            pd.DataFrame,
            Sequence[Union[CompartmentalModel, pd.DataFrame]],
            Dict[str, Union[CompartmentalModel, pd.DataFrame]],
        ]
    ] = None,
    res_types: Sequence[str] = ("CRES", "CWRES", "IWRES"),
    variance_test: Literal["pitman_morgan", "levene"] = "pitman_morgan",
    groupby_col: str = "ID",
    time_col: str = "TIME",
    ode_idx: Union[int, Literal["all"]] = 0,
    coalesce_odes: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Calculates summary residual statistics (MAE, RMS, Variance) for a reference model,
    or performs paired statistical tests (Wilcoxon, Pitman-Morgan / Levene) comparing
    the reference against one or more comparison models.

    Parameters
    ----------
    reference : Union[CompartmentalModel, pd.DataFrame]
        Baseline model or diagnostic DataFrame.
    comparisons : Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]], default None
        Comparison model(s) or DataFrame(s). If None, computes single-model summary statistics.
    res_types : Sequence[str], default ('CRES', 'CWRES', 'IWRES')
        Residual types to summarize / compare.
    variance_test : Literal["pitman_morgan", "levene"], default "pitman_morgan"
        Variance equality test method for paired comparisons.
    groupby_col : str, default 'ID'
        Subject identifier column for paired merges.
    time_col : str, default 'TIME'
        Time column for paired merges.
    ode_idx : Union[int, Literal["all"]], default 0
        ODE index when extracting from CompartmentalModel. If "all" and comparisons is None,
        produces per-ODE breakdowns and a pooled summary side-by-side.
    coalesce_odes : Optional[bool], default None
        Whether to coalesce predictions across ODE systems when extracting diagnostics.

    Returns
    -------
    pd.DataFrame
        Table of residual statistics and statistical test p-values.
    """
    if comparisons is None and ode_idx == "all":
        if not isinstance(reference, pd.DataFrame):
            fr = getattr(reference, "fit_result_", None)
            if fr is not None and getattr(fr, "pred_df", None) is not None and len(fr.pred_df) > 1:
                n_odes = len(fr.pred_df)
                base_lbl = getattr(reference, "model_name", "NiceODE-JAX")
                tables = []
                for i in range(n_odes):
                    sub_df = extract_diagnostic_df(reference, ode_idx=i, coalesce_odes=False, label=f"{base_lbl} (ODE {i})")
                    sub_stats = compare_residual_statistics(
                        sub_df, comparisons=None, res_types=res_types, groupby_col=groupby_col, time_col=time_col
                    )
                    tables.append(sub_stats.set_index(["Residual Type", "Metric"]))
                pooled_df = extract_diagnostic_df(reference, coalesce_odes=True, label=f"{base_lbl} (Pooled)")
                pooled_stats = compare_residual_statistics(
                    pooled_df, comparisons=None, res_types=res_types, groupby_col=groupby_col, time_col=time_col
                )
                tables.append(pooled_stats.set_index(["Residual Type", "Metric"]))
                return pd.concat(tables, axis=1).reset_index()

    actual_ode_idx = 0 if ode_idx == "all" else int(ode_idx)
    ref_df = extract_diagnostic_df(reference, ode_idx=actual_ode_idx, coalesce_odes=coalesce_odes)
    ref_df[groupby_col] = ref_df[groupby_col].astype(str)
    ref_label = ref_df["origin"].iloc[0] if "origin" in ref_df.columns else "Reference"

    def fmt_p(p: float) -> str:
        if pd.isna(p):
            return "N/A"
        return f"{p:.4e}" if p < 0.001 else f"{np.round(p, 4)}"

    # 1. Single Model Summary Mode
    if comparisons is None:
        summary_rows = []
        for res_type in res_types:
            res_re = re.compile(rf"(?:^{res_type}$|__{res_type}$)")
            matches = [c for c in ref_df.columns if bool(re.search(res_re, c))]
            if not matches:
                continue
            col = matches[0]
            vals = ref_df[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue

            mae = float(np.mean(np.abs(vals)))
            rms = float(np.sqrt(np.mean(vals**2)))
            var = float(np.var(vals, ddof=1)) if len(vals) > 1 else np.nan
            is_weighted = "W" in res_type

            summary_rows.extend([
                {
                    "Residual Type": res_type,
                    "Metric": "Mean Absolute Error (MAE)",
                    ref_label: np.round(mae, 4),
                },
                {
                    "Residual Type": res_type,
                    "Metric": "Root Mean Square (RMS)",
                    ref_label: np.round(rms, 4),
                },
                {
                    "Residual Type": res_type,
                    "Metric": "Variance (Ideal = 1.0)" if is_weighted else "Variance",
                    ref_label: np.round(var, 4),
                },
            ])
        return pd.DataFrame(summary_rows)

    # 2. Paired Comparison Mode
    if isinstance(comparisons, dict):
        comp_labels = list(comparisons.keys())
        comp_items = list(comparisons.values())
    elif isinstance(comparisons, (list, tuple)):
        comp_items = list(comparisons)
        comp_labels = [None] * len(comp_items)
    else:
        comp_items = [comparisons]
        comp_labels = [None]

    all_comparison_tables = []

    for comp_item, comp_label in zip(comp_items, comp_labels):
        comp_df = extract_diagnostic_df(comp_item, ode_idx=actual_ode_idx, coalesce_odes=coalesce_odes, label=comp_label)
        comp_df[groupby_col] = comp_df[groupby_col].astype(str)
        curr_comp_label = comp_df["origin"].iloc[0] if "origin" in comp_df.columns else "Comparison"

        for res_type in res_types:
            res_re = re.compile(rf"(?:^{res_type}$|__{res_type}$)")
            ref_cols = [c for c in ref_df.columns if bool(re.search(res_re, c))]
            comp_cols = [c for c in comp_df.columns if bool(re.search(res_re, c))]

            if not ref_cols or not comp_cols:
                continue

            ref_col = ref_cols[0]
            comp_col = comp_cols[0]

            if ref_col == comp_col:
                merged_ref_col = f"{ref_col}_ref"
                merged_comp_col = f"{comp_col}_comp"
            else:
                merged_ref_col = ref_col
                merged_comp_col = comp_col

            merged_df = pd.merge(
                ref_df[[groupby_col, time_col, ref_col]],
                comp_df[[groupby_col, time_col, comp_col]],
                on=[groupby_col, time_col],
                suffixes=("_ref", "_comp"),
            )
            clean_df = merged_df.dropna(subset=[merged_ref_col, merged_comp_col])
            if len(clean_df) == 0:
                continue

            res_ref = clean_df[merged_ref_col].values
            res_comp = clean_df[merged_comp_col].values

            abs_ref = np.abs(res_ref)
            abs_comp = np.abs(res_comp)

            mae_ref = float(np.mean(abs_ref))
            mae_comp = float(np.mean(abs_comp))

            rms_ref = float(np.sqrt(np.mean(res_ref**2)))
            rms_comp = float(np.sqrt(np.mean(res_comp**2)))

            var_ref = float(np.var(res_ref, ddof=1))
            var_comp = float(np.var(res_comp, ddof=1))

            try:
                _, wilcoxon_p = stats.wilcoxon(abs_ref, abs_comp)
            except ValueError:
                wilcoxon_p = np.nan

            if variance_test == "levene":
                try:
                    _, var_p = stats.levene(res_ref, res_comp)
                    test_label = "Levene Equality of Variance"
                except ValueError:
                    var_p = np.nan
                    test_label = "Levene Equality of Variance"
            else:
                _, var_p = pitman_morgan_test(res_ref, res_comp)
                test_label = "Pitman-Morgan Paired Variance"

            is_weighted = "W" in res_type
            ratio_str = f"Ratio: {np.round(var_ref / var_comp, 4)}" if var_comp != 0 else "N/A"

            all_comparison_tables.append(pd.DataFrame({
                "Residual Type": [res_type, res_type, res_type],
                "Metric": [
                    "Mean Absolute Error (MAE)",
                    "Root Mean Square (RMS)",
                    "Variance (Ideal = 1.0)" if is_weighted else "Variance",
                ],
                ref_label: [
                    np.round(mae_ref, 4),
                    np.round(rms_ref, 4),
                    np.round(var_ref, 4),
                ],
                curr_comp_label: [
                    np.round(mae_comp, 4),
                    np.round(rms_comp, 4),
                    np.round(var_comp, 4),
                ],
                f"Effect Size ({ref_label} vs {curr_comp_label})": [
                    f"Diff: {np.round(mae_ref - mae_comp, 4)}",
                    f"Diff: {np.round(rms_ref - rms_comp, 4)}",
                    ratio_str,
                ],
                "Statistical Test": [
                    "Wilcoxon Signed-Rank",
                    "--",
                    test_label,
                ],
                "p-value": [
                    fmt_p(wilcoxon_p),
                    "--",
                    fmt_p(var_p),
                ],
            }))

    if not all_comparison_tables:
        return pd.DataFrame()
    return pd.concat(all_comparison_tables, ignore_index=True)


def plot_goodness_of_fit(
    reference: Union[CompartmentalModel, pd.DataFrame],
    comparisons: Optional[
        Union[
            CompartmentalModel,
            pd.DataFrame,
            Sequence[Union[CompartmentalModel, pd.DataFrame]],
            Dict[str, Union[CompartmentalModel, pd.DataFrame]],
        ]
    ] = None,
    style: Literal["color", "greyscale"] = "color",
    eval_name: str = "eval",
    write_path: Optional[str] = None,
    write_format: Literal["eps", "svg", "png"] = "svg",
    show: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
    ode_idx: int = 0,
    coalesce_odes: Optional[bool] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Generates a standardized 3-panel Goodness-of-Fit plot (Observed DV vs PRED, CPRED, IPRED)
    with Orthogonal Distance Regression (ODR) fit lines, $R^2$ annotations, and Line of Unity.

    Parameters
    ----------
    reference : Union[CompartmentalModel, pd.DataFrame]
        Baseline fitted model or diagnostic DataFrame.
    comparisons : Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]], default None
        Comparison models / DataFrames. If None, plots single model.
    style : Literal["color", "greyscale"], default "color"
        Visual style: 'color' with whitegrid, or 'greyscale' with publication-ready ticks/markers.
    eval_name : str, default 'eval'
        Evaluation label for filename output if write_path is not an exact path.
    write_path : Optional[str], default None
        File path to save the figure to.
    write_format : Literal["eps", "svg", "png"], default "svg"
        Export image format.
    show : bool, default False
        Whether to call plt.show().
    figsize : Optional[Tuple[float, float]], default None
        Figure size in inches. Defaults to (15, 5) for color or (6.85, 3.5) for greyscale.
    ode_idx : int, default 0
        ODE index when extracting from CompartmentalModel.
    coalesce_odes : Optional[bool], default None
        Whether to coalesce predictions across ODE systems when extracting diagnostics.

    Returns
    -------
    Tuple[plt.Figure, np.ndarray]
        Matplotlib figure and axes array.
    """
    ref_df = extract_diagnostic_df(reference, ode_idx=ode_idx, coalesce_odes=coalesce_odes)
    ref_label = ref_df["origin"].iloc[0] if "origin" in ref_df.columns else "Reference"

    comp_dfs = []
    if comparisons is not None:
        if isinstance(comparisons, dict):
            for k, v in comparisons.items():
                comp_dfs.append(extract_diagnostic_df(v, ode_idx=ode_idx, coalesce_odes=coalesce_odes, label=k))
        elif isinstance(comparisons, (list, tuple)):
            for v in comparisons:
                comp_dfs.append(extract_diagnostic_df(v, ode_idx=ode_idx, coalesce_odes=coalesce_odes))
        else:
            comp_dfs.append(extract_diagnostic_df(comparisons, ode_idx=ode_idx, coalesce_odes=coalesce_odes))

    dv_col = _find_column(ref_df, "DV")
    pred_types = ["PRED", "CPRED", "IPRED"]

    def calc_odr_stats(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
        mask = ~np.isnan(x) & ~np.isnan(y)
        x_clean, y_clean = x[mask], y[mask]
        if len(x_clean) < 2:
            return np.nan, np.nan, np.nan

        def linear_func(p, x_val):
            return p[0] * x_val + p[1]

        model = odr.Model(linear_func)
        data = odr.Data(x_clean, y_clean)
        myodr = odr.ODR(data, model, beta0=[1.0, 0.0])
        out = myodr.run()
        slope, intercept = out.beta
        r_val, _ = pearsonr(x_clean, y_clean)
        return float(slope), float(intercept), float(r_val**2)

    sns_style = "ticks" if style == "greyscale" else "whitegrid"
    if figsize is None:
        figsize = (6.85, 3.5) if style == "greyscale" else (15, 5)

    with sns.axes_style(sns_style):
        fig, axes = plt.subplots(ncols=3, figsize=figsize, sharey=True)

        # Calculate global bounding limits
        all_vals = [ref_df[dv_col].dropna().values]
        for p in pred_types:
            c = _find_column(ref_df, rf"{p}(?<![CI]PRED)" if p == "PRED" else p)
            all_vals.append(ref_df[c].dropna().values)
            for cdf in comp_dfs:
                cc = _find_column(cdf, rf"{p}(?<![CI]PRED)" if p == "PRED" else p)
                all_vals.append(cdf[cc].dropna().values)

        flat_vals = np.concatenate(all_vals)
        global_min, global_max = np.min(flat_vals), np.max(flat_vals)
        axis_padding = (global_max - global_min) * 0.05
        lims = [global_min - axis_padding, global_max + axis_padding]
        x_vals = np.array(lims)

        colors = ["blue", "darkorange", "forestgreen", "purple", "crimson"]

        for ax, p_type in zip(axes, pred_types):
            ref_pred_col = _find_column(
                ref_df, rf"{p_type}(?<![CI]PRED)" if p_type == "PRED" else p_type
            )
            x_ref = ref_df[ref_pred_col].to_numpy(dtype=float)
            dv_ref = ref_df[dv_col].to_numpy(dtype=float)
            m_ref, c_ref, r2_ref = calc_odr_stats(x_ref, dv_ref)

            stat_lines = [f"{ref_label}: y={m_ref:.2f}x{c_ref:+.2f}, $R^2$={r2_ref:.3f}"]

            if style == "greyscale":
                ax.grid(True, linestyle=":", alpha=0.6, color="gray", zorder=0)
                # Unfilled circles for reference
                ax.scatter(
                    x_ref,
                    dv_ref,
                    marker="o",
                    facecolors="none",
                    edgecolors="black",
                    alpha=0.6,
                    zorder=2,
                    linewidth=0.8,
                    label=ref_label if len(comp_dfs) == 0 else None,
                )
                ax.plot(
                    x_vals,
                    m_ref * x_vals + c_ref,
                    color="black",
                    linestyle="-",
                    zorder=3,
                    alpha=0.8,
                )

                # Comparisons
                line_styles = ["--", "-.", ":"]
                markers = ["x", "^", "s", "d"]
                for i, cdf in enumerate(comp_dfs):
                    comp_label = cdf["origin"].iloc[0]
                    comp_pred_col = _find_column(
                        cdf, rf"{p_type}(?<![CI]PRED)" if p_type == "PRED" else p_type
                    )
                    x_comp = cdf[comp_pred_col].to_numpy(dtype=float)
                    dv_comp = cdf[dv_col].to_numpy(dtype=float)
                    m_c, c_c, r2_c = calc_odr_stats(x_comp, dv_comp)
                    stat_lines.append(f"{comp_label}: y={m_c:.2f}x{c_c:+.2f}, $R^2$={r2_c:.3f}")
                    ax.scatter(
                        x_comp,
                        dv_comp,
                        marker=markers[i % len(markers)],
                        color="dimgray",
                        alpha=0.6,
                        zorder=2,
                        linewidth=0.8,
                    )
                    ax.plot(
                        x_vals,
                        m_c * x_vals + c_c,
                        color="dimgray",
                        linestyle=line_styles[i % len(line_styles)],
                        zorder=3,
                        alpha=0.9,
                    )
                # Unity line
                ax.plot(lims, lims, color="black", linestyle=":", alpha=0.6, zorder=1)
            else:
                # Color style
                ax.scatter(
                    x_ref,
                    dv_ref,
                    color=colors[0],
                    label=ref_label,
                    alpha=0.5,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                ax.plot(
                    x_vals,
                    m_ref * x_vals + c_ref,
                    color=colors[0],
                    linestyle="-",
                    zorder=3,
                    alpha=0.8,
                )

                for i, cdf in enumerate(comp_dfs):
                    comp_label = cdf["origin"].iloc[0]
                    col_idx = (i + 1) % len(colors)
                    comp_pred_col = _find_column(
                        cdf, rf"{p_type}(?<![CI]PRED)" if p_type == "PRED" else p_type
                    )
                    x_comp = cdf[comp_pred_col].to_numpy(dtype=float)
                    dv_comp = cdf[dv_col].to_numpy(dtype=float)
                    m_c, c_c, r2_c = calc_odr_stats(x_comp, dv_comp)
                    stat_lines.append(f"{comp_label}: y={m_c:.2f}x{c_c:+.2f}, $R^2$={r2_c:.3f}")
                    ax.scatter(
                        x_comp,
                        dv_comp,
                        color=colors[col_idx],
                        label=comp_label,
                        alpha=0.5,
                        zorder=2,
                        edgecolors="white",
                        linewidth=0.5,
                    )
                    ax.plot(
                        x_vals,
                        m_c * x_vals + c_c,
                        color=colors[col_idx],
                        linestyle="-",
                        zorder=3,
                        alpha=0.8,
                    )

                ax.plot(lims, lims, "k--", alpha=0.7, zorder=1, label="Line of Unity")

            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(f"{p_type} Prediction")

            stat_text = "\n".join(stat_lines)
            ax.text(
                0.05,
                0.95,
                stat_text,
                transform=ax.transAxes,
                fontsize=8 if style == "greyscale" else 9,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

        axes[0].set_ylabel("Observed (DV)")

        if style == "greyscale":
            custom_lines = [
                Line2D(
                    [0],
                    [0],
                    color="black",
                    marker="o",
                    linestyle="-",
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markersize=6,
                    label=ref_label,
                )
            ]
            for i, cdf in enumerate(comp_dfs):
                comp_label = cdf["origin"].iloc[0]
                custom_lines.append(
                    Line2D(
                        [0],
                        [0],
                        color="dimgray",
                        marker="x",
                        linestyle="--",
                        markeredgecolor="dimgray",
                        markersize=6,
                        label=comp_label,
                    )
                )
            custom_lines.append(Line2D([0], [0], color="black", linestyle=":", label="Line of Unity"))
            axes[2].legend(handles=custom_lines, loc="lower right", fontsize=8, framealpha=0.9)
            sns.despine()
        else:
            axes[2].legend(loc="lower right", fontsize=9)

        plt.tight_layout()

        if write_path is not None:
            if write_format == "eps":
                plt.rcParams["ps.fonttype"] = 42
                plt.rcParams["pdf.fonttype"] = 42
            fig.savefig(write_path, format=write_format, dpi=600, bbox_inches="tight")

        if show:
            plt.show()

    return fig, axes


def plot_residual_diagnostics(
    reference: Union[CompartmentalModel, pd.DataFrame],
    comparisons: Optional[
        Union[
            CompartmentalModel,
            pd.DataFrame,
            Sequence[Union[CompartmentalModel, pd.DataFrame]],
            Dict[str, Union[CompartmentalModel, pd.DataFrame]],
        ]
    ] = None,
    x: str = "IPRED",
    y: str = "IWRES",
    eval_name: str = "eval",
    textwrap_kwargs: Optional[Dict[str, Any]] = None,
    write_path: Optional[str] = None,
    write_format: Literal["eps", "svg", "png"] = "svg",
    show: bool = False,
    ode_idx: int = 0,
    coalesce_odes: Optional[bool] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Generates a 3-panel residual diagnostic plot:
      - Panel A: Residual vs TIME (temporal check)
      - Panel B: Residual vs Prediction (error model check)
      - Panel C: Violin & Boxplot with median and quartile annotations

    When comparison models are provided, vector shift lines link paired observations.

    Parameters
    ----------
    reference : Union[CompartmentalModel, pd.DataFrame]
        Baseline model or diagnostic DataFrame.
    comparisons : Optional[Union[CompartmentalModel, pd.DataFrame, Sequence, Dict]], default None
        Comparison models / DataFrames. If None, plots single-model residuals.
    x : str, default 'IPRED'
        Prediction column name ('IPRED', 'PRED', or 'CPRED').
    y : str, default 'IWRES'
        Residual column name ('IWRES', 'CWRES', 'CRES', 'WRES', etc.).
    eval_name : str, default 'eval'
        Evaluation tag for titles / output naming.
    textwrap_kwargs : Optional[Dict[str, Any]], default None
        Text wrapping configuration for Panel C labels.
    write_path : Optional[str], default None
        File path to save the figure.
    write_format : Literal["eps", "svg", "png"], default "svg"
        Export image format.
    show : bool, default False
        Whether to call plt.show().
    ode_idx : int, default 0
        ODE index when extracting from CompartmentalModel.
    coalesce_odes : Optional[bool], default None
        Whether to coalesce predictions across ODE systems when extracting diagnostics.

    Returns
    -------
    Tuple[plt.Figure, np.ndarray]
        Matplotlib figure and axes array.
    """
    wrap_kwargs = textwrap_kwargs or {"width": 20}
    ref_df = extract_diagnostic_df(reference, ode_idx=ode_idx, coalesce_odes=coalesce_odes)
    ref_df["ID"] = ref_df["ID"].astype(str)
    ref_label = ref_df["origin"].iloc[0] if "origin" in ref_df.columns else "Reference"

    comp_dfs = []
    if comparisons is not None:
        if isinstance(comparisons, dict):
            for k, v in comparisons.items():
                comp_dfs.append(extract_diagnostic_df(v, ode_idx=ode_idx, coalesce_odes=coalesce_odes, label=k))
        elif isinstance(comparisons, (list, tuple)):
            for v in comparisons:
                comp_dfs.append(extract_diagnostic_df(v, ode_idx=ode_idx, coalesce_odes=coalesce_odes))
        else:
            comp_dfs.append(extract_diagnostic_df(comparisons, ode_idx=ode_idx, coalesce_odes=coalesce_odes))

    x_col_ref = _find_column(ref_df, rf"{x}(?<![CI]PRED)" if x == "PRED" else x)
    y_col_ref = _find_column(ref_df, y)

    nrows = max(1, len(comp_dfs))
    width_ratios = [2, 2, 1.2]

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(
            ncols=3,
            nrows=nrows,
            figsize=(14, 5 * nrows),
            sharey=True,
            gridspec_kw={"width_ratios": width_ratios},
            squeeze=False,
        )

        for row_idx in range(nrows):
            time_ax = axes[row_idx, 0]
            pred_ax = axes[row_idx, 1]
            violin_ax = axes[row_idx, 2]

            if comp_dfs:
                cdf = comp_dfs[row_idx]
                cdf["ID"] = cdf["ID"].astype(str)
                comp_label = cdf["origin"].iloc[0]
                x_col_comp = _find_column(cdf, rf"{x}(?<![CI]PRED)" if x == "PRED" else x)
                y_col_comp = _find_column(cdf, y)

                ref_slice = ref_df[["ID", "TIME", x_col_ref, y_col_ref]].rename(
                    columns={x_col_ref: f"{x}_ref", y_col_ref: f"{y}_ref"}
                )
                comp_slice = cdf[["ID", "TIME", x_col_comp, y_col_comp]].rename(
                    columns={x_col_comp: f"{x}_comp", y_col_comp: f"{y}_comp"}
                )
                merged_df = pd.merge(ref_slice, comp_slice, on=["ID", "TIME"]).dropna()

                # Panel A: Residual vs Time
                time_ax.scatter(
                    merged_df["TIME"],
                    merged_df[f"{y}_ref"],
                    color="blue",
                    label=ref_label,
                    alpha=0.7,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                time_ax.scatter(
                    merged_df["TIME"],
                    merged_df[f"{y}_comp"],
                    color="darkorange",
                    label=comp_label,
                    alpha=0.7,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                time_segments = [
                    [(row["TIME"], row[f"{y}_ref"]), (row["TIME"], row[f"{y}_comp"])]
                    for _, row in merged_df.iterrows()
                ]
                time_ax.add_collection(
                    LineCollection(time_segments, colors="gray", alpha=0.4, linewidths=1.0, zorder=1)
                )

                # Panel B: Residual vs Prediction
                pred_ax.scatter(
                    merged_df[f"{x}_ref"],
                    merged_df[f"{y}_ref"],
                    color="blue",
                    alpha=0.7,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                pred_ax.scatter(
                    merged_df[f"{x}_comp"],
                    merged_df[f"{y}_comp"],
                    color="darkorange",
                    alpha=0.7,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                pred_segments = [
                    [
                        (row[f"{x}_ref"], row[f"{y}_ref"]),
                        (row[f"{x}_comp"], row[f"{y}_comp"]),
                    ]
                    for _, row in merged_df.iterrows()
                ]
                pred_ax.add_collection(
                    LineCollection(pred_segments, colors="gray", alpha=0.4, linewidths=1.0, zorder=1)
                )

                # Panel C: Violin + Boxplot
                lbl_ref_w = textwrap.fill(ref_label, **wrap_kwargs)
                lbl_comp_w = textwrap.fill(comp_label, **wrap_kwargs)
                melt_df = merged_df.copy()
                melt_df[[lbl_ref_w, lbl_comp_w]] = melt_df[[f"{y}_ref", f"{y}_comp"]]
                melt_df = melt_df.melt(
                    value_vars=[lbl_ref_w, lbl_comp_w], var_name="Framework", value_name=y
                )

                sns.violinplot(
                    data=melt_df,
                    x="Framework",
                    y=y,
                    inner=None,
                    alpha=0.7,
                    ax=violin_ax,
                    palette={lbl_ref_w: "blue", lbl_comp_w: "darkorange"},
                )
                sns.boxplot(
                    data=melt_df,
                    x="Framework",
                    y=y,
                    width=0.15,
                    boxprops={"zorder": 2},
                    fill=False,
                    showfliers=True,
                    ax=violin_ax,
                    color="black",
                )

                frameworks = [lbl_ref_w, lbl_comp_w]
            else:
                # Single Model Mode
                # Panel A
                time_ax.scatter(
                    ref_df["TIME"],
                    ref_df[y_col_ref],
                    color="blue",
                    label=ref_label,
                    alpha=0.7,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                # Panel B
                pred_ax.scatter(
                    ref_df[x_col_ref],
                    ref_df[y_col_ref],
                    color="blue",
                    alpha=0.7,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.5,
                )
                # Panel C
                lbl_ref_w = textwrap.fill(ref_label, **wrap_kwargs)
                single_df = pd.DataFrame({"Framework": lbl_ref_w, y: ref_df[y_col_ref].dropna()})
                sns.violinplot(
                    data=single_df,
                    x="Framework",
                    y=y,
                    inner=None,
                    alpha=0.7,
                    ax=violin_ax,
                    palette={lbl_ref_w: "blue"},
                )
                sns.boxplot(
                    data=single_df,
                    x="Framework",
                    y=y,
                    width=0.15,
                    boxprops={"zorder": 2},
                    fill=False,
                    showfliers=True,
                    ax=violin_ax,
                    color="black",
                )
                frameworks = [lbl_ref_w]
                melt_df = single_df

            time_ax.axhline(0, color="black", linestyle="--", linewidth=1)
            time_ax.set_xlabel("Time")
            time_ax.set_ylabel(f"Residual ({y})")
            time_ax.legend(loc="upper right")

            pred_ax.axhline(0, color="black", linestyle="--", linewidth=1)
            prefix = "Population" if ("CPRED" in x or ("PRED" in x and "IPRED" not in x)) else "Individual"
            pred_ax.set_xlabel(f"{prefix} Prediction ({x})")

            violin_ax.axhline(0, color="black", linestyle="--", linewidth=1)
            violin_ax.set_xlabel("Framework")

            for i, fw in enumerate(frameworks):
                y_data = melt_df[melt_df["Framework"] == fw][y].dropna()
                if len(y_data) > 0:
                    med = float(y_data.median())
                    q1 = float(y_data.quantile(0.25))
                    q3 = float(y_data.quantile(0.75))
                    x_offset = i + 0.1
                    violin_ax.text(
                        x_offset,
                        med,
                        f"{med:.2f}",
                        ha="left",
                        va="center",
                        fontsize=9,
                        color="black",
                        fontweight="bold",
                        zorder=3,
                    )
                    violin_ax.text(
                        x_offset,
                        q3,
                        f"{q3:.2f}",
                        ha="left",
                        va="center",
                        fontsize=8,
                        color="black",
                        zorder=3,
                    )
                    violin_ax.text(
                        x_offset,
                        q1,
                        f"{q1:.2f}",
                        ha="left",
                        va="center",
                        fontsize=8,
                        color="black",
                        zorder=3,
                    )

            pred_ax.set_ylabel("")
            violin_ax.set_ylabel("")

        plt.tight_layout()

        if write_path is not None:
            if write_format == "eps":
                plt.rcParams["ps.fonttype"] = 42
                plt.rcParams["pdf.fonttype"] = 42
            fig.savefig(write_path, format=write_format, dpi=600, bbox_inches="tight")

        if show:
            plt.show()

    return fig, axes


def plot_subject_profiles(
    model: CompartmentalModel,
    subjects: Optional[Sequence[Any]] = None,
    n_timepoints: int = 100,
    timepoints: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ncols: int = 3,
    ode_idx: int = 0,
    write_path: Optional[str] = None,
    write_format: Literal["eps", "svg", "png"] = "svg",
    show: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plots subject-level observed data overlaid with continuous PRED and IPRED profile curves.

    Parameters
    ----------
    model : CompartmentalModel
        Fitted compartmental model.
    subjects : Optional[Sequence[Any]], default None
        Subset of subject IDs to plot. If None, plots all subjects.
    n_timepoints : int, default 100
        Number of dense timepoints for continuous prediction curves.
    timepoints : Optional[Union[np.ndarray, Sequence[float]]], default None
        Explicit grid of timepoints. If None, linspace from min to max time is generated.
    ncols : int, default 3
        Number of subplot columns.
    ode_idx : int, default 0
        ODE system index to extract observed dependent variable and predictions for.
    write_path : Optional[str], default None
        File path to save the figure.
    write_format : Literal["eps", "svg", "png"], default "svg"
        Export image format.
    show : bool, default False
        Whether to call plt.show().
    figsize : Optional[Tuple[float, float]], default None
        Figure size in inches.

    Returns
    -------
    Tuple[plt.Figure, np.ndarray]
        Matplotlib figure and axes array.
    """
    if getattr(model, "fit_result_", None) is None:
        raise ValueError("Model must be fitted before plotting subject profiles.")

    groupby_col = model.groupby_col
    time_col = model.time_col
    dep_var_col = model.dep_var_cols[ode_idx]

    obs_df = model.ode_data[ode_idx]["data"].copy()
    all_subject_ids = list(obs_df[groupby_col].unique())

    if subjects is not None:
        selected_subjects = [s for s in subjects if s in all_subject_ids]
    else:
        selected_subjects = all_subject_ids

    if not selected_subjects:
        raise ValueError("No matching subjects found to plot.")

    # Determine timepoints grid
    if timepoints is None:
        t_min = float(obs_df[time_col].min())
        t_max = float(obs_df[time_col].max())
        pred_times = np.linspace(t_min, t_max, n_timepoints)
    else:
        pred_times = np.asarray(timepoints, dtype=float)

    # Filter observation dataset down to selected subjects
    sub_obs_df = obs_df[obs_df[groupby_col].isin(selected_subjects)].copy()
    pred_res = model.predict(data=sub_obs_df, timepoints=pred_times)
    pred_df = pred_res[ode_idx] if isinstance(pred_res, list) else pred_res

    ipred_col = _find_column(pred_df, f"indiv_pred_{dep_var_col}__IPRED")
    pred_col = _find_column(pred_df, f"pop_pred_{dep_var_col}__PRED")

    n_subjects = len(selected_subjects)
    nrows = int(np.ceil(n_subjects / ncols))
    if figsize is None:
        figsize = (4 * ncols, 3.5 * nrows)

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, squeeze=False)
        flat_axes = axes.flatten()

        for idx, subj_id in enumerate(selected_subjects):
            ax = flat_axes[idx]
            s_obs = sub_obs_df[sub_obs_df[groupby_col] == subj_id]
            s_pred = pred_df[pred_df[groupby_col] == subj_id]

            # Observed data points
            ax.scatter(
                s_obs[time_col],
                s_obs[dep_var_col],
                color="black",
                label="Observed",
                zorder=3,
                s=25,
            )

            # Continuous PRED and IPRED lines
            s_pred_sorted = s_pred.sort_values(by=time_col)
            ax.plot(
                s_pred_sorted[time_col],
                s_pred_sorted[pred_col],
                color="blue",
                linestyle="--",
                label="PRED",
                alpha=0.8,
            )
            ax.plot(
                s_pred_sorted[time_col],
                s_pred_sorted[ipred_col],
                color="red",
                linestyle="-",
                label="IPRED",
                alpha=0.9,
            )

            ax.set_title(f"Subject {subj_id}", fontsize=10)
            ax.set_xlabel(time_col, fontsize=9)
            ax.set_ylabel(dep_var_col, fontsize=9)

            if idx == 0:
                ax.legend(loc="best", fontsize=8)

        # Hide any unused subplots
        for idx in range(n_subjects, len(flat_axes)):
            flat_axes[idx].set_visible(False)

        plt.tight_layout()

        if write_path is not None:
            if write_format == "eps":
                plt.rcParams["ps.fonttype"] = 42
                plt.rcParams["pdf.fonttype"] = 42
            fig.savefig(write_path, format=write_format, dpi=600, bbox_inches="tight")

        if show:
            plt.show()

    return fig, axes


def write_csv_if_not_exists(
    df: pd.DataFrame, write_path: str, force_overwrite: bool = False
) -> None:
    """Writes a DataFrame to CSV if file does not exist or force_overwrite is True."""
    if not os.path.exists(write_path) or force_overwrite:
        os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
        df.to_csv(write_path)


def write_md_if_not_exists(
    df: pd.DataFrame, write_path: str, force_overwrite: bool = False
) -> None:
    """Writes a DataFrame to Markdown if file does not exist or force_overwrite is True."""
    if not os.path.exists(write_path) or force_overwrite:
        os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
        df.to_markdown(write_path)


def write_tex_if_not_exists(
    df: pd.DataFrame, write_path: str, force_overwrite: bool = False
) -> None:
    """Writes a DataFrame to LaTeX if file does not exist or force_overwrite is True."""
    if not os.path.exists(write_path) or force_overwrite:
        os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
        df.to_latex(write_path)


def export_table(
    df: pd.DataFrame,
    write_path_prefix: str,
    formats: Sequence[str] = ("csv", "md", "tex"),
    force_overwrite: bool = False,
) -> None:
    """Exports a DataFrame to multiple formats using the given path prefix."""
    for fmt in formats:
        full_path = f"{write_path_prefix}.{fmt}"
        if fmt == "csv":
            write_csv_if_not_exists(df, full_path, force_overwrite=force_overwrite)
        elif fmt == "md":
            write_md_if_not_exists(df, full_path, force_overwrite=force_overwrite)
        elif fmt == "tex":
            write_tex_if_not_exists(df, full_path, force_overwrite=force_overwrite)
