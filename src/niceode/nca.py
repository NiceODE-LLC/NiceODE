from copy import deepcopy
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress
import seaborn as sns
from sklearn.metrics import auc
from tqdm import tqdm

from .utils import safe_signed_log


def estimate_subject_slope_cv(
    df: pd.DataFrame,
    time_col: str = "TIME",
    conc_col: str = "CONC_ln",
    id_col: str = "ID",
) -> pd.DataFrame:
    r"""Evaluate linear regression slopes and variability across all pairwise time windows.

    Iterates through all possible start-time and end-time intervals for a subject's
    concentration-time profile, fits linear regressions on log-transformed concentrations,
    and calculates regression statistics ($R^2$, adjusted $R^2$, standard error) and the
    coefficient of variation of slopes across windows.

    Parameters
    ----------
    df : pd.DataFrame
        Subject dataset containing time and concentration columns.
    time_col : str, default="TIME"
        Name of the observation time column.
    conc_col : str, default="CONC_ln"
        Name of the concentration column.
    id_col : str, default="ID"
        Name of the subject identifier column.

    Returns
    -------
    pd.DataFrame
        DataFrame with rows corresponding to every evaluated `(start_time, end_time)` window,
        including linear regression slopes, adjusted $R^2$, and slope coefficient of variation.
    """
    df = df.copy()
    sub_max_conc = df[conc_col].max()
    max_time = df.loc[df[conc_col] == sub_max_conc, time_col].values[-1]
    df["orig_conc"] = df[conc_col].copy()
    df[conc_col] = safe_signed_log(df[conc_col])
    times = df[time_col].unique()
    results = []
    for start_idx, starttime in enumerate(times):
        start_idx_slopes = []
        if (start_idx + 1) < len(times):
            for end_idx, endtime in enumerate(times[start_idx + 1 :]):
                f = (df[time_col] >= starttime) & (df[time_col] <= endtime)
                work_df = df.loc[f, :]
                x = work_df[time_col].values
                y = work_df[conc_col].values
                auc_y = work_df["orig_conc"].values
                section_auc = auc(x, auc_y)
                auc_per_time = section_auc / (endtime - starttime)
                slope, intercept, r_value, p_value, std_err = linregress(x, y)

                n = len(work_df[time_col].unique())
                k = 1  # Number of predictors (time)
                if n > 2:
                    adj_r2 = 1 - (1 - r_value**2) * (n - 1) / (n - k - 1)
                else:
                    adj_r2 = None
                start_idx_slopes.append(slope)
                if len(start_idx_slopes) > 1:
                    slope_cv = np.std(start_idx_slopes) / np.mean(start_idx_slopes)
                    start_idx_slopes_signs = np.mean(np.sign(start_idx_slopes))
                else:
                    slope_cv = None
                    start_idx_slopes_signs = None
                results.append(
                    {
                        id_col: work_df[id_col].unique()[0],
                        "auc_per_time": auc_per_time,
                        "start_time": starttime,
                        "end_time": endtime,
                        "slope": slope,
                        "startidx_endidx_slope_cv": slope_cv,
                        "startidx_endidx_slope_sign": np.sign(slope),
                        "intercept": intercept,
                        "r_value": r_value,
                        "adj_r2": adj_r2,
                        "n_points": n,
                        "max_conc": sub_max_conc,
                        "max_conc_time": max_time,
                    }
                )
    df_out = pd.DataFrame(results)
    df_out["abs_cv"] = np.abs(df_out["startidx_endidx_slope_cv"])
    signs = (
        df_out.groupby("start_time")["startidx_endidx_slope_sign"]
        .mean()
        .reset_index()
        .rename(columns={"startidx_endidx_slope_sign": "start_time_mean_slope_sign"})
    )
    start_idx_cv_mean = (
        df_out.groupby("start_time")["abs_cv"]
        .mean()
        .reset_index()
        .rename(columns={"abs_cv": "start_time_mean_abs_cv"})
    )
    start_idx_cv_std = (
        df_out.groupby("start_time")["abs_cv"]
        .std()
        .reset_index()
        .rename(columns={"abs_cv": "start_time_std_mean_cv"})
    )
    df_out = (
        df_out.merge(signs, how="left", on="start_time")
        .merge(start_idx_cv_mean, how="left", on="start_time")
        .merge(start_idx_cv_std, how="left", on="start_time")
    )

    return df_out


def masked_signed_safe_log(x: np.ndarray) -> np.ndarray:
    r"""Compute elementwise signed logarithm with zero-preservation mask.

    Evaluates $\text{sign}(x) \cdot \ln(|x|)$ where $x \neq 0$, returning 0.0 at exact zero.

    Parameters
    ----------
    x : np.ndarray
        Input numeric array.

    Returns
    -------
    np.ndarray
        Array of signed logarithmic values with the same shape as `x`.
    """
    s = np.zeros_like(x, dtype=np.float64)
    non_zero_mask = x != 0
    s[non_zero_mask] = np.sign(x[non_zero_mask]) * np.log(np.abs(x[non_zero_mask]))
    return s


def indentify_low_conc_zones2(
    df: pd.DataFrame,
    time_col: str = "TIME",
    conc_col: str = "CONC_ln",
    id_col: str = "ID",
    low_frac: float = 0.005,
) -> pd.DataFrame:
    r"""Identify the onset of terminal low-concentration/washout zones for a single subject DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Subject pharmacokinetic data.
    time_col : str, default="TIME"
        Name of observation time column.
    conc_col : str, default="CONC_ln"
        Name of concentration column.
    id_col : str, default="ID"
        Name of subject identifier column.
    low_frac : float, default=0.005
        Threshold fraction of maximum AUC/$\Delta t$ below which points are classified as low.

    Returns
    -------
    pd.DataFrame
        Summary DataFrame recording the starting time of the low-concentration zone.
    """
    df = df.copy()
    sub_max_conc = df[conc_col].max()
    max_time = df.loc[df[conc_col] == sub_max_conc, time_col].values[-1]
    df["orig_conc"] = df[conc_col].copy()
    df[conc_col] = safe_signed_log(df[conc_col])
    times = df[time_col].unique()
    results = []
    for start_idx, starttime in enumerate(times):
        if (start_idx + 1) < len(times):
            for end_idx, endtime in enumerate(times[start_idx + 1 :]):
                f = (df[time_col] >= starttime) & (df[time_col] <= endtime)
                work_df = df.loc[f, :]
                x = work_df[time_col].values
                auc_y = work_df["orig_conc"].values
                section_auc = auc(x, auc_y)
                auc_per_time = section_auc / (endtime - starttime)

                n = len(work_df[time_col].unique())
                results.append(
                    {
                        id_col: work_df[id_col].unique()[0],
                        "auc_per_time": auc_per_time,
                        "start_time": starttime,
                        "end_time": endtime,
                        "n_points": n,
                        "max_conc": sub_max_conc,
                        "max_conc_time": max_time,
                    }
                )
    tmp_res = pd.DataFrame(results)
    return identify_low_conc_zones([tmp_res], low_frac=low_frac, id_col=id_col)


def identify_low_conc_zones(
    dfs: List[pd.DataFrame],
    low_frac: float = 0.01,
    id_col: str = "ID",
) -> pd.DataFrame:
    r"""Identify the onset of terminal washout/low-concentration zones across subjects.

    Filters time windows post-peak ($t > t_{\text{max}}$) where interval AUC rate falls
    below `low_frac` times the maximum observed AUC rate.

    Parameters
    ----------
    dfs : List[pd.DataFrame]
        List of window regression DataFrames generated by `estimate_subject_slope_cv`.
    low_frac : float, default=0.01
        Fractional threshold of maximum AUC rate defining the washout cutoff.
    id_col : str, default="ID"
        Subject identifier column.

    Returns
    -------
    pd.DataFrame
        DataFrame mapping each subject to their `zero_window_time_start`.
    """
    subject_zero_zones = []
    for tmp in dfs:
        id = tmp[id_col].values[0]
        max_auc = tmp["auc_per_time"].max()
        tmp.loc[tmp["auc_per_time"] < max_auc * low_frac, "auc_per_time_gt_lim"] = 0
        tmp.loc[tmp["auc_per_time"] >= max_auc * low_frac, "auc_per_time_gt_lim"] = 1
        ind = (
            tmp.groupby("start_time")["auc_per_time_gt_lim"]
            .sum()
            .reset_index()
            .rename(columns={"auc_per_time_gt_lim": "start_time_ind"})
        )
        ind.loc[ind["start_time_ind"] != 0] = 1
        tmp = tmp.merge(ind, how="left", on="start_time")
        f1 = tmp["start_time_ind"] == 0
        time_at_max_conc = tmp["max_conc_time"].values[0]
        f2 = tmp["start_time"] > time_at_max_conc
        tmp_f = tmp.loc[f1 & f2, :]
        brack = tmp_f.loc[tmp_f["start_time"] == tmp_f["start_time"].min(), :]

        subject_zero_zones.append(
            {
                id_col: id,
                "zero_window_time_start": brack["start_time"].values[0]
                if len(brack) > 0
                else np.inf,
                "consecutive_zero_windows": len(brack),
            }
        )
    return pd.DataFrame(subject_zero_zones)


def estimate_k_halflife(
    dfs: List[pd.DataFrame],
    zero_zone_df: Optional[pd.DataFrame] = None,
    adj_r2_threshold: float = 0.8,
    id_col: str = "ID",
) -> pd.DataFrame:
    r"""Estimate terminal elimination rate constant $k_{\text{el}}$ and elimination half-life $t_{1/2}$.

    Selects the terminal log-linear phase prior to the low-concentration/washout zone with the
    highest adjusted $R^2$ exceeding `adj_r2_threshold`. Computes elimination rate
    $k_{\text{el}} = -\text{slope}$ and terminal half-life $t_{1/2} = \ln(2) / k_{\text{el}}$.

    Parameters
    ----------
    dfs : List[pd.DataFrame]
        List of window regression DataFrames generated by `estimate_subject_slope_cv`.
    zero_zone_df : Optional[pd.DataFrame], default=None
        Pre-computed low concentration zone table. If None, automatically computed.
    adj_r2_threshold : float, default=0.8
        Minimum adjusted $R^2$ linearity threshold for terminal elimination selection.
    id_col : str, default="ID"
        Subject identifier column name.

    Returns
    -------
    pd.DataFrame
        DataFrame containing selected terminal regression window, estimated $k_{\text{el}}$
        (`window_k_est`), and half-life (`window_halflife_est`) per subject.
    """
    zero_zone_df = (
        identify_low_conc_zones(dfs, id_col=id_col) if zero_zone_df is None else zero_zone_df
    )
    res = []
    for tmp in dfs:
        tmp = tmp.merge(zero_zone_df, how="left", on=id_col)
        f1 = tmp["start_time"] < tmp["zero_window_time_start"]
        f2 = tmp["end_time"] <= tmp["zero_window_time_start"]
        tmp = tmp.loc[f1 & f2, :]

        tmp["startidx_endidx_slope_sign"] = np.sign(tmp["slope"])
        start_idx_avg_slope = (
            tmp.groupby("start_time")["startidx_endidx_slope_sign"]
            .mean()
            .reset_index()
            .rename(columns={"startidx_endidx_slope_sign": "startidx_avg_slope_sign"})
        )
        tmp = tmp.merge(start_idx_avg_slope, how="left", on="start_time")
        f3 = tmp["startidx_avg_slope_sign"] == -1
        tmp = tmp.loc[f3, :]
        tmp["adj_r2_threshold"] = adj_r2_threshold
        tmp.loc[tmp["adj_r2"] >= adj_r2_threshold, "adj_r2_gte_threshold"] = 1
        tmp.loc[tmp["adj_r2"] < adj_r2_threshold, "adj_r2_gte_threshold"] = 0
        start_idx_thresh = (
            tmp.groupby("start_time")["adj_r2_gte_threshold"]
            .mean()
            .reset_index()
            .rename(
                columns={"adj_r2_gte_threshold": "startidx_avg_adj_r2_gte_threshold"}
            )
        )
        avg_adj_r2 = (
            tmp.groupby("start_time")["adj_r2"]
            .mean()
            .reset_index()
            .rename(columns={"adj_r2": "startidx_avg_adj_r2"})
        )
        tmp = tmp.merge(avg_adj_r2, how="left", on="start_time")
        tmp = tmp.merge(start_idx_thresh, how="left", on="start_time")
        f = tmp["startidx_avg_adj_r2_gte_threshold"] == 1
        good_liniearity_df = tmp.loc[f, :]
        if len(good_liniearity_df) > 0:
            tmp = good_liniearity_df.copy()
            f = tmp["startidx_avg_adj_r2"] == tmp["startidx_avg_adj_r2"].max()
            tmp = tmp.loc[f, :].copy()
            f = tmp["end_time"] == tmp["end_time"].max()
            tmp = tmp.loc[f, :].copy()
            tmp["method"] = "adj_r2"

        if len(good_liniearity_df) == 0:
            max_end = tmp["end_time"].max()
            tmp = tmp.loc[tmp["end_time"] == max_end]
            max_start = tmp["start_time"].max()
            tmp = tmp.loc[tmp["start_time"] == max_start]
            tmp["method"] = "final_nonzero_section"
        out_df = tmp.copy()
        out_df["window_k_est"] = -1 * out_df["slope"].values
        out_df["window_halflife_est"] = 0.693 / out_df["window_k_est"]
        res.append(out_df.copy())
    return pd.concat(res).reset_index(drop=True)


def analyze_pk_data(
    df: pd.DataFrame,
    subject_col: str = "subject",
    time_col: str = "time",
    conc_col: str = "conc",
) -> Dict[Any, Dict[str, Optional[float]]]:
    r"""Analyze individual concentration profiles to detect elimination phases and rate constants.

    Calculates running $\text{AUC}/\Delta t$ differentials, identifies the onset of terminal
    elimination ($t_{\text{elim}}$) via rolling standard deviation change points, identifies
    the low-concentration boundary ($t_{\text{zero}}$), and estimates the terminal elimination
    rate constant $k = -\text{slope}$.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing subject, time, and concentration columns.
    subject_col : str, default="subject"
        Subject identifier column name.
    time_col : str, default="time"
        Observation time column name.
    conc_col : str, default="conc"
        Concentration column name.

    Returns
    -------
    Dict[Any, Dict[str, Optional[float]]]
        Dictionary mapping each subject ID to detected parameters `{"t_elim": ..., "t_zero": ..., "k": ...}`.
    """
    results = {}
    for subject_id in df[subject_col].unique():
        subject_data = df[df[subject_col] == subject_id].sort_values(time_col)
        times = subject_data[time_col].values
        concs = subject_data[conc_col].values

        # 1. Calculate running trapezoidal AUC per unit time (AUC/Δt)
        auc_dt = []
        for i in range(1, len(times)):
            auc = np.trapezoid(concs[: i + 1], times[: i + 1])
            dt = times[i] - times[0]
            auc_dt.append(auc / dt)

        # 2. Calculate differences between successive interval rates
        delta_auc_dt = np.diff(auc_dt)

        # 3. Detect terminal elimination phase start via rolling standard deviation
        rolling_sd = pd.Series(delta_auc_dt).rolling(window=3).std().values
        threshold = 0.5 * np.nanmax(rolling_sd)
        t_elim_index = np.where(rolling_sd < threshold)[0]
        t_elim_index = t_elim_index[0] if len(t_elim_index) > 0 else None
        t_elim = times[t_elim_index + 1] if t_elim_index is not None else None

        # 4. Detect zero/washout concentration onset (consecutive low differentials)
        t_zero_index = None
        if t_elim_index is not None:
            for i in range(t_elim_index, len(delta_auc_dt)):
                if np.all(np.abs(delta_auc_dt[i : i + 3]) < 0.001):
                    t_zero_index = i
                    break
        t_zero = times[t_zero_index + 1] if t_zero_index is not None else None

        # 5. Calculate terminal elimination rate constant (k)
        if t_elim is not None and t_zero is not None:
            elim_phase_data = subject_data[
                (subject_data[time_col] >= t_elim) & (subject_data[time_col] <= t_zero)
            ]
            if len(elim_phase_data) > 1:
                slope, intercept, r_value, p_value, std_err = linregress(
                    elim_phase_data[time_col], np.log(elim_phase_data[conc_col])
                )
                k = -slope
            else:
                k = np.nan
        else:
            k = np.nan

        results[subject_id] = {"t_elim": t_elim, "t_zero": t_zero, "k": k}

    return results


def log_trapazoidal_section_auc(
    time: np.ndarray, conc: np.ndarray
) -> np.ndarray:
    r"""Compute interval AUC values using the logarithmic trapezoidal quadrature rule.

    Evaluates the standard pharmacokinetic log-trapezoidal quadrature:

    $$\text{AUC}_{i, i+1} = \frac{C_{i+1} - C_i}{\ln(C_{i+1}) - \ln(C_i)} \cdot (t_{i+1} - t_i)$$

    Returns 0.0 for intervals where $\Delta \ln(C) = 0$.

    Parameters
    ----------
    time : np.ndarray
        Array of observation times.
    conc : np.ndarray
        Array of observed concentrations.

    Returns
    -------
    np.ndarray
        Array of interval log-trapezoidal AUC values of length `len(time) - 1`.
    """
    conc_diff = np.diff(conc)
    log_conc_diff = np.diff(safe_signed_log(conc))
    time_diff = np.diff(time)
    tmp_auc = np.zeros_like(time_diff)
    nonzero_mask = log_conc_diff != 0
    tmp_auc[nonzero_mask] = (
        conc_diff[nonzero_mask] / log_conc_diff[nonzero_mask]
    ) * time_diff[nonzero_mask]
    return tmp_auc


def section_auc(time: np.ndarray, conc: np.ndarray) -> np.ndarray:
    r"""Compute interval AUC values using the linear trapezoidal quadrature rule.

    Evaluates:

    $$\text{AUC}_{i, i+1} = \frac{C_i + C_{i+1}}{2} \cdot (t_{i+1} - t_i)$$

    Parameters
    ----------
    time : np.ndarray
        Array of observation times.
    conc : np.ndarray
        Array of observed concentrations.

    Returns
    -------
    np.ndarray
        Array of interval linear trapezoidal AUC values of length `len(time) - 1`.
    """
    avg_conc = (conc[:-1] + conc[1:]) / 2
    delta_t = np.diff(time)
    return avg_conc * delta_t


def auc_trapz_slope_is_pos(conc: np.ndarray) -> np.ndarray:
    r"""Determine whether concentration increases between adjacent observation points.

    Parameters
    ----------
    conc : np.ndarray
        Array of observed concentrations.

    Returns
    -------
    np.ndarray
        Boolean array of length `len(conc) - 1` where True indicates $C_{i+1} > C_i$.
    """
    tmp = np.sign(np.diff(conc))
    tmp[tmp > 0] = True
    tmp[tmp <= 0] = False
    return tmp.astype(bool)


def extend_auc_to_inf(
    time: np.ndarray,
    conc: np.ndarray,
    zero_start: float,
    terminal_k: float,
) -> pd.DataFrame:
    r"""Extrapolate area under the curve from the last quantifiable point to infinity.

    Evaluates:

    $$\text{AUC}_{\text{last} \to \infty} = \frac{C_{\text{last}}}{k_{\text{el}}}$$

    Parameters
    ----------
    time : np.ndarray
        Array of observation times.
    conc : np.ndarray
        Array of concentrations.
    zero_start : float
        Onset time of the terminal low-concentration/washout zone.
    terminal_k : float
        Terminal elimination rate constant $k_{\text{el}}$.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame representing the extrapolated terminal segment.
    """
    final_conc = conc[time < zero_start][-1]
    final_time = time[time < zero_start][-1]
    auc_to_inf = final_conc / terminal_k

    auc_res = pd.DataFrame()
    auc_res["time_start"] = [final_time]
    auc_res["time_end"] = [np.inf]
    auc_res["conc_start"] = [final_conc]
    auc_res["conc_end"] = [0.0]
    auc_res["section_auc_log_trap"] = [auc_to_inf]
    auc_res["section_auc"] = [auc_to_inf]
    auc_res["section_slope_is_pos"] = [False]

    return auc_res


def extend_aumc_to_inf(
    time: np.ndarray,
    conc: np.ndarray,
    zero_start: float,
    terminal_k: float,
) -> pd.DataFrame:
    r"""Extrapolate area under the first moment curve (AUMC) to infinity.

    Evaluates:

    $$\text{AUMC}_{\text{last} \to \infty} = \frac{C_{\text{last}} t_{\text{last}}}{k_{\text{el}}} + \frac{C_{\text{last}}}{k_{\text{el}}^2}$$

    Parameters
    ----------
    time : np.ndarray
        Array of observation times.
    conc : np.ndarray
        Array of concentrations.
    zero_start : float
        Onset time of the terminal low-concentration/washout zone.
    terminal_k : float
        Terminal elimination rate constant $k_{\text{el}}$.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame representing the extrapolated terminal first-moment segment.
    """
    final_time = time[time < zero_start][-1]
    final_conc = conc[time < zero_start][-1]
    aumc_to_inf = (final_conc * final_time / terminal_k) + (
        final_conc / (terminal_k**2)
    )

    auc_res = pd.DataFrame()
    auc_res["time_start"] = [final_time]
    auc_res["time_end"] = [np.inf]
    auc_res["conc_start"] = [final_conc]
    auc_res["conc_end"] = [0.0]
    auc_res["section_auc_log_trap"] = [aumc_to_inf]
    auc_res["section_auc"] = [aumc_to_inf]
    auc_res["section_slope_is_pos"] = [False]
    return auc_res


def generate_auc_res_df(
    time: np.ndarray,
    conc: np.ndarray,
    log_trap_auc_comp: np.ndarray,
    linear_auc_comp: np.ndarray,
    auc_section_slope: np.ndarray,
) -> pd.DataFrame:
    r"""Construct a structured interval-by-interval AUC summary table.

    Parameters
    ----------
    time : np.ndarray
        Array of observation times.
    conc : np.ndarray
        Array of concentrations.
    log_trap_auc_comp : np.ndarray
        Interval AUCs evaluated via log-trapezoidal quadrature.
    linear_auc_comp : np.ndarray
        Interval AUCs evaluated via linear trapezoidal quadrature.
    auc_section_slope : np.ndarray
        Boolean array indicating positive slope direction per interval.

    Returns
    -------
    pd.DataFrame
        DataFrame with interval start/end times, concentrations, and quadrature components.
    """
    auc_res = pd.DataFrame()
    auc_res["time_start"] = time[:-1]
    auc_res["time_end"] = time[1:]
    auc_res["conc_start"] = conc[:-1]
    auc_res["conc_end"] = conc[1:]
    auc_res["section_auc_log_trap"] = log_trap_auc_comp
    auc_res["section_auc"] = linear_auc_comp
    auc_res["section_slope_is_pos"] = auc_section_slope
    return auc_res


def calculate_section_aucs(
    time: np.ndarray,
    conc: np.ndarray,
    zero_start: Optional[float] = None,
    terminal_k: Optional[float] = None,
) -> pd.DataFrame:
    r"""Calculate linear and logarithmic trapezoidal section AUCs for an observation series.

    Parameters
    ----------
    time : np.ndarray
        Array of observation times.
    conc : np.ndarray
        Array of concentrations.
    zero_start : Optional[float], default=None
        Optional onset time of the washout window.
    terminal_k : Optional[float], default=None
        Optional terminal elimination rate constant.

    Returns
    -------
    pd.DataFrame
        DataFrame containing interval quadrature components and slope indicators.
    """
    t = log_trapazoidal_section_auc(time, conc)
    n = section_auc(time, conc)
    s = auc_trapz_slope_is_pos(conc)
    return generate_auc_res_df(time, conc, t, n, s)


def prepare_section_aucs(
    df: pd.DataFrame,
    id_col: str = "ID",
    conc_col: str = "CONC",
    time_col: str = "TIME",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    r"""Compile interval and extrapolated AUC and AUMC tables for all subjects.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing concentrations, times, estimated $k_{\text{el}}$, and washout bounds.
    id_col : str, default="ID"
        Subject identifier column.
    conc_col : str, default="CONC"
        Concentration column.
    time_col : str, default="TIME"
        Observation time column.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        - `auc_df`: Interval and extrapolated AUC components.
        - `aumc_df`: Interval and extrapolated AUMC components.
    """
    auc_df = []
    aumc_df = []
    for sub in df[id_col].unique():
        work_df = df.loc[df[id_col] == sub, :].copy()
        conc = work_df[conc_col].values
        time = work_df[time_col].values
        zero_start = work_df["zero_window_time_start_x"].unique()[0]
        terminal_k = work_df["window_k_est"].unique()[0]

        # Calculate AUC components (linear and log-trapezoidal + extrapolation)
        aucs = calculate_section_aucs(time, conc, zero_start, terminal_k)
        auc_inf = extend_auc_to_inf(time, conc, zero_start, terminal_k)
        aucs = pd.concat([aucs, auc_inf]).sort_values(by="time_start")
        aucs["zero_window_time_start"] = zero_start
        aucs["terminal_k"] = terminal_k
        aucs[id_col] = sub

        # Calculate AUMC components (time * conc + extrapolation)
        conctime = time * conc
        aumcs = calculate_section_aucs(
            time,
            conctime,
            zero_start,
            terminal_k,
        )
        aumc_inf = extend_aumc_to_inf(time, conc, zero_start, terminal_k)
        aumcs = pd.concat([aumcs, aumc_inf]).sort_values(by="time_start")
        aumcs["zero_window_time_start"] = zero_start
        aumcs["terminal_k"] = terminal_k
        aumcs[id_col] = sub
        auc_df.append(aucs)
        aumc_df.append(aumcs)
    auc_df = pd.concat(auc_df).reset_index(drop=True)
    aumc_df = pd.concat(aumc_df).reset_index(drop=True)
    return auc_df, aumc_df


def calculate_auc_from_sections(
    df: pd.DataFrame, id_col: str = "ID"
) -> pd.DataFrame:
    r"""Aggregate cumulative linear-up / log-down and pure linear AUC per subject.

    Applies the linear trapezoidal rule for ascending intervals and the logarithmic
    trapezoidal rule for descending intervals ("lin-up / log-down"), summing across
    non-zero observation intervals and adding the extrapolated tail.

    Parameters
    ----------
    df : pd.DataFrame
        Interval AUC table generated by `prepare_section_aucs`.
    id_col : str, default="ID"
        Subject identifier column name.

    Returns
    -------
    pd.DataFrame
        Summary table recording cumulative `linup_logdown_auc` and `linear_auc` per subject.
    """
    df = df.copy()
    f1 = df["time_start"] < df["zero_window_time_start"]
    f2 = df["time_end"] < df["zero_window_time_start"]
    f3 = (df["time_start"] < df["zero_window_time_start"]) & (df["time_end"] == np.inf)
    tmp = df.loc[(f1 & f2) | f3, :].copy()
    linear_only_auc = (
        tmp.groupby(id_col)[["section_auc"]]
        .sum()
        .reset_index()
        .rename(columns={"section_auc": "linear_auc"})
    )
    tmp_up = tmp.loc[tmp["section_slope_is_pos"]]
    linear_up = tmp_up.groupby(id_col)["section_auc"].sum().reset_index()
    tmp_down = tmp.loc[~tmp["section_slope_is_pos"]]
    log_down = tmp_down.groupby(id_col)["section_auc_log_trap"].sum().reset_index()
    tmp = linear_up.merge(log_down, how="left", on=id_col)
    tmp["linup_logdown_auc"] = tmp["section_auc"] + tmp["section_auc_log_trap"]
    return tmp.merge(linear_only_auc, how="left", on=id_col).copy()


def plot_nca_sections(
    df: pd.DataFrame,
    ks_df: pd.DataFrame,
    id_col: str = "ID",
    time_col: str = "TIME",
    dv_col: str = "CONC",
) -> None:
    r"""Plot individual concentration-time profiles overlaid with NCA terminal and washout zones.

    Generates 2-panel linear and semi-log plots for each subject, highlighting the selected
    terminal elimination regression interval in green and the low-concentration washout zone in red.
    Saves plots to the `plots/` directory.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing subject observations.
    ks_df : pd.DataFrame
        Summary table of estimated rate constants and washout window start times.
    id_col : str, default="ID"
        Subject identifier column.
    time_col : str, default="TIME"
        Observation time column.
    dv_col : str, default="CONC"
        Concentration column.
    """
    df = df.copy()
    ks = ks_df.copy()
    plot_dir = "plots"
    if not os.path.exists(plot_dir):
        os.makedirs("plots")

    for id in df[id_col].unique():
        fig, axs = plt.subplots(2)
        plot_me = df.loc[(df[id_col] == id) & (df[time_col] < 200), :].copy()
        info_df = ks.loc[ks[id_col] == id,]
        plot_me["conc_ln"] = safe_signed_log(plot_me[dv_col])
        sns.lineplot(plot_me, x=time_col, y=dv_col, ax=axs[0], marker="o")
        y_max = plot_me[dv_col].max()
        y_max_ln = plot_me["conc_ln"].max()
        terminal_slope_start = info_df["start_time"].values[0]
        terminal_slope_end = info_df["end_time"].max()
        x_max = plot_me[time_col].max()
        zero_zone_start = info_df["zero_window_time_start"].values[0]
        axs[0].fill_betweenx(
            y=np.linspace(0, y_max, 5),
            x1=np.repeat(terminal_slope_start, 5),
            x2=np.repeat(terminal_slope_end, 5),
            alpha=0.5,
            color="green",
            label="Terminal Slope Zone",
        )
        axs[0].fill_betweenx(
            y=np.linspace(0, y_max, 5),
            x1=np.repeat(zero_zone_start, 5),
            x2=np.repeat(x_max, 5),
            alpha=0.5,
            color="red",
            label="~0 AUC Zone",
        )
        sns.lineplot(plot_me, x=time_col, y="conc_ln", ax=axs[1], marker="o")
        axs[1].fill_betweenx(
            y=np.linspace(0, y_max_ln, 5),
            x1=np.repeat(terminal_slope_start, 5),
            x2=np.repeat(terminal_slope_end, 5),
            alpha=0.5,
            color="green",
            label="Terminal Slope Zone",
        )
        axs[1].fill_betweenx(
            y=np.linspace(0, y_max_ln, 5),
            x1=np.repeat(zero_zone_start, 5),
            x2=np.repeat(x_max, 5),
            alpha=0.5,
            color="red",
            label="~0 AUC Zone",
        )
        plt.suptitle(f"{id} Concentration Time Profile")

        plt.savefig(os.path.join(plot_dir, f"{id}_conctime_new2.png"), dpi=300)
        plt.close(fig)


def calculate_mrt(
    aumc_df: pd.DataFrame,
    auc_df: pd.DataFrame,
    id_col: str = "ID",
    mrt_result_name: str = "mrt",
) -> pd.DataFrame:
    r"""Compute Mean Residence Time (MRT) from cumulative AUMC and AUC.

    Evaluates:

    $$\text{MRT} = \frac{\text{AUMC}_{\infty}}{\text{AUC}_{\infty}}$$

    Parameters
    ----------
    aumc_df : pd.DataFrame
        AUMC summary table containing `linup_logdown_auc`.
    auc_df : pd.DataFrame
        AUC summary table containing `linup_logdown_auc`.
    id_col : str, default="ID"
        Subject identifier column name.
    mrt_result_name : str, default="mrt"
        Column name for computed MRT values.

    Returns
    -------
    pd.DataFrame
        DataFrame mapping each subject to their computed `mrt`.
    """
    auc_df = auc_df.copy()
    aumc_df = aumc_df.copy()
    aumc_df["linup_logdown_aumc"] = aumc_df["linup_logdown_auc"].copy()
    auc_df["linup_logdown_auc"] = auc_df["linup_logdown_auc"].copy()
    merge_cols_auc = [id_col, "linup_logdown_auc"]
    merge_cols_aumc = [id_col, "linup_logdown_aumc"]
    mrt_res = auc_df[merge_cols_auc].merge(
        aumc_df[merge_cols_aumc], how="left", on=id_col
    )
    mrt_res[mrt_result_name] = mrt_res["linup_logdown_aumc"] / mrt_res["linup_logdown_auc"]
    return mrt_res.copy()


class NCA:
    r"""Non-Compartmental Analysis (NCA) calculation pipeline for pharmacokinetic profiles.

    Computes standard non-compartmental metrics across individual subjects:
    - Terminal elimination rate constant ($k_{\text{el}}$) and half-life ($t_{1/2}$).
    - Area Under the Curve ($\text{AUC}_{0-\infty}$) via linear-up / log-down trapezoidal rule.
    - Area Under the Moment Curve ($\text{AUMC}_{0-\infty}$).
    - Apparent clearance ($\text{CL}/F = \text{Dose} / \text{AUC}_{\infty}$).
    - Mean Residence Time ($\text{MRT} = \text{AUMC}_{\infty} / \text{AUC}_{\infty}$).
    - Apparent steady-state volume of distribution ($V_{ss}/F = \text{MRT} \cdot \text{CL}/F$).
    - Non-parametric bootstrap confidence intervals across parameters.

    Attributes
    ----------
    subject_id_col : str
        Column name identifying individual subjects.
    conc_col : str
        Column name containing observed drug concentrations.
    time_col : str
        Column name containing observation times.
    dose_col : str
        Column name containing administered dose amounts.
    data : pd.DataFrame
        Input pharmacokinetic dataset.
    """

    def __init__(
        self,
        subject_id_col: str,
        conc_col: str,
        time_col: str,
        dose_col: str,
        data: pd.DataFrame,
    ) -> None:
        """Initialize NCA engine with data and column mappings."""
        self.subject_id_col = subject_id_col
        self.conc_col = conc_col
        self.time_col = time_col
        self.dose_col = dose_col
        self.data = data.copy()
        self.auc = None
        self.aumc = None,
        self.halflife = None
        self.elimk_est = None
        self.zero_starts = None
        self.ks = None
        self.mrt_res = None
        self.apparent_cl = None

    def estimate_halflife_elimk(self,
                                zero_zone_low_frac = 0.01,
                                terminal_phase_adj_r2_thresh = 0.8,

                                ) -> pd.DataFrame:
        self.halflife_result_name = 'window_halflife_est'
        self.elimk_result_name = 'window_k_est'
        df = self.data.copy()
        dfs = []
        for sub in df[self.subject_id_col].unique():
            dfs.append(estimate_subject_slope_cv(df.loc[df[self.subject_id_col] == sub, :],
                                                conc_col=self.conc_col, id_col=self.subject_id_col))



        zero_starts = identify_low_conc_zones(dfs,
                                              zero_zone_low_frac,
                                              id_col = self.subject_id_col
                                              )
        ks = estimate_k_halflife(dfs,
                                 zero_zone_df=zero_starts,
                                 id_col = self.subject_id_col,
                                 adj_r2_threshold=terminal_phase_adj_r2_thresh
                                 )
        #ks[[self.halflife_result_name, self.elimk_result_name]].describe()
        self.zero_starts = zero_starts.copy()
        self.halflife = ks[self.halflife_result_name].copy()
        self.elimk_est = ks[self.elimk_result_name].copy()
        self.ks = ks.copy()
        self._dfs = deepcopy(dfs)
        return ks

    def estimate_auc_aumc(self, ):
        df = self.data.copy()
        if self.zero_starts is None:
            _ = self.estimate_halflife_elimk()
        auc_calc_df = (df
               .merge(self.zero_starts, how = 'left', on = self.subject_id_col)
               .merge(self.ks, how = 'left', on = self.subject_id_col)
               .copy())
        auc_sections_df, aumc_sections_df = prepare_section_aucs(auc_calc_df,
                                                                id_col = self.subject_id_col,
                                                                conc_col=self.conc_col,
                                                                time_col = self.time_col
                                                                )
        aumcs_res = calculate_auc_from_sections(aumc_sections_df, id_col = self.subject_id_col)
        auc_res = calculate_auc_from_sections(auc_sections_df, id_col = self.subject_id_col)

        self.auc_sections_df = auc_sections_df.copy()
        self.aumc_sections_df = aumc_sections_df.copy()
        self.aumc = aumcs_res.copy()
        self.auc = auc_res.copy()
        return auc_res.copy(), aumcs_res.copy()

    def estimate_apparent_cl(self, ):
        df = self.data.copy()
        self.apparent_cl_result_name = 'cl/F'
        if self.auc is None:
            _, _ = self.estimate_auc_aumc()
        clf_df = df.merge(self.auc, how = 'left', on = self.subject_id_col)
        clf_df = clf_df.loc[clf_df[self.time_col] == 0, :].copy()
        #clf_df['dose_ng'] = clf_df['AMT']*1000 #defaults to ug, dose is known to be 20mg
        clf_df[self.apparent_cl_result_name] = (clf_df[self.dose_col] #ng
                        /clf_df['linup_logdown_auc'] #ng*h/L
                        )
        clf_df[self.apparent_cl_result_name]
        self.apparent_cl = clf_df.copy()
        return clf_df.copy()

    def estimate_mrt(self, ):
        if self.auc is None:
            _, _ = self.estimate_auc_aumc()
        if self.apparent_cl is None:
            _ = self.estimate_apparent_cl()
        self.mrt_result_name = 'mrt'
        self.mrt_res = calculate_mrt(self.aumc, self.auc, id_col = self.subject_id_col)
        return self.mrt_res.copy()

    def estimate_vss(self, ):
        if self.mrt_res is None:
            _ = self.estimate_mrt()
        if self.apparent_cl is None:
            _ = self.estimate_apparent_cl()
        self.vss_result_name = 'vss'
        vss_res = self.mrt_res.merge(self.apparent_cl, how = 'left', on = self.subject_id_col)
        vss_res[self.vss_result_name] = (vss_res[self.mrt_result_name] * #hr
                        vss_res[self.apparent_cl_result_name] #L/R
                        )
        self.vss_res = vss_res.copy()
        return vss_res[self.vss_result_name].copy()

    def estimate_all_nca_params(self, zero_zone_low_frac = 0.01,
                                terminal_phase_adj_r2_thresh = 0.8,
                                n_boots = 0
                                ):
        if n_boots == 0:
            n_iter = 1
        else:
            n_iter = n_boots
        base_data = self.data.copy()
        subs = base_data[self.subject_id_col].drop_duplicates().copy()
        res_dfs = []
        state_seed = 42
        for iter in tqdm(range(n_iter)):
            if n_boots > 0:
                loop_subs = pd.DataFrame(subs.sample(frac = 1,
                                                     replace = True,
                                                     random_state=state_seed+iter
                                                     )
                                         )
                self.data = loop_subs.merge(base_data, how = 'right', on = 'SUBJID')

            _ = self.estimate_halflife_elimk(zero_zone_low_frac = zero_zone_low_frac,
                                    terminal_phase_adj_r2_thresh = terminal_phase_adj_r2_thresh,)
            _, _ = self.estimate_auc_aumc()
            _ = self.estimate_apparent_cl()
            _ = self.estimate_mrt()
            _ = self.estimate_vss()
            res_df = self.ks[[self.subject_id_col,self.halflife_result_name, self.elimk_result_name]]
            res_df = res_df.merge(self.auc[[self.subject_id_col, 'linup_logdown_auc']],
                                how = 'left', on = self.subject_id_col
                                )
            tmp = (self.aumc[[self.subject_id_col, 'linup_logdown_auc']]
                .rename(columns = {'linup_logdown_auc':'linup_logdown_aumc'})
                )
            res_df = res_df.merge(tmp,
                                how = 'left', on = self.subject_id_col
                                )
            res_df = res_df.merge(self.apparent_cl[[self.subject_id_col, self.apparent_cl_result_name]],
                                how = 'left', on = self.subject_id_col
                                )
            res_df = res_df.merge(self.mrt_res[[self.subject_id_col, self.mrt_result_name]],
                                how = 'left', on = self.subject_id_col)
            res_df = res_df.merge(self.vss_res[[self.subject_id_col, self.vss_result_name]],
                                how = 'left', on = self.subject_id_col

                               )
            res_df['boot_n'] = iter
            res_dfs.append(res_df.copy())
        self.data = base_data.copy()
        res_df = pd.concat(res_dfs, sort = False, ignore_index = True)
        return res_df


