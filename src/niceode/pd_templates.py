from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List
import numpy as np
import pandas as pd


@dataclass
class InitValsPdCols:
    r"""Column names and schema specifications for parameter initialization DataFrames.

    Defines the canonical schema used by `init_vals_pd` to specify population parameters,
    covariates, residual error models, inter-individual random effects, and optimization
    fix statuses.

    Attributes
    ----------
    model_coeff : str
        Base structural model parameter name (e.g. `'ka'`, `'cl'`, `'vc'`).
    log_name : str
        Name used in logs, optimization routines, and summary tables.
    model_coeff_dep_var : str
        Dependent variable column or covariate associated with this parameter.
    population_coeff : str
        Boolean column indicating whether the row represents a population structural parameter.
    model_error : str
        Boolean column indicating whether the row represents a residual error parameter.
    model_error_additive : str
        Boolean column indicating additive residual variance ($\sigma_{\text{add}}$).
    model_error_proportional : str
        Boolean column indicating proportional residual coefficient ($\sigma_{\text{prop}}$).
    init_val : str
        Initial value for numerical optimization.
    allometric : str
        Boolean column indicating whether allometric scaling is enabled for this parameter.
    allometric_norm_value : str
        Reference value used for allometric normalization (e.g. 70.0 kg for weight).
    subject_level_intercept : str
        Boolean column indicating whether an inter-individual random effect ($\eta$) is estimated.
    subject_level_intercept_name : str
        Name identifier for the random effect standard deviation ($\omega$).
    subject_level_intercept_sd_init_val : str
        Initial value for the random effect standard deviation ($\omega$).
    subject_level_intercept_init_vals_column_name : str
        Column name in subject data providing initial empirical Bayes estimates ($b_i$).
    fix_param_value : str
        Boolean column indicating whether the parameter value is fixed during optimization.
    fix_subject_level_effect : str
        Boolean column indicating whether the random effect standard deviation is fixed.
    aux_hierarchy_levels : str
        Column name for auxiliary hierarchical levels.
    aux_hierarchy_names : str
        Column name for auxiliary hierarchy identifiers.
    aux_hierarchy_group_by_cols : str
        Column name for grouping columns defining auxiliary hierarchy.
    aux_hierarchy_init_vals : str
        Column name for auxiliary hierarchy initial values.
    """

    model_coeff: str = "model_coeff"
    log_name: str = "log_name"
    model_coeff_dep_var: str = "model_coeff_dep_var"
    population_coeff: str = "population_coeff"
    model_error: str = "model_error"
    model_error_additive: str = "model_error_additive"
    model_error_proportional: str = "model_error_proportional"
    init_val: str = "init_val"
    allometric: str = "allometric"
    allometric_norm_value: str = "allometric_norm_value"
    subject_level_intercept: str = "subject_level_intercept"
    subject_level_intercept_name: str = "subject_level_intercept_name"
    subject_level_intercept_sd_init_val: str = "subject_level_intercept_sd_init_val"
    subject_level_intercept_init_vals_column_name: str = "subject_level_intercept_init_vals_column_name"
    fix_param_value: str = "fix_param_value"
    fix_subject_level_effect: str = "fix_subject_level_effect"
    occasion_level_intercept: str = "occasion_level_intercept"
    occasion_level_intercept_name: str = "occasion_level_intercept_name"
    occasion_level_intercept_sd_init_val: str = "occasion_level_intercept_sd_init_val"
    fix_occasion_level_effect: str = "fix_occasion_level_effect"

    aux_hierarchy_levels: str = 'aux_hierarchy_levels'
    aux_hierarchy_names: str = 'aux_hierarchy_names'
    aux_hierarchy_group_by_cols: str = 'aux_hierarchy_group_by_cols'
    aux_hierarchy_init_vals: str = 'aux_hierarchy_init_vals'

    def __post_init__(self) -> None:
        """Initialize expected pandas extension dtypes for each template column."""
        self.pd_dtypes: List[Any] = [
            pd.StringDtype(),
            pd.StringDtype(),
            pd.StringDtype(),
            pd.BooleanDtype(),
            pd.BooleanDtype(),  # model_error
            pd.BooleanDtype(),
            pd.BooleanDtype(),
            pd.Float64Dtype(),  # init_val
            pd.BooleanDtype(),  # allometric
            pd.Float64Dtype(),
            pd.BooleanDtype(),
            pd.StringDtype(),   # subject_level_intercept_name
            pd.Float64Dtype(),
            pd.StringDtype(),
            pd.BooleanDtype(),
            pd.BooleanDtype(),
            # Placeholder: aux_hierarchy_levels
            # Placeholder: aux_hierarchy_names
            # Placeholder: aux_hierarchy_group_by_cols
            # Placeholder: aux_hierarchy_init_vals
        ]

    def validate_df_row(self, df_row_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and conform a row dictionary to the template schema.

        Ensures all required fields are present with no unrecognized extra keys,
        and returns the dictionary ordered according to the dataclass fields.

        Parameters
        ----------
        df_row_dict : Dict[str, Any]
            Dictionary representing a single parameter definition row.

        Returns
        -------
        Dict[str, Any]
            Validated and canonicalized dictionary ordered by template fields.

        Raises
        ------
        ValueError
            If extra unrecognized keys or missing required keys are detected.
        """
        new_keys = list(df_row_dict.keys())
        template_keys = list(self.__dataclass_fields__.keys())

        # Verify no unrecognized keys were provided
        new_df_key_in_template = np.isin(new_keys, template_keys)
        test1 = np.all(new_df_key_in_template)
        if not test1:
            extra_keys = [k for k, valid in zip(new_keys, new_df_key_in_template) if not valid]
            raise ValueError(f'`{extra_keys}` is/are provided but only {template_keys} should be provided')

        # Verify all required schema keys are present
        template_in_new_keys = np.isin(template_keys, new_keys)
        test2 = np.all(template_in_new_keys)
        if not test2:
            missing_keys = [k for k, valid in zip(template_keys, template_in_new_keys) if not valid]
            raise ValueError(f'`{missing_keys}` is/are not provided. {template_keys} should be provided.')

        # Reorder keys to match canonical dataclass field sequence
        test3 = new_keys == template_keys
        if not test3:
            new_df_row = {
                k: df_row_dict[k] for k in self.__dataclass_fields__
            }
            df_row_dict = deepcopy(new_df_row)

        return df_row_dict

