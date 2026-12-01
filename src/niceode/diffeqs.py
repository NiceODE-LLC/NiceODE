import abc
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

from jaxtyping import Array, Float
import jax
import jax.numpy as jnp
import numba
from numba import njit
import numpy as np

nca_docstring = """
    Relevant NCA Estimated Parameters:
        Non-Compartmental Analysis (NCA) provides model-independent estimates of
        drug exposure and disposition kinetics directly from concentration-time
        data. These estimates are valuable for summarizing data and informing
        initial parameter guesses or evaluating compartmental models. It is critical that
        the units of the various inputs to the NCA estimation are compatible. For example,
        when using NCA to estimate CL the y axis (concentration) of the conc:time profile
        must have the same mass units as the dose used in the calculation (CL = Dose_IV / AUC_inf_IV).
        Further, because it is fairly standard in PK literature to express volume/time as liters/hr
        the units of time should be converted to hours and the units of volume should be converted to
        liters. You should always be cognizant and keep track of the units of your analysis
        to ensure you are not generating nonsense.

        Key relevant NCA parameters include:

        - AUC_inf (Area Under the Concentration-Time Curve extrapolated to infinity):
            Represents total drug exposure. Calculated using the trapezoidal rule
            up to the last measurable concentration (AUC_last) plus an extrapolated
            area based on the terminal phase: AUC_inf = AUC_last + C_last / lambda_z.
            Units: concentration * time (e.g., mg*hr/L).

        - lambda_z (Terminal Elimination Rate Constant):
            Estimated from the slope of the terminal log-linear decline phase of the
            concentration-time curve via linear regression.
            Units: 1/time (e.g., 1/hr).

        - t_half_z (Terminal Half-life):
            The time required for the concentration to decrease by half during the
            terminal phase. Calculated as t_half_z = ln(2) / lambda_z.
            Units: time (e.g., hr).

        - CL (Total Clearance):
            The volume of plasma (or blood) cleared of drug per unit time. Represents
            the overall efficiency of drug elimination.
            * For Intravenous (IV) data: CL = Dose_IV / AUC_inf_IV.
            * For Extravascular (EV) data: Only Apparent Clearance (CL/F) can be
                estimated without knowing bioavailability (F): CL/F = Dose_EV / AUC_inf_EV.
            Units: volume/time (e.g., L/hr).

        - Vz (Volume of Distribution during Terminal Phase):
            An apparent volume relating plasma concentration to the amount of drug
            in the body during the terminal elimination phase.
            * For IV data: Vz = CL / lambda_z.
            * For EV data: Apparent Volume (Vz/F) is estimated: Vz/F = (CL/F) / lambda_z.
            Units: volume (e.g., L).

        - Vdss (Volume of Distribution at Steady State):
            The theoretical volume the drug would occupy at steady state, reflecting
            the extent of distribution at equilibrium. Usually calculated from IV data
            using Mean Residence Time (MRT): Vdss = CL * MRT_IV = CL * (AUMC_inf_IV / AUC_inf_IV).
            For multi-compartment drugs, often Vdss <= Vz.
            Units: volume (e.g., L).

        - MRT (Mean Residence Time):
            The average time drug molecules spend in the body. Calculated from IV data as
            MRT_IV = AUMC_inf_IV / AUC_inf_IV, where AUMC is the Area Under the First
            Moment Curve (Concentration * time).
            Units: time (e.g., hr).

        - Cmax:
            The maximum observed concentration in the measured data.
            Units: concentration (e.g., mg/L).

        - Tmax:
            The time at which Cmax is observed. Primarily relevant for extravascular routes.
            Units: time (e.g., hr).
    """

class PKBaseODE(abc.ABC):
    """
    Abstract Base Class for Pharmacokinetic ODE models.

    This class defines the generic structure for PK models described by ordinary
    differential equations evaluated via Diffrax. Subclasses must implement:
      - `diffrax_ode_generic`: Pure differential physics function in compartment masses or concentrations.
      - `get_generic_init_state`: Parameter-dependent or baseline initial condition constructor.
      - `calc_observable_dv`: Post-ODE observation mapping states to observed dependent variables.
      - `summary_calculations`: Calculates derived secondary PK parameters (e.g., t_half, AUC, Vss).

    Attributes:
        ordered_str_params (list[str]): Names of structural parameters unpacked from parameter tuple.
        ode_output_names (list[str]): Names of state variables output by the ODE system.
    """
    def __init__(self) -> None:
        pass

    @staticmethod
    @abc.abstractmethod
    def diffrax_ode_generic(
        t: float,
        y: Float[Array, "n_states"],
        args_tuple: Tuple[Any, ...],
        args_unpack_dict: Optional[Dict[str, int]] = None,
    ) -> Float[Array, "n_states"]:
        r"""Define the system of ordinary differential equations $dy/dt = f(t, y, \theta)$.

        Parameters
        ----------
        t : float
            Current integration time point.
        y : Float[Array, "n_states"]
            Array of current state variables (e.g. compartment masses or concentrations).
        args_tuple : Tuple[Any, ...]
            Sequence of true-scale structural parameter values.
        args_unpack_dict : Optional[Dict[str, int]], default=None
            Dictionary mapping parameter names to tuple indices.

        Returns
        -------
        Float[Array, "n_states"]
            Array of time derivatives $dy/dt$.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def get_generic_init_state(
        args_tuple: Tuple[Any, ...],
        dose_amt: Union[Float[Array, ""], float],
        y0: Float[Array, "n_states"],
        args_unpack_dict: Optional[Dict[str, int]] = None,
    ) -> Float[Array, "n_states"]:
        r"""Calculate baseline or parameter-dependent initial conditions for the ODE state vector.

        Parameters
        ----------
        args_tuple : Tuple[Any, ...]
            Sequence of true-scale structural parameter values.
        dose_amt : Union[Float[Array, ""], float]
            Administered dose mass.
        y0 : Float[Array, "n_states"]
            Initial state array populated with event dosing.
        args_unpack_dict : Optional[Dict[str, int]], default=None
            Dictionary mapping parameter names to tuple indices.

        Returns
        -------
        Float[Array, "n_states"]
            State array initialized for integration at $t_0$.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def calc_observable_dv(
        y_out: Float[Array, "... n_states"],
        args_tuple: Tuple[Any, ...],
        args_unpack_dict: Optional[Dict[str, int]] = None,
    ) -> Float[Array, "..."]:
        r"""Convert integrated ODE states into observable dependent variables (e.g., concentration).

        Parameters
        ----------
        y_out : Float[Array, "... n_states"]
            Integrated ODE state amounts over time.
        args_tuple : Tuple[Any, ...]
            Sequence of true-scale parameter values.
        args_unpack_dict : Optional[Dict[str, int]], default=None
            Dictionary mapping parameter names to tuple indices.

        Returns
        -------
        Float[Array, "..."]
            Observable concentration trajectory.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def summary_calculations(
        args_tuple: Tuple[Any, ...],
        args_unpack_dict: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        r"""Calculate derived secondary pharmacokinetic parameters (e.g., $t_{1/2}$, $V_{ss}$, clearance).

        Parameters
        ----------
        args_tuple : Tuple[Any, ...]
            Sequence of true-scale parameter values.
        args_unpack_dict : Optional[Dict[str, int]], default=None
            Dictionary mapping parameter names to tuple indices.

        Returns
        -------
        Dict[str, Any]
            Dictionary of derived secondary PK metrics.
        """
        pass

def smooth_floor(
    x: Union[Float[Array, "..."], float],
    sharpness: float = 100.0,
) -> Union[Float[Array, "..."], float]:
    r"""Compute a smooth, continuously differentiable positive floor approximation $\max(x, 0)$.

    Uses the scaled softplus function:

    $$\text{smooth\_floor}(x) = \frac{\ln(1 + \exp(\text{sharpness} \cdot x))}{\text{sharpness}}$$

    Parameters
    ----------
    x : Union[Float[Array, "..."], float]
        Input tensor or scalar.
    sharpness : float, default=100.0
        Scaling factor controlling tightness of approximation to 0.

    Returns
    -------
    Union[Float[Array, "..."], float]
        Smooth positive floor approximation.
    """
    return jax.nn.softplus(x * sharpness) / sharpness

class NimotuzumabTMDD(PKBaseODE):

    def __init__(self):
        # The expected structural parameters
        self.ordered_str_params = ['cl', 'v1', 'Q', 'v2', 'kss', 'kint', 'ksyn', 'kdeg']
        self.ode_output_names = ["central_total_mass", "peripheral_mass", "d_eff"]

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        """
        Pure physics engine for the Nimotuzumab QSS model.
        y[0]: Total central concentration (mass / v1)
        y[1]: Peripheral mass
        y[2]: Effector / Receptor concentration
        """
        cl = args_tuple[args_unpack_dict['cl']]
        v1 = args_tuple[args_unpack_dict['v1']]
        Q = args_tuple[args_unpack_dict['Q']]
        v2 = args_tuple[args_unpack_dict['v2']]
        kss = args_tuple[args_unpack_dict['kss']]
        kint = args_tuple[args_unpack_dict['kint']]
        ksyn = args_tuple[args_unpack_dict['ksyn']]
        kdeg = args_tuple[args_unpack_dict['kdeg']]

        central_tot_conc, peripheral_mass, eff = (y[0], y[1], y[2])

        k = cl / v1
        k12 = Q / v1
        k21 = Q / v2

        diff = central_tot_conc - eff - kss
        safe_central_tot_conc = smooth_floor(central_tot_conc)
        conc = 0.5 * diff + 0.5 * jnp.sqrt(jnp.square(diff) + 4 * kss * safe_central_tot_conc + 1e-10)

        d_central_tot_conc_dt = -(k + k12) * conc + k21 * peripheral_mass / v1 - kint * eff * conc / (kss + conc)
        d_peripheral_mass_dt = k12 * conc * v1 - k21 * peripheral_mass
        d_eff_dt = ksyn - kdeg * eff - (kint - kdeg) * conc * eff / (kss + conc)

        return jnp.array([d_central_tot_conc_dt, d_peripheral_mass_dt, d_eff_dt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        """
        Calculates the receptor baseline and converts the IV dose mass to concentration.
        """
        ksyn = args_tuple[args_unpack_dict['ksyn']]
        kdeg = args_tuple[args_unpack_dict['kdeg']]
        v1 = args_tuple[args_unpack_dict['v1']]

        # 1. Calculate and inject the steady-state baseline for the effector
        eff_0 = ksyn / kdeg
        y0 = y0.at[2].set(eff_0)

        # 2. Convert the event manager's IV dose (Mass) into Total Concentration
        y0 = y0.at[0].set(y0[0] / v1)

        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        """
        The universal observation block.
        Calculates Free Concentration from the integrated ODE states.
        """
        kss = args_tuple[args_unpack_dict['kss']]

        # Slicing with ... natively handles 1D (jax.jacobian) or 2D (jax.vmap) arrays
        central_tot_conc = y_out[..., 0]
        eff = y_out[..., 2]

        # Re-apply the QSS formula to extract the observable Free Concentration
        diff = central_tot_conc - eff - kss
        safe_central_tot_conc = smooth_floor(central_tot_conc)
        free_conc = 0.5 * diff + 0.5 * jnp.sqrt(jnp.square(diff) + 4 * kss * safe_central_tot_conc + 1e-10)

        return free_conc

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        return {}

class NimotuzumabTMDDLogPred(PKBaseODE):

    def __init__(self):
        # The expected structural parameters
        self.ordered_str_params = ['cl', 'v1', 'Q', 'v2', 'kss', 'kint', 'ksyn', 'kdeg']
        self.ode_output_names = ["central_total_mass", "peripheral_mass", "d_eff"]

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        """
        Pure physics engine for the Nimotuzumab QSS model.
        y[0]: Total central concentration (mass / v1)
        y[1]: Peripheral mass
        y[2]: Effector / Receptor concentration
        """
        cl = args_tuple[args_unpack_dict['cl']]
        v1 = args_tuple[args_unpack_dict['v1']]
        Q = args_tuple[args_unpack_dict['Q']]
        v2 = args_tuple[args_unpack_dict['v2']]
        kss = args_tuple[args_unpack_dict['kss']]
        kint = args_tuple[args_unpack_dict['kint']]
        ksyn = args_tuple[args_unpack_dict['ksyn']]
        kdeg = args_tuple[args_unpack_dict['kdeg']]

        central_tot_conc, peripheral_mass, eff = (y[0], y[1], y[2])

        k = cl / v1
        k12 = Q / v1
        k21 = Q / v2

        diff = central_tot_conc - eff - kss
        safe_central_tot_conc = smooth_floor(central_tot_conc)
        conc = 0.5 * diff + 0.5 * jnp.sqrt(jnp.square(diff) + 4 * kss * safe_central_tot_conc + 1e-10)

        d_central_tot_conc_dt = -(k + k12) * conc + k21 * peripheral_mass / v1 - kint * eff * conc / (kss + conc)
        d_peripheral_mass_dt = k12 * conc * v1 - k21 * peripheral_mass
        d_eff_dt = ksyn - kdeg * eff - (kint - kdeg) * conc * eff / (kss + conc)

        return jnp.array([d_central_tot_conc_dt, d_peripheral_mass_dt, d_eff_dt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        """
        Calculates the receptor baseline and converts the IV dose mass to concentration.
        """
        ksyn = args_tuple[args_unpack_dict['ksyn']]
        kdeg = args_tuple[args_unpack_dict['kdeg']]
        v1 = args_tuple[args_unpack_dict['v1']]

        # 1. Calculate and inject the steady-state baseline for the effector
        eff_0 = ksyn / kdeg
        y0 = y0.at[2].set(eff_0)

        # 2. Convert the event manager's IV dose (Mass) into Total Concentration
        y0 = y0.at[0].set(y0[0] / v1)

        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        """
        The universal observation block.
        Calculates Free Concentration from the integrated ODE states.
        """
        kss = args_tuple[args_unpack_dict['kss']]

        # Slicing with ... natively handles 1D (jax.jacobian) or 2D (jax.vmap) arrays
        central_tot_conc = y_out[..., 0]
        eff = y_out[..., 2]

        # Re-apply the QSS formula to extract the observable Free Concentration
        diff = central_tot_conc - eff - kss
        safe_central_tot_conc = smooth_floor(central_tot_conc)
        free_conc = 0.5 * diff + 0.5 * jnp.sqrt(jnp.square(diff) + 4 * kss * safe_central_tot_conc + 1e-10)

        #jax.debug.print("pre-log free conc: {free_conc}", free_conc = free_conc)
        return jnp.log(free_conc + 1e-8)

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        return {}


class OneCompartmentConc(PKBaseODE):
    def __init__(self):
        self.ordered_str_params = ['cl', 'vd']
        self.ode_output_names = ['central_conc']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        C = y[0]
        dCdt = -(cl / vd) * C
        return jnp.array([dCdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict['vd']]
        return y0.at[0].set(y0[0] / vd)

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        return y_out[..., 0]

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics from one-compartment concentration model parameters.

        Args:
            args_tuple: A tuple containing the model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('cl', 'vd') to indices.

        Returns:
            A dictionary of summary statistics.
        """
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        ln_2 = jnp.log(2.0)

        # Ensure parameters are positive for stable calculations
        cl_safe = jnp.maximum(cl, 1e-9) # Add small epsilon for safety if cl can be zero
        vd_safe = jnp.maximum(vd, 1e-9) # Add small epsilon for safety if vd can be zero

        ke = cl_safe / vd_safe
        t_half_elim = ln_2 / jnp.maximum(ke, 1e-9)

        summary = {
            "ke": ke,
            "t_half_elim": t_half_elim,
            "cl": cl, # Direct parameter
            "vd": vd   # Direct parameter
        }

        # --- Documentation for comparison ---
        # "ke": Elimination rate constant (1/time).
        #       - Comparison: Fundamental property. Can be compared to ke from other
        #                     one-compartment models or the terminal elimination rate (beta)
        #                     from multi-compartment models.
        # "t_half_elim": Elimination half-life (time).
        #                - Comparison: Often compared to the half-life estimated from
        #                              Non-Compartmental Analysis (NCA).
        # "cl": Clearance (volume/time).
        #       - Comparison: Should be comparable to NCA-derived total clearance if the
        #                     model describes the data well.
        # "vd": Volume of distribution (volume).
        #       - Comparison: Can be compared to NCA Vz (volume of distribution during terminal phase)
        #                     or Vss. Differences are expected if a one-compartment model
        #                     is a simplification of multi-compartmental kinetics. A poor fit
        #                     of a one-compartment model to clearly multi-compartmental data
        #                     will yield a Vd that may not align well with NCA parameters or
        #                     volumes from more complex models.
        return summary


class OneCompartmentAbsorption(PKBaseODE):
    """
    One-compartment model with first-order absorption (Gut -> Central).
    Parameterized by Ka, Apparent Clearance (CL/F), Apparent Volume (Vd/F).

    Represents oral or other extravascular administration with first-order
    absorption and first-order elimination from a single compartment. That is,
    oral or extravascular administration where drug enters the central compartment
    via a first-order absorption process from a hypothetical 'gut' or depot compartment.
    This is a common baseline model for extravascular PK data.

    Key Model Assumptions:
        - First-order absorption process (rate proportional to amount at absorption site).
        - Single, well-stirred central compartment.
        - First-order elimination process (rate proportional to amount in central compartment).
        - Instantaneous distribution within the compartment.
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        y[1]: Mass in Gut/Absorption Compartment (amount)
        Order: [Central, Gut]

    Parameters (*params for ode/mass_to_depvar):
        ka (float): First-order absorption rate constant (1/time).
        cl_f (float): Apparent clearance (CL/F) from the central compartment (volume/time).
                      CL is the true clearance, F is bioavailability.
        vd_f (float): Apparent volume of distribution (Vd/F) of the central compartment (volume).
                      Vd is the true volume.

    Units and Output:
        - Ensure consistency in units (e.g., hours, Liters, mg).
        - Typical units: ka(1/hr), cl_f(L/hr), vd_f(L).
        - The ODE solver returns mass in compartments [Central, Gut] over time.
        - `calc_observable_dv` converts Central mass (y[0]) to concentration using Vd/F.
          Concentration = Mass / (Vd/F).

    Handling Dosing in Simulations:
        - Dosing is handled *externally* to the ODE function by the solver setup.
        - For a dose `Dose` at t=0: Set initial conditions `y0 = [0, Dose]`.
        - For multiple doses: At each dose time, add `Dose` to the current mass in
          the Gut compartment (y[1]) and restart/continue the simulation.

    Common Derived Parameters:
        - Elimination rate constant: ke = cl_f / vd_f (= CL/Vd, independent of F).
        - Half-life (terminal): t1/2 = ln(2) / ke = ln(2) * (vd_f / cl_f).
        - Area Under Curve (AUC): AUC_inf = Dose / cl_f = (F * Dose) / CL.

    Initial Conditions (y0 for ODE solver):
        Typically, for a single dose `Dose` at t=0: y0 = [0, Dose]

    Initial Parameter Estimates (for optimization):
        - ka: Related to Tmax (time of peak concentration). Guess ~1/Tmax.
        - cl_f: Estimate from NCA: CL/F = Dose / AUC_inf.
        - vd_f: Estimate from NCA: Vd/F = (CL/F) / lambda_z (where lambda_z ≈ ke). lambda_z
            is the terminal slope of the ln(conc):time profile. Alternatively: Vd/F ~ Dose / (AUC*lambda_z).
            Often larger than physiological volumes. Check literature for similar drugs.

        Optimizer Bounds:
         - Lower Bounds: ka, cl_f, vd_f typically set > small positive value (e.g., 1e-9).
        - Upper Bounds: Less critical, but use plausible limits.
           - ka: Can be large (e.g., 10 or 100 1/hr), but usually < 50.
           - cl_f: Should generally not exceed physiological limits like cardiac output or relevant organ blood flow (e.g., < 100-200 L/hr for human hepatic/renal flow).
           - vd_f: Highly variable, but unlikely to be thousands of L/kg. Can be informed by Vz/F from NCA. Start relatively large if unsure (e.g., 1000 L).


    Common Covariate Associations (Fixed Effects):
        - cl_f: CL often related to weight (allometry), renal/hepatic function, age, genetics. F affected by gut factors.
        - vd_f: Vd often related to weight (allometry), body composition, age. F affects apparent value.
        - ka: Formulation, food, GI conditions (transit time, pH), age.

    Parameterization of Random Effects (Mixed Effects):
        In population modeling, inter-individual variability (IIV) is estimated:
        - Concept: Assumes each subject's parameter value (P_i) varies around the
                   typical population value (P_pop), often modeled using a log-normal
                   distribution: P_i = P_pop * exp(eta_i), where eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: CL/F, Vd/F, Ka often show significant IIV.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV). Range 0.1-0.6.
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).



    When to Prefer This Model:
        1. Default Choice: Often the first model tried for extravascular data
           due to its relative simplicity.
        2. Post-Absorption Decline: The concentration-time profile (semi-log plot)
           shows a reasonably linear terminal phase (mono-exponential decline)
           after Cmax, suggesting distribution is rapid compared to elimination or
           that a peripheral compartment is negligible.
        3. Simplicity Preferred: When data is too sparse or variable to reliably
           support a more complex model (like a two-compartment model).
        4. Statistical Justification: Model selection criteria (AIC, BIC) do not
           significantly favor a more complex model, or a simpler model (e.g.,
           assuming instantaneous absorption if Tmax is very early) is clearly inadequate.

    Potential Fitting Difficulties:
        1. Estimating Ka: Can be difficult if absorption is very fast (ka >> ke),
           making the absorption phase poorly defined ("bolus-like" input). If
           absorption is very slow (ka << ke, "flip-flop" kinetics), the terminal
           slope reflects ka, not ke, potentially confounding estimates if not recognized.
        2. Confounding Ka and Ke/CL/Vd: Especially with sparse data around Cmax,
           it can be hard to separate the rates of input (ka) and disposition (ke or cl/vd).
        3. Apparent Parameters: Without IV data or known bioavailability (F), only
           apparent clearance (CL/F) and volume (Vd/F) can be estimated. Changes
           in F cannot be distinguished from changes in CL or Vd.
        4. Data Quality: Requires sufficient sampling during absorption, peak, and
           elimination phases for reliable parameter estimation.

    Advanced Fitting Strategies:
        1. NCA Guidance: Use Non-Compartmental Analysis (NCA) results robustly for
           initial estimates: lambda_z informs ke (or cl/vd), AUC informs cl/F,
           Tmax informs ka.
        2. Sequential Fitting (with IV data): If IV data is available, fit a
           one-compartment IV bolus model first to obtain reliable estimates (or priors)
           for CL and Vd. Then, fit the oral data using this model, fixing or using
           strong priors for CL and Vd, primarily estimating ka and potentially F.
        3. Fixing Ka: If absorption is known to be very rapid from formulation
           properties or previous studies, ka might be fixed to a large value.
        4. Population Modeling: In population PK (PopPK), relationships between F, CL,
           and Vd can sometimes be disentangled using data from multiple dose levels
           or studies, potentially leveraging covariate information.

    Potential Model Extensions:
        - Add compartments (Two-compartment absorption model).
        - Implement non-linear elimination (Michaelis-Menten).
        - Add transit compartments for absorption delay.
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `ka`: Faster absorption, earlier Tmax, potentially higher Cmax.
        - Increasing `cl_f`: Lower AUC, lower Cmax, faster decline (shorter t1/2).
        - Increasing `vd_f`: Lower Cmax, slower decline (longer t1/2), no change to AUC.


    """
    def __init__(self, ):
        self.central_compartment_param_idx = 2
        self.ordered_str_params = ['ka', 'cl', 'vd']
        self.ode_output_names = ['central_mass', 'gut_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        """
        Pure physics engine. Tracks strict differential states in MASS.
        y[0] = Central Mass
        y[1] = Gut Mass
        """
        ka = args_tuple[args_unpack_dict['ka']]
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]

        central_mass, gut_mass = y[0], y[1]

        dCMdt = ka * gut_mass - (cl / vd) * central_mass
        dGdt = -ka * gut_mass

        return jnp.array([dCMdt, dGdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        """
        The event manager has already populated y0[1] with the oral dose.
        No parameter-dependent baseline states exist in this model.
        """
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        """
        The universal post-ODE conversion block. JAX will automatically trace
        this function with jax.jacobian to derive the exact quotient chain rule.
        """
        # Unpack the volume of distribution
        vd = args_tuple[args_unpack_dict['vd']]

        # JAX array slicing natively handles 1D (single timepoint) or 2D (timeseries)
        # y[..., 0] extracts the central compartment mass
        central_mass = y_out[..., 0]

        # Calculate the Observable Dependent Variable (Concentration)
        depvar_concentration = central_mass / vd

        return depvar_concentration

    @staticmethod
    def nondim_diffrax_ode(t, y, args_tuple):
        """
        Nondimensionalized JAX-compatible ODE function.
        t: dimensionless time τ
        y: [central_mass_nondim (κ), gut_mass_nondim (γ)]
        args_tuple: (beta,) where beta = cl / (vd * ka)
        """
        beta, = args_tuple  # The only parameter is the dimensionless beta
        kappa, gamma = y[0], y[1]

        d_kappa_d_tau = gamma - beta * kappa
        d_gamma_d_tau = -gamma

        return jnp.array([d_kappa_d_tau, d_gamma_d_tau])

    @staticmethod
    def nondim_to_concentration(
        kappa_trajectory, # The dimensionless central mass trajectory
        dimensional_params, # A tuple of the original (ka, cl, vd)
        dose_i #vector of doses for each subject
        ):
        """
        Converts the dimensionless central mass (κ) trajectory back to
        dimensional concentration.

        This happens *after* the ODE solve.
        """
        ka, cl, vd = dimensional_params

        # We need the initial dose D to get back to dimensional mass
        # Assuming D=1 here, but in a real model you'd pass D in.
        #Dose = 1.0

        # Convert dimensionless mass κ back to dimensional mass C
        dimensional_mass_C = kappa_trajectory * dose_i

        # Convert dimensional mass C to concentration
        concentration = dimensional_mass_C / vd

        return concentration

    @staticmethod
    def get_nondim_defs(dimensional_params: list):
        """
        Takes dimensional PyMC params and nondimensional initial conditions,
        and returns the recipe for the nondimensional model.
        """
        ka, cl, vd = dimensional_params


        nondim_param_formulas = {
            'beta_i': cl / (vd * ka)
        }

        # The function now returns the y0_nondim that was passed into it.
        return nondim_param_formulas

    @staticmethod
    def get_nondim_time(dimensional_params, dimensional_time ):

        ka, cl, vd = dimensional_params
        ka = ka.reshape((-1,1))
        tau = dimensional_time / ka

        return tau

    @staticmethod
    def get_hybrid_nondim_defs(dimensional_params: dict):
        """
        Returns the recipe for creating the dimensionless parameters
        needed for the hybrid ODE system.

        For the 1-cpt model, this is only beta.
        """
        ka, cl, vd = dimensional_params

        # The only NEW dimensionless parameter we need is beta.
        # The 'ka' parameter will be passed in directly from the dimensional set.
        hybrid_param_formulas = {
            'ka_hybrid':ka,
            'beta': cl / (vd * ka)
        }
        return hybrid_param_formulas

    @staticmethod
    def hybrid_nondim_diffrax_ode(t, y, args_tuple):
        """
        Partially non-dimensional JAX-compatible ODE function.
        Derivatives are with respect to dimensional time 't'.

        Args:
            t: dimensional time
            y: [central_mass_nondim (κ), gut_mass_nondim (γ)]
            args_tuple: (ka, beta) - A mix of dimensional and dimensionless params
        """
        # Unpack the required parameters
        ka, beta = args_tuple
        kappa, gamma = y[0], y[1]

        # The hybrid ODE system derived previously
        d_kappa_dt = ka * (gamma - beta * kappa)
        d_gamma_dt = -ka * gamma

        return jnp.array([d_kappa_dt, d_gamma_dt])

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics from one-compartment absorption model parameters.

        Args:
            args_tuple: A tuple containing (ka, cl, vd).
            args_unpack_dict: Dictionary mapping parameter names ('ka', 'cl', 'vd') to indices.

        Returns:
            A dictionary of summary statistics.
        """
        ka = args_tuple[args_unpack_dict['ka']]
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        ln_2 = jnp.log(2.0)

        ka_safe = jnp.maximum(ka, 1e-9)
        cl_safe = jnp.maximum(cl, 1e-9)
        vd_safe = jnp.maximum(vd, 1e-9)

        ke = cl_safe / vd_safe
        t_half_elim = ln_2 / jnp.maximum(ke, 1e-9)
        t_half_abs = ln_2 / ka_safe

        summary = {
            "ka": ka, # Direct parameter
            "ke": ke,
            "t_half_elim": t_half_elim,
            "t_half_abs": t_half_abs,
            "cl": cl, # Direct parameter
            "vd": vd  # Direct parameter
        }
        # --- Documentation for comparison ---
        # "ka": Absorption rate constant (1/time).
        #       - Comparison: Reflects the speed of drug absorption.
        # "ke": Elimination rate constant (1/time). (See OneCompartmentConc)
        # "t_half_elim": Elimination half-life (time). (See OneCompartmentConc)
        # "t_half_abs": Absorption half-life (time).
        #               - Comparison: Reflects how quickly the drug is absorbed. Can be
        #                             qualitatively compared to the time to maximum concentration (Tmax).
        # "cl": Clearance (volume/time). (See OneCompartmentConc)
        # "vd": Volume of distribution (volume). (See OneCompartmentConc)
        return summary


class OneCompartmentAbsorption2(PKBaseODE):
    """
    One-compartment model with first-order absorption (Gut -> Central).
    Parameterized by Ka, Elimination Rate Constant (Ke), Apparent Volume (Vd/F).

    Represents oral or other extravascular administration with first-order
    absorption and first-order elimination from a single compartment. This uses
    the elimination rate constant (Ke) directly.

    Key Model Assumptions:
        - First-order absorption process.
        - Single, well-stirred central compartment.
        - First-order elimination process (parameterized by Ke).
        - Instantaneous distribution within the compartment.
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        y[1]: Mass in Gut/Absorption Compartment (amount)
        Order: [Central, Gut]

    Parameters (*params for ode/mass_to_depvar):
        ka (float): First-order absorption rate constant (1/time).
        ke (float): First-order elimination rate constant (1/time). Note: Ke = CL/Vd.
        vd_f (float): Apparent volume of distribution (Vd/F) of the central compartment (volume).

    Units and Output:
        - Ensure consistency in units (e.g., hours, Liters, mg).
        - Typical units: ka(1/hr), ke(1/hr), vd_f(L).
        - ODE solver returns mass in compartments [Central, Gut] over time.
        - `calc_observable_dv` converts Central mass (y[0]) to concentration using Vd/F.
          Concentration = Mass / (Vd/F).

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - Dose `Dose` at t=0: `y0 = [0, Dose]`.
        - Multiple doses: Add `Dose` to Gut compartment mass (y[1]) at dose time.

    Common Derived Parameters:
        - Half-life (terminal): t1/2 = ln(2) / ke.
        - Apparent Clearance (CL/F): cl_f = ke * vd_f.
        - Area Under Curve (AUC): AUC_inf = Dose / cl_f = Dose / (ke * vd_f).

    Initial Conditions (y0 for ODE solver):
        Typically, for a single dose `Dose` at t=0: y0 = [0, Dose]

    Initial Parameter Estimates (for optimization):
        - ka: Related to Tmax. Guess ~1/Tmax.
        - ke: Estimate from terminal slope of ln(C) vs t: ke ≈ lambda_z.
        - vd_f: Estimate from NCA: Vd/F = (Dose / AUC_inf) / ke = CL/F / ke.

        Optimizer Bounds:
         - Lower Bounds: ka, ke, vd_f typically set > small positive value (e.g., 1e-9).
        - Upper Bounds: Less critical, but use plausible limits.
           - ka: Can be large (e.g., 10 or 100 1/hr), but usually < 50.
           - vd(/F): Highly variable, but unlikely to be thousands of L/kg. Can be informed by Vz/F from NCA. Start relatively large if unsure (e.g., 1000 L).
           - ke: Usually < 10 1/hr. Related to cl/vd bounds.

    Common Covariate Associations (Fixed Effects):
        - ke: As CL/Vd, influenced by factors affecting both (weight, organ function, age). Often modeled via CL and Vd covariates.
        - vd_f: Vd often related to weight, body composition, age. F affects apparent value.
        - ka: Formulation, food, GI conditions (transit time, pH), age.

    Parameterization of Random Effects (Mixed Effects):
        In population modeling, inter-individual variability (IIV) is estimated:
        - Concept: Assumes each subject's parameter value (P_i) varies around the
                   typical population value (P_pop), often modeled using a log-normal
                   distribution: P_i = P_pop * exp(eta_i), where eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: Ke (or CL/F), Vd/F, Ka often show IIV.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV).
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).


    When to Prefer This Model:
        1. Default Choice: Often the first model tried for extravascular data
           due to its relative simplicity.
        2. Post-Absorption Decline: The concentration-time profile (semi-log plot)
           shows a reasonably linear terminal phase (mono-exponential decline)
           after Cmax, suggesting distribution is rapid compared to elimination or
           that a peripheral compartment is negligible.
        3. Simplicity Preferred: When data is too sparse or variable to reliably
           support a more complex model (like a two-compartment model).
        4. Statistical Justification: Model selection criteria (AIC, BIC) do not
           significantly favor a more complex model, or a simpler model (e.g.,
           assuming instantaneous absorption if Tmax is very early) is clearly inadequate.

    Potential Fitting Difficulties:
        1. Estimating Ka: Can be difficult if absorption is very fast (ka >> ke),
           making the absorption phase poorly defined ("bolus-like" input). If
           absorption is very slow (ka << ke, "flip-flop" kinetics), the terminal
           slope reflects ka, not ke, potentially confounding estimates if not recognized.
        2. Confounding Ka and Ke/CL/Vd: Especially with sparse data around Cmax,
           it can be hard to separate the rates of input (ka) and disposition (ke or cl/vd).
        3. Apparent Parameters: Without IV data or known bioavailability (F), only
           apparent clearance (CL/F) and volume (Vd/F) can be estimated. Changes
           in F cannot be distinguished from changes in CL or Vd.
        4. Data Quality: Requires sufficient sampling during absorption, peak, and
           elimination phases for reliable parameter estimation.

    Advanced Fitting Strategies:
        1. NCA Guidance: Use Non-Compartmental Analysis (NCA) results robustly for
           initial estimates: lambda_z informs ke (or cl/vd), AUC informs cl/F,
           Tmax informs ka.
        2. Sequential Fitting (with IV data): If IV data is available, fit a
           one-compartment IV bolus model first to obtain reliable estimates (or priors)
           for CL and Vd. Then, fit the oral data using this model, fixing or using
           strong priors for CL and Vd, primarily estimating ka and potentially F.
        3. Fixing Ka: If absorption is known to be very rapid from formulation
           properties or previous studies, ka might be fixed to a large value.
        4. Population Modeling: In population PK (PopPK), relationships between F, CL,
           and Vd can sometimes be disentangled using data from multiple dose levels
           or studies, potentially leveraging covariate information.

    Potential Model Extensions:
        - Add compartments (Two-compartment absorption model).
        - Implement non-linear elimination (Michaelis-Menten).
        - Add transit compartments for absorption delay.
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `ka`: Faster absorption, earlier Tmax, potentially higher Cmax.
        - Increasing `ke`: Faster elimination rate, shorter t1/2, lower AUC (assuming fixed Vd/F), lower Cmax.
        - Increasing `vd_f`: Lower concentrations overall (C = Mass / (Vd/F)), lower Cmax, longer time to
            eliminate a given mass but t1/2 depends only on Ke in this param. Increases apparent
            CL (CL/F = ke * Vd/F) leading to lower AUC.


    """
    def __init__(self):
        self.ordered_str_params = ['ka', 'ke', 'vd']
        self.ode_output_names = ['central_mass', 'gut_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        ka = args_tuple[args_unpack_dict['ka']]
        ke = args_tuple[args_unpack_dict['ke']]
        central_mass, gut_mass = y[0], y[1]
        dCMdt = ka * gut_mass - ke * central_mass
        dGdt = -ka * gut_mass
        return jnp.array([dCMdt, dGdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict['vd']]
        return y_out[..., 0] / vd

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics. ke is a direct parameter.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('ka', 'ke', 'vd') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        ka = args_tuple[args_unpack_dict['ka']]
        ke = args_tuple[args_unpack_dict['ke']]
        vd = args_tuple[args_unpack_dict['vd']]
        ln_2 = jnp.log(2.0)

        ka_safe = jnp.maximum(ka, 1e-9)
        ke_safe = jnp.maximum(ke, 1e-9)

        cl_derived = ke_safe * vd
        t_half_elim = ln_2 / ke_safe
        t_half_abs = ln_2 / ka_safe

        summary = {
            "ka": ka, # Direct parameter
            "ke": ke, # Direct parameter
            "vd": vd, # Direct parameter
            "cl_derived": cl_derived,
            "t_half_elim": t_half_elim,
            "t_half_abs": t_half_abs
        }
        # --- Documentation for comparison ---
        # "ka": Absorption rate constant (1/time). (See OneCompartmentAbsorption)
        # "ke": Elimination rate constant (1/time). (See OneCompartmentConc)
        # "vd": Volume of distribution (volume). (See OneCompartmentConc)
        # "cl_derived": Derived clearance (volume/time), calculated as ke * vd.
        #               - Comparison: Should be comparable to NCA-derived total clearance.
        # "t_half_elim": Elimination half-life (time). (See OneCompartmentConc)
        # "t_half_abs": Absorption half-life (time). (See OneCompartmentAbsorption)
        return summary

class OneCompartmentBolus_CL(PKBaseODE):
    """
    One-compartment IV Bolus model. Parameterized by Clearance (CL) and Volume (Vd).

    Simplest model for IV bolus injection, assuming instantaneous distribution
    and first-order elimination. Forms the basis for many PK calculations.

    Key Model Assumptions:
        - Instantaneous administration and distribution (bolus input).
        - Single, well-stirred central compartment.
        - First-order elimination process (rate proportional to amount).
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        Order: [Central]

    Parameters (*params for ode/mass_to_depvar):
        cl (float): Clearance from the central compartment (volume/time).
        vd (float): Volume of distribution of the central compartment (volume).

    Units and Output:
        - Ensure consistency (e.g., hr, L, mg). Typical units: cl(L/hr), vd(L).
        - ODE solver returns mass in the Central compartment (y[0]) over time.
        - `mass_to_depvar` converts Central mass to concentration using Vd.
          Concentration = Mass / Vd.

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - For dose `Dose` at t=0: Set initial conditions `y0 = [Dose]`.
        - Multiple doses: At dose time, set/add `Dose` to Central compartment mass (y[0]).

    Common Derived Parameters:
        - Elimination rate constant: ke = cl / vd.
        - Half-life: t1/2 = ln(2) / ke = ln(2) * vd / cl.
        - Area Under Curve (AUC): AUC_inf = Dose / cl.
        - Initial Concentration (theoretical): C0 = Dose / vd.

    Initial Conditions (y0 for ODE solver):
        For a single IV bolus dose `Dose` at t=0: y0 = [Dose]

    Initial Parameter Estimates (for optimization):
        - cl: Estimate from NCA: CL = Dose / AUC_inf.
        - vd: Estimate from NCA: Vd = CL / lambda_z (this Vd is Vz). lambda_z is the slope of the
            terminal phase of the the ln(conc):time profile.
            Alternatively: Vd ≈ Dose / C0 (C0 defined in `Common Derived Parameters`).

        Optimizer Bounds:
         - Lower Bounds: cl, vd typically set > small positive value (e.g., 1e-9).
         - Upper Bounds: Plausible physiological limits (CL < blood flow, Vd < huge).

    Common Covariate Associations (Fixed Effects):
        - cl: Weight (allometry), renal/hepatic function, age, genetics.
        - vd: Weight (allometry), body composition, age.

    Parameterization of Random Effects (Mixed Effects):
        - Concept: P_i = P_pop * exp(eta_i), eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: CL and Vd typically show IIV.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV).
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).

    When to Prefer This Model:
        1. Rapid IV Administration: Applicable for IV bolus or very short infusions.
        2. Mono-exponential Decline: Concentration-time profile (semi-log plot)
           shows a single, linear decline phase, indicating negligible distribution
           effects or very rapid distribution compared to elimination.
        3. Simplicity/Data Sparsity: When data is insufficient to support a more
           complex multi-compartment model, or for initial characterization.
        4. Foundational Analysis: Often used as a building block or reference for
           understanding basic PK parameters (CL, Vd, half-life).

    Potential Fitting Difficulties:
        1. Model Mismatch: The primary difficulty arises if the *true* PK is
           multi-compartmental. Forcing a one-compartment fit to bi-exponential data
           will lead to poor model fit (systematic residuals) and biased parameter
           estimates (e.g., Vd estimate will be closer to Vz or Vdss, not V1; CL might
           also be biased depending on weighting).
        2. Estimating Vd from C0: Extrapolating back to C0 can be inaccurate if
           early samples are missing or if there's rapid initial distribution.
        3. Weighting Issues: Choice of data weighting can influence parameter
           estimates, especially if the concentration range is wide.

    Advanced Fitting Strategies:
        1. Strong NCA Guidance: NCA results (CL, Vd from terminal phase, lambda_z)
           are often very good initial estimates for this model if it's appropriate.
        2. Residual Analysis: Closely examine residual plots (predicted vs observed)
           for systematic trends. If trends indicate a distribution phase is missed,
           a multi-compartment model should be considered.
        3. Informing Multi-Compartment Models: The CL and Vd estimated here (often
           representing CL and Vz/Vdss) can provide starting points or bounds when
           developing a two-compartment model (where CL is the same, but Vd splits
           into V1 and V2).

    Potential Model Extensions:
        - Add peripheral compartments (Two-compartment bolus model).
        - Implement non-linear elimination (Michaelis-Menten).
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `cl`: Faster decline (shorter t1/2), lower AUC.
        - Increasing `vd`: Slower decline (longer t1/2), lower C0/initial concentrations, no change to AUC.


    """
    def __init__(self):
        self.ordered_str_params = ['cl', 'vd']
        self.ode_output_names = ['central_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        central_mass = y[0]
        dCMdt = -(cl / vd) * central_mass
        return jnp.array([dCMdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict['vd']]
        return y_out[..., 0] / vd

    @staticmethod
    def nondim_diffrax_ode(t, y, args_tuple):
        r"""
        Defines the nondimensionalized ODE for the model.
        For this model, dκ/dτ = -κ, where κ is the dimensionless mass
        and τ is the dimensionless time. No parameters are needed.

        Args:
            t: Nondimensional time (τ).
            y: Nondimensional state variables (κ).
            args_tuple: An empty tuple, as no parameters remain in the ODE.

        Derivation:
            1. Start with the dimensional ODE, defining the elimination rate constant $k_e = \frac{cl}{vd}$:
               $$ \frac{d(CM)}{dt} = -k_e \cdot CM $$
            2. Define dimensionless variables for mass ($\kappa$) and time ($\tau$). Mass is scaled by the initial dose ($D$), and time is scaled by the elimination rate constant ($k_e$):
               $$ \kappa = \frac{CM}{D} \quad \implies \quad CM = \kappa \cdot D $$
               $$ \tau = k_e \cdot t \quad \implies \quad t = \frac{\tau}{k_e} $$
            3. Use the chain rule to substitute the dimensionless variables into the derivative:
               $$ \frac{d(CM)}{dt} = \frac{d(\kappa \cdot D)}{d(\tau / k_e)} = D \cdot k_e \cdot \frac{d\kappa}{d\tau} $$
            4. Substitute the expressions from steps 2 and 3 back into the original ODE from step 1:
               $$ D \cdot k_e \cdot \frac{d\kappa}{d\tau} = -k_e \cdot (\kappa \cdot D) $$
            5. Simplify the equation by canceling the dimensional terms ($D$ and $k_e$) from both sides, which yields the final nondimensional ODE:
               $$ \frac{d\kappa}{d\tau} = -\kappa $$

        Returns:
            A JAX array of the derivatives of the nondimensional state variables.
        """
        kappa, = y
        d_kappa_d_tau = -kappa
        return jnp.array([d_kappa_d_tau])

    @staticmethod
    def nondim_to_concentration(kappa_trajectory, dimensional_params, dose_i):
        """
        Converts a nondimensional mass trajectory back to a dimensional concentration.

        Args:
            kappa_trajectory: The trajectory of the nondimensional mass (κ).
            dimensional_params: A list or tuple of dimensional parameters [cl, vd].
            dose_i: The initial dose administered.

        Returns:
            The dimensional concentration trajectory.
        """
        _cl, vd = dimensional_params
        dimensional_mass_C = kappa_trajectory * dose_i
        concentration = dimensional_mass_C / vd
        return concentration

    @staticmethod
    def get_nondim_defs(dimensional_params: list):
        """
        Returns the definitions for the nondimensional parameters. For this model's
        scaling, there are no remaining parameters in the nondimensional ODE.

        Args:
            dimensional_params: A list or tuple of dimensional parameters [cl, vd].

        Returns:
            An empty dictionary.
        """
        return {}

    @staticmethod
    def get_nondim_time(dimensional_params, dimensional_time):
        """
        Converts dimensional time to nondimensional time (τ).
        τ = ke * t = (cl / vd) * t

        Args:
            dimensional_params: A list or tuple of dimensional parameters [cl, vd].
            dimensional_time: The dimensional time vector.

        Returns:
            The nondimensional time vector (τ).
        """
        cl, vd = dimensional_params
        ke = cl / vd
        ke = ke.reshape((-1, 1))
        tau = dimensional_time * ke
        return tau

    @staticmethod
    def get_hybrid_nondim_defs(dimensional_params: dict):
        """
        Returns the definitions for hybrid nondimensional parameters, where only
        state variables are scaled, not time. The resulting ODE is dκ/dt = -ke * κ.

        Args:
            dimensional_params: A dictionary of dimensional parameters {'cl': ..., 'vd': ...}.

        Returns:
            A dictionary defining the hybrid parameter 'ke'.
        """
        cl = dimensional_params['cl']
        vd = dimensional_params['vd']
        hybrid_param_formulas = {'ke': cl / vd}
        return hybrid_param_formulas

    @staticmethod
    def hybrid_nondim_diffrax_ode(t, y, args_tuple):
        """
        Defines the hybrid nondimensional ODE, where time is dimensional.
        dκ/dt = -ke * κ

        Args:
            t: Dimensional time.
            y: Nondimensional state variables (κ).
            args_tuple: A tuple containing the hybrid parameter 'ke'.

        Returns:
            A JAX array of the derivatives of the nondimensional state variables.
        """
        ke, = args_tuple
        kappa, = y
        d_kappa_dt = -ke * kappa
        return jnp.array([d_kappa_dt])

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics. Same as OneCompartmentConc.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('cl', 'vd') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        ln_2 = jnp.log(2.0)
        cl_safe = jnp.maximum(cl, 1e-9)
        vd_safe = jnp.maximum(vd, 1e-9)

        ke = cl_safe / vd_safe
        t_half_elim = ln_2 / jnp.maximum(ke, 1e-9)

        summary = {
            "ke": ke,
            "t_half_elim": t_half_elim,
            "cl": cl,
            "vd": vd
        }
        # Doc same as OneCompartmentConc
        return summary

class OneCompartmentBolus_Ke(PKBaseODE):
    """
    One-compartment IV Bolus model. Parameterized by Elimination Rate Constant (Ke) and Volume (Vd).

    Alternative parameterization for IV bolus, assuming instantaneous distribution
    and first-order elimination defined by Ke.

    Key Model Assumptions:
        - Instantaneous administration and distribution (bolus input).
        - Single, well-stirred central compartment.
        - First-order elimination process (parameterized by Ke).
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        Order: [Central]

    Parameters (*params for ode/mass_to_depvar):
        ke (float): First-order elimination rate constant (1/time). Note: Ke = CL/Vd.
        vd (float): Volume of distribution of the central compartment (volume).

    Units and Output:
        - Ensure consistency (e.g., hr, L, mg). Typical units: ke(1/hr), vd(L).
        - ODE solver returns mass in the Central compartment (y[0]) over time.
        - `mass_to_depvar` converts Central mass to concentration using Vd.
          Concentration = Mass / Vd.

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - Dose `Dose` at t=0: `y0 = [Dose]`.
        - Multiple doses: Set/add `Dose` to Central compartment mass (y[0]) at dose time.

    Common Derived Parameters:
        - Half-life: t1/2 = ln(2) / ke.
        - Clearance: cl = ke * vd.
        - Area Under Curve (AUC): AUC_inf = Dose / cl = Dose / (ke * vd).
        - Initial Concentration (theoretical): C0 = Dose / vd.

    Initial Conditions (y0 for ODE solver):
        For a single IV bolus dose `Dose` at t=0: y0 = [Dose]

    Initial Parameter Estimates (for optimization):
        - ke: Estimate from terminal slope of log(C) vs t: ke ≈ lambda_z.
        - vd: Estimate from NCA: Vd = (Dose / AUC_inf) / ke. Or Vd ≈ Dose / C0 (extrapolated).

    Optimizer Bounds:
        - Lower Bounds: ke, vd typically set > small positive value (e.g., 1e-9).
        - Upper Bounds: Use plausible physiological limits.
           - cl: Should not exceed cardiac output / relevant organ blood flow (e.g., < 100-200 L/hr for human).
           - vd: Highly variable. Informed by Vz from NCA. Start large if unsure (e.g., 1000 L).
           - ke: Usually < 10 1/hr. Related to cl/vd bounds.

    Common Covariate Associations (Fixed Effects):
        - ke: As CL/Vd, influenced by factors affecting both (weight, organ function, age).
            Often modeled via CL and Vd covariates.
        - vd: Weight (allometry), body composition, age.

    Parameterization of Random Effects (Mixed Effects):
        In population modeling, inter-individual variability (IIV) is estimated:
        - Concept: P_i = P_pop * exp(eta_i), eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: Ke (or CL) and Vd typically show IIV.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV).
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).


    When to Prefer This Model:
        1. Rapid IV Administration: Applicable for IV bolus or very short infusions.
        2. Mono-exponential Decline: Concentration-time profile (semi-log plot)
           shows a single, linear decline phase, indicating negligible distribution
           effects or very rapid distribution compared to elimination.
        3. Simplicity/Data Sparsity: When data is insufficient to support a more
           complex multi-compartment model, or for initial characterization.
        4. Foundational Analysis: Often used as a building block or reference for
           understanding basic PK parameters (CL, Vd, half-life).

    Potential Fitting Difficulties:
        1. Model Mismatch: The primary difficulty arises if the *true* PK is
           multi-compartmental. Forcing a one-compartment fit to bi-exponential data
           will lead to poor model fit (systematic residuals) and biased parameter
           estimates (e.g., Vd estimate will be closer to Vz or Vdss, not V1; CL might
           also be biased depending on weighting).
        2. Estimating Vd from C0: Extrapolating back to C0 can be inaccurate if
           early samples are missing or if there's rapid initial distribution.
        3. Weighting Issues: Choice of data weighting can influence parameter
           estimates, especially if the concentration range is wide.

    Advanced Fitting Strategies:
        1. Strong NCA Guidance: NCA results (CL, Vd from terminal phase, lambda_z)
           are often very good initial estimates for this model if it's appropriate.
        2. Residual Analysis: Closely examine residual plots (predicted vs observed)
           for systematic trends. If trends indicate a distribution phase is missed,
           a multi-compartment model should be considered.
        3. Informing Multi-Compartment Models: The CL and Vd estimated here (often
           representing CL and Vz/Vdss) can provide starting points or bounds when
           developing a two-compartment model (where CL is the same, but Vd splits
           into V1 and V2).

    Potential Model Extensions:
        - Add peripheral compartments (Two-compartment bolus model).
        - Implement non-linear elimination (Michaelis-Menten).
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `ke`: Faster decline (shorter t1/2), lower AUC (assuming fixed Vd).
        - Increasing `vd`: Lower C0/initial concentrations, no change to t1/2 (fixed Ke), lower AUC (as CL = Ke*Vd increases).


    """
    def __init__(self):
        self.ordered_str_params = ['ke', 'vd']
        self.ode_output_names = ['central_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        ke = args_tuple[args_unpack_dict['ke']]
        central_mass = y[0]
        dCMdt = -ke * central_mass
        return jnp.array([dCMdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict['vd']]
        return y_out[..., 0] / vd

    @staticmethod
    def nondim_diffrax_ode(t, y, args_tuple):
        r"""
        Defines the nondimensionalized ODE for the model.
        For this model, dκ/dτ = -κ, where κ is the dimensionless mass
        and τ is the dimensionless time. No parameters are needed.

        Derivation:
            1. Start with the dimensional ODE:
               $$ \frac{d(CM)}{dt} = -k_e \cdot CM $$
            2. Define dimensionless variables for mass ($\kappa$) and time ($\tau$):
               $$ \kappa = \frac{CM}{Dose} \quad \text{and} \quad \tau = k_e \cdot t $$
            3. Substitute the dimensionless variables into the ODE using the chain rule:
               $$ \frac{d(\kappa \cdot Dose)}{d(\tau / k_e)} = -k_e \cdot (\kappa \cdot Dose) $$
               $$ Dose \cdot k_e \cdot \frac{d\kappa}{d\tau} = -k_e \cdot \kappa \cdot Dose $$
            4. Simplify to get the final nondimensional ODE:
               $$ \frac{d\kappa}{d\tau} = -\kappa $$
        """
        kappa, = y
        d_kappa_d_tau = -kappa
        return jnp.array([d_kappa_d_tau])

    @staticmethod
    def nondim_to_concentration(kappa_trajectory, dimensional_params, dose_i):
        """
        Converts a nondimensional mass trajectory back to a dimensional concentration.
        """
        _ke, vd = dimensional_params
        dimensional_mass_C = kappa_trajectory * dose_i
        concentration = dimensional_mass_C / vd
        return concentration

    @staticmethod
    def get_nondim_defs(dimensional_params: list):
        """
        Returns definitions for nondimensional parameters. None are needed for this model.
        """
        return {}

    @staticmethod
    def get_nondim_time(dimensional_params, dimensional_time):
        """
        Converts dimensional time to nondimensional time (τ = ke * t).
        """
        ke, _vd = dimensional_params
        ke = ke.reshape((-1, 1))
        tau = dimensional_time * ke
        return tau

    @staticmethod
    def get_hybrid_nondim_defs(dimensional_params: dict):
        """
        Returns definitions for hybrid nondimensional parameters (dκ/dt = -ke * κ).
        """
        ke = dimensional_params['ke']
        hybrid_param_formulas = {'ke': ke}
        return hybrid_param_formulas

    @staticmethod
    def hybrid_nondim_diffrax_ode(t, y, args_tuple):
        """
        Defines the hybrid nondimensional ODE, where time is dimensional.
        """
        ke, = args_tuple
        kappa, = y
        d_kappa_dt = -ke * kappa
        return jnp.array([d_kappa_dt])

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics. ke is a direct parameter.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('ke', 'vd') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        ke = args_tuple[args_unpack_dict['ke']]
        vd = args_tuple[args_unpack_dict['vd']]
        ln_2 = jnp.log(2.0)
        ke_safe = jnp.maximum(ke, 1e-9)

        cl_derived = ke_safe * vd
        t_half_elim = ln_2 / ke_safe

        summary = {
            "ke": ke,
            "vd": vd,
            "cl_derived": cl_derived,
            "t_half_elim": t_half_elim
        }
        # Doc similar to OneCompartmentAbsorption2 (without absorption parts)
        return summary

class TwoCompartmentBolus(PKBaseODE):
    """
    Two-compartment IV Bolus model (Central, Peripheral).
    Parameterized by Clearance (cl), Volume Central (v1),
    Inter-compartmental Clearance (q), Volume Peripheral (v2).

    Models drug distribution between central and peripheral compartments following
    an IV bolus, with first-order elimination from the central compartment.

    Key Model Assumptions:
        - Instantaneous administration and distribution into V1 (bolus input).
        - Two well-stirred compartments (Central, Peripheral).
        - First-order transfer between compartments (governed by Q, V1, V2).
        - First-order elimination from the central compartment (governed by CL, V1).
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        y[1]: Mass in Peripheral Compartment (amount)
        Order: [Central, Peripheral]

    Parameters (*params for ode/mass_to_depvar):
        cl (float): Clearance from central compartment (volume/time).
        v1 (float): Central volume (volume).
        q (float): Inter-compartmental clearance (volume/time).
        v2 (float): Peripheral volume (volume).

    Units and Output:
        - Ensure consistency (e.g., hr, L, mg). Typical units: cl, q (L/hr); v1, v2 (L).
        - ODE solver returns mass in compartments [Central, Peripheral] over time.
        - `mass_to_depvar` converts Central mass (y[0]) to concentration using V1.
          Concentration = Mass / V1.

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - Dose `Dose` at t=0: `y0 = [Dose, 0]`.
        - Multiple doses: Set/add `Dose` to Central compartment mass (y[0]) at dose time.

    Common Derived Parameters:
        - Micro-constants: k10=cl/v1, k12=q/v1, k21=q/v2.
        - Hybrid rate constants (alpha, beta): Derived from micro-constants, define the
                                             bi-exponential decline. alpha > beta.
        - Terminal half-life: t1/2,beta = ln(2) / beta (beta ≈ lambda_z).
        - Volume of distribution at steady state: Vdss = v1 + v2.
        - Area Under Curve (AUC): AUC_inf = Dose / cl.

    Initial Conditions (y0 for ODE solver):
        For a single IV bolus dose `Dose` at t=0: y0 = [Dose, 0]

    Initial Parameter Estimates (for optimization):
        - cl: Estimate from NCA: CL = Dose / AUC_inf.
        - v1: Often estimated initially from Vd ≈ Dose / C0 (from C(t) extrapolation),
              but V1 is typically smaller than Vd from NCA (Vdss or Vz). Start with
              a value smaller than Vdss (e.g., 1/3 to 1/2 Vdss), or based on physiology
              (e.g., plasma volume). Check literature. Challenging. Smaller than Vdss/Vz.
              Use Dose / C0 cautiously.
        - q: Distribution speed. Start similar to CL or based on visual inspection/literature.
        - v2: Related to Vdss (Vd at steady state = V1 + V2). (1) Use NCA Vdss = Dose*AUMC/AUC^2,
            (2) plug Vdss into: V2 ≈ Vdss - V1_guess.

        Optimizer Bounds:
         - Lower Bounds: cl, v1, q, v2 typically set > small positive value (e.g., 1e-9).
        - Upper Bounds: Use plausible limits.
           - cl: < Cardiac output / organ blood flow (e.g., < 100-200 L/hr).
           - v1: Typically > plasma volume but < Vz. Maybe < 500 L.
           - q: Highly variable, can exceed CL. Maybe < 500 L/hr.
           - v2: Can be large. Maybe < 2000 L. Informed by Vdss/Vz.

    Common Covariate Associations (Fixed Effects):
        - cl: Weight (allometry), renal/hepatic function, age, genetics.
        - v1, v2: Weight (allometry), body composition, age.
        - q: Less common, potentially cardiac output or weight.

    Parameterization of Random Effects (Mixed Effects):
        - Concept: P_i = P_pop * exp(eta_i), eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: CL and V1 often show IIV. Q and V2 variability may also exist.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV) for CL, V1. Maybe lower for Q, V2.
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).


    When to Prefer This Model:
        1. Bi-exponential Decline: IV bolus data clearly shows a bi-exponential
           decline on a semi-log plot (distinct distribution phase followed by a
           terminal elimination phase).
        2. Physiological Rationale: Drug properties (lipophilicity, tissue binding)
           or known physiology suggest significant, non-instantaneous distribution
           into a peripheral compartment is likely.
        3. Poor 1-Cpt Fit: A one-compartment bolus model fails to capture the initial,
           steeper decline phase, leading to systematic prediction errors.
        4. Statistical Support: Model selection criteria (AIC, BIC, LRT) significantly
           favor this model over the one-compartment alternative.
        5. Not Absorption Route: Clearly preferred over absorption models when the
           route of administration is IV bolus (or a very short infusion).

    Potential Fitting Difficulties:
        1. Identifiability: Requires rich data, especially early after the bolus,
           to clearly define the distribution phase and separate V1, Q, and V2.
           Sparse early data makes these parameters hard to estimate precisely.
        2. Parameter Correlation: High correlation between V1, V2, and Q is very
           common, affecting optimization stability and estimate precision.
        3. Initial Estimates: Getting good starting values for V1, V2, Q can be
           less intuitive than for CL; poor guesses can lead to convergence failure
           or local minima.
        4. Local Minima: The complex interplay between parameters increases the risk
           of the optimizer settling in a local minimum.
        5. Over-parameterization: If the data lacks a clear distribution phase (true
           PK closer to 1-Cpt), fitting this model might yield unstable estimates
           (e.g., very large Q, very small V2, parameters hitting bounds).

    Advanced Fitting Strategies:
        1. Robust NCA Guidance: Use NCA extensively for initial guesses: CL from
           Dose/AUC; use Vdss (= V1+V2) from Dose*AUMC/AUC^2 and Vz (= CL/lambda_z)
           to inform the scale of volumes; use lambda_z itself. Note that V1 is typically
           less than Vz or Vdss.
        2. Graphical "Peeling": Method of residuals (feathering/peeling) on semi-log
           plots can provide rough initial estimates for the two exponential rates
           and intercepts, which can be converted to micro-constants (k10, k12, k21)
           and then to CL, V1, Q, V2 to start the optimization.
        3. Fixing Parameters: If CL is known very reliably from NCA or other studies,
           fixing it might help stabilize the estimation of V1, Q, V2. Similarly, if
           V1 (initial dilution volume) is expected to be close to plasma volume,
           it could potentially be fixed or constrained.
        4. Sequential Fitting Approaches: While less common for bolus, one could
           theoretically analyze the terminal phase first to inform CL and Vz, then
           use this information when fitting the full curve.
        5. Population Modeling: Greatly enhances the ability to estimate all parameters,
           especially the correlated distribution parameters, by leveraging data from
           multiple individuals.

    Potential Model Extensions:
        - Add more compartments (Three-compartment model).
        - Implement non-linear elimination (Michaelis-Menten) or distribution.
        - Model Target-Mediated Drug Disposition (TMDD) if applicable.
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `cl`: Faster terminal decline (beta), lower AUC. Little effect on initial distribution phase (alpha).
        - Increasing `v1`: Lower initial concentration (C0), may slightly slow initial decline, complex effect on terminal phase.
        - Increasing `q`: Faster distribution phase (larger alpha), faster transfer between compartments.
            Terminal phase (beta) may become faster or slower depending on relative rates. Lower initial peak.
        - Increasing `v2`: Slower distribution (smaller alpha), slower terminal phase (smaller beta, longer t1/2,beta), larger Vdss.
            Less impact on initial concentration.


    """
    def __init__(self):
        self.ordered_str_params = ['cl', 'v1', 'q', 'v2']
        self.ode_output_names = ['central_mass', 'peripheral_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        cl = args_tuple[args_unpack_dict['cl']]
        v1 = args_tuple[args_unpack_dict['v1']]
        q = args_tuple[args_unpack_dict['q']]
        v2 = args_tuple[args_unpack_dict['v2']]
        central_mass, peripheral_mass = y[0], y[1]

        k10 = cl / v1
        k12 = q / v1
        k21 = q / v2

        dCMdt = k21 * peripheral_mass - k12 * central_mass - k10 * central_mass
        dPMdt = k12 * central_mass - k21 * peripheral_mass
        return jnp.array([dCMdt, dPMdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        v1 = args_tuple[args_unpack_dict['v1']]
        return y_out[..., 0] / v1

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics from two-compartment bolus model parameters.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('cl', 'v1', 'q', 'v2') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        cl = args_tuple[args_unpack_dict['cl']]
        v1 = args_tuple[args_unpack_dict['v1']]
        q = args_tuple[args_unpack_dict['q']]
        v2 = args_tuple[args_unpack_dict['v2']]
        ln_2 = jnp.log(2.0)

        v1_safe = jnp.maximum(v1, 1e-9)
        v2_safe = jnp.maximum(v2, 1e-9)

        k10 = cl / v1_safe
        k12 = q / v1_safe
        k21 = q / v2_safe

        Vd_sum_equals_Vss = v1 + v2

        sum_k = k10 + k12 + k21
        prod_k10_k21 = k10 * k21

        discriminant = sum_k**2 - 4 * prod_k10_k21
        sqrt_discriminant = jnp.sqrt(jnp.maximum(0.0, discriminant))

        alpha = 0.5 * (sum_k + sqrt_discriminant)
        beta = 0.5 * (sum_k - sqrt_discriminant)

        alpha_safe = jnp.maximum(alpha, 1e-9)
        beta_safe = jnp.maximum(beta, 1e-9)

        t_half_alpha = ln_2 / alpha_safe
        t_half_beta = ln_2 / beta_safe

        summary = {
            "cl": cl, "v1": v1, "q": q, "v2": v2,
            "Vss": Vd_sum_equals_Vss,
            "k10": k10, "k12": k12, "k21": k21,
            "alpha": alpha, "beta": beta,
            "t_half_alpha": t_half_alpha,
            "t_half_beta": t_half_beta
        }
        return summary
        # --- Documentation for comparison ---
        # "Vss": Volume of distribution at steady state (v1 + v2).
        #        - Comparison: This is a key parameter. It should be comparable to Vss
        #                      estimated by NCA if the model and NCA are appropriate.
        #                      As you noted, expect it to be on the same order of magnitude.
        #                      It might differ from a Vd from a one-compartment model fit
        #                      to the same data, especially if the one-compartment model
        #                      was a poor fit.
        # "k10", "k12", "k21": Micro-rate constants (1/time).
        #                      - Comparison: Fundamental model parameters describing drug disposition.
        # "alpha", "beta": Hybrid rate constants (1/time) where alpha > beta.
        #                  Alpha governs the initial rapid distribution phase, beta governs
        #                  the terminal elimination phase.
        #                  - Comparison: Beta can be compared to the terminal elimination
        #                                rate constant from NCA (lambda_z).
        # "t_half_alpha": Distribution half-life (time).
        #                 - Comparison: Reflects the speed of drug distribution between central
        #                               and peripheral compartments.
        # "t_half_beta": Terminal elimination half-life (time).
        #                - Comparison: This is often the clinically reported half-life and
        #                              should be comparable to the half-life estimated from NCA.
        return summary

class TwoCompartmentAbsorption(PKBaseODE):
    """
    Two-compartment model with first-order absorption (Gut -> Central -> Peripheral).
    Parameterized by Absorption Rate Const (ka), Clearance (cl), Volume Central (v1),
    Inter-compartmental Clearance (q), Volume Peripheral (v2).

    Models extravascular administration with absorption, distribution between central
    and peripheral compartments, and elimination from central.

    Key Model Assumptions:
        - First-order absorption process.
        - Two well-stirred compartments (Central, Peripheral) plus absorption site.
        - First-order transfer between compartments (Q/F, V1/F, V2/F).
        - First-order elimination from central compartment (CL/F, V1/F).
        - Instantaneous distribution within each compartment.
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        y[1]: Mass in Peripheral Compartment (amount)
        y[2]: Mass in Gut/Absorption Compartment (amount)
        Order: [Central, Peripheral, Gut]

    Parameters (*params for ode/mass_to_depvar):
        ka (float): First-order absorption rate constant (1/time).
        cl_f (float): Apparent clearance (CL/F) from central compartment (volume/time).
        v1_f (float): Apparent central volume (V1/F) (volume).
        q_f (float): Apparent inter-compartmental clearance (Q/F) (volume/time).
        v2_f (float): Apparent peripheral volume (V2/F) (volume).
        Note: Apparent parameters due to unknown bioavailability F.

    Units and Output:
        - Ensure consistency (e.g., hr, L, mg). Typical units: ka(1/hr); cl_f, q_f (L/hr); v1_f, v2_f (L).
        - ODE solver returns mass in compartments [Central, Peripheral, Gut] over time.
        - `mass_to_depvar` converts Central mass (y[0]) to concentration using V1/F.
          Concentration = Mass / (V1/F).

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - Dose `Dose` at t=0: `y0 = [0, 0, Dose]`.
        - Multiple doses: Add `Dose` to Gut compartment mass (y[2]) at dose time.

    Common Derived Parameters:
        - Micro-constants (apparent): k10=cl_f/v1_f, k12=q_f/v1_f, k21=q_f/v2_f.
        - Hybrid rate constants (alpha, beta) and terminal half-life (t1/2,beta = ln(2)/beta).
        - Apparent volume at steady state: Vdss/F = v1_f + v2_f.
        - Area Under Curve (AUC): AUC_inf = Dose / cl_f = (F * Dose) / CL.

    Initial Conditions (y0 for ODE solver):
        Typically, for a single dose `Dose` at t=0: y0 = [0, 0, Dose]

    Initial Parameter Estimates (for optimization):
        - ka: Related to Tmax. Guess ~1/Tmax.
        - cl_f: Estimate from NCA: CL/F = Dose / AUC_inf.
        - v1_f: Often smaller than total Vd. Start with a plausible physiological volume
            (e.g., plasma volume ~3-5L for humans) or a fraction of the total Vd estimate.
            Literature for similar drugs is helpful. Note that: Vdss/F = V1/F + V2/F.
        - q_f: Distribution speed. Start similar to cl_f or based on literature/shape.
        - v2_f: Related to the extent of distribution. Estimate total Vdss/F or Vz/F
              from NCA (e.g., Vz/F = (CL/F, Vdss = Cl/F * MRT) / lambda_z). Initial guess:
              V2/F ≈ (Vz/F OR Vdss/F) - V1/F (ensure V1/F < Vz/F).

        Optimizer Bounds:
         - Lower Bounds: ka, cl_f, v1_f, q_f, v2_f typically set > small positive value (e.g., 1e-9).
         - - Upper Bounds: Use plausible limits.
           - ka: Typically < 50 1/hr.
           - cl(/F): < Cardiac output / organ blood flow (e.g., < 100-200 L/hr).
           - v1(/F): Typically larger than plasma volume but smaller than Vz/F. Maybe < 500 L.
           - q(/F): Highly variable, can exceed CL. Maybe < 500 L/hr.
           - v2(/F): Can be large, especially for lipophilic drugs. Maybe < 2000 L.
           Bounds often informed by NCA Vz/F and Vdss/F.

    Common Covariate Associations (Fixed Effects):
        - cl_f: CL often related to weight (allometry), renal/hepatic function, age, genetics. F affects apparent value.
        - v1_f, v2_f: V1, V2 often related to weight (allometry), body composition, age. F affects apparent value.
        - q_f: Q less commonly linked, potentially cardiac output or weight. F affects apparent value.
        - ka: Formulation, food, GI factors, age.

    Parameterization of Random Effects (Mixed Effects):
        In population modeling, inter-individual variability (IIV) is estimated:
        - Concept: P_i = P_pop * exp(eta_i), eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: CL/F, V1/F, Ka often show IIV. V2/F and Q/F variability also possible.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV) for CL/F, V1/F, Ka. Maybe lower for Q/F, V2/F.
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).


    When to Prefer This Model:
        1. Bi-exponential Decline Post-Absorption: The concentration-time data
           (semi-log plot) clearly shows a bi-exponential decline after Cmax (steeper
           initial decline followed by shallower terminal phase), suggesting significant
           distribution kinetics not captured by a 1-Cpt model.
        2. Physiological Plausibility: The drug is known or expected to distribute
           significantly and non-instantaneously into tissues (e.g., lipophilic drugs,
           high tissue binding).
        3. Poor 1-Cpt Fit: A one-compartment absorption model provides a demonstrably poor
           fit, showing systematic deviations in residuals or visual predictive checks,
           especially during the post-peak phase.
        4. Statistical Improvement: Model selection criteria (AIC, BIC, LRT) favor
           this model over a one-compartment alternative, indicating the improved fit
           justifies the added complexity.
        5. IV Data Comparison: If corresponding IV data clearly requires a two-compartment
           model, it's highly likely the oral data will also benefit from modeling
           the same distribution process.

    Potential Fitting Difficulties:
        1. Identifiability: With potentially five parameters (plus F) estimated, needs
           rich data, especially around Cmax and during the distribution phase. Sparse
           data can make unique estimation hard.
        2. Parameter Correlation: High correlation is common between distribution parameters
           (v1, v2, q) and potentially with ka or cl/F, impacting estimate precision and
           optimization stability.
        3. Local Minima: Increased risk during optimization; good initial estimates and
           possibly multiple runs are important.
        4. Estimating Ka: Subject to issues if absorption is very fast (approaching bolus)
           or very slow (flip-flop kinetics).
        5. Distinguishing Distribution: Separating V1/F, V2/F, and Q/F requires good data
           post-Cmax; late sampling hinders this.
        6. Over-parameterization Risk: Applying this model to data adequately described
           by 1-Cpt can lead to unstable/unreliable estimates.

    Advanced Fitting Strategies:
        1. Strong NCA Guidance: Use NCA results (CL/F, Vz/F, Vdss/F, lambda_z, Tmax) to
           inform initial guesses for all parameters, recognizing the relationships
           (e.g., Vz/F > V1/F).
        2. Sequential Fitting (with IV data): Fit IV data first using a two-compartment
           bolus model to get CL, V1, Q, V2. Use these as fixed values or strong priors
           when fitting oral data to estimate ka and F (or ka if F is assumed/fixed).
        3. Fixing Parameters: If certain parameters are known reliably (e.g., F from a
           separate study, or distribution is very fast suggesting fixing Q to a large value),
           fixing them can stabilize the estimation of others.
        4. Population Modeling: Analyzing data from multiple individuals/dose levels together
           can significantly improve the identifiability and precision of all parameters,
           especially the distribution-related ones. Allows estimation of inter-individual
           variability and potential estimation of F.

    Potential Model Extensions:
        - Add more compartments (Three-compartment absorption model).
        - Implement non-linear elimination (MM) or distribution/absorption.
        - Add transit compartments for absorption delay.
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `ka`: Faster absorption, earlier Tmax, potentially higher Cmax.
        - Increasing `cl_f`: Lower AUC, faster terminal decline, potentially lower Cmax.
        - Increasing `v1_f`: Lower initial concentrations post-absorption, complex effects on profile shape.
        - Increasing `q_f`: Faster distribution phase, potentially lower peak concentration (Cmax).
        - Increasing `v2_f`: Slower distribution, slower terminal decline (longer t1/2,beta), larger Vdss/F.


    """
    def __init__(self):
        self.ordered_str_params = ['ka', 'cl', 'v1', 'q', 'v2']
        self.ode_output_names = ['central_mass', 'peripheral_mass', 'gut_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        ka = args_tuple[args_unpack_dict['ka']]
        cl = args_tuple[args_unpack_dict['cl']]
        v1 = args_tuple[args_unpack_dict['v1']]
        q = args_tuple[args_unpack_dict['q']]
        v2 = args_tuple[args_unpack_dict['v2']]
        central_mass, peripheral_mass, gut_mass = y[0], y[1], y[2]

        k10 = cl / v1
        k12 = q / v1
        k21 = q / v2

        dCMdt = ka * gut_mass + k21 * peripheral_mass - k12 * central_mass - k10 * central_mass
        dPMdt = k12 * central_mass - k21 * peripheral_mass
        dGdt = -ka * gut_mass
        return jnp.array([dCMdt, dPMdt, dGdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        v1 = args_tuple[args_unpack_dict['v1']]
        return y_out[..., 0] / v1

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics from two-compartment absorption model parameters.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('ka', 'cl', 'v1', 'q', 'v2') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        ka = args_tuple[args_unpack_dict['ka']]
        cl = args_tuple[args_unpack_dict['cl']]
        v1 = args_tuple[args_unpack_dict['v1']]
        q = args_tuple[args_unpack_dict['q']]
        v2 = args_tuple[args_unpack_dict['v2']]
        ln_2 = jnp.log(2.0)

        ka_safe = jnp.maximum(ka, 1e-9)
        v1_safe = jnp.maximum(v1, 1e-9)
        v2_safe = jnp.maximum(v2, 1e-9)

        k10 = cl / v1_safe
        k12 = q / v1_safe
        k21 = q / v2_safe

        Vd_sum_equals_Vss = v1 + v2

        sum_k = k10 + k12 + k21
        prod_k10_k21 = k10 * k21
        discriminant = sum_k**2 - 4 * prod_k10_k21
        sqrt_discriminant = jnp.sqrt(jnp.maximum(0.0, discriminant))

        alpha = 0.5 * (sum_k + sqrt_discriminant)
        beta = 0.5 * (sum_k - sqrt_discriminant)

        alpha_safe = jnp.maximum(alpha, 1e-9)
        beta_safe = jnp.maximum(beta, 1e-9)

        t_half_alpha = ln_2 / alpha_safe
        t_half_beta = ln_2 / beta_safe
        t_half_abs = ln_2 / ka_safe

        summary = {
            "ka": ka, "cl": cl, "v1": v1, "q": q, "v2": v2,
            "Vss": Vd_sum_equals_Vss,
            "k10": k10, "k12": k12, "k21": k21,
            "alpha": alpha, "beta": beta,
            "t_half_alpha": t_half_alpha,
            "t_half_beta": t_half_beta,
            "t_half_abs": t_half_abs
        }
        return summary
        # Doc same as TwoCompartmentBolus, plus:
        # "t_half_abs": Absorption half-life (time). (See OneCompartmentAbsorption)
        return summary

class OneCompartmentInfusion(PKBaseODE):
    """
    One-compartment model with zero-order infusion.
    Parameterized by Infusion Rate (R0), Clearance (cl), Volume (vd).

    Models drug administration via constant rate infusion into a single
    compartment with first-order elimination.

    Key Model Assumptions:
        - Constant, zero-order infusion rate (R0) during infusion period.
        - Single, well-stirred central compartment.
        - First-order elimination process (rate proportional to amount).
        - Instantaneous distribution within the compartment.
        - Constant parameters over time and concentration range.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        Order: [Central]

    Parameters (*params for ode/mass_to_depvar):
        R0 (float): Zero-order infusion rate (amount/time). (Often fixed).
        cl (float): Clearance from the central compartment (volume/time).
        vd (float): Volume of distribution of the central compartment (volume).

    Units and Output:
        - Ensure consistency (e.g., hr, L, mg). Typical units: R0(mg/hr), cl(L/hr), vd(L).
        - ODE solver returns mass in Central compartment (y[0]) over time.
        - `mass_to_depvar` converts Central mass to concentration using Vd.
          Concentration = Mass / Vd.

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - Requires logic to set the `R0` parameter to the infusion rate during the
          infusion period and set `R0 = 0` after the infusion stops (t > Tinf).

    Common Derived Parameters:
        - Elimination rate constant: ke = cl / vd.
        - Half-life: t1/2 = ln(2) / ke = ln(2) * vd / cl.
        - Steady-state concentration (if Tinf >> t1/2): Css = R0 / cl.
        - Time to reach fraction (e.g., 90%) of Css: Approx 3.3 * t1/2.

    Initial Conditions (y0 for ODE solver):
        Typically, if starting at t=0 with the infusion: y0 = [0]

    Initial Parameter Estimates (for optimization):
        - R0: Usually known/fixed.
        - cl: Estimate from Css if reached: CL = R0 / Css. Else use NCA post-infusion.
        - vd: Estimate from post-infusion lambda_z: Vd = CL / lambda_z.

        Optimizer Bounds (if estimating CL, Vd):
         - Lower Bounds: cl, vd typically set > small positive value (e.g., 1e-9).
         - Upper Bounds: Plausible physiological limits (CL < blood flow, Vd < huge).

    Common Covariate Associations (Fixed Effects):
        - cl: Weight (allometry), renal/hepatic function, age, genetics.
        - vd: Weight (allometry), body composition, age.

    Parameterization of Random Effects (Mixed Effects):
        - Concept: P_i = P_pop * exp(eta_i), eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: CL and Vd typically show IIV.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV).
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).

    When to Prefer This Model:
        1. Infusion Administration: Directly applicable for constant-rate IV infusion.
        2. Mono-exponential Post-Infusion Decline: Concentration decline after
           stopping the infusion is mono-exponential (linear on semi-log plot).
        3. Data Limitations: When data is insufficient (e.g., sparse sampling during
           or after infusion) to support a multi-compartment structure.
        4. Simplicity: As a simpler alternative to multi-compartment infusion models.

    Potential Fitting Difficulties:
        1. Model Mismatch: If true PK is multi-compartmental, fitting this model
           will result in poor fit during the initial phase or post-infusion phase,
           and biased parameters.
        2. Handling R0: Requires careful implementation in the solver loop to
           correctly switch R0 on and off at the infusion start/stop times (Tinf).
        3. Reaching Steady State: If the infusion duration (Tinf) is short relative
           to the drug's half-life (< 3-5 half-lives), true steady state (Css) is
           not reached, making CL estimation from Css impossible and requiring
           reliance on post-infusion data or more complex fitting.
        4. Sparse Post-Infusion Data: If sampling after the infusion stops is
           limited, estimating the terminal slope (lambda_z) and thus CL and Vd
           can be inaccurate.

    Advanced Fitting Strategies:
        1. Leverage Steady State: If Css is reliably measured, use CL = R0 / Css
           as a strong estimate or constraint for CL.
        2. Combine with Bolus Data: If IV bolus data is available, estimate CL and
           Vd from that data first using the bolus model, then use those estimates
           as strong priors or fixed values when fitting the infusion data (helps
           confirm model consistency).
        3. Sequential Infusion/Post-Infusion Fit: One could potentially fit the
           post-infusion decline first (treating it like a bolus starting from C_Tinf)
           to estimate ke (=lambda_z) and Vd, then fit the infusion phase using
           these estimates to potentially refine CL.
        4. Informing Multi-Compartment Infusion: Estimates of CL and Vd (as Vz/Vdss)
           can inform the development of a two-compartment infusion model.

    Potential Model Extensions:
        - Add peripheral compartments (Two-compartment infusion model).
        - Implement non-linear elimination (Michaelis-Menten).
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `R0`: Higher concentrations during infusion, higher Css.
        - Increasing `cl`: Lower concentrations during infusion, lower Css, faster decline post-infusion (shorter t1/2).
        - Increasing `vd`: Slower approach to Css, lower concentrations for a given mass, slower
            decline post-infusion (longer t1/2), no change to Css.


    """
    def __init__(self):
        self.ordered_str_params = ['R0', 'cl', 'vd']
        self.ode_output_names = ['central_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        R0 = args_tuple[args_unpack_dict['R0']]
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        central_mass = y[0]
        dCMdt = R0 - (cl / vd) * central_mass
        return jnp.array([dCMdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict['vd']]
        return y_out[..., 0] / vd

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics for a one-compartment infusion model.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('R0', 'cl', 'vd') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        R0 = args_tuple[args_unpack_dict['R0']]
        cl = args_tuple[args_unpack_dict['cl']]
        vd = args_tuple[args_unpack_dict['vd']]
        ln_2 = jnp.log(2.0)

        cl_safe = jnp.maximum(cl, 1e-9)
        vd_safe = jnp.maximum(vd, 1e-9)

        ke = cl_safe / vd_safe
        t_half_elim = ln_2 / jnp.maximum(ke, 1e-9)
        Css = R0 / cl_safe

        summary = {
            "R0": R0, "cl": cl, "vd": vd,
            "ke": ke,
            "t_half_elim": t_half_elim,
            "Css": Css
        }
        return summary
        # --- Documentation for comparison ---
        # "ke": Elimination rate constant (1/time). (See OneCompartmentConc)
        # "t_half_elim": Elimination half-life (time). (See OneCompartmentConc)
        # "cl": Clearance (volume/time). (See OneCompartmentConc)
        # "vd": Volume of distribution (volume). (See OneCompartmentConc)
        # "Css": Steady-state concentration (mass/volume).
        #        - Comparison: Theoretical concentration achieved if the infusion
        #                      continues indefinitely. Can be compared to observed
        #                      concentrations during prolonged infusions.
        return summary

class OneCompartmentBolusMM(PKBaseODE):
    """
    One-compartment IV Bolus model with Michaelis-Menten (saturable) elimination.
    Parameterized by Max Elimination Rate (vmax), Michaelis Constant (km),
    and Volume of Distribution (vd).

    Models non-linear, saturable elimination following IV bolus administration.

    Key Model Assumptions:
        - Instantaneous administration and distribution (bolus input).
        - Single, well-stirred central compartment.
        - Saturable elimination process following Michaelis-Menten kinetics.
        - Constant Vmax, Km, Vd parameters over time.

    States (y):
        y[0]: Mass in Central Compartment (amount)
        Order: [Central]

    Parameters (*params for ode/mass_to_depvar):
        vmax (float): Maximum rate of elimination (amount/time).
        km (float): Michaelis constant (concentration units); concentration at half Vmax.
        vd (float): Volume of distribution (volume).

    Units and Output:
        - Ensure consistency (e.g., hr, L, mg). Typical units: vmax(mg/hr), km(mg/L), vd(L).
        - ODE solver returns mass in the Central compartment (y[0]) over time.
        - `mass_to_depvar` converts Central mass to concentration using Vd.
          Concentration (C) = Mass / Vd. The elimination rate is Vmax*C / (Km + C).

    Handling Dosing in Simulations:
        - Dosing handled externally by solver setup.
        - Dose `Dose` at t=0: `y0 = [Dose]`.
        - Multiple doses: Set/add `Dose` to Central compartment mass (y[0]) at dose time.

    Common Derived Parameters:
        - Concentration-dependent Clearance: CL(C) = Vmax / (Km + C).
        - Low-Concentration Clearance (C << Km): CL_linear ≈ Vmax / Km.
        - Half-life is concentration-dependent and not constant.

    Initial Conditions (y0 for ODE solver):
        For a single IV bolus dose `Dose` at t=0: y0 = [Dose]

    Initial Parameter Estimates (for optimization):
        - vmax, km, vd: Challenging. Use literature/in vitro data if possible. Low-dose
                       data might give Vd and Vmax/Km ratio. Requires data spanning Km.

        Optimizer Bounds:
         - Lower Bounds: vmax, km, vd typically set > small positive value (e.g., 1e-9).
                  - Upper Bounds: Plausible limits.
           - vmax: Can be large, related to max enzyme/transporter capacity. Informed by
                   CL_linear * Km_guess. Start relatively large if needed.
           - km: Highly context dependent (concentration units). Can range from nM to mM.
                 Bounds should encompass expected therapeutic concentrations.
           - vd: Similar bounds as for linear Vd (e.g., < 1000 L).

    Common Covariate Associations (Fixed Effects):
        - vmax: Weight (allometry), organ function, genetics (enzymes/transporters), interactions.
        - km: Less commonly linked to simple covariates, potentially genetics (affinity changes).
        - vd: Weight (allometry), body composition, age.

    Parameterization of Random Effects (Mixed Effects):
        In population modeling, inter-individual variability (IIV) is estimated:
        - Concept: P_i = P_pop * exp(eta_i), eta_i ~ N(0, omega^2).
        - Estimated Term: omega^2 (variance) or omega (SD) of IIV.
        - Common Parameters with IIV: Vmax, Vd often show IIV. Km variability also possible.
        - Initial Estimates for omega (SD): Start ~0.3 (30% CV) for Vmax, Vd.
        - Bounds for omega^2 (Variance): Lower > 0. Upper relatively large (e.g., 1-4).

    When to Prefer This Model:
        1. Non-Linear Kinetics Observed: Clearance appears dose-dependent (decreases
           with increasing dose/concentration). AUC increases more than proportionally
           with dose. Half-life increases with dose. Semi-log plot of C vs t is
           concave (not a straight line).
        2. Saturation Mechanism Known: There is physiological or in vitro evidence
           suggesting a saturable enzyme or transporter is primarily responsible
           for elimination.
        3. Poor Linear Model Fit: Standard first-order models fail to describe the
           data adequately, especially across a range of doses or high concentrations.

    Potential Fitting Difficulties:
        1. Data Requirements: Accurately estimating both Vmax and Km requires data
           that spans concentrations both well below and near/above Km. If data is only
           at low concentrations (C << Km), kinetics appear linear (Rate ≈ (Vmax/Km)*C),
           and only the ratio Vmax/Km (apparent first-order CL) and Vd can be estimated.
           If data is only at high concentrations (C >> Km), kinetics appear zero-order
           (Rate ≈ Vmax), and Km is poorly identifiable.
        2. Parameter Correlation: Vmax and Km can be highly correlated, making unique
           estimation difficult without informative data across the right concentration range.
           Vd estimates can also influence Vmax and Km.
        3. Distinguishing from Multi-Compartment: With limited data, especially if
           sampling misses the early, high-concentration phase, non-linear elimination
           can sometimes be difficult to distinguish from multi-compartment linear kinetics.
        4. Identifiability of Vd: Estimating Vd simultaneously with Vmax and Km can
           be challenging. Sometimes Vd is fixed based on low-dose linear data or
           literature values.

    Advanced Fitting Strategies:
        1. Utilize Low-Dose Data: If data from low doses (expected C << Km) is
           available, fit a linear one-compartment model (`OneCompartmentBolus_CL`)
           first to get estimates for Vd and the apparent low-concentration clearance
           (CL_low ≈ Vmax/Km).
        2. Fix Vd: Use the Vd estimated from low-dose linear data (or literature)
           and fix it when fitting the MM model to higher-dose data. This reduces
           the number of estimated parameters to Vmax and Km, often improving stability.
        3. Use Vmax/Km Ratio: Use the CL_low ≈ Vmax/Km relationship from linear fits
           to inform initial guesses or constrain the ratio during MM fitting.
        4. In Vitro / In Silico Data: Incorporate information from in vitro enzyme
           kinetics (Km, Vmax for specific enzymes scaled to in vivo levels) as
           initial estimates or priors.
        5. Population Approach: Analyzing data from multiple dose levels simultaneously
           in a population context can significantly improve the ability to estimate
           MM parameters compared to fitting individual datasets separately.

    Potential Model Extensions:
        - Add peripheral compartments (Two-compartment MM model).
        - Implement non-linear absorption or distribution.
        - Include effect compartment for PK/PD modeling.

    Parameter Sensitivity (Qualitative):
        - Increasing `vmax`: Faster elimination, especially at higher concentrations (C > Km). Lower AUC.
        - Increasing `km`: Decreases saturation, makes kinetics more linear over a wider range.
            Increases concentrations needed to reach Vmax/2. Increases CL(C) at C >> Km.
        - Increasing `vd`: Lower concentrations overall (C=Mass/Vd), which indirectly slows elimination rate (Vmax*C/(Km+C)).
            Prolongs elimination time.


    """
    def __init__(self):
        self.ordered_str_params = ['vmax', 'km', 'vd']
        self.ode_output_names = ['central_mass']

    @staticmethod
    def diffrax_ode_generic(t, y, args_tuple, args_unpack_dict=None):
        vmax = args_tuple[args_unpack_dict['vmax']]
        km = args_tuple[args_unpack_dict['km']]
        vd = args_tuple[args_unpack_dict['vd']]
        central_mass = y[0]

        denominator = km * vd + central_mass
        elimination_rate = jnp.where(
            jnp.abs(denominator) < 1e-12,
            0.0,
            vmax * central_mass / denominator
        )
        dCMdt = -elimination_rate
        return jnp.array([dCMdt])

    @staticmethod
    def get_generic_init_state(args_tuple, dose_amt, y0, args_unpack_dict=None):
        return y0

    @staticmethod
    def calc_observable_dv(y_out, args_tuple, args_unpack_dict=None):
        vd = args_tuple[args_unpack_dict['vd']]
        depvar_unit_result = jnp.where(
            jnp.abs(vd) < 1e-12,
            jnp.zeros_like(y_out[..., 0]),
            y_out[..., 0] / vd
        )
        return depvar_unit_result

    @staticmethod
    def summary_calculations(args_tuple, args_unpack_dict=None) -> dict:
        """
        Calculates summary PK statistics for a one-compartment Michaelis-Menten model.

        Args:
            args_tuple: A tuple containing model parameters.
            args_unpack_dict: Dictionary mapping parameter names ('vmax', 'km', 'vd') to indices.
        Returns:
            A dictionary of summary statistics.
        """
        vmax = args_tuple[args_unpack_dict['vmax']]
        km = args_tuple[args_unpack_dict['km']]
        vd = args_tuple[args_unpack_dict['vd']]

        km_safe = jnp.maximum(km, 1e-9)
        cl_linear_approx = vmax / km_safe

        summary = {
            "vmax": vmax,
            "km": km,
            "vd": vd,
            "cl_linear_approx_at_low_conc": cl_linear_approx
        }
        return summary
        # --- Documentation for comparison ---
        # "vmax": Maximum elimination rate (mass/time).
        #         - Comparison: Fundamental parameter of non-linear elimination.
        # "km": Michaelis constant (concentration units, e.g., mg/L).
        #       The concentration at which the elimination rate is Vmax/2.
        #       - Comparison: Fundamental parameter. Indicates the concentration range
        #                     where kinetics transition from first-order to zero-order.
        # "vd": Volume of distribution (volume).
        #       - Comparison: (See OneCompartmentConc). The interpretation is similar,
        #                     representing the apparent volume the drug distributes into.
        # "cl_linear_approx_at_low_conc": Approximated first-order clearance (Vmax/Km)
        #                                 that applies when concentrations are much lower than Km.
        #                                 - Comparison: Can be compared to clearance values from
        #                                               linear models (e.g., NCA CL, or CL from
        #                                               a first-order model) if the observed
        #                                               concentrations predominantly fall in the
        #                                               linear (low concentration) range of the
        #                                               MM kinetics. If concentrations are often near
        #                                               or above Km, this linear CL approximation
        #                                               will not match an 'overall' NCA CL well.
        # Note: True half-life and clearance are concentration-dependent in MM kinetics.
        return summary



