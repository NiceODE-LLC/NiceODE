# src/niceode/compositional_jet_solver.py
r"""Parallel Compositional Local ODE Jet & Taylor Surrogate Solver Stack.

Enables Exact FOCE-I (Order 2), True Laplace (Order 3), and Outer Hessians /
Asymptotic Inference (Stages 2–4) for multi-occasion models with Inter-Occasion
Variability (IOV, \kappa_{i, k}) and occasion-varying covariates (X_{i, k}).

Implements the three compositional sensitivity tricks from the 2026 literature:
1. Extended \mu-Referencing in Log-Parameter Space (z_k = \ln \theta_k):
   Linear parameterization eliminating exponential Faà di Bruno terms in cross-occasion AD.
2. Causal (n_y + n_p)-Dimensional Local Bottleneck (\tilde{u}_k = [y_{k,0}^T, z_k^T]^T):
   ODE sensitivity state size depends only on local compartment and parameter dimension,
   independent of the number of occasions K and IOV random effect dimension.
3. Decoupled Two-Pass Architecture:
   - Pass 1: Local ODE jet extraction per occasion around nominal \bar{u}_k in either
     "analytic" (variational ODE) or "anchored_fd" (central FD of order-(d-1) local jet) mode.
   - Pass 2: Pure algebraic Taylor surrogate polynomial scan across occasions k = 0 ... K-1
     differentiated via forward-mode AD with zero Diffrax calls.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict, Literal, Optional, Sequence, Tuple, Union

import diffrax
from diffrax import ODETerm, SaveAt, diffeqsolve
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int


# ==============================================================================
# 1. Local Variational ODE Vector-Field Constructors
# ==============================================================================

def create_compositional_1storder_ode(diffrax_ode: Callable) -> Callable:
    r"""Construct 1st-order local bottleneck ODE vector field wrt \tilde{u}_k = [y_{k,0}^T, z_k^T]^T \in \mathbb{R}^{n_y + n_p}.

    Couples the physical state y(t) \in \mathbb{R}^{n_y} and the forward sensitivity
    matrix S_{\tilde{u}}(t) = \partial y(t) / \partial \tilde{u}_k \in \mathbb{R}^{n_y \times (n_y + n_p)}:
        dy/dt = f(t, y, \exp(z_k))
        dS_{\tilde{u}}/dt = (\partial f / \partial y) S_{\tilde{u}} + (\partial f / \partial z_k) [0_{n_p \times n_y} \mid I_{n_p}]

    Evaluated via parallel directional derivatives (JVP) across the (n_y + n_p) bottleneck coordinates.
    """
    def comp_1st_ode(t, aug_state, z_k):
        y, s_u = aug_state
        n_y = y.shape[0]
        n_p = z_k.shape[0]
        n_u = n_y + n_p
        eye_u_z = jnp.eye(n_u, dtype=z_k.dtype)[n_y:, :]  # (n_p, n_u): dz_k / d\tilde{u}_k

        def rhs_0th(y_, z_):
            return diffrax_ode(t, y_, jnp.exp(z_))

        def jvp_along_a(s_a, dz_a):
            primals, tangents = jax.jvp(rhs_0th, (y, z_k), (s_a, dz_a))
            return primals, tangents

        dy_dt, ds_u_dt = jax.vmap(
            jvp_along_a,
            in_axes=(1, 1),
            out_axes=(None, 1),
        )(s_u, eye_u_z)
        return (dy_dt, ds_u_dt)

    return comp_1st_ode


def create_compositional_2ndorder_ode(diffrax_ode: Callable) -> Callable:
    r"""Construct 2nd-order local bottleneck ODE vector field wrt \tilde{u}_k = [y_{k,0}^T, z_k^T]^T \in \mathbb{R}^{n_y + n_p}.

    Couples physical state y(t), Jacobian S_{\tilde{u}}(t), and Hessian tensor
    Q_{\tilde{u}\tilde{u}}(t) = \partial^2 y(t) / \partial \tilde{u}_k^2 \in \mathbb{R}^{n_y \times (n_y + n_p) \times (n_y + n_p)}
    via recursive JVP pushforwards over create_compositional_1storder_ode.
    """
    ode_1st_fn = create_compositional_1storder_ode(diffrax_ode)

    def comp_2nd_ode(t, aug_state, z_k):
        y, s_u, q_uu = aug_state
        n_y = y.shape[0]
        n_p = z_k.shape[0]
        n_u = n_y + n_p
        eye_u_z = jnp.eye(n_u, dtype=z_k.dtype)[n_y:, :]  # (n_p, n_u)

        def rhs_1st(y_, s_, z_):
            return ode_1st_fn(t, (y_, s_), z_)

        def jvp_along_b(s_b, q_b, dz_b):
            primals, tangents = jax.jvp(
                rhs_1st,
                (y, s_u, z_k),
                (s_b, q_b, dz_b),
            )
            dy_dt, ds_dt = primals
            _, dq_b_dt = tangents
            return (dy_dt, ds_dt), dq_b_dt

        (dy_dt, ds_u_dt), dq_uu_dt = jax.vmap(
            jvp_along_b,
            in_axes=(1, 2, 1),
            out_axes=((None, None), 2),
        )(s_u, q_uu, eye_u_z)
        return (dy_dt, ds_u_dt, dq_uu_dt)

    return comp_2nd_ode


def create_compositional_3rdorder_ode(diffrax_ode: Callable) -> Callable:
    r"""Construct 3rd-order local bottleneck ODE vector field wrt \tilde{u}_k = [y_{k,0}^T, z_k^T]^T \in \mathbb{R}^{n_y + n_p}.

    Couples physical state y(t), Jacobian S_{\tilde{u}}(t), Hessian Q_{\tilde{u}\tilde{u}}(t), and
    3rd-order tensor T_{\tilde{u}\tilde{u}\tilde{u}}(t) = \partial^3 y(t) / \partial \tilde{u}_k^3 \in \mathbb{R}^{n_y \times n_u \times n_u \times n_u}
    via recursive JVP pushforwards over create_compositional_2ndorder_ode.
    """
    ode_2nd_fn = create_compositional_2ndorder_ode(diffrax_ode)

    def comp_3rd_ode(t, aug_state, z_k):
        y, s_u, q_uu, t_uuu = aug_state
        n_y = y.shape[0]
        n_p = z_k.shape[0]
        n_u = n_y + n_p
        eye_u_z = jnp.eye(n_u, dtype=z_k.dtype)[n_y:, :]  # (n_p, n_u)

        def rhs_2nd(y_, s_, q_, z_):
            return ode_2nd_fn(t, (y_, s_, q_), z_)

        def jvp_along_c(s_c, q_c, t_c, dz_c):
            primals, tangents = jax.jvp(
                rhs_2nd,
                (y, s_u, q_uu, z_k),
                (s_c, q_c, t_c, dz_c),
            )
            dy_dt, ds_dt, dq_dt = primals
            _, _, dt_c_dt = tangents
            return (dy_dt, ds_dt, dq_dt), dt_c_dt

        (dy_dt, ds_u_dt, dq_uu_dt), dt_uuu_dt = jax.vmap(
            jvp_along_c,
            in_axes=(1, 2, 3, 1),
            out_axes=((None, None, None), 3),
        )(s_u, q_uu, t_uuu, eye_u_z)
        return (dy_dt, ds_u_dt, dq_uu_dt, dt_uuu_dt)

    return comp_3rd_ode


# ==============================================================================
# 2. Pass 1: Local Jet Extraction per Occasion
# ==============================================================================

def _assemble_positivity_preserving_fd_1st(
    f_nom: jax.Array,
    all_plus: jax.Array,
    all_alt: jax.Array,
    inv_scale: jax.Array,
    use_fwd: jax.Array,
) -> jax.Array:
    """Combine central FD and zero-boundary 2nd-order forward FD slices along axis 0."""
    extra_dims = (1,) * (f_nom.ndim)
    use_fwd_bc = use_fwd.reshape((-1,) + extra_dims)
    inv_scale_bc = inv_scale.reshape((-1,) + extra_dims)
    diff_central = all_plus - all_alt
    diff_forward = -3.0 * f_nom[None, ...] + 4.0 * all_plus - all_alt
    return jnp.where(use_fwd_bc, diff_forward, diff_central) * inv_scale_bc


def _solve_single_occasion_jet_2ndorder(
    y0_k: Float[Array, "n_states"],
    z_k: Float[Array, "n_params"],
    tspan: Float[Array, "2"],
    teval: Float[Array, "n_timepoints"],
    dt0: Optional[float],
    comp_1st_ode_func: Callable,
    comp_2nd_ode_func: Callable,
    diffrax_solver: diffrax.AbstractSolver,
    diffrax_step_ctrl: diffrax.AbstractStepSizeController,
    diffrax_max_steps: Optional[int],
    jet_mode: Literal["analytic", "anchored_fd"] = "analytic",
    fd_eps: float = 1e-5,
    scale_fd_step: bool = True,
) -> Tuple[Float[Array, "n_timepoints n_states"], Float[Array, "n_timepoints n_states n_u"], Float[Array, "n_timepoints n_states n_u n_u"]]:
    r"""Extract 2nd-order local bottleneck state jet on occasion k."""
    n_y = y0_k.shape[0]
    n_p = z_k.shape[0]
    n_u = n_y + n_p

    S0_u = jnp.concatenate([jnp.eye(n_y, dtype=y0_k.dtype), jnp.zeros((n_y, n_p), dtype=y0_k.dtype)], axis=1)
    Q0_uu = jnp.zeros((n_y, n_u, n_u), dtype=y0_k.dtype)

    if jet_mode == "analytic":
        ode_term = ODETerm(comp_2nd_ode_func)
        augmented_y0 = (y0_k, S0_u, Q0_uu)
        solution = diffeqsolve(
            terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
            y0=augmented_y0, args=z_k, max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
        )
        y_traj_k, S_u_k, Q_uu_k = solution.ys
        return y_traj_k, S_u_k, Q_uu_k

    # Anchored FD mode: solve 1st-order ODE at nominal and perturb bottleneck coordinates
    ode_term = ODETerm(comp_1st_ode_func)
    sol_nom = diffeqsolve(
        terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
        y0=(y0_k, S0_u), args=z_k, max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
    )
    y_traj_k, S_u_nom = sol_nom.ys

    h_state = (fd_eps * jnp.maximum(jnp.abs(y0_k), 1.0)) if scale_fd_step else jnp.full((n_y,), fd_eps, dtype=y0_k.dtype)
    h_param = jnp.full((n_p,), fd_eps, dtype=z_k.dtype)
    h_vec = jnp.concatenate([h_state, h_param], axis=0)  # (n_u,)

    I_u = jnp.eye(n_u, dtype=y0_k.dtype)
    delta_u = h_vec[:, None] * I_u  # (n_u, n_u)
    use_fwd_y = y0_k < h_state
    use_fwd_u = jnp.concatenate([use_fwd_y, jnp.zeros((n_p,), dtype=bool)], axis=0)

    all_y0_plus = y0_k[None, :] + delta_u[:, :n_y]
    all_z_plus = z_k[None, :] + delta_u[:, n_y:]
    all_y0_alt = jnp.where(
        use_fwd_u[:, None],
        y0_k[None, :] + 2.0 * delta_u[:, :n_y],
        y0_k[None, :] - delta_u[:, :n_y],
    )
    all_z_minus = z_k[None, :] - delta_u[:, n_y:]

    def solve_pert(y0_pert, z_pert):
        sol = diffeqsolve(
            terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
            y0=(y0_pert, S0_u), args=z_pert, max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
        )
        return sol.ys[1]  # S_u: (n_tau, n_y, n_u)

    all_S_plus = jax.vmap(solve_pert)(all_y0_plus, all_z_plus)    # (n_u, n_tau, n_y, n_u)
    all_S_alt = jax.vmap(solve_pert)(all_y0_alt, all_z_minus)    # (n_u, n_tau, n_y, n_u)

    diff_S = _assemble_positivity_preserving_fd_1st(
        S_u_nom, all_S_plus, all_S_alt, 1.0 / (2.0 * h_vec), use_fwd_u
    )  # (n_u, n_tau, n_y, n_u)
    Q_uu_raw = jnp.transpose(diff_S, (1, 2, 3, 0))  # (n_tau, n_y, n_u, n_u)
    Q_uu_k = 0.5 * (Q_uu_raw + jnp.swapaxes(Q_uu_raw, -2, -1))
    return y_traj_k, S_u_nom, Q_uu_k


def _solve_single_occasion_jet_3rdorder(
    y0_k: Float[Array, "n_states"],
    z_k: Float[Array, "n_params"],
    tspan: Float[Array, "2"],
    teval: Float[Array, "n_timepoints"],
    dt0: Optional[float],
    comp_2nd_ode_func: Callable,
    comp_3rd_ode_func: Callable,
    diffrax_solver: diffrax.AbstractSolver,
    diffrax_step_ctrl: diffrax.AbstractStepSizeController,
    diffrax_max_steps: Optional[int],
    jet_mode: Literal["analytic", "anchored_fd"] = "analytic",
    fd_eps: float = 1e-5,
    scale_fd_step: bool = True,
    fd_param_scale: Literal["log", "true"] = "log",
) -> Tuple[
    Float[Array, "n_timepoints n_states"],
    Float[Array, "n_timepoints n_states n_u"],
    Float[Array, "n_timepoints n_states n_u n_u"],
    Float[Array, "n_timepoints n_states n_u n_u n_u"],
]:
    r"""Extract 3rd-order local bottleneck state jet on occasion k."""
    n_y = y0_k.shape[0]
    n_p = z_k.shape[0]
    n_u = n_y + n_p

    S0_u = jnp.concatenate([jnp.eye(n_y, dtype=y0_k.dtype), jnp.zeros((n_y, n_p), dtype=y0_k.dtype)], axis=1)
    Q0_uu = jnp.zeros((n_y, n_u, n_u), dtype=y0_k.dtype)
    T0_uuu = jnp.zeros((n_y, n_u, n_u, n_u), dtype=y0_k.dtype)

    if jet_mode == "analytic":
        ode_term = ODETerm(comp_3rd_ode_func)
        augmented_y0 = (y0_k, S0_u, Q0_uu, T0_uuu)
        solution = diffeqsolve(
            terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
            y0=augmented_y0, args=z_k, max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
        )
        y_traj_k, S_u_k, Q_uu_k, T_uuu_k = solution.ys
        return y_traj_k, S_u_k, Q_uu_k, T_uuu_k

    # Anchored FD mode: solve 2nd-order ODE at nominal and perturb bottleneck coordinates
    ode_term = ODETerm(comp_2nd_ode_func)
    sol_nom = diffeqsolve(
        terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
        y0=(y0_k, S0_u, Q0_uu), args=z_k, max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
    )
    y_traj_k, S_u_nom, Q_uu_nom = sol_nom.ys

    h_state = (fd_eps * jnp.maximum(jnp.abs(y0_k), 1.0)) if scale_fd_step else jnp.full((n_y,), fd_eps, dtype=y0_k.dtype)
    use_fwd_y = y0_k < h_state
    use_fwd_u = jnp.concatenate([use_fwd_y, jnp.zeros((n_p,), dtype=bool)], axis=0)
    if fd_param_scale == "true":
        p_k = jnp.exp(z_k)
        h_param_nat = (fd_eps * jnp.maximum(jnp.abs(p_k), 1.0)) if scale_fd_step else (fd_eps * jnp.maximum(jnp.abs(p_k), 1e-12))
        eye_y = jnp.eye(n_y, dtype=y0_k.dtype)
        eye_p = jnp.eye(n_p, dtype=z_k.dtype)
        delta_y0 = h_state[:, None] * eye_y

        p_plus_1d = jnp.maximum(p_k + h_param_nat, 1e-12)
        p_minus_1d = jnp.maximum(p_k - h_param_nat, 1e-12)
        dz_plus_1d = jnp.log(p_plus_1d) - z_k
        dz_minus_1d = jnp.log(p_minus_1d) - z_k

        y0_plus_y = y0_k[None, :] + delta_y0
        y0_alt_y = jnp.where(
            use_fwd_y[:, None],
            y0_k[None, :] + 2.0 * delta_y0,
            y0_k[None, :] - delta_y0,
        )
        z_nom_y = jnp.broadcast_to(z_k[None, :], (n_y, n_p))

        z_plus_p = z_k[None, :] + dz_plus_1d[:, None] * eye_p
        z_minus_p = z_k[None, :] + dz_minus_1d[:, None] * eye_p
        y0_nom_p = jnp.broadcast_to(y0_k[None, :], (n_p, n_y))

        all_y0_plus = jnp.concatenate([y0_plus_y, y0_nom_p], axis=0)
        all_y0_alt = jnp.concatenate([y0_alt_y, y0_nom_p], axis=0)
        all_z_plus = jnp.concatenate([z_nom_y, z_plus_p], axis=0)
        all_z_minus = jnp.concatenate([z_nom_y, z_minus_p], axis=0)

        denom_p = jnp.maximum(p_plus_1d - p_minus_1d, 1e-30)
        inv_scale = jnp.concatenate([1.0 / (2.0 * h_state), p_k / denom_p], axis=0)
    else:
        h_param = jnp.full((n_p,), fd_eps, dtype=z_k.dtype)
        h_vec = jnp.concatenate([h_state, h_param], axis=0)  # (n_u,)

        I_u = jnp.eye(n_u, dtype=y0_k.dtype)
        delta_u = h_vec[:, None] * I_u  # (n_u, n_u)

        all_y0_plus = y0_k[None, :] + delta_u[:, :n_y]
        all_z_plus = z_k[None, :] + delta_u[:, n_y:]
        all_y0_alt = jnp.where(
            use_fwd_u[:, None],
            y0_k[None, :] + 2.0 * delta_u[:, :n_y],
            y0_k[None, :] - delta_u[:, :n_y],
        )
        all_z_minus = z_k[None, :] - delta_u[:, n_y:]
        inv_scale = 1.0 / (2.0 * h_vec)

    def solve_pert(y0_pert, z_pert):
        sol = diffeqsolve(
            terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0,
            y0=(y0_pert, S0_u, Q0_uu), args=z_pert, max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False,
        )
        return sol.ys[2]  # Q_uu: (n_tau, n_y, n_u, n_u)

    all_Q_plus = jax.vmap(solve_pert)(all_y0_plus, all_z_plus)    # (n_u, n_tau, n_y, n_u, n_u)
    all_Q_alt = jax.vmap(solve_pert)(all_y0_alt, all_z_minus)    # (n_u, n_tau, n_y, n_u, n_u)

    diff_Q = _assemble_positivity_preserving_fd_1st(
        Q_uu_nom, all_Q_plus, all_Q_alt, inv_scale, use_fwd_u
    )  # (n_u, n_tau, n_y, n_u, n_u)
    T_uuu_raw = jnp.transpose(diff_Q, (1, 2, 3, 4, 0))  # (n_tau, n_y, n_u, n_u, n_u)
    T_uuu_k = (
        T_uuu_raw
        + jnp.transpose(T_uuu_raw, (0, 1, 2, 4, 3))
        + jnp.transpose(T_uuu_raw, (0, 1, 3, 2, 4))
        + jnp.transpose(T_uuu_raw, (0, 1, 3, 4, 2))
        + jnp.transpose(T_uuu_raw, (0, 1, 4, 2, 3))
        + jnp.transpose(T_uuu_raw, (0, 1, 4, 3, 2))
    ) / 6.0
    return y_traj_k, S_u_nom, Q_uu_nom, T_uuu_k


# ==============================================================================
# Fused Forward-AD JVP Helpers for Taylor Polynomial Surrogate Evaluation
# ==============================================================================

def _value_jac_and_hess_fwd(fn: Callable, x: Float[Array, "n_phi"]):
    """Fused single-pass evaluation of (y_conc, y_state), 1st-order Jacobians, and 2nd-order y_conc Hessian."""
    n = x.shape[0]
    basis = jnp.eye(n, dtype=x.dtype)

    def jvp_first(v):
        return jax.jvp(fn, (x,), (v,))

    def jvp_conc_only(x_):
        def jvp_c(v):
            _, (dc, _) = jax.jvp(fn, (x_,), (v,))
            return dc
        return jax.vmap(jvp_c, out_axes=-1)(basis)

    (y_conc, y_state), (J_conc, J_state) = jax.vmap(
        jvp_first, out_axes=((None, None), (-1, -1))
    )(basis)
    _, H_conc = jax.vmap(
        lambda v: jax.jvp(jvp_conc_only, (x,), (v,)),
        out_axes=(None, -1),
    )(basis)
    return (y_conc, y_state), (J_conc, J_state), H_conc


def _value_jac_hess_and_tensor3_fwd(fn: Callable, x: Float[Array, "n_phi"]):
    """Fused evaluation of (y_conc, y_state), 1st-order Jacobians, and 2nd/3rd-order y_conc jets."""
    n = x.shape[0]
    basis = jnp.eye(n, dtype=x.dtype)

    def jvp_first(v):
        return jax.jvp(fn, (x,), (v,))

    def jvp_conc_1st(x_):
        def jvp_c(v):
            _, (dc, _) = jax.jvp(fn, (x_,), (v,))
            return dc
        return jax.vmap(jvp_c, out_axes=-1)(basis)

    def jvp_conc_2nd(x_):
        return jax.vmap(
            lambda v: jax.jvp(jvp_conc_1st, (x_,), (v,))[1],
            out_axes=-1,
        )(basis)

    (y_conc, y_state), (J_conc, J_state) = jax.vmap(
        jvp_first, out_axes=((None, None), (-1, -1))
    )(basis)
    H_conc, T_conc = jax.vmap(
        lambda v: jax.jvp(jvp_conc_2nd, (x,), (v,)),
        out_axes=(None, -1),
    )(basis)
    return (y_conc, y_state), (J_conc, J_state), H_conc, T_conc


# ==============================================================================
# 3. Pass 2: Pure Algebraic Taylor Surrogate Scan & Sensitivity Tensor Assembly
# ==============================================================================


def _reattach_first_order_theta_tangent(
    y_conc_trajectory: Float[Array, "T"],
    y_trajectory: Float[Array, "T n_states"],
    J_conc_theta: Float[Array, "T n_theta"],
    J_state_theta: Float[Array, "T n_states n_theta"],
    z_bar_occ: Float[Array, "n_occ n_p"],
    occ_varying_theta: bool,
) -> Tuple[Float[Array, "T"], Float[Array, "T n_states"]]:
    r"""Re-attach 1st-order parameter dependence to detached Pass-1 primal trajectories.

    Pass 1 stops gradients on the base trajectory `y_bar_occ`; adding a zero-valued
    linearized log-parameter offset preserves bit-for-bit primal outputs while restoring
    exact reverse-mode likelihood gradients w.r.t. theta when `reuse_inner=False`.
    """
    n_occ, n_p = z_bar_occ.shape
    if occ_varying_theta:
        dz_rev_flat = (z_bar_occ - jax.lax.stop_gradient(z_bar_occ)).reshape((n_occ * n_p,))
    else:
        z_mean = jnp.mean(z_bar_occ, axis=0)
        dz_rev_flat = z_mean - jax.lax.stop_gradient(z_mean)
    y_conc_out = y_conc_trajectory + jax.lax.stop_gradient(J_conc_theta) @ dz_rev_flat
    y_traj_out = y_trajectory + jax.lax.stop_gradient(J_state_theta) @ dz_rev_flat
    return y_conc_out, y_traj_out


def solve_compositional_2ndorder_ivp_worker(
    y0: Float[Array, "n_occ n_states"],
    args: Float[Array, "..."],
    dose_mass: Union[Float[Array, "n_occ"], float],
    next_occ_teval_idx: Optional[Int[Array, "n_occ"]] = None,
    occ_active: Optional[Bool[Array, "n_occ"]] = None,
    tspan: Optional[Float[Array, "2"]] = None,
    teval: Optional[Float[Array, "n_timepoints"]] = None,
    dt0: Optional[float] = None,
    comp_1st_ode_func: Optional[Callable] = None,
    comp_2nd_ode_func: Optional[Callable] = None,
    get_initial_state_func: Optional[Callable] = None,
    calc_observable_func: Optional[Callable] = None,
    diffrax_solver: Optional[diffrax.AbstractSolver] = None,
    diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
    diffrax_max_steps: Optional[int] = None,
    pop_coeff_for_J_idx: Optional[Union[Int[Array, "n_etas"], Sequence[int]]] = None,
    pop_coeff_w_iov_bi_idx: Optional[Union[Int[Array, "..."], Sequence[int]]] = None,
    reset_state_on_occasion: bool = False,
    occ_varying_theta: bool = False,
    jet_mode: Literal["analytic", "anchored_fd"] = "analytic",
    fd_eps: float = 1e-5,
    scale_fd_step: bool = True,
    **kwargs,
) -> Tuple[
    Float[Array, "T n_states"],
    Float[Array, "T"],
    Float[Array, "..."],
    Dict[str, Float[Array, "..."]],
    Dict[str, Float[Array, "..."]],
]:
    r"""Solve 2nd-order Exact FOCE-I multi-occasion sensitivities with IOV and occasion-varying covariates."""
    true_scale_params = args
    n_occ = y0.shape[0]
    n_states = y0.shape[1]
    n_p = true_scale_params.shape[-1]
    n_tau = len(teval)
    n_u = n_states + n_p

    # Ensure true_scale_params has shape (n_occ, n_p)
    if true_scale_params.ndim == 1:
        p_occ_nominal = jnp.broadcast_to(true_scale_params[None, :], (n_occ, n_p))
    else:
        p_occ_nominal = true_scale_params

    z_bar_occ = jnp.log(p_occ_nominal)

    n_iiv = len(pop_coeff_for_J_idx) if pop_coeff_for_J_idx is not None else 0
    iiv_idx = jnp.asarray(pop_coeff_for_J_idx, dtype=jnp.int32) if n_iiv > 0 else jnp.empty((0,), dtype=jnp.int32)

    n_iov = len(pop_coeff_w_iov_bi_idx) if pop_coeff_w_iov_bi_idx is not None else 0
    iov_idx = jnp.asarray(pop_coeff_w_iov_bi_idx, dtype=jnp.int32) if n_iov > 0 else jnp.empty((0,), dtype=jnp.int32)
    has_iov = (n_iov > 0)

    n_b = n_iiv + n_occ * n_iov if has_iov else n_iiv
    n_theta_eff = (n_occ * n_p) if occ_varying_theta else n_p
    n_phi = n_b + n_theta_eff

    ode_fn = kwargs.get("ode_func")
    if comp_1st_ode_func is None and ode_fn is not None:
        comp_1st_ode_func = create_compositional_1storder_ode(ode_fn)
    if jet_mode == "analytic" and comp_2nd_ode_func is None and ode_fn is not None:
        comp_2nd_ode_func = create_compositional_2ndorder_ode(ode_fn)

    # -------------------------------------------------------------------------
    # Pass 1: Extract detached local state jets per occasion
    # -------------------------------------------------------------------------
    p0 = p_occ_nominal[0]
    y_base_0 = get_initial_state_func(p0, 0.0, jnp.zeros(n_states, dtype=y0.dtype))

    def pass1_scan_step(carry, k):
        y_carry = carry
        active = occ_active[k] if occ_active is not None else True
        p_k = p_occ_nominal[k]
        z_k = z_bar_occ[k]
        d_k = dose_mass[k]
        y0_k_in = y0[k]
        w_k = jnp.where(k == 0, 0.0, 0.0 if reset_state_on_occasion else 1.0)

        def solve_active(_):
            y_with_dose = get_initial_state_func(p_k, d_k, y0_k_in)
            y_base_k = get_initial_state_func(p_k, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            y0_k = w_k * y_carry + y_with_dose - w_k * y_base_k

            y_traj_k, S_u_k, Q_uu_k = _solve_single_occasion_jet_2ndorder(
                y0_k=y0_k, z_k=z_k, tspan=tspan, teval=teval, dt0=dt0,
                comp_1st_ode_func=comp_1st_ode_func, comp_2nd_ode_func=comp_2nd_ode_func,
                diffrax_solver=diffrax_solver, diffrax_step_ctrl=diffrax_step_ctrl,
                diffrax_max_steps=diffrax_max_steps, jet_mode=jet_mode,
                fd_eps=fd_eps, scale_fd_step=scale_fd_step,
            )
            idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
            next_carry = y_traj_k[idx]
            return next_carry, (y_traj_k, y0_k, S_u_k, Q_uu_k)

        def solve_inactive(_):
            y_traj_k = jnp.zeros((n_tau, n_states), dtype=y_carry.dtype)
            y0_k = jnp.zeros((n_states,), dtype=y_carry.dtype)
            S_u_k = jnp.zeros((n_tau, n_states, n_u), dtype=y_carry.dtype)
            Q_uu_k = jnp.zeros((n_tau, n_states, n_u, n_u), dtype=y_carry.dtype)
            return y_carry, (y_traj_k, y0_k, S_u_k, Q_uu_k)

        next_carry, jet_k = jax.lax.cond(active, solve_active, solve_inactive, operand=None)
        return next_carry, jet_k

    _, (y_bar_occ, y0_bar_occ, S_u_occ, Q_uu_occ) = jax.lax.scan(
        pass1_scan_step, y_base_0, jnp.arange(n_occ)
    )

    # Detach local jets
    y_bar_occ = jax.lax.stop_gradient(y_bar_occ)
    y0_bar_occ = jax.lax.stop_gradient(y0_bar_occ)
    S_u_occ = jax.lax.stop_gradient(S_u_occ)
    Q_uu_occ = jax.lax.stop_gradient(Q_uu_occ)

    # -------------------------------------------------------------------------
    # Pass 2: Pure algebraic Taylor polynomial surrogate scan
    # -------------------------------------------------------------------------
    vmap_observable = jax.vmap(calc_observable_func, in_axes=(0, None))

    def _delta_phi_to_delta_z_occ(delta_phi):
        delta_b_i = delta_phi[:n_b]
        delta_z_fe = delta_phi[n_b:]

        if occ_varying_theta:
            dz_occ_fe = delta_z_fe.reshape((n_occ, n_p))
        else:
            dz_occ_fe = jnp.broadcast_to(delta_z_fe[None, :], (n_occ, n_p))

        dz_occ = dz_occ_fe
        if n_iiv > 0:
            delta_eta = delta_b_i[:n_iiv]
            dz_occ = dz_occ.at[:, iiv_idx].add(delta_eta[None, :])
        if has_iov:
            delta_kappa = delta_b_i[n_iiv:].reshape((n_occ, n_iov))
            if occ_active is not None:
                delta_kappa = jnp.where(occ_active[:, None], delta_kappa, 0.0)
            dz_occ = dz_occ.at[:, iov_idx].add(delta_kappa)

        return dz_occ

    z_bar_pass2 = jax.lax.stop_gradient(z_bar_occ)

    def _eval_surrogate_trajectories(delta_phi):
        dz_occ = _delta_phi_to_delta_z_occ(delta_phi)
        z_occ = z_bar_pass2 + dz_occ
        p_occ = jnp.exp(z_occ)

        p0_eval = p_occ[0]
        y_base_0_eval = get_initial_state_func(p0_eval, 0.0, jnp.zeros(n_states, dtype=y0.dtype))

        def surrogate_scan_step(y_carry, k):
            active = occ_active[k] if occ_active is not None else True
            p_k = p_occ[k]
            dz_k = dz_occ[k]
            d_k = dose_mass[k]
            y0_k_in = y0[k]
            w_k = jnp.where(k == 0, 0.0, 0.0 if reset_state_on_occasion else 1.0)

            y_with_dose = get_initial_state_func(p_k, d_k, y0_k_in)
            y_base_k = get_initial_state_func(p_k, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            y0_k = w_k * y_carry + y_with_dose - w_k * y_base_k

            dy0_k = y0_k - y0_bar_occ[k]
            du_k = jnp.concatenate([dy0_k, dz_k], axis=0)  # (n_u,)

            # Degree-2 Taylor polynomial surrogate for state
            y_surr_k = (
                y_bar_occ[k]
                + jnp.einsum("tja,a->tj", S_u_occ[k], du_k)
                + 0.5 * jnp.einsum("tjab,a,b->tj", Q_uu_occ[k], du_k, du_k)
            )

            y_conc_surr_k = vmap_observable(y_surr_k, p_k)
            idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
            next_carry_active = y_surr_k[idx]

            next_carry = jnp.where(active, next_carry_active, y_carry)
            y_surr_k = jnp.where(active, y_surr_k, jnp.zeros_like(y_surr_k))
            y_conc_surr_k = jnp.where(active, y_conc_surr_k, jnp.zeros_like(y_conc_surr_k))
            return next_carry, (y_surr_k, y_conc_surr_k)

        _, (y_surr_occ, y_conc_surr_occ) = jax.lax.scan(
            surrogate_scan_step, y_base_0_eval, jnp.arange(n_occ)
        )
        y_traj = y_surr_occ.reshape(n_occ * n_tau, n_states)
        y_conc_traj = y_conc_surr_occ.reshape(n_occ * n_tau)
        return y_conc_traj, y_traj

    delta_phi_0 = jnp.zeros((n_phi,), dtype=y0.dtype)

    (y_conc_trajectory, y_trajectory), (J_conc_phi, J_state_phi), H_conc_phi = (
        _value_jac_and_hess_fwd(_eval_surrogate_trajectories, delta_phi_0)
    )
    y_conc_trajectory, y_trajectory = _reattach_first_order_theta_tangent(
        y_conc_trajectory,
        y_trajectory,
        J_conc_phi[:, n_b:],
        J_state_phi[:, :, n_b:],
        z_bar_occ,
        occ_varying_theta,
    )

    # Symmetrize Hessian
    H_conc_phi = 0.5 * (H_conc_phi + jnp.swapaxes(H_conc_phi, -2, -1))

    # Slice observable sensitivities into random effects (b_i) and fixed effects (theta)
    J_conc = {
        "J_conc_wrt_eta": J_conc_phi[:, :n_b],
        "J_conc_wrt_theta": J_conc_phi[:, n_b:],
    }
    H_conc = {
        "H_conc_wrt_eta": H_conc_phi[:, :n_b, :n_b],
        "H_conc_wrt_eta_theta": H_conc_phi[:, :n_b, n_b:],
        "H_conc_wrt_theta": H_conc_phi[:, n_b:, n_b:],
    }

    J_wrt_theta = J_state_phi[:, :, n_b:]

    return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc)


def solve_compositional_3rdorder_ivp_worker(
    y0: Float[Array, "n_occ n_states"],
    args: Float[Array, "..."],
    dose_mass: Union[Float[Array, "n_occ"], float],
    next_occ_teval_idx: Optional[Int[Array, "n_occ"]] = None,
    occ_active: Optional[Bool[Array, "n_occ"]] = None,
    tspan: Optional[Float[Array, "2"]] = None,
    teval: Optional[Float[Array, "n_timepoints"]] = None,
    dt0: Optional[float] = None,
    comp_2nd_ode_func: Optional[Callable] = None,
    comp_3rd_ode_func: Optional[Callable] = None,
    get_initial_state_func: Optional[Callable] = None,
    calc_observable_func: Optional[Callable] = None,
    diffrax_solver: Optional[diffrax.AbstractSolver] = None,
    diffrax_step_ctrl: Optional[diffrax.AbstractStepSizeController] = None,
    diffrax_max_steps: Optional[int] = None,
    pop_coeff_for_J_idx: Optional[Union[Int[Array, "n_etas"], Sequence[int]]] = None,
    pop_coeff_w_iov_bi_idx: Optional[Union[Int[Array, "..."], Sequence[int]]] = None,
    reset_state_on_occasion: bool = False,
    occ_varying_theta: bool = False,
    jet_mode: Literal["analytic", "anchored_fd"] = "analytic",
    fd_eps: float = 1e-5,
    scale_fd_step: bool = True,
    fd_param_scale: Literal["log", "true"] = "log",
    **kwargs,
) -> Tuple[
    Float[Array, "T n_states"],
    Float[Array, "T"],
    Float[Array, "..."],
    Dict[str, Float[Array, "..."]],
    Dict[str, Float[Array, "..."]],
    Dict[str, Float[Array, "..."]],
]:
    r"""Solve 3rd-order True Laplace & Outer Hessian multi-occasion sensitivities with IOV and occasion-varying covariates."""
    true_scale_params = args
    n_occ = y0.shape[0]
    n_states = y0.shape[1]
    n_p = true_scale_params.shape[-1]
    n_tau = len(teval)
    n_u = n_states + n_p

    if true_scale_params.ndim == 1:
        p_occ_nominal = jnp.broadcast_to(true_scale_params[None, :], (n_occ, n_p))
    else:
        p_occ_nominal = true_scale_params

    z_bar_occ = jnp.log(p_occ_nominal)

    n_iiv = len(pop_coeff_for_J_idx) if pop_coeff_for_J_idx is not None else 0
    iiv_idx = jnp.asarray(pop_coeff_for_J_idx, dtype=jnp.int32) if n_iiv > 0 else jnp.empty((0,), dtype=jnp.int32)

    n_iov = len(pop_coeff_w_iov_bi_idx) if pop_coeff_w_iov_bi_idx is not None else 0
    iov_idx = jnp.asarray(pop_coeff_w_iov_bi_idx, dtype=jnp.int32) if n_iov > 0 else jnp.empty((0,), dtype=jnp.int32)
    has_iov = (n_iov > 0)

    n_b = n_iiv + n_occ * n_iov if has_iov else n_iiv
    n_theta_eff = (n_occ * n_p) if occ_varying_theta else n_p
    n_phi = n_b + n_theta_eff

    ode_fn = kwargs.get("ode_func")
    if comp_2nd_ode_func is None and ode_fn is not None:
        comp_2nd_ode_func = create_compositional_2ndorder_ode(ode_fn)
    if jet_mode == "analytic" and comp_3rd_ode_func is None and ode_fn is not None:
        comp_3rd_ode_func = create_compositional_3rdorder_ode(ode_fn)

    # -------------------------------------------------------------------------
    # Pass 1: Extract detached 3rd-order local state jets per occasion
    # -------------------------------------------------------------------------
    p0 = p_occ_nominal[0]
    y_base_0 = get_initial_state_func(p0, 0.0, jnp.zeros(n_states, dtype=y0.dtype))

    def pass1_scan_step(carry, k):
        y_carry = carry
        active = occ_active[k] if occ_active is not None else True
        p_k = p_occ_nominal[k]
        z_k = z_bar_occ[k]
        d_k = dose_mass[k]
        y0_k_in = y0[k]
        w_k = jnp.where(k == 0, 0.0, 0.0 if reset_state_on_occasion else 1.0)

        def solve_active(_):
            y_with_dose = get_initial_state_func(p_k, d_k, y0_k_in)
            y_base_k = get_initial_state_func(p_k, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            y0_k = w_k * y_carry + y_with_dose - w_k * y_base_k

            y_traj_k, S_u_k, Q_uu_k, T_uuu_k = _solve_single_occasion_jet_3rdorder(
                y0_k=y0_k, z_k=z_k, tspan=tspan, teval=teval, dt0=dt0,
                comp_2nd_ode_func=comp_2nd_ode_func, comp_3rd_ode_func=comp_3rd_ode_func,
                diffrax_solver=diffrax_solver, diffrax_step_ctrl=diffrax_step_ctrl,
                diffrax_max_steps=diffrax_max_steps, jet_mode=jet_mode,
                fd_eps=fd_eps, scale_fd_step=scale_fd_step,
                fd_param_scale=fd_param_scale,
            )
            idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
            next_carry = y_traj_k[idx]
            return next_carry, (y_traj_k, y0_k, S_u_k, Q_uu_k, T_uuu_k)

        def solve_inactive(_):
            y_traj_k = jnp.zeros((n_tau, n_states), dtype=y_carry.dtype)
            y0_k = jnp.zeros((n_states,), dtype=y_carry.dtype)
            S_u_k = jnp.zeros((n_tau, n_states, n_u), dtype=y_carry.dtype)
            Q_uu_k = jnp.zeros((n_tau, n_states, n_u, n_u), dtype=y_carry.dtype)
            T_uuu_k = jnp.zeros((n_tau, n_states, n_u, n_u, n_u), dtype=y_carry.dtype)
            return y_carry, (y_traj_k, y0_k, S_u_k, Q_uu_k, T_uuu_k)

        next_carry, jet_k = jax.lax.cond(active, solve_active, solve_inactive, operand=None)
        return next_carry, jet_k

    _, (y_bar_occ, y0_bar_occ, S_u_occ, Q_uu_occ, T_uuu_occ) = jax.lax.scan(
        pass1_scan_step, y_base_0, jnp.arange(n_occ)
    )

    # Detach local jets
    y_bar_occ = jax.lax.stop_gradient(y_bar_occ)
    y0_bar_occ = jax.lax.stop_gradient(y0_bar_occ)
    S_u_occ = jax.lax.stop_gradient(S_u_occ)
    Q_uu_occ = jax.lax.stop_gradient(Q_uu_occ)
    T_uuu_occ = jax.lax.stop_gradient(T_uuu_occ)

    # -------------------------------------------------------------------------
    # Pass 2: Pure algebraic Taylor polynomial surrogate scan
    # -------------------------------------------------------------------------
    vmap_observable = jax.vmap(calc_observable_func, in_axes=(0, None))

    def _delta_phi_to_delta_z_occ(delta_phi):
        delta_b_i = delta_phi[:n_b]
        delta_z_fe = delta_phi[n_b:]

        if occ_varying_theta:
            dz_occ_fe = delta_z_fe.reshape((n_occ, n_p))
        else:
            dz_occ_fe = jnp.broadcast_to(delta_z_fe[None, :], (n_occ, n_p))

        dz_occ = dz_occ_fe
        if n_iiv > 0:
            delta_eta = delta_b_i[:n_iiv]
            dz_occ = dz_occ.at[:, iiv_idx].add(delta_eta[None, :])
        if has_iov:
            delta_kappa = delta_b_i[n_iiv:].reshape((n_occ, n_iov))
            if occ_active is not None:
                delta_kappa = jnp.where(occ_active[:, None], delta_kappa, 0.0)
            dz_occ = dz_occ.at[:, iov_idx].add(delta_kappa)

        return dz_occ

    z_bar_pass2 = jax.lax.stop_gradient(z_bar_occ)

    def _eval_surrogate_trajectories(delta_phi):
        dz_occ = _delta_phi_to_delta_z_occ(delta_phi)
        z_occ = z_bar_pass2 + dz_occ
        p_occ = jnp.exp(z_occ)

        p0_eval = p_occ[0]
        y_base_0_eval = get_initial_state_func(p0_eval, 0.0, jnp.zeros(n_states, dtype=y0.dtype))

        def surrogate_scan_step(y_carry, k):
            active = occ_active[k] if occ_active is not None else True
            p_k = p_occ[k]
            dz_k = dz_occ[k]
            d_k = dose_mass[k]
            y0_k_in = y0[k]
            w_k = jnp.where(k == 0, 0.0, 0.0 if reset_state_on_occasion else 1.0)

            y_with_dose = get_initial_state_func(p_k, d_k, y0_k_in)
            y_base_k = get_initial_state_func(p_k, 0.0, jnp.zeros(n_states, dtype=y0.dtype))
            y0_k = w_k * y_carry + y_with_dose - w_k * y_base_k

            dy0_k = y0_k - y0_bar_occ[k]
            du_k = jnp.concatenate([dy0_k, dz_k], axis=0)  # (n_u,)

            # Degree-3 Taylor polynomial surrogate for state
            y_surr_k = (
                y_bar_occ[k]
                + jnp.einsum("tja,a->tj", S_u_occ[k], du_k)
                + 0.5 * jnp.einsum("tjab,a,b->tj", Q_uu_occ[k], du_k, du_k)
                + (1.0 / 6.0) * jnp.einsum("tjabc,a,b,c->tj", T_uuu_occ[k], du_k, du_k, du_k)
            )

            y_conc_surr_k = vmap_observable(y_surr_k, p_k)
            idx = next_occ_teval_idx[k] if next_occ_teval_idx is not None else 0
            next_carry_active = y_surr_k[idx]

            next_carry = jnp.where(active, next_carry_active, y_carry)
            y_surr_k = jnp.where(active, y_surr_k, jnp.zeros_like(y_surr_k))
            y_conc_surr_k = jnp.where(active, y_conc_surr_k, jnp.zeros_like(y_conc_surr_k))
            return next_carry, (y_surr_k, y_conc_surr_k)

        _, (y_surr_occ, y_conc_surr_occ) = jax.lax.scan(
            surrogate_scan_step, y_base_0_eval, jnp.arange(n_occ)
        )
        y_traj = y_surr_occ.reshape(n_occ * n_tau, n_states)
        y_conc_traj = y_conc_surr_occ.reshape(n_occ * n_tau)
        return y_conc_traj, y_traj

    delta_phi_0 = jnp.zeros((n_phi,), dtype=y0.dtype)

    (y_conc_trajectory, y_trajectory), (J_conc_phi, J_state_phi), H_conc_phi, T_conc_phi = (
        _value_jac_hess_and_tensor3_fwd(_eval_surrogate_trajectories, delta_phi_0)
    )
    y_conc_trajectory, y_trajectory = _reattach_first_order_theta_tangent(
        y_conc_trajectory,
        y_trajectory,
        J_conc_phi[:, n_b:],
        J_state_phi[:, :, n_b:],
        z_bar_occ,
        occ_varying_theta,
    )

    # Symmetrize Hessian and 3rd-order tensor
    H_conc_phi = 0.5 * (H_conc_phi + jnp.swapaxes(H_conc_phi, -2, -1))
    T_conc_phi = (
        T_conc_phi
        + jnp.transpose(T_conc_phi, (0, 1, 3, 2))
        + jnp.transpose(T_conc_phi, (0, 2, 1, 3))
        + jnp.transpose(T_conc_phi, (0, 2, 3, 1))
        + jnp.transpose(T_conc_phi, (0, 3, 1, 2))
        + jnp.transpose(T_conc_phi, (0, 3, 2, 1))
    ) / 6.0

    J_conc = {
        "J_conc_wrt_eta": J_conc_phi[:, :n_b],
        "J_conc_wrt_theta": J_conc_phi[:, n_b:],
    }
    H_conc = {
        "H_conc_wrt_eta": H_conc_phi[:, :n_b, :n_b],
        "H_conc_wrt_eta_theta": H_conc_phi[:, :n_b, n_b:],
        "H_conc_wrt_theta": H_conc_phi[:, n_b:, n_b:],
    }
    T_conc = {
        "T_conc_wrt_eta": T_conc_phi[:, :n_b, :n_b, :n_b],
        "T_conc_wrt_eta_eta_theta": T_conc_phi[:, :n_b, :n_b, n_b:],
        "T_conc_wrt_eta_theta_theta": T_conc_phi[:, :n_b, n_b:, n_b:],
        "T_conc_wrt_theta": T_conc_phi[:, n_b:, n_b:, n_b:],
    }

    J_wrt_theta = J_state_phi[:, :, n_b:]

    return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc, H_conc, T_conc)
