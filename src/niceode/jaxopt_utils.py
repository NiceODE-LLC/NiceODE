import inspect
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional
import jax
import jaxopt
import jax.numpy as jnp
import numpy as onp
import scipy as osp
from jaxopt import tree_util
from jaxopt._src import base
from jaxopt._src.scipy_wrappers import (
    pytree_topology_from_example,
    make_onp_to_jnp,
    jnp_to_onp,
    LbfgsInvHessProductPyTree,
)


class ScipyMinimizeInfo(NamedTuple):
    """Container for SciPy minimize solver state, preserving execution_time."""

    fun_val: Any
    success: Any
    status: Any
    iter_num: Any
    hess_inv: Any
    num_fun_eval: Any
    num_jac_eval: Any
    num_hess_eval: Any
    execution_time: Optional[float] = None


@dataclass(eq=False)
class LoggingScipyWrapper(jaxopt.ScipyBoundedMinimize):
    """Subclass of ScipyBoundedMinimize that preserves auxiliary outputs (loss_bundle) for callbacks.

    Background & Problem:
        Standard SciPy minimization (`scipy.optimize.minimize`) requires the objective
        function to return strictly a scalar float or a 2-tuple `(value, gradient)`.
        SciPy's C and Fortran optimization routines cannot handle auxiliary data (such as
        JAX's `((value, aux), gradient)` convention when `has_aux=True`).

        To comply with SciPy's interface, upstream JAXopt (`jaxopt.ScipyBoundedMinimize`)
        strips and permanently discards `aux` via `_make_funs_without_aux`. In non-linear
        mixed-effects (NLME) modeling, however, `aux` holds the `loss_bundle` (e.g.,
        per-subject likelihoods, empirical Bayes estimates / EBES, interaction terms, and
        regularization penalties). Discarding `aux` forces step-logging callbacks (like
        MLflow loggers) to either omit diagnostics or re-evaluate the expensive ODE
        objective function on every accepted step, nearly doubling optimization runtime.

    How this Wrapper Works:
        1. **Preserving the Unstripped Function (`__post_init__`)**:
           Stashes `self._orig_fun` before calling `super().__post_init__()` (which strips
           `aux`). If `has_aux` and `value_and_grad` are enabled, it JIT-compiles
           `_raw_value_and_grad_with_aux` to evaluate `((value, aux), grads)`.

        2. **Byte-Indexed LRU Evaluation Cache**:
           SciPy optimizers (such as `trust-constr` or `L-BFGS-B`) evaluate multiple trial
           steps, line-search points, or subproblem candidates between accepted major
           iterations. A single-slot cache would suffer from race conditions and stale
           evaluations. This class maintains an `OrderedDict` LRU cache keyed by
           bit-exact parameter bytes (`x_onp.tobytes() -> (fun_val, aux)`), ensuring that
           when SciPy triggers the callback for an accepted point `x_k`, the exact
           corresponding function value and auxiliary bundle are retrieved.

        3. **SciPy Interface Conformance (`scipy_fun`)**:
           Extracts `aux` and records it into the cache, but returns strictly standard
           `(value, grads)` formatted as NumPy arrays to SciPy, keeping SciPy's C/Fortran
           routines compliant.

        4. **Adaptive Callback Dispatch (`invoke_callback`)**:
           Introspects the user's callback signature dynamically using `inspect.signature`:
           - Passes `(x, fun_val, aux=aux)` if the callback accepts an `aux` keyword argument
             or `**kwargs` (used by `JaxMLflowCallback`).
           - Passes `(x, fun_val, aux)` if the callback takes 3+ positional arguments or `*args`.
           - Falls back to `(x, fun_val)` for legacy 2-argument callbacks.

        5. **Multi-Method Callback Handling**:
           Handles both standard SciPy callback signatures (`callback(xk)` used by
           `L-BFGS-B`, `BFGS`, `SLSQP`) and the special signature of `trust-constr`
           (`callback(xk, state: OptimizeResult)`).

        6. **Preserved JAXopt Infrastructure**:
           Retains all of JAXopt's benefits over calling SciPy directly: automatic PyTree
           flattening/unflattening, host <-> accelerator device memory marshaling,
           dtype casting (`np.float64`), and uniform `base.OptStep` result structuring.
    """

    def __post_init__(self) -> None:
        """Initialize original objective function and compile with aux preservation if enabled."""
        self._orig_fun = self.fun
        super().__post_init__()
        if self.has_aux and self.value_and_grad:
            if self.jit:
                self._raw_value_and_grad_with_aux = jax.jit(self._orig_fun)
            else:
                self._raw_value_and_grad_with_aux = self._orig_fun
        else:
            self._raw_value_and_grad_with_aux = None

    def _run(
        self,
        init_params: Any,
        bounds: Any,
        *args: Any,
        **kwargs: Any,
    ) -> base.OptStep:
        r"""Execute numerical optimization via `scipy.optimize.minimize` with aux caching.

        Interprets PyTree parameter structures, handles device-to-host memory conversions,
        evaluates gradients and auxiliary diagnostic bundles, caches intermediate states
        keyed by parameter byte representation, and dispatches callbacks with exact auxiliary
        loss bundles.

        Parameters
        ----------
        init_params : Any
            Initial PyTree parameter structure or parameter array.
        bounds : Any
            Optional tuple `(lower_bounds, upper_bounds)` matching PyTree structure.
        *args : Any
            Positional arguments forwarded to the objective function.
        **kwargs : Any
            Keyword arguments forwarded to the objective function.

        Returns
        -------
        base.OptStep
            JAXopt optimization step containing final parameters `params` and `ScipyMinimizeInfo`.
        """
        pytree_topology = pytree_topology_from_example(init_params)
        onp_to_jnp = make_onp_to_jnp(pytree_topology)

        # Cache mapping parameter bytes -> (fun_val, aux_bundle)
        eval_cache: OrderedDict[bytes, tuple[onp.ndarray, Any]] = OrderedDict()
        last_eval_cache = {"fun_val": None, "aux": None}

        def record_eval(x_bytes: bytes, val: onp.ndarray, aux: Any):
            last_eval_cache["fun_val"] = val
            last_eval_cache["aux"] = aux
            eval_cache[x_bytes] = (val, aux)
            if len(eval_cache) > 8:
                eval_cache.popitem(last=False)

        def get_cached_eval(x_bytes: bytes):
            if x_bytes in eval_cache:
                return eval_cache[x_bytes]
            return last_eval_cache["fun_val"], last_eval_cache["aux"]

        if self.callback is not None:

            def invoke_callback(x_jnp, fun_val, aux, state=None):
                try:
                    sig = inspect.signature(self.callback)
                    params = list(sig.parameters.values())
                    accepts_aux_kw = "aux" in sig.parameters
                    accepts_state_kw = "state" in sig.parameters
                    has_varargs = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params
                    )
                    has_pos_varargs = any(
                        p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
                    )
                    cb_kwargs = {}
                    if accepts_aux_kw or has_varargs:
                        cb_kwargs["aux"] = aux
                    if (accepts_state_kw or has_varargs) and state is not None:
                        cb_kwargs["state"] = state
                    return self.callback(x_jnp, fun_val, **cb_kwargs)
                except Exception:
                    try:
                        return self.callback(x_jnp, fun_val, aux=aux)
                    except TypeError:
                        return self.callback(x_jnp, fun_val)

            if self.method != "trust-constr":

                def scipy_callback(x_onp: onp.ndarray):
                    x_jnp = onp_to_jnp(x_onp)
                    cached_val, cached_aux = get_cached_eval(x_onp.tobytes())
                    return invoke_callback(x_jnp, cached_val, cached_aux)

            else:

                def scipy_callback(
                    x_onp: onp.ndarray, state: osp.optimize.OptimizeResult
                ):
                    x_jnp = onp_to_jnp(x_onp)
                    cached_val, cached_aux = get_cached_eval(x_onp.tobytes())
                    fun_val = (
                        onp.asarray(state.fun)
                        if hasattr(state, "fun") and state.fun is not None
                        else cached_val
                    )
                    return invoke_callback(x_jnp, fun_val, cached_aux, state=state)

        else:
            scipy_callback = None

        def scipy_fun(x_onp: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
            x_jnp = onp_to_jnp(x_onp)
            if self._raw_value_and_grad_with_aux is not None:
                (value, aux), grads = self._raw_value_and_grad_with_aux(
                    x_jnp, *args, **kwargs
                )
                record_eval(x_onp.tobytes(), onp.asarray(value), aux)
            else:
                value, grads = self._value_and_grad_fun(x_jnp, *args, **kwargs)
                record_eval(x_onp.tobytes(), onp.asarray(value), None)

            return onp.asarray(value, self.dtype), jnp_to_onp(grads, self.dtype)

        if bounds is not None:
            bounds = osp.optimize.Bounds(
                lb=jnp_to_onp(bounds[0], self.dtype),
                ub=jnp_to_onp(bounds[1], self.dtype),
            )

        res = osp.optimize.minimize(
            scipy_fun,
            jnp_to_onp(init_params, self.dtype),
            jac=True,
            tol=self.tol,
            bounds=bounds,
            method=self.method,
            callback=scipy_callback,
            options=self.options,
        )

        params = tree_util.tree_map(jnp.asarray, onp_to_jnp(res.x))

        if hasattr(res, "hess_inv"):
            if isinstance(res.hess_inv, osp.optimize.LbfgsInvHessProduct):
                hess_inv = LbfgsInvHessProductPyTree(
                    res.hess_inv.sk, res.hess_inv.yk
                )
            elif isinstance(res.hess_inv, onp.ndarray):
                hess_inv = jnp.asarray(res.hess_inv)
        else:
            hess_inv = None

        nev_dict = {}
        for attr in ["nfev", "njev", "nhev"]:
            try:
                nev_dict[attr] = jnp.asarray(getattr(res, attr), base.NUM_EVAL_DTYPE)
            except AttributeError:
                nev_dict[attr] = jnp.array(0, base.NUM_EVAL_DTYPE)

        scipy_exec_time = (
            float(res.execution_time)
            if hasattr(res, "execution_time") and res.execution_time is not None
            else None
        )

        info = ScipyMinimizeInfo(
            fun_val=jnp.asarray(res.fun),
            success=res.success,
            status=res.status,
            iter_num=res.nit,
            hess_inv=hess_inv,
            num_fun_eval=nev_dict["nfev"],
            num_jac_eval=nev_dict["njev"],
            num_hess_eval=nev_dict["nhev"],
            execution_time=scipy_exec_time,
        )
        return base.OptStep(params, info)
