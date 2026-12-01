"""Experimental optimization runners and wrappers for niceode."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple
import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx


def run_chunk(init_carry, num_steps, solver, fn, args, options, hessian_tags):
    """Run a JIT-compiled chunk of 'num_steps' iterations using Optimistix.

    Args:
        init_carry: The (y, state) from the last chunk.
        num_steps: Number of iterations in this chunk.
        solver: Static optimistix solver instance.
        fn: Static loss function.
        args: Dynamic data for loss function.
        options: Dynamic runtime options dictionary.
        hessian_tags: Lineax tags for Hessian structure.
    """

    def optimization_step(carry, _):
        y, state = carry
        y_next, state_next, aux = solver.step(
            fn, y, args, options, state, tags=hessian_tags
        )
        new_carry = (y_next, state_next)
        history_slice = {
            "params": y_next,
            "loss": state_next.f,
            "iter_num": state_next.step,
            "aux_data": aux,
            "state": state_next,
        }
        return new_carry, history_slice

    (final_carry, history_chunk) = jax.lax.scan(
        optimization_step, init_carry, xs=None, length=num_steps
    )
    return final_carry, history_chunk


def run_training_loop(
    init_params,
    total_iterations,
    chunk_fun,
    chunk_size,
    solver,
    fn,
    args,
    options,
    hessian_tags,
):
    """Run a chunked Optimistix training loop with progress checkpoints."""
    history_list = []
    loss_struct, aux_struct = jax.eval_shape(fn, init_params, args)

    init_state = solver.init(
        fn, init_params, args, options, loss_struct, aux_struct, tags=hessian_tags
    )
    current_carry = (init_params, init_state)

    num_chunks = total_iterations // chunk_size
    if total_iterations % chunk_size != 0:
        num_chunks += 1

    chunk_fun_partial = partial(
        chunk_fun, steps_in_this_chunk=chunk_size, options=options
    )
    for i in range(num_chunks):
        print(
            f"--- Running JIT'ted chunk {i+1}/{num_chunks} (for {chunk_size} steps) ---"
        )
        final_carry, history_chunk = chunk_fun_partial(current_carry, args)
        history_list.append(jax.device_get(history_chunk))
        current_carry = final_carry
        final_params, final_state = final_carry

        current_result = jax.device_get(final_state.result)
        if current_result != optx.solution.RUNNING:
            print(
                f"\n--- Solver signaled 'done' (Result: {current_result.name}) at iteration {final_state.step}. ---"
            )
            break

        if final_state.step >= total_iterations:
            print(f"\n--- Reached global max iterations ({total_iterations}). ---")
            break

    print("\n--- Main loop finished ---")
    final_params, final_state = final_carry
    return final_params, final_state, history_list


def run_optax_optimization(
    opt_params,
    value_and_grad_fn: Callable,
    optimizer: Any = None,
    num_steps: int = 1000,
):
    """Run an Optax gradient descent / Adam optimization loop."""
    import optax

    if optimizer is None:
        optimizer = optax.adam(learning_rate=1e-3)

    opt_state = optimizer.init(opt_params)

    def update_step(i, state_carry):
        params, opt_st, _ = state_carry
        (loss_val, aux), grads = value_and_grad_fn(params)
        updates, new_opt_st = optimizer.update(grads, opt_st, params)
        new_params = optax.apply_updates(params, updates)
        return (new_params, new_opt_st, loss_val)

    initial_state = (opt_params, opt_state, 0.0)
    opt_params, opt_state, loss_val = jax.lax.fori_loop(
        0, num_steps, update_step, initial_state
    )
    return opt_params, opt_state, loss_val


def run_jaxopt_lbfgsb(
    opt_params,
    bounds,
    value_and_grad_fn: Callable,
    maxiter: int = 2000,
    tol: float = 1e-4,
    jit: bool = True,
    has_aux: bool = True,
    callback: Optional[Callable] = None,
):
    """Run JAXopt L-BFGS-B bounded minimization."""
    import jaxopt

    solver = jaxopt.LBFGSB(
        fun=value_and_grad_fn,
        maxiter=maxiter,
        tol=tol,
        value_and_grad=True,
        jit=jit,
        has_aux=has_aux,
    )
    res = solver.run(init_params=opt_params, bounds=bounds, callback=callback)
    return res
