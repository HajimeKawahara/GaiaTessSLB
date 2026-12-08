"""Exact parallel OU filter experiment; does not modify the running fit.

Variance updates are fractional-linear maps, composed as normalized 2x2
matrices. Conditional mean updates are affine maps. Both use parallel scans.
The statistical target is identical to the original sequential Kalman filter.
"""
import argparse
import json
import time
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from slc6.data import load_data, OUT
from slc6.likelihood import Likelihood, to_unconstrained
from joint_slb.jax_fit import ou_whiten as sequential_ou


def parallel_ou(time, variance, amp, tau, matrix, mask=None):
    if mask is None:
        mask = jnp.ones(time.shape, dtype=bool)
    dt = jnp.concatenate([jnp.zeros(1), jnp.diff(time)])
    rho = jnp.exp(-dt / tau)
    r2 = rho * rho
    q = -jnp.expm1(-2 * dt / tau)
    relative_error = variance / (amp * amp)
    maps = jnp.stack([relative_error * r2, relative_error * q,
                      r2, q + relative_error], axis=-1).reshape((-1, 2, 2))
    maps = jnp.where(mask[:, None, None], maps, jnp.eye(2))
    maps = maps / jnp.max(maps, axis=(-2, -1), keepdims=True)

    def projective_compose(left, right):
        product = right @ left
        return product / jnp.max(product, axis=(-2, -1), keepdims=True)

    products = lax.associative_scan(projective_compose, maps)
    applied = jnp.sum(products, axis=-1)  # initial normalized variance is 1
    posterior_variance = applied[:, 0] / applied[:, 1]
    previous_variance = jnp.concatenate([jnp.ones(1), posterior_variance[:-1]])
    predicted_variance = amp * amp * (r2 * previous_variance + q)
    total = predicted_variance + variance
    gain = predicted_variance / total
    a = jnp.where(mask, rho * (1 - gain), 1.)
    b = jnp.where(mask[:, None], gain[:, None] * matrix, 0.)

    def affine_compose(left, right):
        a1, b1 = left
        a2, b2 = right
        return a2 * a1, a2[..., None] * b1 + b2

    _, states = lax.associative_scan(affine_compose, (a, b))
    previous_state = jnp.concatenate([jnp.zeros((1, matrix.shape[-1])), states[:-1]])
    innovation = matrix - rho[:, None] * previous_state
    white = jnp.where(mask[:, None], innovation / jnp.sqrt(total[:, None]), 0.)
    logdet = jnp.sum(jnp.where(mask, jnp.log(total), 0.))
    return white, logdet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-benchmark", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(382044802)
    records = []
    # Check both outputs and derivatives, including padding and extreme S/N.
    for n in (37, 289):
        t = np.cumsum(rng.uniform(.002, .025, n))
        error = rng.uniform(5e-5, 3e-4, n)
        values = rng.normal(size=(n, 4))
        mask = np.arange(n) < n - 7
        for amp in (1e-7, 1e-4, .002):
            def objective(params, function):
                aa, tau = jnp.exp(params)
                w, ld = function(jnp.array(t), jnp.array(error**2), aa, tau,
                                 jnp.array(values), jnp.array(mask))
                return jnp.sum(w**2) * 1e-8 + ld
            params = jnp.log(jnp.array([amp, .2]))
            one = jax.jit(jax.value_and_grad(lambda p: objective(p, sequential_ou)))(params)
            two = jax.jit(jax.value_and_grad(lambda p: objective(p, parallel_ou)))(params)
            np.testing.assert_allclose(one[0], two[0], atol=1e-8, rtol=1e-12)
            np.testing.assert_allclose(one[1], two[1], atol=1e-8, rtol=1e-10)
            wa, lda = sequential_ou(jnp.array(t), jnp.array(error**2), amp, .2,
                                    jnp.array(values), jnp.array(mask))
            wb, ldb = parallel_ou(jnp.array(t), jnp.array(error**2), amp, .2,
                                  jnp.array(values), jnp.array(mask))
            np.testing.assert_allclose(wa, wb, atol=1e-8, rtol=1e-10)
            records.append(dict(n=n, amplitude=amp, value_abs_difference=float(abs(one[0]-two[0])),
                                gradient_max_abs_difference=float(jnp.max(jnp.abs(one[1]-two[1])))))
    result = dict(backend=jax.default_backend(), filter_checks=records)
    print("FILTER_CHECKS", json.dumps(result), flush=True)
    if args.full_benchmark:
        import joint_slb.jax_fit as old
        like = Likelihood(load_data(write=False))
        p = json.loads((OUT / "initialization.json").read_text())["parameters"]
        z = to_unconstrained(p)
        original = jax.jit(jax.value_and_grad(like.potential))
        value, grad = original(z)
        jax.block_until_ready((value, grad))
        old.ou_whiten = parallel_ou
        accelerated = jax.jit(jax.value_and_grad(lambda x: like.potential(x)))
        value2, grad2 = accelerated(z)
        jax.block_until_ready((value2, grad2))
        checks = []
        for trial in range(5):
            zz = z + jnp.array(rng.normal(size=z.shape)) * .05 * trial
            a, b = original(zz), accelerated(zz)
            np.testing.assert_allclose(a[0], b[0], rtol=0, atol=1e-7)
            np.testing.assert_allclose(a[1], b[1], rtol=1e-5, atol=1e-5)
            checks.append(dict(value_abs_difference=float(abs(a[0]-b[0])),
                               gradient_max_abs_difference=float(jnp.max(jnp.abs(a[1]-b[1])))))
        timings = {}
        for name, function in [("sequential", original), ("parallel", accelerated)]:
            elapsed = []
            for _ in range(20):
                start = time.perf_counter()
                jax.block_until_ready(function(z))
                elapsed.append(time.perf_counter()-start)
            timings[name] = dict(median_seconds=float(np.median(elapsed)), min_seconds=min(elapsed))
        result.update(full_potential_checks=checks, timings=timings,
                      speedup=timings["sequential"]["median_seconds"]/timings["parallel"]["median_seconds"])
        (OUT / "parallel_ou_benchmark.json").write_text(json.dumps(result, indent=2)+"\n")
        print("FULL_BENCHMARK", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
