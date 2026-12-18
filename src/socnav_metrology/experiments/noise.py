"""Seeded phase and observation-error generation frozen by protocol core-v1.

RNG contract (protocol core-v1):

* master seed 20260925; ``numpy.random.Generator(PCG64(SeedSequence(entropy)))``;
* phase entropy ``[20260925, 0, scenario_code, trial_id]``; ``phi_ns`` is an
  integer drawn uniformly from 0..399,999,999 with one ``integers`` call;
* noise entropy ``[20260925, branch_code, scenario_code, trial_id,
  process_code, agent_code]``; one ``standard_normal((801, n_axes))`` call
  produces the innovations for the shared 0.01 s base grid;
* i.i.d.: the draws are the unit errors; exponential: ``e[0] = xi[0]`` and
  ``e[k] = rho e[k-1] + sqrt(1 - rho^2) xi[k]`` with ``rho = exp(-0.01/tau)``;
* errors are scaled by sigma after generation; rate and sigma are not seed inputs;
* bootstrap entropy ``[20260925, 90, branch_code, scenario_code]``; one
  ``integers(0, n_trials, size=(2000, n_trials))`` call.
"""

from __future__ import annotations

import math

import numpy as np


MASTER_SEED = 20260925
PHASE_STREAM = 0
BOOTSTRAP_STREAM = 90
BASE_STEP_NS = 10_000_000
BASE_SAMPLES = 801
PHASE_HIGH_EXCLUSIVE_NS = 400_000_000
WINDOW_NS = 8_000_000_000

BRANCH_CODES = {"position": 1, "scalar_speed": 2}
PROCESS_CODES = {"iid": 1, "exp_tau0.2": 2, "exp_tau1": 3}
PROCESS_TAU_S = {"iid": None, "exp_tau0.2": 0.2, "exp_tau1": 1.0}
AGENT_CODES = {"robot": 0, "person": 1}


def generator(entropy: list[int]) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def phase_ns(scenario_code: int, trial_id: int) -> int:
    rng = generator([MASTER_SEED, PHASE_STREAM, int(scenario_code), int(trial_id)])
    return int(rng.integers(0, PHASE_HIGH_EXCLUSIVE_NS))


def time_grid_ns(phase: int, step_ns: int) -> np.ndarray:
    if WINDOW_NS % step_ns or step_ns % BASE_STEP_NS:
        raise ValueError("step must divide the 8 s window and be a multiple of the 10 ms base step")
    count = WINDOW_NS // step_ns + 1
    return np.int64(phase) + np.arange(count, dtype=np.int64) * np.int64(step_ns)


def base_indices(step_ns: int) -> np.ndarray:
    """Indices of the shared 100 Hz base grid observed at a given rate."""

    stride = step_ns // BASE_STEP_NS
    return np.arange(0, BASE_SAMPLES, stride, dtype=np.int64)


def rho(tau_s: float, step_s: float = BASE_STEP_NS / 1e9) -> float:
    return math.exp(-step_s / tau_s)


def unit_process(branch_code: int, scenario_code: int, trial_id: int, process: str, agent_code: int,
                 n_axes: int, *, master_seed: int = MASTER_SEED) -> np.ndarray:
    """Unit-stationary-variance error on the 801-sample base grid, shape (801, n_axes).

    ``master_seed`` differs from the study seed only in generator validation.
    """

    rng = generator([int(master_seed), int(branch_code), int(scenario_code), int(trial_id), PROCESS_CODES[process],
                     int(agent_code)])
    xi = rng.standard_normal((BASE_SAMPLES, n_axes))
    tau = PROCESS_TAU_S[process]
    if tau is None:
        return xi
    r = rho(tau)
    scale = math.sqrt(1.0 - r * r)
    # Same float64 operations as the row recursion e[i] = r*e[i-1] + scale*xi[i]
    # (separate multiply and add, no fusion), run per axis on Python floats.
    errors = np.empty_like(xi)
    for axis in range(n_axes):
        column = xi[:, axis].tolist()
        previous = column[0]
        output = [previous]
        for value in column[1:]:
            previous = r * previous + scale * value
            output.append(previous)
        errors[:, axis] = output
    return errors


def bootstrap_indices(branch_code: int, scenario_code: int, n_resamples: int = 2000, n_trials: int = 100) -> np.ndarray:
    rng = generator([MASTER_SEED, BOOTSTRAP_STREAM, int(branch_code), int(scenario_code)])
    return rng.integers(0, n_trials, size=(n_resamples, n_trials))


def predicted_difference_variance(order: int, sigma: float, rho_h: float, h: float) -> float:
    """Variance of a k-th forward difference of stationary AR(1) error divided by h^k."""

    polynomials = {
        1: 2.0 - 2.0 * rho_h,
        2: 6.0 - 8.0 * rho_h + 2.0 * rho_h**2,
        3: 20.0 - 30.0 * rho_h + 12.0 * rho_h**2 - 2.0 * rho_h**3,
    }
    return sigma**2 * polynomials[order] / h ** (2 * order)
