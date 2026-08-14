import itertools

import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
    WhiteKernel,
)

from .particles import signed_particle_update
from .distance import empirical_distance

@dataclass
class AnalogyCandidate:
    x: Any
    x_prime: Any
    sign_ab: int
    sign_ac: int
    distance_ab: float
    distance_ac: float
    distance_d: float
    objective: float
    ess_ab: float
    ess_ac: float
    ess_d_from_b: float
    ess_d_from_c: float
    d_from_b: np.ndarray
    d_from_c: np.ndarray

def evaluate_candidate(
    theta_A: np.ndarray,
    theta_B: np.ndarray,
    theta_C: np.ndarray,
    x: Any,
    x_prime: Any,
    sign_ab: int,
    sign_ac: int,
    log_likelihood: Callable[[Any, np.ndarray], np.ndarray],
    rng: np.random.Generator,
    distance_method: str = "wasserstein",
    n_particles: int = 1500,
    min_ess: float = 10.0,
) -> Optional[AnalogyCandidate]:

    b_hat = signed_particle_update(theta_A, x, sign_ab, log_likelihood, rng,
                                   n_output=n_particles, min_ess=min_ess)
    c_hat = signed_particle_update(theta_A, x_prime, sign_ac, log_likelihood, rng,
                                   n_output=n_particles, min_ess=min_ess)
    d_from_b = signed_particle_update(theta_B, x_prime, sign_ac, log_likelihood, rng,
                                      n_output=n_particles, min_ess=min_ess)
    d_from_c = signed_particle_update(theta_C, x, sign_ab, log_likelihood, rng,
                                      n_output=n_particles, min_ess=min_ess)

    updates = [b_hat, c_hat, d_from_b, d_from_c]
    if not all(update.success for update in updates):
        return None

    distance_ab = empirical_distance(theta_B, b_hat.particles, method=distance_method)
    distance_ac = empirical_distance(theta_C, c_hat.particles, method=distance_method)
    distance_d = empirical_distance(d_from_b.particles, d_from_c.particles, method=distance_method)

    return AnalogyCandidate(
        x=x,
        x_prime=x_prime,
        sign_ab=int(sign_ab),
        sign_ac=int(sign_ac),
        distance_ab=distance_ab,
        distance_ac=distance_ac,
        distance_d=distance_d,
        objective=distance_ab + distance_ac + distance_d,
        ess_ab=b_hat.ess,
        ess_ac=c_hat.ess,
        ess_d_from_b=d_from_b.ess,
        ess_d_from_c=d_from_c.ess,
        d_from_b=d_from_b.particles,
        d_from_c=d_from_c.particles,
    )



###############################################################################
## Analogy
###############################################################################


def solve_analogy_grid(
    theta_A: np.ndarray,
    theta_B: np.ndarray,
    theta_C: np.ndarray,
    log_likelihood: Callable[[Any, np.ndarray], np.ndarray],
    x_grid: Sequence[Any],
    x_prime_grid: Sequence[Any],
    epsilon: float,
    rng: np.random.Generator,
    distance_method: str = "wasserstein",
    n_particles: int = 1500,
    min_ess: float = 10.0,
) -> Tuple[Optional[AnalogyCandidate], pd.DataFrame]:

    records: List[Dict[str, float]] = []
    accepted_candidates: List[AnalogyCandidate] = []

    for sign_ab, sign_ac in itertools.product((-1, +1), repeat=2):
        for x, x_prime in itertools.product(x_grid, x_prime_grid):
            candidate = evaluate_candidate(
                theta_A=theta_A,
                theta_B=theta_B,
                theta_C=theta_C,
                x=x,
                x_prime=x_prime,
                sign_ab=sign_ab,
                sign_ac=sign_ac,
                log_likelihood=log_likelihood,
                rng=rng,
                distance_method=distance_method,
                n_particles=n_particles,
                min_ess=min_ess,
            )

            if candidate is None:
                continue

            accepted = (
                candidate.distance_ab <= epsilon
                and candidate.distance_ac <= epsilon
                and candidate.distance_d <= epsilon
            )

            records.append({
                "x": candidate.x,
                "x_prime": candidate.x_prime,
                "sign_ab": candidate.sign_ab,
                "sign_ac": candidate.sign_ac,
                "distance_ab": candidate.distance_ab,
                "distance_ac": candidate.distance_ac,
                "distance_d": candidate.distance_d,
                "objective": candidate.objective,
                "accepted": accepted,
                "ess_ab": candidate.ess_ab,
                "ess_ac": candidate.ess_ac,
                "ess_d_from_b": candidate.ess_d_from_b,
                "ess_d_from_c": candidate.ess_d_from_c,
            })

            if accepted:
                accepted_candidates.append(candidate)

    results = pd.DataFrame(records)

    if not accepted_candidates:
        return None, results.sort_values("objective").reset_index(drop=True)

    best = min(accepted_candidates, key=lambda c: c.objective)
    return best, results.sort_values("objective").reset_index(drop=True)





def _unit_to_bounds(
    unit_point: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
) -> np.ndarray:
    """Map a point from [0,1]^d to the requested search bounds."""
    return lower_bounds + unit_point * (upper_bounds - lower_bounds)


def _expected_improvement(
    model: GaussianProcessRegressor,
    points: np.ndarray,
    best_observed: float,
    exploration: float = 0.01,
) -> np.ndarray:
    """Expected improvement acquisition for minimization."""
    mean, std = model.predict(
        points,
        return_std=True,
    )

    std = np.maximum(std, 1e-12)

    improvement = (
        best_observed
        - mean
        - exploration
    )

    standardized = improvement / std

    return (
        improvement * norm.cdf(standardized)
        + std * norm.pdf(standardized)
    )


def solve_analogy_bo(
    theta_A: np.ndarray,
    theta_B: np.ndarray,
    theta_C: np.ndarray,
    log_likelihood: Callable[[Any, np.ndarray], np.ndarray],
    predictor_bounds: Tuple[float, float],
    response_bounds: Tuple[float, float],
    epsilon: float,
    rng: np.random.Generator,
    distance_method: str = "wasserstein",
    n_particles: int = 1500,
    min_ess: float = 10.0,
    n_initial: int = 15,
    n_iterations: int = 40,
    acquisition_candidates: int = 2000,
    exploration: float = 0.01,
    invalid_penalty: float = 100.0,
) -> Tuple[Optional[AnalogyCandidate], pd.DataFrame]:
    """Solve a regression-likelihood analogy with Bayesian optimization.

    The optimized vector is

        (z, y, z_prime, y_prime),

    where x=(z,y) and x_prime=(z_prime,y_prime).

    A separate Bayesian optimization is run for each orientation pair
    (sign_ab, sign_ac).
    """

    if n_initial < 2:
        raise ValueError("n_initial must be at least 2.")

    if n_iterations < 0:
        raise ValueError("n_iterations must be nonnegative.")

    if acquisition_candidates < 1:
        raise ValueError(
            "acquisition_candidates must be positive."
        )

    z_min, z_max = predictor_bounds
    y_min, y_max = response_bounds

    if not z_min < z_max:
        raise ValueError(
            "predictor_bounds must satisfy lower < upper."
        )

    if not y_min < y_max:
        raise ValueError(
            "response_bounds must satisfy lower < upper."
        )

    # Search coordinates:
    # [z, y, z_prime, y_prime]
    lower_bounds = np.array(
        [z_min, y_min, z_min, y_min],
        dtype=float,
    )

    upper_bounds = np.array(
        [z_max, y_max, z_max, y_max],
        dtype=float,
    )

    records: List[Dict[str, Any]] = []
    accepted_candidates: List[AnalogyCandidate] = []

    for sign_ab, sign_ac in itertools.product(
        (-1, +1),
        repeat=2,
    ):
        # The Gaussian process works in the normalized cube [0,1]^4.
        evaluated_unit_points: List[np.ndarray] = []
        evaluated_objectives: List[float] = []

        # Keep successful candidate objects so that the returned best
        # candidate contains its generated D particle sets.
        successful_candidates: List[AnalogyCandidate] = []

        def evaluate_unit_point(
            unit_point: np.ndarray,
        ) -> float:
            physical_point = _unit_to_bounds(
                unit_point,
                lower_bounds,
                upper_bounds,
            )

            z, y, z_prime, y_prime = physical_point

            x = (float(z), float(y))
            x_prime = (
                float(z_prime),
                float(y_prime),
            )

            candidate = evaluate_candidate(
                theta_A=theta_A,
                theta_B=theta_B,
                theta_C=theta_C,
                x=x,
                x_prime=x_prime,
                sign_ab=sign_ab,
                sign_ac=sign_ac,
                log_likelihood=log_likelihood,
                rng=rng,
                distance_method=distance_method,
                n_particles=n_particles,
                min_ess=min_ess,
            )

            if candidate is None:
                records.append({
                    "z": z,
                    "y": y,
                    "z_prime": z_prime,
                    "y_prime": y_prime,
                    "sign_ab": sign_ab,
                    "sign_ac": sign_ac,
                    "distance_ab": np.nan,
                    "distance_ac": np.nan,
                    "distance_d": np.nan,
                    "objective": invalid_penalty,
                    "accepted": False,
                    "valid": False,
                    "ess_ab": np.nan,
                    "ess_ac": np.nan,
                    "ess_d_from_b": np.nan,
                    "ess_d_from_c": np.nan,
                })

                return float(invalid_penalty)

            accepted = (
                candidate.distance_ab <= epsilon
                and candidate.distance_ac <= epsilon
                and candidate.distance_d <= epsilon
            )

            records.append({
                "z": z,
                "y": y,
                "z_prime": z_prime,
                "y_prime": y_prime,
                "sign_ab": sign_ab,
                "sign_ac": sign_ac,
                "distance_ab": candidate.distance_ab,
                "distance_ac": candidate.distance_ac,
                "distance_d": candidate.distance_d,
                "objective": candidate.objective,
                "accepted": accepted,
                "valid": True,
                "ess_ab": candidate.ess_ab,
                "ess_ac": candidate.ess_ac,
                "ess_d_from_b": candidate.ess_d_from_b,
                "ess_d_from_c": candidate.ess_d_from_c,
            })

            successful_candidates.append(candidate)

            if accepted:
                accepted_candidates.append(candidate)

            return candidate.objective

        # Random initialization.
        initial_points = rng.uniform(
            low=0.0,
            high=1.0,
            size=(n_initial, 4),
        )

        for point in initial_points:
            objective = evaluate_unit_point(point)

            evaluated_unit_points.append(point)
            evaluated_objectives.append(objective)

        # Bayesian optimization iterations.
        for _ in range(n_iterations):
            X = np.asarray(
                evaluated_unit_points,
                dtype=float,
            )

            y_objective = np.asarray(
                evaluated_objectives,
                dtype=float,
            )

            kernel = (
                ConstantKernel(
                    constant_value=1.0,
                    constant_value_bounds=(1e-3, 1e3),
                )
                * Matern(
                    length_scale=np.ones(4),
                    length_scale_bounds=(1e-2, 10.0),
                    nu=2.5,
                )
                + WhiteKernel(
                    noise_level=1e-3,
                    noise_level_bounds=(1e-8, 1.0),
                )
            )

            model = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                alpha=1e-6,
                n_restarts_optimizer=1,
                random_state=int(
                    rng.integers(0, 2**31 - 1)
                ),
            )

            model.fit(X, y_objective)

            candidate_pool = rng.uniform(
                low=0.0,
                high=1.0,
                size=(acquisition_candidates, 4),
            )

            acquisition = _expected_improvement(
                model=model,
                points=candidate_pool,
                best_observed=float(
                    np.min(y_objective)
                ),
                exploration=exploration,
            )

            next_point = candidate_pool[
                int(np.argmax(acquisition))
            ]

            next_objective = evaluate_unit_point(
                next_point
            )

            evaluated_unit_points.append(next_point)
            evaluated_objectives.append(
                next_objective
            )

    results = pd.DataFrame(records)

    if results.empty:
        return None, results

    results = results.sort_values(
        "objective"
    ).reset_index(drop=True)

    if not accepted_candidates:
        return None, results

    best = min(
        accepted_candidates,
        key=lambda candidate: candidate.objective,
    )

    return best, results