import numpy as np
from scipy.special import logsumexp
from dataclasses import dataclass
from typing import Tuple, Optional, Callable



@dataclass
class UpdateResult:
    particles: np.ndarray
    normalized_weights: np.ndarray
    ess: float
    success: bool
    message: str = ""


def normalize_log_weights(log_w: np.ndarray) -> Tuple[np.ndarray, bool]:
    if not np.all(np.isfinite(log_w)):
        finite = np.isfinite(log_w)
        if not np.any(finite):
            return np.empty(0), False
        floor = np.min(log_w[finite]) - 50.0
        log_w = np.where(finite, log_w, floor)

    log_norm = logsumexp(log_w)
    weights = np.exp(log_w - log_norm)

    valid = (
        np.all(np.isfinite(weights))
        and np.all(weights >= 0)
        and weights.sum() > 0
    )
    return weights, valid


def weighted_resample(
    particles: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
    n_output: Optional[int] = None
) -> np.ndarray:
    if n_output is None:
        n_output = len(particles)
    indices = rng.choice(
        len(particles),
        size=n_output,
        replace=True,
        p=weights,
    )
    return particles[indices]

def signed_particle_update(
    particles: np.ndarray,
    x: float,
    sign: int,
    log_likelihood: Callable[[float, np.ndarray], np.ndarray],
    rng: np.random.Generator,
    n_output: Optional[int] = None,
    min_ess: float = 5.0,
) -> UpdateResult:
    """
    Approximate T_x^sign(p), where sign=+1 is a forward update
    and sign=-1 is an inverse-likelihood update.
    """
    if sign not in (-1, +1):
        raise ValueError("sign must be either -1 or +1")

    particles = np.asarray(particles, dtype=float)
    log_w = sign * log_likelihood(x, particles)
    weights, valid = normalize_log_weights(log_w)

    if not valid:
        return UpdateResult(
            particles=np.empty(0),
            normalized_weights=np.empty(0),
            ess=0.0,
            success=False,
            message="The importance weights could not be normalized.",
        )

    ess = 1.0 / np.sum(weights**2)

    if ess < min_ess:
        return UpdateResult(
            particles=np.empty(0),
            normalized_weights=weights,
            ess=ess,
            success=False,
            message=f"Weight degeneracy: ESS={ess:.2f} < {min_ess:.2f}.")

    resampled = weighted_resample(particles, weights, rng, n_output=n_output)

    return UpdateResult(
        particles=resampled,
        normalized_weights=weights,
        ess=ess,
        success=True)