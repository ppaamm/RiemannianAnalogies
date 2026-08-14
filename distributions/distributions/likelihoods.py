import numpy as np
from scipy.stats import norm

from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Any, Union, Tuple


class Likelihood(ABC):
    @abstractmethod
    def log_likelihood(self, x: Any, theta: Any) -> float:
        ...
    
    @abstractmethod
    def sample(self, theta: Any, rng: np.random.Generator,) -> Any:
        ...


@dataclass(frozen=True)
class NormalLikelihood(Likelihood):
    sigma: float
    
    
    def log_likelihood(self, x: float, theta: np.ndarray) -> np.ndarray:
        """Return log p(x | theta) for the Gaussian observation model."""
        return norm.logpdf(x, loc=theta, scale=self.sigma)
    
    def sample(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Generate x ~ p(x | theta)."""
        return rng.normal(loc=theta, scale=self.sigma)
    
    
    
RegressionObservation = Union[Tuple[float, float], np.ndarray]
    
@dataclass(frozen=True)
class LinearRegressionLikelihood(Likelihood):
    r"""Gaussian linear-regression likelihood for a scalar coefficient.

    An observation is a pair ``(z, y)`` and the statistical model is

        y | z, theta ~ N(z * theta, sigma^2).

    Consequently, as a function of theta,

        log p((z, y) | theta)
        = const + (z*y/sigma^2) theta
                - (z^2/(2*sigma^2)) theta^2.

    This is the quadratic likelihood used with a normal prior in the paper.

    ``default_predictor`` is used by :meth:`sample`, whose signature is fixed by
    the common Likelihood interface. Use :meth:`sample_observation` when a
    particular predictor z is required.
    """

    sigma: float
    default_predictor: float = 1.0

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError("sigma must be strictly positive.")
        if not np.isfinite(self.default_predictor):
            raise ValueError("default_predictor must be finite.")

    @staticmethod
    def _unpack_observation(x: RegressionObservation) -> Tuple[float, float]:
        observation = np.asarray(x, dtype=float)
        if observation.shape != (2,):
            raise ValueError(
                "A regression observation must be a pair (predictor, response)."
            )

        predictor, response = float(observation[0]), float(observation[1])
        if not np.isfinite(predictor) or not np.isfinite(response):
            raise ValueError("Predictor and response must be finite.")
        return predictor, response

    def log_likelihood(
        self,
        x: RegressionObservation,
        theta: np.ndarray,
    ) -> np.ndarray:
        """Return log p((z, y) | theta), vectorized over theta."""
        predictor, response = self._unpack_observation(x)
        theta = np.asarray(theta, dtype=float)
        return norm.logpdf(
            response,
            loc=predictor * theta,
            scale=self.sigma,
        )

    def sample(self, theta: Any, rng: np.random.Generator) -> Tuple[float, Any]:
        """Sample ``(z, y)`` using ``default_predictor`` as z."""
        return self.sample_observation(
            theta=theta,
            predictor=self.default_predictor,
            rng=rng,
        )

    def sample_observation(
        self,
        theta: Any,
        predictor: float,
        rng: np.random.Generator,
    ) -> Tuple[float, Any]:
        """Sample an observation (z, y) with y ~ N(z*theta, sigma^2)."""
        if not np.isfinite(predictor):
            raise ValueError("predictor must be finite.")

        response = rng.normal(
            loc=predictor * np.asarray(theta),
            scale=self.sigma,
        )
        return float(predictor), response

    def natural_increment(self, x: RegressionObservation) -> np.ndarray:
        r"""Natural-parameter increment induced by one observation.

        For a normal prior with natural parameters
        ``(mu/sigma_prior^2, -1/(2*sigma_prior^2))``, a forward update adds

            (z*y/sigma^2, -z^2/(2*sigma^2)).
        """
        predictor, response = self._unpack_observation(x)
        variance = self.sigma**2
        return np.array(
            [
                predictor * response / variance,
                -0.5 * predictor**2 / variance,
            ],
            dtype=float,
        )