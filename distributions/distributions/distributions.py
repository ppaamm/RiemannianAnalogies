import numpy as np
from dataclasses import dataclass

@dataclass
class NormalParameters:
    mu: float
    sigma2: float
    
    def __post_init__(self) -> None:
        if self.sigma2 <= 0:
            raise ValueError("sigma2 must be strictly positive.")
    
    def natural_parameters(self):
        return np.array([ self.mu / self.sigma2, -0.5 / self.sigma2 ])
    
    @staticmethod
    def from_natural_parameters(natural_parameters: np.ndarray):
        sigma2 = - 0.5 / natural_parameters[1]
        mu = natural_parameters[0] * sigma2
        return NormalParameters(mu, sigma2)


    def sample_from_distribution(self, n_points: int, rng: np.random.Generator):
        return rng.normal(loc=self.mu, scale=np.sqrt(self.sigma2), size=n_points)
    
    
    
def solve_analogy_normal(p_A: NormalParameters, 
                         p_B: NormalParameters, 
                         p_C: NormalParameters):
    D_natural = p_C.natural_parameters() + p_B.natural_parameters() - p_A.natural_parameters()
    if D_natural[1] >= 0: return []
    solutions = [NormalParameters.from_natural_parameters(D_natural)]
    if p_B == p_C: solutions.append(p_A)
    return solutions