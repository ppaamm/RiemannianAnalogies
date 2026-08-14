import numpy as np
import pandas as pd
from method.analogy import solve_analogy_bo
from distributions.likelihoods import LinearRegressionLikelihood
from distributions.distributions import NormalParameters, solve_analogy_normal
from time import perf_counter
from matplotlib import pyplot as plt

rng = np.random.default_rng(42) 




n_analogies = 5000
n_samples = 100


# Parameters of the chosen normal distributions

min_mean = -5
max_mean = 5
min_sigma2 = 0.001
max_sigma2 = 1.5
generation_predictor_bounds = (0.2, 0.8)
generation_coefficient_bounds = (-3.0, 3.0)


# Parameters of the search grid

#predictor_grid = np.linspace(0.1, 5.0, 15)
#response_grid = np.linspace(-15.0, 15.0, 31)

#x_grid = [
#    (float(z), float(y))
#    for z in predictor_grid
#    for y in response_grid
#]

#x_prime_grid = x_grid.copy()



predictor_bounds = (0.05, 5.0)
response_bounds = (-20.0, 20.0)



# Parameters of the analogical solver

EPSILON = 0.5
n_particles = 1500
min_ess = 15.0



# Parameters of the BO

n_initial=15
n_iterations=40
acquisition_candidates=2000
exploration=0.01
invalid_penalty=100.0



# Configuration of the likelihood

sigma_likelihood = 1.0
likelihood = LinearRegressionLikelihood(sigma=sigma_likelihood)









def generate_normal_parameter(min_mean: float, 
                              max_mean: float, 
                              min_sigma2: float, 
                              max_sigma2: float):
    mu = rng.uniform(min_mean, max_mean)
    sigma2 = rng.uniform(min_sigma2, max_sigma2)
    return NormalParameters(mu, sigma2)




def generate_reachable_normal_analogy(
    rng: np.random.Generator,
    likelihood: LinearRegressionLikelihood,
    min_mean: float,
    max_mean: float,
    min_sigma2: float,
    max_sigma2: float,
    predictor_bounds: tuple[float, float],
    coefficient_bounds: tuple[float, float],
) -> dict:
    """
    Generate a reachable analogy

        A : B :: C : D

    using two forward linear-regression likelihood updates.

    First sample A and two observations

        x       = (z,  y),
        x_prime = (z', y').

    Then construct

        eta_B = eta_A + Delta(x),
        eta_C = eta_A + Delta(x'),
        eta_D = eta_A + Delta(x) + Delta(x').

    Therefore,

        eta_D = eta_B + eta_C - eta_A,

    and all four relevant transformations are forward updates.
    """

    # Sample the initial Gaussian A.
    p_a = NormalParameters(
        mu=float(rng.uniform(min_mean, max_mean)),
        sigma2=float(rng.uniform(min_sigma2, max_sigma2))
    )

    # Sample the first likelihood observation.
    z = float(rng.uniform(*predictor_bounds))
    coefficient = float(rng.uniform(*coefficient_bounds))

    # y / z = coefficient.
    y = z * coefficient
    x = (z, y)

    # Sample the second likelihood observation.
    z_prime = float(rng.uniform(*predictor_bounds))

    coefficient_prime = float(rng.uniform(*coefficient_bounds))

    y_prime = z_prime * coefficient_prime
    x_prime = (z_prime, y_prime)

    # Compute the exact natural increments using the likelihood itself.
    delta = np.asarray(likelihood.natural_increment(x), dtype=float)

    delta_prime = np.asarray(likelihood.natural_increment(x_prime), dtype=float)

    eta_a = p_a.natural_parameters()

    # Construct the three remaining Gaussian distributions.
    p_b = NormalParameters.from_natural_parameters(eta_a + delta)

    p_c = NormalParameters.from_natural_parameters(eta_a + delta_prime)

    p_d = NormalParameters.from_natural_parameters(eta_a + delta + delta_prime)

    return {
        "p_a": p_a,
        "p_b": p_b,
        "p_c": p_c,
        "p_d": p_d,

        "x": x,
        "x_prime": x_prime,

        "delta": delta,
        "delta_prime": delta_prime,

        # All generated transformations are forward updates.
        "sign_ab": +1,
        "sign_ac": +1,

        # Generation diagnostics.
        "coefficient": coefficient,
        "coefficient_prime": coefficient_prime,
    }






records = []

for analogy_id in range(n_analogies):
    # 1. Generate a valid analytical analogy.
    # p_a = generate_normal_parameter(min_mean, max_mean, min_sigma2, max_sigma2)
    # p_b = generate_normal_parameter(min_mean, max_mean, min_sigma2, max_sigma2)
    # p_c = generate_normal_parameter(min_mean, max_mean, min_sigma2, max_sigma2)
    # analytical_solutions = solve_analogy_normal(p_a, p_b, p_c)
    
    # Reject triples outside the analytical support.
    # if len(analytical_solutions) != 1:
    #     continue
    # p_d_analytical = analytical_solutions[0]
    
    generated = generate_reachable_normal_analogy(
        rng=rng,
        likelihood=likelihood,
        min_mean=min_mean,
        max_mean=max_mean,
        min_sigma2=min_sigma2,
        max_sigma2=max_sigma2,
        predictor_bounds=generation_predictor_bounds,
        coefficient_bounds=generation_coefficient_bounds
    )

    p_a = generated["p_a"]
    p_b = generated["p_b"]
    p_c = generated["p_c"]
    p_d_analytical = generated["p_d"]




    # 2. Generate samples from A, B, and C.
    theta_a = p_a.sample_from_distribution(n_samples, rng)
    theta_b = p_b.sample_from_distribution(n_samples, rng)
    theta_c = p_c.sample_from_distribution(n_samples, rng)

    # 3. Run the numerical solver.
    start = perf_counter()
    
    
    # best, solutions = solve_analogy_grid(
    #     theta_A=theta_a,
    #     theta_B=theta_b,
    #     theta_C=theta_c,
    #     log_likelihood=likelihood.log_likelihood,
    #     x_grid=x_grid,
    #     x_prime_grid=x_prime_grid,
    #     epsilon=EPSILON,
    #     rng=rng,
    #     distance_method="wasserstein",
    #     n_particles=n_particles,
    #     min_ess=15.0,
    # )
    
    
    best, optimization_history = solve_analogy_bo(
        theta_A=theta_a,
        theta_B=theta_b,
        theta_C=theta_c,
        log_likelihood=likelihood.log_likelihood,
    
        predictor_bounds=predictor_bounds,
        response_bounds=response_bounds,
    
        epsilon=EPSILON,
        rng=rng,
    
        distance_method="wasserstein",
        n_particles=n_particles,
        min_ess=min_ess,
    
        n_initial=n_initial,
        n_iterations=n_iterations,
        acquisition_candidates=acquisition_candidates,
        exploration=exploration,
        invalid_penalty=invalid_penalty,
    )
    
    solver_time = perf_counter() - start

    # 4. Store failure explicitly.
    if best is None:
        records.append({
            "analogy_id": analogy_id,
            "success": False,
            "solver_time": solver_time,
        })
        continue

    # 5. Combine the two numerical constructions of D and fit a normal.
    theta_d_b = best.d_from_b
    theta_d_c = best.d_from_c
    
    # Both paths normally contain n_particles samples, so concatenation
    # gives them equal weight.
    theta_d = np.concatenate((theta_d_b, theta_d_c))
    
    # Maximum-likelihood estimates for a normal distribution.
    mu_hat = np.mean(theta_d)
    sigma2_hat = np.var(theta_d, ddof=0)
    sigma_hat = np.sqrt(sigma2_hat)
    
    # Optional: estimate each path separately to measure their agreement.
    mu_hat_b = np.mean(theta_d_b)
    sigma_hat_b = np.std(theta_d_b, ddof=0)
    
    mu_hat_c = np.mean(theta_d_c)
    sigma_hat_c = np.std(theta_d_c, ddof=0)
    
    z_hat, y_hat = best.x
    z_prime_hat, y_prime_hat = best.x_prime

    # 6. Compute metrics.
    sigma_d_analytical = np.sqrt(p_d_analytical.sigma2)

    records.append({
        "analogy_id": analogy_id,
        "success": True,
    
        "mu_d_analytical": p_d_analytical.mu,
        "sigma2_d_analytical": p_d_analytical.sigma2,
        "sigma_d_analytical": sigma_d_analytical,
    
        "mu_d_numerical": mu_hat,
        "sigma2_d_numerical": sigma2_hat,
        "sigma_d_numerical": sigma_hat,
    
        "mean_absolute_error": abs(
            mu_hat - p_d_analytical.mu
        ),
        "std_absolute_error": abs(
            sigma_hat - sigma_d_analytical
        ),
    
        "gaussian_w2": np.sqrt(
            (mu_hat - p_d_analytical.mu) ** 2
            + (sigma_hat - sigma_d_analytical) ** 2
        ),
    
        "mu_d_from_b": mu_hat_b,
        "sigma_d_from_b": sigma_hat_b,
        "mu_d_from_c": mu_hat_c,
        "sigma_d_from_c": sigma_hat_c,
        "path_mean_difference": abs(mu_hat_b - mu_hat_c),
        "path_std_difference": abs(sigma_hat_b - sigma_hat_c),
    
        "path_distance": best.distance_d,
        "solver_time": solver_time,
        "orientation_ab": best.sign_ab,
        "orientation_ac": best.sign_ac,
        "z_hat": z_hat,
        "y_hat": y_hat,
        "z_prime_hat": z_prime_hat,
        "y_prime_hat": y_prime_hat,
        "ess_d_from_b": best.ess_d_from_b,
        "ess_d_from_c": best.ess_d_from_c,
    })
    
    if analogy_id % 100 == 0:
        results = pd.DataFrame(records)
        results.to_csv("normal_validation_temp.csv", index=False)
        

results = pd.DataFrame(records)
results.to_csv("normal_validation_results.csv", index=False)





###############################################################################
## PLOTS
###############################################################################


# General columns
SUCCESS_COLUMN = "success"
ERROR_COLUMN = "gaussian_w2"

# Ground-truth and recovered Gaussian parameters
TRUE_MEAN_COLUMN = "mu_d_analytical"
RECOVERED_MEAN_COLUMN = "mu_d_numerical"

TRUE_VARIANCE_COLUMN = "sigma2_d_analytical"
RECOVERED_VARIANCE_COLUMN = "sigma2_d_numerical"

# Effective sample sizes
ESS_B_COLUMN = "ess_d_from_b"
ESS_C_COLUMN = "ess_d_from_c"

# Likelihood standard deviation used in the experiment
SIGMA_LIKELIHOOD = 1.0

# Number of bins for the success-rate plot
N_STRENGTH_BINS = 8




def require_columns(dataframe: pd.DataFrame, columns: list[str]) -> None:
    """Raise an informative error when required columns are absent."""
    missing = [column for column in columns if column not in dataframe.columns]

    if missing:
        raise ValueError(
            "The following columns are missing from the results file:\n"
            f"{missing}\n\n"
            "Available columns are:\n"
            f"{dataframe.columns.tolist()}"
        )
        
def add_identity_line(x: pd.Series, y: pd.Series) -> None:
    """Add the line y=x over the joint range of x and y."""
    lower = min(x.min(), y.min())
    upper = max(x.max(), y.max())

    margin = 0.05 * (upper - lower)

    if margin == 0:
        margin = 1.0

    lower -= margin
    upper += margin

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        label="Identity",
    )

    plt.xlim(lower, upper)
    plt.ylim(lower, upper)
        
def save_figure(filename: str) -> None:
    """Save the current figure as PNG and PDF."""
    #OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(
        f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.savefig(
        f"{filename}.pdf",
        bbox_inches="tight",
    )
    plt.show()
    plt.close()




# Conservative ESS: both paths need to remain numerically reliable.
results["minimum_ess"] = results[
    [ESS_B_COLUMN, ESS_C_COLUMN]
].min(axis=1)

successful = results.loc[results[SUCCESS_COLUMN]].copy()

if successful.empty:
    raise ValueError(
        "There are no successful cases, so the recovery-error plots "
        "cannot be generated."
    )
    
    
    
# ============================================================
# Plot 2: analytical versus recovered mean
# ============================================================

mean_data = successful[
    [TRUE_MEAN_COLUMN, RECOVERED_MEAN_COLUMN]
].dropna()

plt.figure(figsize=(6, 6))
plt.scatter(
    mean_data[TRUE_MEAN_COLUMN],
    mean_data[RECOVERED_MEAN_COLUMN],
    alpha=0.7,
)

add_identity_line(
    mean_data[TRUE_MEAN_COLUMN],
    mean_data[RECOVERED_MEAN_COLUMN],
)

plt.xlabel(r"Analytical target mean $\mu_D$")
plt.ylabel(r"Recovered mean $\widehat{\mu}_D$")
plt.title("Analytical versus recovered mean")
plt.legend()
plt.grid(alpha=0.3)

save_figure("analytical_vs_recovered_mean")


# ============================================================
# Plot 3: analytical versus recovered variance
# ============================================================

variance_data = successful[
    [TRUE_VARIANCE_COLUMN, RECOVERED_VARIANCE_COLUMN]
].dropna()

plt.figure(figsize=(6, 6))
plt.scatter(
    variance_data[TRUE_VARIANCE_COLUMN],
    variance_data[RECOVERED_VARIANCE_COLUMN],
    alpha=0.7,
)

add_identity_line(
    variance_data[TRUE_VARIANCE_COLUMN],
    variance_data[RECOVERED_VARIANCE_COLUMN],
)

plt.xlabel(r"Analytical target variance $\sigma_D^2$")
plt.ylabel(r"Recovered variance $\widehat{\sigma}_D^2$")
plt.title("Analytical versus recovered variance")
plt.legend()
plt.grid(alpha=0.3)

save_figure("analytical_vs_recovered_variance")


# ============================================================
# Plot 4: ESS versus Gaussian Wasserstein error
# ============================================================

plot_data = successful[
    ["minimum_ess", "gaussian_w2"]
].dropna().copy()

plot_data["ess_bin"] = pd.cut(
    plot_data["minimum_ess"],
    bins=np.linspace(
        plot_data["minimum_ess"].min(),
        plot_data["minimum_ess"].max(),
        11,
    ),
    include_lowest=True,
)

binned = (
    plot_data
    .groupby("ess_bin", observed=True)
    .agg(
        mean_ess=("minimum_ess", "mean"),
        median_error=("gaussian_w2", "median"),
        q90_error=("gaussian_w2", lambda x: x.quantile(0.90)),
    )
    .dropna()
)

plt.figure(figsize=(7, 5))

plt.scatter(
    plot_data["minimum_ess"],
    plot_data["gaussian_w2"],
    alpha=0.25,
    s=15,
    label="Individual cases",
)

plt.plot(
    binned["mean_ess"],
    binned["median_error"],
    marker="o",
    linewidth=2,
    label="Binned median",
)

plt.plot(
    binned["mean_ess"],
    binned["q90_error"],
    marker="s",
    linestyle="--",
    linewidth=2,
    label="Binned 90th percentile",
)

plt.xlabel("Minimum ESS over the two paths")
plt.ylabel(r"Gaussian Wasserstein error $W_2$")
plt.title("Approximation error versus effective sample size")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# Wasserstein errors can have a long right tail.
# Uncomment this when a few large errors compress the plot:
#
# plt.yscale("log")

save_figure("wasserstein_error_vs_ess")



## ESS histogram


ess = successful["minimum_ess"].dropna()

plt.figure(figsize=(7, 5))
plt.hist(
    ess,
    bins=np.linspace(0, 100, 21),
    edgecolor="black",
    alpha=0.75,
)

plt.axvline(
    ess.median(),
    linestyle="--",
    linewidth=2,
    label=f"Median = {ess.median():.1f}",
)

plt.xlabel("Minimum ESS over the two paths")
plt.ylabel("Number of solved cases")
plt.title("Distribution of effective sample size")
plt.xlim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


## Wasserstein histogram


errors = successful["gaussian_w2"].dropna()

plt.figure(figsize=(7, 5))
plt.hist(
    errors,
    bins=30,
    edgecolor="black",
    alpha=0.75,
)

plt.axvline(
    errors.median(),
    linestyle="--",
    linewidth=2,
    label=f"Median = {errors.median():.3f}",
)

plt.axvline(
    errors.quantile(0.90),
    linestyle=":",
    linewidth=2,
    label=f"90th percentile = {errors.quantile(0.90):.3f}",
)

plt.xlabel(r"Gaussian Wasserstein error $W_2$")
plt.ylabel("Number of solved cases")
plt.title("Distribution of approximation errors")
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()