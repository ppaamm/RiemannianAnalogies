import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


###############################################################################
# Basic SPD matrix operations
###############################################################################


def symmetrize(A):
    """Numerically enforce symmetry."""
    A = np.asarray(A, dtype=float)
    return 0.5 * (A + A.T)


def check_square(A):
    """Check that A is a square matrix."""
    A = np.asarray(A, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(
            f"Expected a square matrix, got shape {A.shape}."
        )

    return A


def is_spd(A, tol=1e-12):
    """
    Check whether A is symmetric positive definite.
    """
    A = check_square(A)
    A = symmetrize(A)

    eigenvalues = np.linalg.eigvalsh(A)
    return np.all(eigenvalues > tol)


def check_spd(A, name="A", tol=1e-12):
    """
    Validate and return an SPD matrix.
    """
    A = check_square(A)
    A = symmetrize(A)

    eigenvalues = np.linalg.eigvalsh(A)

    if np.min(eigenvalues) <= tol:
        raise ValueError(
            f"{name} is not positive definite. "
            f"Smallest eigenvalue: {np.min(eigenvalues):.3e}"
        )

    return A


def spd_function(A, function, tol=1e-12):
    """
    Apply a scalar function to the eigenvalues of an SPD matrix.

    Parameters
    ----------
    A : ndarray, shape (n, n)
        Symmetric positive-definite matrix.

    function : callable
        Scalar function applied to the eigenvalues.

    tol : float
        Lower threshold used when validating positive definiteness.
    """
    A = check_spd(A, tol=tol)

    eigenvalues, eigenvectors = np.linalg.eigh(A)
    transformed = function(eigenvalues)

    result = (
        eigenvectors
        @ np.diag(transformed)
        @ eigenvectors.T
    )

    return symmetrize(result)


def spd_sqrt(A):
    """Principal square root of an SPD matrix."""
    return spd_function(A, np.sqrt)


def spd_inv_sqrt(A):
    """Inverse of the principal square root of an SPD matrix."""
    return spd_function(A, lambda x: 1.0 / np.sqrt(x))


def spd_inverse(A):
    """Inverse of an SPD matrix."""
    return spd_function(A, lambda x: 1.0 / x)


def spd_log(A):
    """Principal matrix logarithm of an SPD matrix."""
    return spd_function(A, np.log)


def symmetric_exp(S):
    """
    Matrix exponential of a real symmetric matrix.
    """
    S = check_square(S)
    S = symmetrize(S)

    eigenvalues, eigenvectors = np.linalg.eigh(S)

    result = (
        eigenvectors
        @ np.diag(np.exp(eigenvalues))
        @ eigenvectors.T
    )

    return symmetrize(result)


###############################################################################
# Affine-invariant Riemannian geometry
###############################################################################


def spd_geodesic(P, Q, t):
    """
    Point at time t on the affine-invariant geodesic from P to Q.

    gamma(t) =
        P^(1/2)
        (P^(-1/2) Q P^(-1/2))^t
        P^(1/2)

    Parameters
    ----------
    P, Q : ndarray, shape (n, n)
        SPD matrices.

    t : float
        Geodesic parameter. Values in [0, 1] interpolate between P and Q.
        Values outside [0, 1] perform geodesic extrapolation.
    """
    P = check_spd(P, name="P")
    Q = check_spd(Q, name="Q")

    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape.")

    P_sqrt = spd_sqrt(P)
    P_inv_sqrt = spd_inv_sqrt(P)

    relative = P_inv_sqrt @ Q @ P_inv_sqrt
    relative = symmetrize(relative)

    relative_power = spd_function(
        relative,
        lambda x: x**t,
    )

    result = P_sqrt @ relative_power @ P_sqrt
    return symmetrize(result)


def spd_midpoint(P, Q):
    """
    Affine-invariant geometric mean P # Q.

    This is the midpoint of the geodesic joining P and Q.
    """
    return spd_geodesic(P, Q, 0.5)


def spd_distance(P, Q):
    """
    Affine-invariant Riemannian distance between two SPD matrices.

    d(P, Q) =
        || log(P^(-1/2) Q P^(-1/2)) ||_F
    """
    P = check_spd(P, name="P")
    Q = check_spd(Q, name="Q")

    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape.")

    P_inv_sqrt = spd_inv_sqrt(P)
    relative = P_inv_sqrt @ Q @ P_inv_sqrt
    relative = symmetrize(relative)

    return np.linalg.norm(spd_log(relative), ord="fro")


def spd_log_map(P, Q):
    """
    Riemannian logarithm of Q at P for the affine-invariant metric.

    Log_P(Q) =
        P^(1/2)
        log(P^(-1/2) Q P^(-1/2))
        P^(1/2)
    """
    P = check_spd(P, name="P")
    Q = check_spd(Q, name="Q")

    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape.")

    P_sqrt = spd_sqrt(P)
    P_inv_sqrt = spd_inv_sqrt(P)

    relative = P_inv_sqrt @ Q @ P_inv_sqrt
    relative = symmetrize(relative)

    result = P_sqrt @ spd_log(relative) @ P_sqrt
    return symmetrize(result)


def spd_exp_map(P, V):
    """
    Riemannian exponential at P applied to tangent vector V.

    Exp_P(V) =
        P^(1/2)
        exp(P^(-1/2) V P^(-1/2))
        P^(1/2)

    V must be symmetric.
    """
    P = check_spd(P, name="P")
    V = check_square(V)
    V = symmetrize(V)

    if P.shape != V.shape:
        raise ValueError("P and V must have the same shape.")

    P_sqrt = spd_sqrt(P)
    P_inv_sqrt = spd_inv_sqrt(P)

    normalized_tangent = P_inv_sqrt @ V @ P_inv_sqrt
    normalized_tangent = symmetrize(normalized_tangent)

    result = (
        P_sqrt
        @ symmetric_exp(normalized_tangent)
        @ P_sqrt
    )

    return symmetrize(result)


def spd_geodesic_symmetry(P, X):
    """
    Geodesic symmetry of X around the SPD matrix P.

    s_P(X) = P X^(-1) P

    Equivalently,

        s_P(X) = Exp_P(-Log_P(X)).
    """
    P = check_spd(P, name="P")
    X = check_spd(X, name="X")

    if P.shape != X.shape:
        raise ValueError("P and X must have the same shape.")

    result = P @ spd_inverse(X) @ P
    return symmetrize(result)


###############################################################################
# SPD analogy
###############################################################################


def analogy_spd(A, B, C):
    """
    Solve the SPD-valued analogical equation

        A : B :: C : D

    under the midpoint-based symmetric-space definition.

    The construction is:

        M = midpoint(B, C),
        D = s_M(A) = M A^(-1) M.

    Parameters
    ----------
    A, B, C : ndarray, shape (n, n)
        Symmetric positive-definite matrices.

    Returns
    -------
    D : ndarray, shape (n, n)
        Solution of the analogical equation.

    M : ndarray, shape (n, n)
        Geodesic midpoint of B and C.
    """
    A = check_spd(A, name="A")
    B = check_spd(B, name="B")
    C = check_spd(C, name="C")

    if not (A.shape == B.shape == C.shape):
        raise ValueError("A, B, and C must have the same shape.")

    M = spd_midpoint(B, C)
    D = spd_geodesic_symmetry(M, A)

    return D, M


def analogy_spd_direct(A, B, C):
    B_sqrt = spd_sqrt(B)
    B_inv_sqrt = spd_inv_sqrt(B)

    relative = B_inv_sqrt @ C @ B_inv_sqrt
    M = B_sqrt @ spd_sqrt(relative) @ B_sqrt

    D = M @ np.linalg.inv(A) @ M

    return symmetrize(D), symmetrize(M)



###############################################################################
# Verification
###############################################################################


def verify_spd_analogy(A, B, C, D, atol=1e-8):
    """
    Numerically verify the midpoint characterization of the analogy.

    A : B :: C : D holds when B and C have the same midpoint
    as A and D.
    """
    midpoint_bc = spd_midpoint(B, C)
    midpoint_ad = spd_midpoint(A, D)

    midpoint_error = np.linalg.norm(
        midpoint_bc - midpoint_ad,
        ord="fro",
    )

    distance_error = abs(
        spd_distance(A, midpoint_bc)
        - spd_distance(D, midpoint_bc)
    )

    return {
        "valid": midpoint_error <= atol,
        "midpoint_error": midpoint_error,
        "symmetry_distance_error": distance_error,
        "minimum_eigenvalue_D": np.min(np.linalg.eigvalsh(D)),
    }



###############################################################################
# Visualization
###############################################################################


def check_spd_2d(Sigma, name="Sigma", tol=1e-12):
    """
    Validate a 2 x 2 symmetric positive-definite matrix.
    """
    Sigma = np.asarray(Sigma, dtype=float)

    if Sigma.shape != (2, 2):
        raise ValueError(
            f"{name} must have shape (2, 2), got {Sigma.shape}."
        )

    Sigma = 0.5 * (Sigma + Sigma.T)
    eigenvalues = np.linalg.eigvalsh(Sigma)

    if np.min(eigenvalues) <= tol:
        raise ValueError(
            f"{name} is not positive definite. "
            f"Eigenvalues: {eigenvalues}"
        )

    return Sigma



def ellipse_parameters(Sigma, level=1.0):
    """
    Convert a 2 x 2 SPD matrix into ellipse parameters.

    The represented ellipse is

        x.T @ inv(Sigma) @ x = level**2.

    Parameters
    ----------
    Sigma : ndarray, shape (2, 2)
        SPD matrix.

    level : float
        Radius in Mahalanobis units. For covariance matrices:
            level = 1.0 gives the one-standard-deviation ellipse.

    Returns
    -------
    width : float
        Full length of the major axis.

    height : float
        Full length of the minor axis.

    angle : float
        Rotation angle in degrees.
    """
    Sigma = check_spd_2d(Sigma)

    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)

    # Sort from largest to smallest eigenvalue.
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    major_direction = eigenvectors[:, 0]

    width = 2.0 * level * np.sqrt(eigenvalues[0])
    height = 2.0 * level * np.sqrt(eigenvalues[1])

    angle = np.degrees(
        np.arctan2(major_direction[1], major_direction[0])
    )

    return width, height, angle


def ellipse_extent(Sigma, level=1.0):
    """
    Return the exact horizontal and vertical half-extents of the ellipse.

    For

        x.T @ inv(Sigma) @ x = level**2,

    the maximum absolute coordinates are

        max |x_1| = level * sqrt(Sigma[0, 0]),
        max |x_2| = level * sqrt(Sigma[1, 1]).
    """
    Sigma = check_spd_2d(Sigma)

    x_extent = level * np.sqrt(Sigma[0, 0])
    y_extent = level * np.sqrt(Sigma[1, 1])

    return x_extent, y_extent


def plot_spd_analogy(
    A,
    B,
    C,
    D,
    level=1.0,
    padding=0.12,
    output_prefix=None,
    file_format="pdf",
    dpi=300,
    fill=False,
    show_center=False,
    show_titles=False,
    transparent=True,
):
    """
    Plot four 2 x 2 SPD matrices as covariance ellipses.

    Four separate figures are produced. All four figures use exactly the
    same coordinate limits, figure size, and aspect ratio, allowing direct
    visual comparison.

    The coordinate axes, ticks, and frame are hidden.

    Parameters
    ----------
    A, B, C, D : ndarray, shape (2, 2)
        SPD matrices.

    level : float, default=1.0
        Mahalanobis radius of the displayed ellipse.

    padding : float, default=0.12
        Relative margin added around the largest ellipse.

    output_prefix : str or None
        When provided, the four figures are saved as

            <output_prefix>_A.<file_format>
            <output_prefix>_B.<file_format>
            <output_prefix>_C.<file_format>
            <output_prefix>_D.<file_format>

    file_format : str, default="pdf"
        Output format, for example "pdf", "png", or "svg".

    dpi : int, default=300
        Resolution for raster formats.

    fill : bool, default=False
        Whether to fill the ellipses.

    show_center : bool, default=False
        Whether to draw the ellipse center.

    show_titles : bool, default=False
        Whether to show A, B, C, or D above each ellipse.

    transparent : bool, default=True
        Whether saved figures have a transparent background.

    Returns
    -------
    figures : dict
        Dictionary mapping "A", "B", "C", and "D" to the corresponding
        Matplotlib figures.
    """
    if level <= 0:
        raise ValueError("level must be strictly positive.")

    matrices = {
        "A": check_spd_2d(A, name="A"),
        "B": check_spd_2d(B, name="B"),
        "C": check_spd_2d(C, name="C"),
        "D": check_spd_2d(D, name="D"),
    }

    # Determine common limits from all four ellipses.
    extents = [
        ellipse_extent(Sigma, level=level)
        for Sigma in matrices.values()
    ]

    max_x_extent = max(x_extent for x_extent, _ in extents)
    max_y_extent = max(y_extent for _, y_extent in extents)

    # Use a square common coordinate window. This ensures that all figures
    # have not only identical limits, but also identical physical scales.
    max_extent = max(max_x_extent, max_y_extent)
    limit = max_extent * (1.0 + padding)

    x_limits = (-limit, limit)
    y_limits = (-limit, limit)

    figures = {}

    for label, Sigma in matrices.items():
        width, height, angle = ellipse_parameters(
            Sigma,
            level=level,
        )

        fig, ax = plt.subplots(figsize=(4, 4))

        ellipse = Ellipse(
            xy=(0.0, 0.0),
            width=width,
            height=height,
            angle=angle,
            fill=fill,
            linewidth=2.5,
            facecolor="none" if not fill else None,
        )

        ax.add_patch(ellipse)

        if show_center:
            ax.scatter(
                [0.0],
                [0.0],
                s=25,
                zorder=3,
            )

        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)
        ax.set_aspect("equal", adjustable="box")

        if show_titles:
            ax.set_title(label)

        ax.axis("off")
        fig.subplots_adjust(
            left=0,
            right=1,
            bottom=0,
            top=1,
        )

        if output_prefix is not None:
            filename = (
                f"{output_prefix}_{label}.{file_format}"
            )

            fig.savefig(
                filename,
                format=file_format,
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=0,
                transparent=transparent,
            )

        figures[label] = fig

    plt.show()

    return figures


###############################################################################
# Example
###############################################################################


if __name__ == "__main__":

    A = np.array([
        [2.0, 0.0],
        [0.0, 1.0],
    ])
    
    B = np.array([
        [3.0, 1.0],
        [1.0, 1.0],
    ])
    
    C = np.array([
        [1.0, -0.3],
        [-0.3, 2.0],
    ])

    D, M = analogy_spd(A, B, C)

    np.set_printoptions(precision=6, suppress=True)

    print("A =")
    print(A)

    print("\nB =")
    print(B)

    print("\nC =")
    print(C)

    print("\nMidpoint M of B and C =")
    print(M)

    print("\nAnalogical solution D =")
    print(D)

    verification = verify_spd_analogy(A, B, C, D)

    print("\nVerification:")
    for key, value in verification.items():
        print(f"{key}: {value}")
        
        
    plot_spd_analogy(A, B, C, D, level=1.0, output_prefix="spd_analogy", file_format="png")