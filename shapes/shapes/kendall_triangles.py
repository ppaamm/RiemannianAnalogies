import numpy as np
import matplotlib.pyplot as plt


###############################################################################
##  Operations on the sphere
###############################################################################


def spherical_to_cartesian(theta, phi):
    """Convert spherical coordinates to a Cartesian point on the unit sphere."""
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.array([x, y, z], dtype=float)


def cartesian_to_spherical(x, y, z):
    """Convert a Cartesian point to spherical coordinates theta, phi."""
    r = np.sqrt(x**2 + y**2 + z**2)
    if r < 1e-12:
        raise ValueError("Cannot convert the zero vector to spherical coordinates.")
    phi = np.arccos(np.clip(z / r, -1.0, 1.0))
    theta = np.arctan2(y, x)
    return theta, phi


def proj_to_tangent(p, w):
    """Project vector w onto the tangent space at point p on the unit sphere."""
    p = p / np.linalg.norm(p)
    return w - np.dot(p, w) * p


def exp_map(p, v):
    """Exponential map on the unit sphere at point p, applied to tangent vector v."""
    p = p / np.linalg.norm(p)
    v = proj_to_tangent(p, v)
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-10:
        return p
    return np.cos(v_norm) * p + np.sin(v_norm) * (v / v_norm)


def log_map(p, q):
    """Logarithmic map on the unit sphere at point p, mapping q to a tangent vector at p."""
    p = p / np.linalg.norm(p)
    q = q / np.linalg.norm(q)
    dot = np.clip(np.dot(p, q), -1.0, 1.0)
    theta = np.arccos(dot)
    if theta < 1e-10:
        return np.zeros_like(p)
    w = proj_to_tangent(p, q)
    return theta * w / np.linalg.norm(w)


def geodesic_points(p, q, n=40):
    """Sample n points along the geodesic from p to q."""
    w = log_map(p, q)
    return np.array([exp_map(p, t * w) for t in np.linspace(0, 1, n)])


def analogy_sphere(a, b, c):
    """
    A simple sphere-valued analogy operation.

    Parameters
    ----------
    a, b, c : array-like, shape (3,)
        Cartesian unit vectors on the sphere.

    Returns
    -------
    d : array-like, shape (3,)
        The output point on the sphere.
    m : array-like, shape (3,)
        Intermediate midpoint-like point between b and c.
    """
    w = log_map(b, c)
    m = exp_map(b, 0.5 * w)
    v = log_map(a, m)
    d = exp_map(a, 2.0 * v)
    return d, m




###############################################################################
##  Kendall triangle space
###############################################################################


def center_triangle(T):
    """
    Center a 2x3 triangle by removing translation.

    T[:, i] is vertex i.
    """
    T = np.asarray(T, dtype=float)
    return T - T.mean(axis=1, keepdims=True)


def normalize_triangle(T):
    """
    Remove scale from a centered triangle.
    """
    T = center_triangle(T)
    norm = np.linalg.norm(T)
    if norm < 1e-12:
        raise ValueError("Degenerate triangle with zero size.")
    return T / norm


def triangle_to_complex_preshape(T):
    """
    Convert a 2x3 triangle to two complex preshape coordinates.

    The triangle is first centered and scaled.
    """
    T = normalize_triangle(T)

    z = T[0] + 1j * T[1]   # three complex vertices

    # Helmert basis for centered 3-point configurations
    u = (z[1] - z[0]) / np.sqrt(2)
    v = (2 * z[2] - z[0] - z[1]) / np.sqrt(6)

    return u, v



def triangle_to_sphere(T):
    u, v = triangle_to_complex_preshape(T)

    x = np.abs(u)**2 - np.abs(v)**2
    y = 2 * np.real(u * np.conj(v))
    z = 2 * np.imag(u * np.conj(v))

    p = np.array([x, y, z], dtype=float)
    return p / np.linalg.norm(p)


def sphere_to_triangle(theta, phi):
    """
    Map a point on Kendall's shape sphere to a representative triangle.

    This is consistent with triangle_to_sphere().
    """
    x, y, z = spherical_to_cartesian(theta, phi)

    u_abs = np.sqrt(np.clip((1 + x) / 2, 0.0, 1.0))
    v_abs = np.sqrt(np.clip((1 - x) / 2, 0.0, 1.0))

    alpha = np.arctan2(z, y)

    u = u_abs
    v = v_abs * np.exp(-1j * alpha)

    z0 = -u / np.sqrt(2) - v / np.sqrt(6)
    z1 =  u / np.sqrt(2) - v / np.sqrt(6)
    z2 =  2 * v / np.sqrt(6)

    vertices = np.array([z0, z1, z2])
    return np.vstack([vertices.real, vertices.imag])


###############################################################################
##  Plots
###############################################################################


def canonicalize_triangle(T):
    """
    Put a triangle into a readable canonical frame.

    Vertex 0 is mapped to (0, 0),
    vertex 1 is mapped to (1, 0),
    and vertex 2 is placed in the upper half-plane.

    Translation, rotation, and scale are removed.
    """
    T = np.asarray(T, dtype=float)

    edge = T[:, 1] - T[:, 0]
    length = np.linalg.norm(edge)

    if length < 1e-12:
        raise ValueError("Vertices 0 and 1 define a degenerate edge.")

    # Rotate the edge T0--T1 onto the positive x-axis.
    angle = np.arctan2(edge[1], edge[0])

    R = np.array([
        [ np.cos(angle),  np.sin(angle)],
        [-np.sin(angle),  np.cos(angle)],
    ])

    # Translate vertex 0 to the origin, rotate, and normalize the base length.
    T_canonical = R @ (T - T[:, [0]])
    T_canonical /= length

    return T_canonical




def plot_triangle_analogy(A, B, C, D, output_prefix=None, padding=0.08):
    """
    Display A, B, C, and D in four separate figures.

    All figures:
      - use exactly the same x- and y-axis limits;
      - use the same physical aspect ratio;
      - hide the axes;
      - preserve whether the third vertex is above or below the base.

    Parameters
    ----------
    A, B, C, D : ndarray, shape (2, 3)
        Input triangles.

    output_prefix : str or None
        When provided, figures are saved as:
            <output_prefix>_A.pdf
            <output_prefix>_B.pdf
            <output_prefix>_C.pdf
            <output_prefix>_D.pdf

    padding : float
        Fraction of the global coordinate range added around the triangles.
    """
    labels = ["A", "B", "C", "D"]

    triangles = [
        canonicalize_triangle(A),
        canonicalize_triangle(B),
        canonicalize_triangle(C),
        canonicalize_triangle(D),
    ]

    # Compute common limits from all four triangles.
    all_vertices = np.hstack(triangles)

    x_min = np.min(all_vertices[0])
    x_max = np.max(all_vertices[0])
    y_min = np.min(all_vertices[1])
    y_max = np.max(all_vertices[1])

    x_range = x_max - x_min
    y_range = y_max - y_min

    # Avoid zero padding if all y coordinates happen to coincide.
    reference_range = max(x_range, y_range, 1e-12)
    margin = padding * reference_range

    x_limits = (x_min - margin, x_max + margin)
    y_limits = (y_min - margin, y_max + margin)

    figures = []

    for triangle, label in zip(triangles, labels):
        fig, ax = plt.subplots(figsize=(4, 4))

        closed = np.column_stack([triangle, triangle[:, 0]])

        ax.plot(closed[0], closed[1], linewidth=2.5)

        ax.scatter(triangle[0], triangle[1], s=45, zorder=3)

        # Identical coordinate limits for every figure.
        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)

        # One coordinate unit has the same physical size horizontally
        # and vertically.
        ax.set_aspect("equal", adjustable="box")

        # Remove axes, ticks, labels, and frame.
        ax.axis("off")

        # Remove additional whitespace around the axes.
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        if output_prefix is not None:
            fig.savefig(
                f"{output_prefix}_{label}.png",
                bbox_inches="tight",
                pad_inches=0,
                transparent=True,
            )

        figures.append(fig)

    plt.show()

    return figures




###############################################################################
##  Example
###############################################################################


A = np.array([[0.0, 1.0, 0.50], [0.0, 0.0, 0.866]])
B = np.array([[0.0, 1.0, 0.70], [0.0, 0.0, 0.60]])
C = np.array([[0.0, 1.0, 0.30], [0.0, 0.0, 0.90]])
a = triangle_to_sphere(A)
b = triangle_to_sphere(B)
c = triangle_to_sphere(C)

#a_angles = np.array([1.3, 0.3])
#b_angles = np.array([0.4, 0.4])
#c_angles = np.array([0.2, 0.2])
#A = sphere_to_triangle(*a_angles)
#B = sphere_to_triangle(*b_angles)
#C = sphere_to_triangle(*c_angles)

#a = spherical_to_cartesian(*a_angles)
#b = spherical_to_cartesian(*b_angles)
#c = spherical_to_cartesian(*c_angles)

d, m = analogy_sphere(a, b, c)



d_angles = cartesian_to_spherical(*d)
m_angles = cartesian_to_spherical(*m)

D = sphere_to_triangle(*d_angles)
M = sphere_to_triangle(*m_angles)

print("d angles:", d_angles)
print("m angles:", m_angles)

plot_triangle_analogy(A, B, C, D, "triangle")
