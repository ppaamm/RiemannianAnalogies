from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pyvista as pv

from morphomatics.geom import Surface
from morphomatics.manifold import FundamentalCoords


PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# OBJ loading and writing
# ---------------------------------------------------------------------------

def load_obj(path: PathLike) -> tuple[np.ndarray, np.ndarray]:
    """
    Load vertices and triangular faces from an OBJ file.

    The loader supports face entries of the forms

        f v1 v2 v3
        f v1/vt1 v2/vt2 v3/vt3
        f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3

    Polygonal faces are triangulated with a fan triangulation.

    Returns
    -------
    vertices:
        Array of shape (n_vertices, 3).

    faces:
        Integer array of shape (n_faces, 3), using zero-based indices.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"OBJ file not found: {path}")

    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as obj_file:
        for line_number, raw_line in enumerate(obj_file, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()
            record_type = parts[0]

            if record_type == "v":
                if len(parts) < 4:
                    raise ValueError(
                        f"Invalid vertex at line {line_number} in {path}"
                    )

                vertices.append([
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                ])

            elif record_type == "f":
                if len(parts) < 4:
                    raise ValueError(
                        f"Face with fewer than three vertices at "
                        f"line {line_number} in {path}"
                    )

                polygon: list[int] = []

                for item in parts[1:]:
                    # For example:
                    #   17
                    #   17/4
                    #   17/4/8
                    vertex_token = item.split("/")[0]

                    if not vertex_token:
                        raise ValueError(
                            f"Missing vertex index at line {line_number} "
                            f"in {path}"
                        )

                    obj_index = int(vertex_token)

                    # OBJ indexing starts at 1. Negative indices are relative
                    # to the end of the current vertex list.
                    if obj_index > 0:
                        vertex_index = obj_index - 1
                    else:
                        vertex_index = len(vertices) + obj_index

                    if not 0 <= vertex_index < len(vertices):
                        raise IndexError(
                            f"Invalid vertex index {obj_index} at "
                            f"line {line_number} in {path}"
                        )

                    polygon.append(vertex_index)

                # Fan triangulation:
                #
                # [v0, v1, v2, v3] becomes
                # [v0, v1, v2] and [v0, v2, v3].
                for i in range(1, len(polygon) - 1):
                    faces.append([
                        polygon[0],
                        polygon[i],
                        polygon[i + 1],
                    ])

    vertices_array = np.asarray(vertices, dtype=np.float64)
    faces_array = np.asarray(faces, dtype=np.int64)

    if vertices_array.ndim != 2 or vertices_array.shape[1] != 3:
        raise ValueError(
            f"Expected vertices of shape (n, 3), got "
            f"{vertices_array.shape} in {path}"
        )

    if faces_array.ndim != 2 or faces_array.shape[1] != 3:
        raise ValueError(
            f"Expected triangular faces of shape (m, 3), got "
            f"{faces_array.shape} in {path}"
        )

    if not np.all(np.isfinite(vertices_array)):
        raise ValueError(f"Non-finite vertex coordinates found in {path}")

    print(
        f"Loaded {path.name}: "
        f"{len(vertices_array)} vertices, "
        f"{len(faces_array)} triangles"
    )

    return vertices_array, faces_array


def save_obj(
    path: PathLike,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> None:
    """
    Save a triangular mesh as an OBJ file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    with path.open("w", encoding="utf-8") as obj_file:
        obj_file.write("# Analogical completion generated with Morphomatics\n")

        for x, y, z in vertices:
            obj_file.write(f"v {x:.12g} {y:.12g} {z:.12g}\n")

        # Convert zero-based Python indices to one-based OBJ indices.
        for i, j, k in faces:
            obj_file.write(f"f {i + 1} {j + 1} {k + 1}\n")

    print(f"Saved analogical completion to {path}")


# ---------------------------------------------------------------------------
# Mesh validation
# ---------------------------------------------------------------------------

def check_mesh_correspondence(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    vertices_c: np.ndarray,
    faces_c: np.ndarray,
) -> None:
    """
    Check that A, B, and C are registered meshes with identical topology.

    Fundamental-coordinate operations assume that corresponding vertex
    indices describe corresponding points on all meshes.
    """
    vertex_counts = {
        len(vertices_a),
        len(vertices_b),
        len(vertices_c),
    }

    if len(vertex_counts) != 1:
        raise ValueError(
            "The three meshes have different numbers of vertices: "
            f"A={len(vertices_a)}, "
            f"B={len(vertices_b)}, "
            f"C={len(vertices_c)}."
        )

    face_counts = {
        len(faces_a),
        len(faces_b),
        len(faces_c),
    }

    if len(face_counts) != 1:
        raise ValueError(
            "The three meshes have different numbers of faces: "
            f"A={len(faces_a)}, "
            f"B={len(faces_b)}, "
            f"C={len(faces_c)}."
        )

    if not np.array_equal(faces_a, faces_b):
        raise ValueError(
            "Meshes A and B do not have identical face connectivity. "
            "They must be registered meshes with the same vertex ordering."
        )

    if not np.array_equal(faces_a, faces_c):
        raise ValueError(
            "Meshes A and C do not have identical face connectivity. "
            "They must be registered meshes with the same vertex ordering."
        )


# ---------------------------------------------------------------------------
# Analogical solver
# ---------------------------------------------------------------------------

def solve_analogy(
    surface_a: Surface,
    surface_b: Surface,
    surface_c: Surface,
) -> np.ndarray:
    """
    Solve the analogical equation

        A : B :: C : D

    by reflecting A through a geodesic midpoint of B and C.

    More precisely,

        M = Exp_B(1/2 Log_B(C)),
        D = Exp_A(2 Log_A(M)).

    Returns
    -------
    vertices_d:
        Vertex coordinates of the completed surface D.
    """
    manifold = FundamentalCoords(surface_a)

    coords_a = manifold.to_coords(surface_a.v)
    coords_b = manifold.to_coords(surface_b.v)
    coords_c = manifold.to_coords(surface_c.v)

    # Midpoint M of B and C.
    tangent_bc = manifold.connec.log(coords_b, coords_c)
    coords_m = manifold.connec.exp(coords_b, 0.5 * tangent_bc)

    # Geodesic reflection of A through M.
    tangent_am = manifold.connec.log(coords_a, coords_m)
    coords_d = manifold.connec.exp(coords_a, 2.0 * tangent_am)

    vertices_d = manifold.from_coords(coords_d)

    return np.asarray(vertices_d, dtype=np.float64)


# ---------------------------------------------------------------------------
# PyVista visualization
# ---------------------------------------------------------------------------

def make_pyvista_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> pv.PolyData:
    """
    Convert vertices and triangular faces to a PyVista PolyData object.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    # PyVista face format:
    # [3, i, j, k, 3, i, j, k, ...]
    pyvista_faces = np.column_stack([
        np.full(len(faces), 3, dtype=np.int64),
        faces,
    ]).ravel()

    mesh = pv.PolyData(vertices, pyvista_faces)
    mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        inplace=True,
    )

    return mesh


def visualize_analogy(
    vertices_a: np.ndarray,
    vertices_b: np.ndarray,
    vertices_c: np.ndarray,
    vertices_d: np.ndarray,
    faces: np.ndarray,
    *,
    show_edges: bool = False,
    screenshot_path: PathLike | None = None,
) -> None:
    """
    Display A, B, C, and D in a 2-by-2 layout.
    """
    meshes = [
        make_pyvista_mesh(vertices_a, faces),
        make_pyvista_mesh(vertices_b, faces),
        make_pyvista_mesh(vertices_c, faces),
        make_pyvista_mesh(vertices_d, faces),
    ]

    labels = [
        r"A",
        r"B",
        r"C",
        r"D = A : B :: C : ?",
    ]

    plotter = pv.Plotter(
        shape=(2, 2),
        window_size=(1500, 1100),
        off_screen=screenshot_path is not None,
    )

    for index, (mesh, label) in enumerate(zip(meshes, labels)):
        row, column = divmod(index, 2)
        plotter.subplot(row, column)

        plotter.add_mesh(
            mesh,
            color="lightblue",
            show_edges=show_edges,
            smooth_shading=not show_edges,
            line_width=1,
        )

        plotter.add_text(
            label,
            position="upper_left",
            font_size=18,
        )

        plotter.add_axes()
        plotter.reset_camera()

    # Moving the camera in one subplot moves it in every subplot.
    plotter.link_views()

    if screenshot_path is not None:
        screenshot_path = Path(screenshot_path)
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)

        plotter.show(
            screenshot=str(screenshot_path),
            auto_close=True,
        )
        print(f"Saved visualization to {screenshot_path}")
    else:
        plotter.show()


# ---------------------------------------------------------------------------
# Complete OBJ pipeline
# ---------------------------------------------------------------------------

def solve_obj_analogy(
    path_a: PathLike,
    path_b: PathLike,
    path_c: PathLike,
    output_path: PathLike,
    *,
    visualize: bool = True,
    show_edges: bool = False,
    screenshot_path: PathLike | None = None,
) -> np.ndarray:
    """
    Load three corresponding OBJ meshes, solve A:B::C:D, and save D.
    """
    vertices_a, faces_a = load_obj(path_a)
    vertices_b, faces_b = load_obj(path_b)
    vertices_c, faces_c = load_obj(path_c)

    check_mesh_correspondence(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        vertices_c,
        faces_c,
    )

    surface_a = Surface(vertices_a, faces_a)
    surface_b = Surface(vertices_b, faces_a)
    surface_c = Surface(vertices_c, faces_a)

    vertices_d = solve_analogy(
        surface_a,
        surface_b,
        surface_c,
    )

    save_obj(output_path, vertices_d, faces_a)

    if visualize or screenshot_path is not None:
        visualize_analogy(
            vertices_a,
            vertices_b,
            vertices_c,
            vertices_d,
            faces_a,
            show_edges=show_edges,
            screenshot_path=screenshot_path,
        )

    return vertices_d


# ---------------------------------------------------------------------------
# Example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    solve_obj_analogy(
        path_a="dog_B/dog_B_tpose.obj",
        path_b="dog_B/dog_B_posed_0006.obj",
        path_c="cow_A/cow_A_tpose.obj",
        output_path="results/dog-to-cow_0006.obj",
        visualize=True,
        show_edges=False,
        screenshot_path=None,
    )