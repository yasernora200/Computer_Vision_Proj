"""Member 4 (Eman) — 2.5D Height-Map Mesh & Lighting for Pattern Recognition.

This module is the importable core for Part 4 of the classical MVTec AD
``metal_nut`` inspection pipeline. It lives in ``cv_modules`` so Member 5's
pipeline can import it the same way it imports Member 1/2/3 modules
(``filters.py``, ``morphology.py``, ``features_shape.py``). The thin CLI
wrapper expected by ``TASKS.md`` is ``parts/part4_3d_lighting.py``.

What Part 4 does
----------------
1. 2.5D Height-Map Construction: Converts a 512x512 aligned grayscale image
   (and optional defect mask from Member 2) into a 3D triangular surface
   mesh (vertices, triangular faces, vertex normals) by treating smoothed
   pixel intensity / defect relief as elevation Z(x, y).
2. Classical Phong Illumination Models: Computes per-vertex shading under
   three distinct light source models:
- Directional lighting (infinite parallel rays, uniform direction).
- Point lighting (local light source with inverse-square distance attenuation).
- Spot lighting (local cone-shaped light beam with angular falloff).
3. ASCII PLY Export & Preview Rendering: Exports colored 3D meshes in
   standard ``.ply`` format (readable in MeshLab, CloudCompare, Blender, or
   Open3D) and generates 2D shaded renders + 3D surface previews for reports.

Fixed protocol (aligned with Members 1–3)
-----------------------------------------
- Input resolution: 512x512 grayscale (aligned via Member 3's
  ``align_to_reference`` when a reference is provided).
- Mesh grid step: configurable ``step`` (default ``2`` -> 256x256 grid =
  65,536 vertices and 130,050 triangles) for fast execution and compact
  ``.ply`` files.
- Elevation scaling: normalized intensity [0, 1] scaled by ``z_scale``
  (default ``40.0``), with optional defect-relief boost when a defect mask
  is supplied.

Main entry points for Member 5
------------------------------
- ``build_height_mesh(gray512, defect_mask=None, z_scale=40.0, step=2)``
- ``render_lighting_modes(mesh, out_dir=None)``
- ``export_ply(filepath, vertices, faces, colors_rgb, normals=None)``
- ``process(reference, query, defect_mask=None, out_dir=None)``
- ``run_dataset(data_dir, out_dir="outputs/part4")``
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .features_shape import align_to_reference, load_gray_512

CLASSES = ("good", "bent", "color", "flip", "scratch")
REFERENCE_IMAGE = "good/000.png"


# ----------------------------------------------------------------------
# 2.5D Height-Map & Triangular Mesh Construction
# ----------------------------------------------------------------------

def compute_height_map(
    gray512: np.ndarray,
    defect_mask: np.ndarray | None = None,
    z_scale: float = 40.0,
    defect_depth: float = 15.0,
    smooth_sigma: float = 1.2,
) -> np.ndarray:
    """Convert a 512x512 grayscale image into a smooth 2.5D elevation map Z(x, y).

    Bright metallic surfaces form raised ridges while darker regions and
    segmented surface defects (scratches/dents) form recessed grooves.
    """
    img = load_gray_512(gray512)
    smoothed = cv2.GaussianBlur(img, (5, 5), smooth_sigma).astype(np.float32) / 255.0
    z = smoothed * float(z_scale)

    if defect_mask is not None:
        mask = np.asarray(defect_mask)
        if mask.shape != img.shape:
            mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        defect_smooth = cv2.GaussianBlur((mask > 0).astype(np.float32), (5, 5), 1.0)
        z = z - defect_smooth * float(defect_depth)

    return z.astype(np.float32)


def build_height_mesh(
    gray512: np.ndarray,
    defect_mask: np.ndarray | None = None,
    z_scale: float = 40.0,
    defect_depth: float = 15.0,
    step: int = 2,
) -> dict:
    """Build a 2.5D triangular surface mesh from a 512x512 grayscale image.

    Returns a dictionary containing:
- ``vertices``: ``(V, 3)`` float32 array of ``(x, y, z)`` coordinates.
- ``faces``: ``(F, 3)`` int32 array of triangle vertex indices.
- ``normals``: ``(V, 3)`` float32 unit vertex normals.
- ``grid_shape``: ``(rows, cols)`` tuple of the sampled height grid.
- ``z_grid``: ``(rows, cols)`` float32 elevation grid.
- ``stats``: summary geometry metrics (vertex count, face count, z range, surface area).
    """
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    z_full = compute_height_map(
        gray512,
        defect_mask=defect_mask,
        z_scale=z_scale,
        defect_depth=defect_depth,
    )
    h, w = z_full.shape
    ys = np.arange(0, h, step, dtype=np.float32)
    xs = np.arange(0, w, step, dtype=np.float32)
    z_grid = z_full[::step, ::step]
    rows, cols = z_grid.shape

    xx, yy = np.meshgrid(xs, ys)
    vertices = np.stack([xx, yy, z_grid], axis=-1).reshape(-1, 3).astype(np.float32)

    # Vectorized quad-to-two-triangles indexing
    r_idx = np.arange(rows - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(cols - 1, dtype=np.int32)[None, :]
    v00 = r_idx * cols + c_idx
    v01 = v00 + 1
    v10 = (r_idx + 1) * cols + c_idx
    v11 = v10 + 1

    tri1 = np.stack([v00, v10, v01], axis=-1).reshape(-1, 3)
    tri2 = np.stack([v01, v10, v11], axis=-1).reshape(-1, 3)
    faces = np.concatenate([tri1, tri2], axis=0).astype(np.int32)

    # Surface normals via finite differences on the height grid
    dz_dy, dz_dx = np.gradient(z_grid, float(step), float(step))
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(z_grid, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normals = np.stack([nx / norm, ny / norm, nz / norm], axis=-1).reshape(-1, 3).astype(np.float32)

    # Approximate 3D surface area from triangle cross products
    p0 = vertices[faces[:, 0]]
    p1 = vertices[faces[:, 1]]
    p2 = vertices[faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    surface_area = float(0.5 * np.linalg.norm(cross, axis=1).sum())

    stats = {
        "grid_rows": int(rows),
        "grid_cols": int(cols),
        "step": int(step),
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "z_min": round(float(z_grid.min()), 3),
        "z_max": round(float(z_grid.max()), 3),
        "z_mean": round(float(z_grid.mean()), 3),
        "z_std": round(float(z_grid.std()), 3),
        "surface_area_3d": round(surface_area, 1),
    }

    return {
        "vertices": vertices,
        "faces": faces,
        "normals": normals,
        "grid_shape": (rows, cols),
        "z_grid": z_grid,
        "stats": stats,
    }


# ----------------------------------------------------------------------
# Lighting Models: Directional, Point, and Spot Lighting
# ----------------------------------------------------------------------

def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
    return v / n


def shade_directional(
    vertices: np.ndarray,
    normals: np.ndarray,
    direction: tuple[float, float, float] = (-0.5, -0.5, 0.7),
    light_color: tuple[float, float, float] = (1.0, 0.98, 0.94),
    ambient: float = 0.18,
    diffuse_weight: float = 0.72,
    specular_weight: float = 0.30,
    shininess: float = 24.0,
) -> np.ndarray:
    """Apply parallel directional lighting (infinite sun-like source)."""
    L = _normalize(np.array(direction, dtype=np.float32))
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = _normalize(L + V)

    ndotl = np.clip(normals @ L, 0.0, 1.0)
    ndoth = np.clip(normals @ H, 0.0, 1.0)
    spec = np.power(ndoth, shininess)

    intensity = ambient + diffuse_weight * ndotl + specular_weight * spec
    rgb = np.clip(intensity[:, None] * np.array(light_color, dtype=np.float32), 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


def shade_point(
    vertices: np.ndarray,
    normals: np.ndarray,
    light_pos: tuple[float, float, float] = (160.0, 160.0, 180.0),
    light_color: tuple[float, float, float] = (0.95, 0.97, 1.0),
    ambient: float = 0.12,
    diffuse_weight: float = 1.15,
    specular_weight: float = 0.45,
    shininess: float = 32.0,
    attenuation_ref: float = 220.0,
) -> np.ndarray:
    """Apply local point lighting with inverse-square distance attenuation."""
    pos = np.array(light_pos, dtype=np.float32)
    vec = pos[None, :] - vertices
    dist = np.linalg.norm(vec, axis=-1, keepdims=True) + 1e-8
    L = vec / dist

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = _normalize(L + V[None, :])

    ndotl = np.clip(np.sum(normals * L, axis=-1), 0.0, 1.0)
    ndoth = np.clip(np.sum(normals * H, axis=-1), 0.0, 1.0)
    spec = np.power(ndoth, shininess)

    # Smooth inverse-square falloff normalized around attenuation_ref
    att = 1.0 / (1.0 + (dist[:, 0] / attenuation_ref) ** 2)
    intensity = ambient + att * (diffuse_weight * ndotl + specular_weight * spec)
    rgb = np.clip(intensity[:, None] * np.array(light_color, dtype=np.float32), 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


def shade_spot(
    vertices: np.ndarray,
    normals: np.ndarray,
    light_pos: tuple[float, float, float] = (256.0, 256.0, 210.0),
    target_pos: tuple[float, float, float] = (256.0, 256.0, 0.0),
    inner_deg: float = 18.0,
    outer_deg: float = 34.0,
    light_color: tuple[float, float, float] = (1.0, 0.92, 0.80),
    ambient: float = 0.08,
    diffuse_weight: float = 1.25,
    specular_weight: float = 0.50,
    shininess: float = 36.0,
    attenuation_ref: float = 240.0,
) -> np.ndarray:
    """Apply cone-shaped spot lighting with smooth inner/outer angular falloff."""
    pos = np.array(light_pos, dtype=np.float32)
    spot_dir = _normalize(np.array(target_pos, dtype=np.float32) - pos)

    vec = pos[None, :] - vertices
    dist = np.linalg.norm(vec, axis=-1, keepdims=True) + 1e-8
    L = vec / dist  # surface -> light
    light_to_surf = -L

    cos_theta = np.sum(light_to_surf * spot_dir[None, :], axis=-1)
    cos_inner = float(np.cos(np.deg2rad(inner_deg)))
    cos_outer = float(np.cos(np.deg2rad(outer_deg)))
    spot_factor = np.clip((cos_theta - cos_outer) / max(cos_inner - cos_outer, 1e-6), 0.0, 1.0)
    spot_factor = spot_factor * spot_factor * (3.0 - 2.0 * spot_factor)  # smoothstep

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = _normalize(L + V[None, :])
    ndotl = np.clip(np.sum(normals * L, axis=-1), 0.0, 1.0)
    ndoth = np.clip(np.sum(normals * H, axis=-1), 0.0, 1.0)
    spec = np.power(ndoth, shininess)

    att = 1.0 / (1.0 + (dist[:, 0] / attenuation_ref) ** 2)
    intensity = ambient + spot_factor * att * (diffuse_weight * ndotl + specular_weight * spec)
    rgb = np.clip(intensity[:, None] * np.array(light_color, dtype=np.float32), 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


# ----------------------------------------------------------------------
# PLY Export & Visualization Helpers
# ----------------------------------------------------------------------

def export_ply(
    filepath: str | os.PathLike,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors_rgb: np.ndarray,
    normals: np.ndarray | None = None,
) -> Path:
    """Export a colored 3D triangular mesh to an ASCII ``.ply`` file."""
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)

    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    c = np.asarray(colors_rgb, dtype=np.uint8)

    has_normals = normals is not None
    if has_normals:
        n = np.asarray(normals, dtype=np.float32)

    header_lines = [
        "ply",
        "format ascii 1.0",
        "comment Generated by DefectLens Part 4 (Eman — 2.5D Height-Map & Lighting)",
        f"element vertex {len(v)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_normals:
        header_lines.extend([
            "property float nx",
            "property float ny",
            "property float nz",
        ])
    header_lines.extend([
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        f"element face {len(f)}",
        "property list uchar int vertex_indices",
        "end_header",
    ])

    with open(out, "w", encoding="utf-8") as fp:
        fp.write("\n".join(header_lines) + "\n")
        if has_normals:
            for (x, y, z), (nx, ny, nz), (r, g, b) in zip(v, n, c):
                fp.write(f"{x:.3f} {y:.3f} {z:.3f} {nx:.4f} {ny:.4f} {nz:.4f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for (x, y, z), (r, g, b) in zip(v, c):
                fp.write(f"{x:.3f} {y:.3f} {z:.3f} {int(r)} {int(g)} {int(b)}\n")
        for i0, i1, i2 in f:
            fp.write(f"3 {int(i0)} {int(i1)} {int(i2)}\n")

    return out


def render_lighting_panel(
    gray512: np.ndarray,
    mesh: dict,
    shaded_modes: dict[str, np.ndarray],
    save_path: str | os.PathLike,
) -> Path:
    """Save a 2x3 comparison figure: original, height-map, 3D surface, and 3 lights."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = mesh["grid_shape"]

    fig = plt.figure(figsize=(13, 8))

    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(gray512, cmap="gray")
    ax1.set_title("1. Aligned Input (512x512)")
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 3, 2)
    im = ax2.imshow(mesh["z_grid"], cmap="viridis")
    ax2.set_title("2. 2.5D Height-Map Z(x, y)")
    ax2.axis("off")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(2, 3, 3, projection="3d")
    ds = max(1, rows // 64)
    z_sub = mesh["z_grid"][::ds, ::ds]
    yy, xx = np.mgrid[0:z_sub.shape[0], 0:z_sub.shape[1]]
    ax3.plot_surface(xx, yy, z_sub, cmap="viridis", linewidth=0, antialiased=True)
    ax3.set_title("3. 3D Surface Mesh Preview")
    ax3.set_xticks([])
    ax3.set_yticks([])

    titles = [
        ("directional", "4. Directional Lighting"),
        ("point", "5. Point Lighting (Attenuated)"),
        ("spot", "6. Spot Lighting (Cone Falloff)"),
    ]
    for idx, (key, title) in enumerate(titles, start=4):
        ax = fig.add_subplot(2, 3, idx)
        rgb_img = shaded_modes[key].reshape(rows, cols, 3)
        ax.imshow(rgb_img)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# Part 4 Processing API
# ----------------------------------------------------------------------

def _lighting_metrics(colors_rgb: np.ndarray) -> dict:
    lum = (
        0.299 * colors_rgb[:, 0].astype(np.float32)
        + 0.587 * colors_rgb[:, 1].astype(np.float32)
        + 0.114 * colors_rgb[:, 2].astype(np.float32)
    ) / 255.0
    return {
        "mean_luminance": round(float(lum.mean()), 4),
        "std_luminance": round(float(lum.std()), 4),
        "highlight_ratio": round(float((lum > 0.85).mean()), 4),
        "shadow_ratio": round(float((lum < 0.15).mean()), 4),
    }


def process(
    query,
    reference=None,
    defect_mask=None,
    out_dir=None,
    image_name=None,
    defect_type=None,
    z_scale: float = 40.0,
    step: int = 2,
    export_all_ply: bool = False,
) -> dict:
    """Run Part 4 (2.5D height-map mesh + 3 lighting models + PLY export)."""
    t0 = time.perf_counter()
    qry = load_gray_512(query)

    alignment_used = False
    if reference is not None:
        aligned_res = align_to_reference(qry, reference, method="SURF")
        if aligned_res.get("homography") is not None:
            qry = aligned_res["aligned"]
            alignment_used = True

    mesh = build_height_mesh(qry, defect_mask=defect_mask, z_scale=z_scale, step=step)
    vertices = mesh["vertices"]
    faces = mesh["faces"]
    normals = mesh["normals"]

    shaded = {
        "directional": shade_directional(vertices, normals),
        "point": shade_point(vertices, normals),
        "spot": shade_spot(vertices, normals),
    }

    lighting_summary = {mode: _lighting_metrics(rgb) for mode, rgb in shaded.items()}

    out_path = Path(out_dir) if out_dir else None
    artifacts = {}
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)
        panel_path = render_lighting_panel(qry, mesh, shaded, out_path / "lighting_comparison.png")
        artifacts["comparison_figure"] = panel_path.name

        # Always export directional-lit PLY; optionally export point & spot PLYs
        ply_modes = ("directional", "point", "spot") if export_all_ply else ("directional",)
        for mode in ply_modes:
            ply_name = f"mesh_{mode}.ply"
            export_ply(out_path / ply_name, vertices, faces, shaded[mode], normals=normals)
            artifacts[f"ply_{mode}"] = ply_name

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    record = {
        "image": image_name or (os.path.basename(str(query)) if isinstance(query, (str, os.PathLike)) else "query"),
        "defect_type": defect_type,
        "alignment_applied": alignment_used,
        "mesh": mesh["stats"],
        "lighting": lighting_summary,
        "artifacts": artifacts,
        "runtime_ms": runtime_ms,
    }

    if out_path:
        with open(out_path / "results.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

    return record


def _mean(rows, getter):
    vals = [getter(r) for r in rows]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def summarise_by_class(runs: list[dict]) -> dict:
    summary = {}
    for cls in CLASSES:
        rows = [r for r in runs if r["defect_type"] == cls]
        if not rows:
            continue
        lights = {}
        for mode in ("directional", "point", "spot"):
            lights[mode] = {
                "mean_luminance": _mean(rows, lambda r: r["lighting"][mode]["mean_luminance"]),
                "std_luminance": _mean(rows, lambda r: r["lighting"][mode]["std_luminance"]),
                "highlight_ratio": _mean(rows, lambda r: r["lighting"][mode]["highlight_ratio"]),
                "shadow_ratio": _mean(rows, lambda r: r["lighting"][mode]["shadow_ratio"]),
            }
        summary[cls] = {
            "n_images": len(rows),
            "mean_z_std": _mean(rows, lambda r: r["mesh"]["z_std"]),
            "mean_surface_area_3d": _mean(rows, lambda r: r["mesh"]["surface_area_3d"]),
            "lighting": lights,
            "mean_runtime_ms": _mean(rows, lambda r: r["runtime_ms"]),
        }
    return summary


def run_dataset(data_dir, out_dir="outputs/part4", representative_exports=True) -> dict:
    """Run the fixed 19-image Part 4 evaluation and write aggregate outputs."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    if representative_exports:
        figures_dir.mkdir(parents=True, exist_ok=True)

    reference_path = data_dir / REFERENCE_IMAGE
    if not reference_path.exists():
        raise FileNotFoundError(f"reference image not found: {reference_path}")

    representative = {
        "good/001.png", "bent/000.png", "color/000.png",
        "flip/000.png", "scratch/000.png",
    }

    runs = []
    for cls in CLASSES:
        indexes = (1, 2, 3) if cls == "good" else (0, 1, 2, 3)
        for idx in indexes:
            rel = f"{cls}/{idx:03d}.png"
            query_path = data_dir / rel
            pair_out = None
            export_all = False
            if representative_exports and rel in representative:
                pair_out = figures_dir / f"{cls}_{idx:03d}"
                export_all = True
            record = process(
                query_path,
                reference=reference_path,
                out_dir=pair_out,
                image_name=rel,
                defect_type=cls,
                export_all_ply=export_all,
            )
            if pair_out:
                record["artifacts"] = {
                    k: f"figures/{cls}_{idx:03d}/{v}" for k, v in record["artifacts"].items()
                }
            runs.append(record)
            print(
                f"{rel}: verts={record['mesh']['vertex_count']} "
                f"area={record['mesh']['surface_area_3d']} "
                f"dir_lum={record['lighting']['directional']['mean_luminance']:.3f} "
                f"pt_lum={record['lighting']['point']['mean_luminance']:.3f} "
                f"spot_lum={record['lighting']['spot']['mean_luminance']:.3f} "
                f"({record['runtime_ms']:.1f}ms)"
            )

    try:
        display_data_dir = str(data_dir.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        display_data_dir = "MVTec AD metal_nut test split (local mirror)"

    aggregate = {
        "metadata": {
            "member": "Member 4 — Eman (3D height-map mesh & lighting)",
            "reference": REFERENCE_IMAGE,
            "protocol": "512x512 aligned grayscale -> Gaussian blur (5x5, sigma=1.2) -> 2.5D grid mesh (step=2) -> Directional / Point / Spot Phong lighting -> ASCII PLY export",
            "data_dir": display_data_dir,
            "n_runs": len(runs),
        },
        "runs": runs,
        "summary_by_class": summarise_by_class(runs),
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    csv_path = out_dir / "summary_by_class.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "class", "n_images", "mean_z_std", "mean_surface_area_3d",
            "dir_mean_lum", "point_mean_lum", "spot_mean_lum", "mean_runtime_ms",
        ])
        for cls, row in aggregate["summary_by_class"].items():
            writer.writerow([
                cls,
                row["n_images"],
                row["mean_z_std"],
                row["mean_surface_area_3d"],
                row["lighting"]["directional"]["mean_luminance"],
                row["lighting"]["point"]["mean_luminance"],
                row["lighting"]["spot"]["mean_luminance"],
                row["mean_runtime_ms"],
            ])

    print(f"Wrote {out_dir / 'results.json'} and {csv_path}")
    return aggregate


__all__ = [
    "compute_height_map",
    "build_height_mesh",
    "shade_directional",
    "shade_point",
    "shade_spot",
    "export_ply",
    "render_lighting_panel",
    "process",
    "run_dataset",
]
