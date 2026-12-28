"""
Refinamiento geométrico local determinista sobre RM T2 para la pose intracavitaria
(Etapa 1) del aplicador Utrecht.

Algoritmo: **Iterative Trimmed Perpendicular-Peak Kabsch SVD (ICP sobre lúmenes)**
  1. Para cada punto `p_i` muestreado a lo largo de los canales `O1`, `O2` e `IU`
     (partiendo del *warm-start* de la Etapa 1), evalúa un disco 2D ortogonal a la
     tangente local (`±r_search`) y busca el pico de máximo contraste tubular:
       - `has_dummies=True` (estiletes acuosos hiperintensos): `I_pico - I_anillo`
       - `has_dummies=False` (lumen vacío hipointenso): `I_anillo - I_pico`
  2. Filtra detecciones con contraste real y aplica **Kabsch SVD recortado**
     (robusto frente a cortes cercanos a vejiga/recto o artefactos).
  3. Repite en modo *coarse-to-fine* (`r_search = 8.0 -> 5.0 -> 3.0 -> 1.8 mm`),
     manteniendo una puerta de seguridad (`min_final_contrast`) para **no aceptar
     nunca** un ajuste peor que el *warm-start* inicial.

Puro NumPy + SciPy (sin Slicer/VTK/Qt), 0 parámetros entrenables y ~0.1–0.3 s en CPU.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates


def _orthonormal_basis(tangent: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t = tangent / (np.linalg.norm(tangent) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(t[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=float)
    u = np.cross(t, ref)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(t, u)
    return u, v


def normalize_mri(vol: np.ndarray) -> np.ndarray:
    v = np.asarray(vol, dtype=np.float32)
    p1, p99 = np.percentile(v, [1.0, 99.0])
    return np.clip((v - p1) / max(float(p99 - p1), 1e-6), 0.0, 1.0)


def _kabsch_se3(src: np.ndarray, dst: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Calcula la transformación rígida exacta T ∈ SE(3) que minimiza Σ w_i ||T p_i - q_i||²."""
    if weights is None:
        w = np.ones(len(src), dtype=float)
    else:
        w = np.asarray(weights, dtype=float).clip(min=0.0)
    w_sum = w.sum()
    if w_sum < 1e-12:
        return np.eye(4, dtype=float)
    w = w / w_sum
    p_bar = (w[:, None] * src).sum(axis=0)
    q_bar = (w[:, None] * dst).sum(axis=0)
    P = (src - p_bar) * w[:, None]
    Q = dst - q_bar
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = q_bar - R @ p_bar
    return T


def _sample_contrast_points(
    vol_norm: np.ndarray,
    ras_to_ijk: np.ndarray,
    pts: np.ndarray,
    tangents: np.ndarray,
    sign: float,
    collar_radius_mm: float = 2.8,
    n_angles: int = 8,
) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    rings = []
    for p, t in zip(pts, tangents):
        u, v = _orthonormal_basis(t)
        for a in angles:
            rings.append(p + collar_radius_mm * (math.cos(a) * u + math.sin(a) * v))
    flat = np.vstack([pts, np.asarray(rings, dtype=float)])
    ones = np.ones((len(flat), 1), dtype=float)
    ijk = (np.hstack([flat, ones]) @ ras_to_ijk.T)[:, :3]
    vals = map_coordinates(vol_norm, [ijk[:, 0], ijk[:, 1], ijk[:, 2]], order=1, mode="nearest")
    S = len(pts)
    ic = vals[:S]
    ir = vals[S:].reshape(S, n_angles).mean(axis=1)
    return sign * (ic - ir)


def build_tube_ring_offsets(
    points_mm: np.ndarray,
    ring_radii_mm: Tuple[float, ...] = (2.8,),
    n_angles: int = 8,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compatibilidad con la interfaz de canales: empaqueta puntos y pesos por canal."""
    pts = np.asarray(points_mm, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("points_mm debe tener forma (N>=2, 3)")
    w = np.ones(len(pts), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    return {"pts": pts, "weights": w / (w.sum() + 1e-12)}


def refine_pose_on_mri(
    volume: np.ndarray,
    ras_to_ijk: np.ndarray,
    channels_ras: List[Dict[str, np.ndarray]],
    anchor_ras: Optional[np.ndarray] = None,
    has_dummies: bool = True,
    voxel_spacing_mm: Optional[Tuple[float, float, float]] = None,
    search_radii_mm: Tuple[float, ...] = (8.5, 5.5, 3.2, 1.8),
    collar_radius_mm: float = 2.8,
    min_peak_contrast: float = 0.25,
    max_rot_deg: float = 15.0,
    max_trans_mm: float = 12.0,
    min_final_contrast: float = 0.25,
) -> Dict[str, object]:
    """
    Refina la pose rígida ΔSE(3) mediante **Iterative Trimmed Perpendicular-Peak
    Kabsch SVD** sobre los lúmenes de `O1`, `O2` e `IU`.
    """
    if not channels_ras:
        raise ValueError("channels_ras no puede estar vacío")

    vol_norm = normalize_mri(volume)
    ras_to_ijk = np.asarray(ras_to_ijk, dtype=float)
    sign = 1.0 if has_dummies else -1.0

    # Concatenar puntos y tangentes de los canales iniciales
    pts0_list, tang0_list, ch_ids = [], [], []
    for ci, ch in enumerate(channels_ras):
        p = np.asarray(ch["pts"], dtype=float)
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        pts0_list.append(p)
        tang0_list.append(t)
        ch_ids.append(np.full(len(p), ci, dtype=int))
    pts0 = np.vstack(pts0_list)
    tang0 = np.vstack(tang0_list)
    ch_ids = np.concatenate(ch_ids)
    S = len(pts0)

    if anchor_ras is None:
        anchor = pts0.mean(axis=0)
    else:
        anchor = np.asarray(anchor_ras, dtype=float)

    init_scores = _sample_contrast_points(vol_norm, ras_to_ijk, pts0, tang0, sign, collar_radius_mm)
    init_contrast = float(np.mean(init_scores))

    # Precomputar ángulos del collar de contraste para los candidatos 2D
    n_ring = 8
    ring_ang = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    ring_cos = np.cos(ring_ang) * collar_radius_mm
    ring_sin = np.sin(ring_ang) * collar_radius_mm

    T_total = np.eye(4, dtype=float)
    n_valid_last = 0

    for rad in search_radii_mm:
        step = max(0.5, rad / 6.0)
        grid_1d = np.arange(-rad, rad + 1e-6, step)
        du_g, dv_g = np.meshgrid(grid_1d, grid_1d, indexing="ij")
        keep = (du_g * du_g + dv_g * dv_g) <= (rad * rad + 1e-6)
        du_list = du_g[keep]
        dv_list = dv_g[keep]
        G = len(du_list)

        pts_cur = (pts0 @ T_total[:3, :3].T) + T_total[:3, 3]
        tang_cur = tang0 @ T_total[:3, :3].T

        src_pts, dst_pts, peak_w = [], [], []
        # Calcular candidatos 2D ortogonales y elegir pico tubo-en-anillo por punto
        for i in range(S):
            p = pts_cur[i]
            u, v = _orthonormal_basis(tang_cur[i])
            cands = p[None, :] + du_list[:, None] * u[None, :] + dv_list[:, None] * v[None, :]  # (G, 3)
            # Evaluar intensidad del candidato y su anillo local (r = collar_radius_mm)
            ring_x = ring_cos[:, None] * u[None, :] + ring_sin[:, None] * v[None, :]  # (n_ring, 3)
            rings = cands[:, None, :] + ring_x[None, :, :]  # (G, n_ring, 3)
            flat = np.vstack([cands, rings.reshape(G * n_ring, 3)])
            ijk = (np.hstack([flat, np.ones((len(flat), 1))]) @ ras_to_ijk.T)[:, :3]
            vals = map_coordinates(vol_norm, [ijk[:, 0], ijk[:, 1], ijk[:, 2]], order=1, mode="nearest")
            ic = vals[:G]
            ir = vals[G:].reshape(G, n_ring).mean(axis=1)
            scores = sign * (ic - ir)
            # Pequeño sesgo hacia el centro en la primera iteración para evitar saltar a otro tubo vecino
            dist_pen = 0.015 * np.sqrt(du_list * du_list + dv_list * dv_list)
            best_idx = int(np.argmax(scores - dist_pen))
            best_sc = float(scores[best_idx])
            if best_sc >= min_peak_contrast:
                src_pts.append(pts0[i])
                dst_pts.append(cands[best_idx])
                peak_w.append(best_sc)

        if len(src_pts) < 6:
            continue

        src_arr = np.asarray(src_pts, dtype=float)
        dst_arr = np.asarray(dst_pts, dtype=float)
        w_arr = np.asarray(peak_w, dtype=float)

        # Kabsch SVD robusto (2 pasos IRLS Huber-Tukey para descartar outliers de vejiga/ruido)
        T_fit = _kabsch_se3(src_arr, dst_arr, w_arr)
        for _ in range(2):
            res = np.linalg.norm(((src_arr @ T_fit[:3, :3].T) + T_fit[:3, 3]) - dst_arr, axis=1)
            med = max(float(np.median(res)), 0.8)
            inlier_w = w_arr / (1.0 + (res / (1.5 * med)) ** 2)
            # Descartar outliers duros > 3.5 * med
            inlier_w[res > 3.5 * med] = 0.0
            if int((inlier_w > 0).sum()) >= 6:
                T_fit = _kabsch_se3(src_arr, dst_arr, inlier_w)
                n_valid_last = int((inlier_w > 0).sum())
            else:
                n_valid_last = len(src_arr)
                break

        # Guardia de magnitud frente al warm-start
        cos_ang = np.clip((np.trace(T_fit[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
        ang_deg = float(np.degrees(np.arccos(cos_ang)))
        anchor_shift = float(np.linalg.norm(((T_fit[:3, :3] @ anchor) + T_fit[:3, 3]) - anchor))
        if ang_deg <= max_rot_deg and anchor_shift <= max_trans_mm:
            T_total = T_fit

    # Evaluación final sobre RM original sin suavizar
    pts_f = (pts0 @ T_total[:3, :3].T) + T_total[:3, 3]
    tang_f = tang0 @ T_total[:3, :3].T
    final_scores = _sample_contrast_points(vol_norm, ras_to_ijk, pts_f, tang_f, sign, collar_radius_mm)
    final_contrast = float(np.mean(final_scores))

    accepted = (
        final_contrast > init_contrast + 0.02
        and final_contrast >= min_final_contrast
        and n_valid_last >= 6
    )
    if not accepted:
        T_total = np.eye(4, dtype=float)
        final_contrast = init_contrast

    cos_ang = np.clip((np.trace(T_total[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(cos_ang)))
    trans_norm_mm = float(np.linalg.norm(((T_total[:3, :3] @ anchor) + T_total[:3, 3]) - anchor))

    return {
        "T_delta": T_total,
        "rot_deg": rot_deg,
        "trans_norm_mm": trans_norm_mm,
        "init_contrast": init_contrast,
        "final_contrast": final_contrast,
        "contrast_gain": final_contrast - init_contrast,
        "n_inliers": n_valid_last,
        "accepted": bool(accepted),
    }
