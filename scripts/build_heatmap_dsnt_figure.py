"""Genera una figura editorial de alta resolución mostrando un heatmap gaussiano 3D objetivo
(kp_sigma_mm = 6.0 mm, training/losses.py) superpuesto sobre la RM T2 real anonimizada
de /home/agente/UtrechtTool/Jupyter/Example/ (Zero-PHI verificado en cabecera NRRD).
"""

import json
import os
import nrrd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

MRI_PATH = "/home/agente/UtrechtTool/Jupyter/Example/6 AX T2 PRUEBA.nrrd"
MARKUP_DIR = "/home/agente/UtrechtTool/Jupyter/Example"
OUT_PATH = "/home/agente/presentacion-UtrechtTool/assets/fig_heatmap_dsnt_kp0.png"

SIGMA_MM = 6.0        # Exact kp_sigma_mm from training/losses.py:170
CELL_XY_MM = 2.0      # Exact DSNT grid spacing (80x80x32 over 160x160x144 mm)
CELL_Z_MM = 4.5
SLICE_Z = 13          # Clearest axial cross-section through both ovoids & IU


def load_lps_curve(name, origin, dirs):
    with open(os.path.join(MARKUP_DIR, f"{name}.mrk.json"), encoding="utf-8") as f:
        pts = np.array([cp["position"] for cp in json.load(f)["markups"][0]["controlPoints"]], float)
    ijk = np.array([np.linalg.solve(dirs.T, p - origin) for p in pts])
    return pts, ijk


def make_alpha_cmap():
    """Colormap transparente -> cian -> teal -> ámbar -> rojo (alineado con theme.py)."""
    colors = [
        (0.00, (0.01, 0.52, 0.78, 0.00)),
        (0.18, (0.01, 0.52, 0.78, 0.22)),
        (0.45, (0.05, 0.58, 0.53, 0.55)),
        (0.75, (0.96, 0.62, 0.04, 0.78)),
        (1.00, (0.86, 0.15, 0.15, 0.90)),
    ]
    return LinearSegmentedColormap.from_list("ut_heatmap", colors)


def main():
    vol, hdr = nrrd.read(MRI_PATH)
    origin = np.array(hdr["space origin"], float)
    dirs = np.array(hdr["space directions"], float)
    sx, sy, sz = dirs[0, 0], dirs[1, 1], dirs[2, 2]

    o1_lps, o1_ijk = load_lps_curve("O1", origin, dirs)
    o2_lps, o2_ijk = load_lps_curve("O2", origin, dirs)
    iu_lps, iu_ijk = load_lps_curve("IU", origin, dirs)

    # Centro del ovoide derecho (KP0) sobre el plano axial z = SLICE_Z
    # Interpolamos el punto exacto de la curva O1 que cruza z = SLICE_Z
    order = np.argsort(o1_ijk[:, 2])
    kp0_i = float(np.interp(SLICE_Z, o1_ijk[order, 2], o1_ijk[order, 0]))
    kp0_j = float(np.interp(SLICE_Z, o1_ijk[order, 2], o1_ijk[order, 1]))
    kp0_k = float(SLICE_Z)
    kp0_lps = origin + dirs.T @ np.array([kp0_i, kp0_j, kp0_k])

    # Coordenadas del ovoide izquierdo (KP1) y la IU en el mismo plano
    ord2 = np.argsort(o2_ijk[:, 2])
    kp1_i = float(np.interp(SLICE_Z, o2_ijk[ord2, 2], o2_ijk[ord2, 0]))
    kp1_j = float(np.interp(SLICE_Z, o2_ijk[ord2, 2], o2_ijk[ord2, 1]))
    ordiu = np.argsort(iu_ijk[:, 2])
    iu_i = float(np.interp(SLICE_Z, iu_ijk[ordiu, 2], iu_ijk[ordiu, 0]))
    iu_j = float(np.interp(SLICE_Z, iu_ijk[ordiu, 2], iu_ijk[ordiu, 1]))

    # Estilo editorial claro alineado con custom.scss / theme.py
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "text.color": "#0F172A",
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    })

    fig = plt.figure(figsize=(15.2, 6.0), dpi=200, facecolor="#FFFFFF")
    gs = GridSpec(1, 3, width_ratios=[1.18, 1.02, 1.00], wspace=0.28,
                  left=0.05, right=0.975, top=0.80, bottom=0.21)

    cmap_hm = make_alpha_cmap()
    vmax = float(np.percentile(vol, 99.6))

    # ---------------- PANEL A: Axial T2 real + Heatmap 2D ----------------
    axA = fig.add_subplot(gs[0, 0])
    # Ventana física centrada en el aplicador: 74 x 74 mm
    cx_mm = origin[0] + 248.0 * sx
    cy_mm = origin[1] + 240.0 * sy
    half_ax = 35.0
    i0 = max(0, int(np.floor((cx_mm - half_ax - origin[0]) / sx)))
    i1 = min(vol.shape[0], int(np.ceil((cx_mm + half_ax - origin[0]) / sx)))
    j0 = max(0, int(np.floor((cy_mm - half_ax - origin[1]) / sy)))
    j1 = min(vol.shape[1], int(np.ceil((cy_mm + half_ax - origin[1]) / sy)))

    sl_ax = vol[i0:i1, j0:j1, SLICE_Z].T
    xs_ax = origin[0] + np.arange(i0, i1) * sx - kp0_lps[0]
    ys_ax = origin[1] + np.arange(j0, j1) * sy - kp0_lps[1]
    X_ax, Y_ax = np.meshgrid(xs_ax, ys_ax)
    G_ax = np.exp(-0.5 * (X_ax**2 + Y_ax**2) / SIGMA_MM**2)

    axA.imshow(
        sl_ax, cmap="gray", vmin=0, vmax=vmax, origin="lower",
        extent=[xs_ax[0], xs_ax[-1], ys_ax[0], ys_ax[-1]], aspect="equal",
    )
    imA = axA.imshow(
        G_ax, cmap=cmap_hm, vmin=0.0, vmax=1.0, origin="lower",
        extent=[xs_ax[0], xs_ax[-1], ys_ax[0], ys_ax[-1]], aspect="equal",
    )
    axA.contour(X_ax, Y_ax, G_ax, levels=[np.exp(-2.0), np.exp(-0.5)],
                colors=["#E0F2FE", "#FFFFFF"], linewidths=[1.0, 1.4], linestyles=["--", "-"])

    # Marcas de KP0, OV2 e IU sobre el corte
    axA.scatter([0.0], [0.0], marker="+", s=160, c="#FFFFFF", linewidths=2.2, zorder=6)
    axA.scatter([0.0], [0.0], marker="o", s=36, facecolors="none", edgecolors="#0F172A", linewidths=1.3, zorder=6)
    ov2_dx = (kp1_i - kp0_i) * sx
    ov2_dy = (kp1_j - kp0_j) * sy
    iu_dx = (iu_i - kp0_i) * sx
    iu_dy = (iu_j - kp0_j) * sy
    axA.scatter([ov2_dx], [ov2_dy], s=48, c="#2563EB", edgecolors="#FFFFFF", linewidths=1.2, zorder=5)
    axA.scatter([iu_dx], [iu_dy], s=48, c="#0D9488", edgecolors="#FFFFFF", linewidths=1.2, zorder=5)

    axA.text(1.5, 9.2, "KP0 (OV1)\n1σ = 6 mm", color="#FFFFFF", fontsize=8.8, fontweight="bold",
             va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#0F172A", ec="none", alpha=0.68))
    axA.text(ov2_dx, ov2_dy - 5.2, "OV2", color="#FFFFFF", fontsize=8.5, fontweight="bold",
             ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.18", fc="#1D4ED8", ec="none", alpha=0.82))
    axA.text(iu_dx, iu_dy - 5.2, "IU", color="#FFFFFF", fontsize=8.5, fontweight="bold",
             ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.18", fc="#0F766E", ec="none", alpha=0.82))
    axA.text(xs_ax[0] + 1.8, ys_ax[-1] - 2.0, "2σ = 12 mm (---)", color="#E0F2FE",
             fontsize=7.8, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.18", fc="#0F172A", ec="none", alpha=0.55))

    axA.set_title("A. Corte axial T2 real (Z = −7,5 mm)\nHeatmap gaussiano 3D centrado en KP0",
                  fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    axA.set_xlabel("ΔX relativo a KP0 (mm)", fontsize=9.5)
    axA.set_ylabel("ΔY relativo a KP0 (mm)", fontsize=9.5)

    # ---------------- PANEL B: Sagital T2 real + Rejilla DSNT 2×4,5 mm ----------------
    axB = fig.add_subplot(gs[0, 1])
    i_sag = int(round(kp0_i))
    half_y = 30.0
    j0s = max(0, int(np.floor((kp0_lps[1] - half_y - origin[1]) / sy)))
    j1s = min(vol.shape[1], int(np.ceil((kp0_lps[1] + half_y - origin[1]) / sy)))
    k0s = 0
    k1s = min(vol.shape[2], 24)

    sl_sag = vol[i_sag, j0s:j1s, k0s:k1s].T  # row=k (Z), col=j (Y)
    ys_sag = origin[1] + np.arange(j0s, j1s) * sy - kp0_lps[1]
    zs_sag = origin[2] + np.arange(k0s, k1s) * sz - kp0_lps[2]
    Y_sag, Z_sag = np.meshgrid(ys_sag, zs_sag)
    G_sag = np.exp(-0.5 * (Y_sag**2 + Z_sag**2) / SIGMA_MM**2)

    axB.imshow(
        sl_sag, cmap="gray", vmin=0, vmax=vmax, origin="lower",
        extent=[ys_sag[0], ys_sag[-1], zs_sag[0], zs_sag[-1]], aspect="equal",
    )
    axB.imshow(
        G_sag, cmap=cmap_hm, vmin=0.0, vmax=1.0, origin="lower",
        extent=[ys_sag[0], ys_sag[-1], zs_sag[0], zs_sag[-1]], aspect="equal",
    )
    axB.contour(Y_sag, Z_sag, G_sag, levels=[np.exp(-2.0), np.exp(-0.5)],
                colors=["#E0F2FE", "#FFFFFF"], linewidths=[0.9, 1.3], linestyles=["--", "-"])

    # Rejilla discontinua mostrando las celdas DSNT (2,0 mm en Y × 4,5 mm en Z)
    for gx in np.arange(-24, 25, CELL_XY_MM):
        if ys_sag[0] <= gx <= ys_sag[-1]:
            axB.axvline(gx, color="#E2E8F0", lw=0.45, alpha=0.42)
    for gz in np.arange(-36, 36, CELL_Z_MM):
        if zs_sag[0] <= gz <= zs_sag[-1]:
            axB.axhline(gz, color="#E2E8F0", lw=0.45, alpha=0.42)

    # Curva O1 proyectada
    o1_dy = (o1_ijk[:, 1] - kp0_j) * sy
    o1_dz = (o1_ijk[:, 2] - kp0_k) * sz
    axB.plot(o1_dy, o1_dz, color="#38BDF8", lw=1.6, alpha=0.85, label="Curva O1 anotada")
    axB.scatter([0.0], [0.0], marker="+", s=150, c="#FFFFFF", linewidths=2.2, zorder=6)

    axB.text(ys_sag[0] + 1.5, zs_sag[-1] - 2.0, "Rejilla DSNT:\n2,0 × 4,5 mm", color="#F8FAFC",
             fontsize=7.8, fontweight="bold", va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#0F172A", ec="none", alpha=0.68))

    axB.set_xlim(ys_sag[0], ys_sag[-1])
    axB.set_ylim(zs_sag[0], zs_sag[-1])
    axB.set_title("B. Corte sagital por KP0 (escala real)\nMismo σ = 6 mm sobre celdas anisotrópicas",
                  fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    axB.set_xlabel("ΔY relativo a KP0 (mm)", fontsize=9.5)
    axB.set_ylabel("ΔZ relativo a KP0 (mm)", fontsize=9.5)

    # ---------------- PANEL C: Marginal 1D Px y centro de masas DSNT ----------------
    axC = fig.add_subplot(gs[0, 2])
    axC.set_facecolor("#F8FAFC")
    # Centros de celda DSNT (Δx = 2,0 mm) desplazados 0,65 mm para mostrar precisión sub-vóxel
    offset_mm = 0.65
    x_cells = np.arange(-16.0, 16.01, CELL_XY_MM)
    logits = -0.5 * ((x_cells - offset_mm) ** 2) / (SIGMA_MM ** 2)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    x_hat = float(np.sum(probs * x_cells))

    # Gaussiana continua de referencia
    x_fine = np.linspace(-17, 17, 400)
    p_fine = np.exp(-0.5 * ((x_fine - offset_mm) ** 2) / (SIGMA_MM ** 2))
    p_fine /= (p_fine.sum() * (x_fine[1] - x_fine[0]) / CELL_XY_MM)

    axC.bar(x_cells, probs, width=CELL_XY_MM * 0.86, color="#0284C7", alpha=0.72,
            edgecolor="#0369A1", linewidth=0.8, label="P_x en celdas de 2,0 mm")
    axC.plot(x_fine, p_fine, color="#0F172A", lw=1.6, linestyle="--", alpha=0.75, label="Gaussiana continua")
    axC.axvline(x_hat, color="#DC2626", lw=2.2, label=f"DSNT x̂₀ = {x_hat:+.2f} mm")

    # Resaltar el máximo discreto (argmax) en x=0,0 vs sub-vóxel x̂₀=+0,65 mm
    imax = int(np.argmax(probs))
    axC.scatter([x_cells[imax]], [probs[imax]], s=55, color="#D97706", edgecolor="#FFFFFF",
                linewidth=1.2, zorder=6, label=f"argmax entero = {x_cells[imax]:.1f} mm")

    axC.text(0.04, 0.94,
             "∑ P_x(xᵢ) = 1,00\n"
             "x̂₀ = ∑ P_x(xᵢ)·xᵢ\n"
             "(sub-vóxel continuo)",
             transform=axC.transAxes, fontsize=8.5, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#CBD5E1", lw=1.0))

    axC.set_xlim(-17, 17)
    axC.set_ylim(0, probs.max() * 1.56)
    axC.grid(axis="y", color="#E2E8F0", lw=0.8)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    axC.set_title("C. Qué calcula DSNT (marginal en X)\nCentro de masas vs. argmax entero",
                  fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    axC.set_xlabel("ΔX respecto al centro de celda (mm)", fontsize=9.5)
    axC.set_ylabel("Probabilidad P_x(xᵢ)", fontsize=9.5)

    # Barra de color discreta para el heatmap (entre A y B abajo)
    cax = fig.add_axes([0.12, 0.085, 0.44, 0.025])
    cb = fig.colorbar(imA, cax=cax, orientation="horizontal")
    cb.set_label("Amplitud relativa del heatmap gaussiano objetivo  G(x,y,z) = exp(−d² / 2σ²)",
                 fontsize=8.4, color="#334155")
    cb.ax.tick_params(labelsize=7.9)

    # Título general y nota de transparencia
    fig.suptitle(
        "Cómo se representa y localiza un punto clave (KP0, ovoide OV1) con mapas de calor 3D + DSNT",
        fontsize=13.5, fontweight="bold", y=0.955, color="#0F172A",
    )
    fig.text(
        0.5, 0.902,
        "RM T2 real anonimizada (UtrechtTool/Jupyter/Example, 0 PHI) con curva O1 anotada + gaussiana objetivo exacta σ = 6,0 mm (training/losses.py)",
        ha="center", fontsize=9.2, color="#64748B",
    )
    fig.text(
        0.975, 0.055,
        "Nota: mapa objetivo (no inferencia cruda); desplazamiento 0,65 mm ilustrativo en panel C.",
        ha="right", fontsize=7.9, color="#64748B", style="italic",
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=200, facecolor="#FFFFFF")
    print(f"Saved: {OUT_PATH} ({os.path.getsize(OUT_PATH):,} B)")
    print(f"KP0 LPS (mm): {np.round(kp0_lps, 2)} | ijk: ({kp0_i:.2f}, {kp0_j:.2f}, {kp0_k:.1f})")


if __name__ == "__main__":
    main()
