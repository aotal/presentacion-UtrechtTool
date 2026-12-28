"""
Módulo de Modelado Convolucional y Cinemático para la Reconstrucción de Agujas Intersticiales.

Implementa:
1. Inversión analítica de longitud de arco diferenciable en PyTorch (sample_needle_trajectory_torch).
2. Extracción de prismas cilíndricos oblicuos rectificados a profundidad constante de 50 mm
   con canal de prior de longitud de herramienta (extract_needle_cylindrical_crops).
3. Capa de Soft-Argmax 2D por corte (SpatialSoftArgmax2D) que devuelve centroide sub-píxel,
   mapa de probabilidad espacial y confianza por corte.
4. Red neuronal real sin memorización de poses (NeedleTrajectoryNet):
   - Backbone 3D anisotrópico entrenado end-to-end.
   - Ajuste parabólico en voladizo (a1 = 0) ponderado por confianza directamente sobre
     la línea central detectada (equivariante a rotación acimutal phi).
   - Cabeza longitudinal 1D sobre perfil de atención para localización de punta z_tip in [0, 50] mm
     combinada mediante Fusión Bayesiana MAP con el prior de regla L_tool y cota PVE.
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object


def _arc_primitive_torch(u):
    """Primitiva analítica en PyTorch: 0.5 * (u * sqrt(1 + u^2) + asinh(u))."""
    return 0.5 * (u * torch.sqrt(1.0 + u ** 2) + torch.asinh(u))


def sample_needle_trajectory_torch(a2, a1, phi, L, num_points=20, max_iter=3):
    """
    Decodificador Cinemático Diferenciable de Aguja Planar de Grado 2:
    A partir de los coeficientes de curvatura (a2, a1), el ángulo acimutal phi y
    la longitud física L, resuelve en forma analítica cerrada la inversión de longitud
    de arco L(z) -> z_end mediante Newton-Raphson y muestrea num_points puntos de control 3D.
    """
    B = a2.shape[0]
    device = a2.device
    dtype = a2.dtype

    s_steps = torch.linspace(0.0, 1.0, num_points, device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
    s = s_steps * L.unsqueeze(-1)  # (B, K)

    a2_exp = a2.unsqueeze(-1)
    a1_exp = a1.unsqueeze(-1)
    phi_exp = phi.unsqueeze(-1)

    denom = torch.sqrt(1.0 + a1_exp ** 2)
    z = s / denom

    u0 = a1_exp
    F0 = _arc_primitive_torch(u0)

    for _ in range(max_iter):
        u = 2.0 * a2_exp * z + a1_exp
        L_z = torch.where(
            torch.abs(a2_exp) > 1e-6,
            (_arc_primitive_torch(u) - F0) / (2.0 * a2_exp),
            z * denom
        )
        dL_dz = torch.sqrt(1.0 + u ** 2)
        z = z - (L_z - s) / (dL_dz + 1e-8)

    x_local = a2_exp * (z ** 2) + a1_exp * z
    px = x_local * torch.cos(phi_exp)
    py = x_local * torch.sin(phi_exp)
    pz = z

    pts = torch.stack([px, py, pz], dim=-1)  # (B, K, 3)
    z_end = z[:, -1]
    return pts, z_end


def extract_needle_cylindrical_crops(
    image,
    connectors_SE3,
    lengths_mm=None,
    tool_available_mask=None,
    spatial_size=(32, 32, 32),
    window_trans_mm=24.0,
    max_depth_mm=50.0,
    image_extent_mm=(160.0, 160.0, 144.0),
    include_tool_prior_channel=True,
    augment_intensity=False,
    noise_std=0.015,
    contrast_range=(0.85, 1.15),
    brightness_range=(-0.05, 0.05)
):
    """
    Recorte Tubular / Prismático Oblicuo Diferenciable con grid_sample:
    Muestrea un prisma local de dimensiones (window_trans_mm x window_trans_mm x max_depth_mm)
    alineado con el eje de salida +Z del canal del ovoide a profundidad física constante (50 mm).
    """
    N = connectors_SE3.shape[0]
    device = image.device
    dtype = image.dtype

    nx, ny, nz = spatial_size
    half_w = window_trans_mm * 0.5

    lx = torch.linspace(-half_w, half_w, nx, device=device, dtype=dtype)
    ly = torch.linspace(-half_w, half_w, ny, device=device, dtype=dtype)
    lz = torch.linspace(0.0, max_depth_mm, nz, device=device, dtype=dtype)

    grid_x, grid_y = torch.meshgrid(lx, ly, indexing="ij")
    grid_x = grid_x.view(1, nx, ny, 1).expand(N, -1, -1, nz)
    grid_y = grid_y.view(1, nx, ny, 1).expand(N, -1, -1, nz)
    grid_z = lz.view(1, 1, 1, nz).expand(N, nx, ny, -1)
    ones = torch.ones_like(grid_x)

    pts_local_h = torch.stack([grid_x, grid_y, grid_z, ones], dim=-1)

    T = connectors_SE3.view(N, 1, 1, 1, 4, 4)
    pts_img_h = torch.matmul(T, pts_local_h.unsqueeze(-1)).squeeze(-1)
    pts_img = pts_img_h[..., :3]

    ext_x, ext_y, ext_z = image_extent_mm
    norm_x = pts_img[..., 0] / (0.5 * ext_x)
    norm_y = pts_img[..., 1] / (0.5 * ext_y)
    norm_z = pts_img[..., 2] / (0.5 * ext_z)

    grid = torch.stack([norm_z, norm_y, norm_x], dim=-1).permute(0, 3, 1, 2, 4)

    B_img = image.shape[0]
    img_expanded = image.expand(N, -1, -1, -1, -1) if (B_img == 1 and N > 1) else image

    sampled_mri = F.grid_sample(
        img_expanded,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False
    ).permute(0, 1, 3, 4, 2)

    if augment_intensity:
        B_crops = sampled_mri.shape[0]
        alpha = torch.empty((B_crops, 1, 1, 1, 1), device=device, dtype=dtype).uniform_(contrast_range[0], contrast_range[1])
        beta = torch.empty((B_crops, 1, 1, 1, 1), device=device, dtype=dtype).uniform_(brightness_range[0], brightness_range[1])
        noise = torch.randn_like(sampled_mri) * noise_std
        sampled_mri = torch.clamp(sampled_mri * alpha + beta + noise, 0.0, 1.0)

    if not include_tool_prior_channel:
        return sampled_mri

    if lengths_mm is not None:
        l_tool = lengths_mm.view(N, 1, 1, 1).to(device=device, dtype=dtype)
        prior_mask = torch.sigmoid((l_tool - grid_z) / 2.0)
        if tool_available_mask is not None:
            prior_mask = prior_mask * tool_available_mask.view(N, 1, 1, 1).to(device=device, dtype=dtype)
        prior_channel = prior_mask.unsqueeze(1)
    else:
        prior_channel = torch.zeros_like(sampled_mri)

    return torch.cat([sampled_mri, prior_channel], dim=1)


def apply_random_axial_roll_torch(crops, gt_pts_local=None, angles=None):
    """
    Aumentación física exacta de rotación acimutal (roll) alrededor del eje Z' del conector.
    Mantiene invariante el canal 1 (prior longitudinal) y la coordenada z'.
    """
    B, C, H, W, D = crops.shape
    device = crops.device
    dtype = crops.dtype
    if angles is None:
        angles = torch.empty(B, device=device, dtype=dtype).uniform_(-np.pi, np.pi)
    else:
        angles = angles.to(device=device, dtype=dtype)

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    # Para rotar el contenido del tensor por +angle en (x=dim2, y=dim3),
    # el muestreo inverso en grid_sample (que usa orden (y, x)) aplica -angle.
    theta = torch.zeros(B, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a

    # Reordenar (B, C, H, W, D) -> (B*D, C, H, W) para affine_grid 2D exacto por corte
    crops_2d = crops.permute(0, 4, 1, 2, 3).reshape(B * D, C, H, W)
    theta_rep = theta.unsqueeze(1).expand(-1, D, -1, -1).reshape(B * D, 2, 3)
    grid_2d = F.affine_grid(theta_rep, size=crops_2d.shape, align_corners=False)
    rot_mri = F.grid_sample(
        crops_2d[:, 0:1], grid_2d, mode="bilinear", padding_mode="border", align_corners=False
    ).view(B, D, 1, H, W).permute(0, 2, 3, 4, 1)

    if C > 1:
        rot_crops = torch.cat([rot_mri, crops[:, 1:]], dim=1)
    else:
        rot_crops = rot_mri

    rot_pts = None
    if gt_pts_local is not None:
        gx = gt_pts_local[..., 0]
        gy = gt_pts_local[..., 1]
        gz = gt_pts_local[..., 2]
        ca = cos_a.unsqueeze(-1)
        sa = sin_a.unsqueeze(-1)
        rx = ca * gx - sa * gy
        ry = sa * gx + ca * gy
        rot_pts = torch.stack([rx, ry, gz], dim=-1)

    return rot_crops, rot_pts, angles


class SpatialSoftArgmax2D(nn.Module if TORCH_AVAILABLE else object):
    """
    Capa de Soft-Argmax 2D por Corte:
    Calcula para cada corte axial D la posición continua (x'_m, y'_m) del centroide
    del catéter mediante softmax espacial diferenciable con temperatura aprendible.
    """
    def __init__(self, in_channels, spatial_size=(16, 16), window_trans_mm=24.0, temperature=1.0):
        super().__init__()
        self.conv_heatmap = nn.Conv3d(in_channels, 1, kernel_size=1)
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(max(temperature, 1e-2))), dtype=torch.float32))
        h, w = spatial_size
        half_w = window_trans_mm * 0.5
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(-half_w, half_w, h),
            torch.linspace(-half_w, half_w, w),
            indexing="ij"
        )
        self.register_buffer("grid_x", grid_x.contiguous().clone(), persistent=False)
        self.register_buffer("grid_y", grid_y.contiguous().clone(), persistent=False)

    def forward(self, x):
        B, C, H, W, D = x.shape
        temp = torch.exp(self.log_temperature).clamp(0.2, 5.0).to(dtype=x.dtype)
        logits = self.conv_heatmap(x).squeeze(1) / temp  # (B, H, W, D)
        probs = F.softmax(logits.view(B, H * W, D), dim=1).view(B, H, W, D)

        gx = self.grid_x.view(1, H, W, 1).to(dtype=x.dtype)
        gy = self.grid_y.view(1, H, W, 1).to(dtype=x.dtype)

        coords_x = torch.sum(probs * gx, dim=(1, 2))  # (B, D)
        coords_y = torch.sum(probs * gy, dim=(1, 2))  # (B, D)
        centerlines = torch.stack([coords_x, coords_y], dim=-1)  # (B, D, 2)

        max_logits = torch.amax(logits, dim=(1, 2))
        mean_logits = torch.mean(logits, dim=(1, 2))
        confidence = torch.sigmoid(max_logits - mean_logits)  # (B, D)

        return centerlines, confidence, probs


class NeedleTrajectoryNet(nn.Module if TORCH_AVAILABLE else object):
    """
    Red Neuronal Convolucional 3D Anisotrópica + Ajuste Parabólico Equivariante
    + Cabeza 1D de Punta Longitudinal con Fusión Bayesiana MAP.

    Procesa el prisma local rectificado de la aguja (B, 2, 32, 32, 32) y estima:
    1. Línea central sub-píxel (x'(z), y'(z)) en cada uno de los 32 cortes axiales.
    2. Deflexión transversal d_tip en mm combinando ajuste parabólico ponderado sobre la
       línea central detectada (x'(z) = a * z^2) y un pequeño residuo acotado.
    3. Perfil de probabilidad 1D de la punta en z in [0, max_depth_mm] y su incertidumbre.
    4. Longitud corregida L_fused mediante Fusión Bayesiana MAP con el prior L_tool.
    5. Parámetros analíticos de grado 2 (a2, a1, phi) y trayectoria 3D completa.
    """
    def __init__(
        self,
        in_channels=2,
        base_channels=32,
        axial_slices=32,
        window_trans_mm=24.0,
        max_depth_mm=50.0,
        max_deflection_mm=15.0,
        max_delta_L_mm=20.0,
        enforce_tangency=True,
        sigma_tool_default=2.5
    ):
        super().__init__()
        self.axial_slices = axial_slices
        self.window_trans_mm = float(window_trans_mm)
        self.max_depth_mm = float(max_depth_mm)
        self.max_deflection_mm = float(max_deflection_mm)
        self.max_delta_L_mm = float(max_delta_L_mm)
        self.enforce_tangency = enforce_tangency
        self.sigma_tool_default = float(sigma_tool_default)

        if TORCH_AVAILABLE:
            z_grid = torch.linspace(0.0, self.max_depth_mm, axial_slices, dtype=torch.float32)
            self.register_buffer("z_grid", z_grid, persistent=False)

        g1 = min(8, base_channels)
        g2 = min(8, base_channels * 2)

        # 1. Backbone Convolucional 3D Anisotrópico (usa solo canal RM para localización pura;
        #    el prior longitudinal L_tool se inyecta en la cabeza 1D de punta y Fusión MAP)
        self.stem = nn.Sequential(
            nn.Conv3d(1, base_channels, kernel_size=(3, 3, 1), padding=(1, 1, 0), bias=False),
            nn.GroupNorm(g1, base_channels),
            nn.GELU(),
            nn.Conv3d(base_channels, base_channels, kernel_size=(3, 3, 1), padding=(1, 1, 0), bias=False),
            nn.GroupNorm(g1, base_channels),
            nn.GELU(),
        )
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 2, 1))
        self.layer1 = nn.Sequential(
            nn.Conv3d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g2, base_channels * 2),
            nn.GELU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv3d(base_channels * 2, base_channels * 2, kernel_size=3, padding=(1, 1, 2), dilation=(1, 1, 2), bias=False),
            nn.GroupNorm(g2, base_channels * 2),
            nn.GELU(),
        )

        # 2. Soft-Argmax 2D por corte (equivariante a traslación y roll 2D)
        self.soft_argmax = SpatialSoftArgmax2D(
            in_channels=base_channels * 2,
            spatial_size=(16, 16),
            window_trans_mm=window_trans_mm
        )

        # 3. Cabeza 1D Longitudinal de Punta híbrida (features + contraste + dI/dz + prior L_tool)
        feat_c = base_channels * 2
        self.tip_head_1d = nn.Sequential(
            nn.Conv1d(feat_c + 4, 48, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv1d(48, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.log_s_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.tip_temp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # 4. Residuo opcional acotado de curvatura/reparto beta (a1 != 0 cuando enforce_tangency=False)
        self.beta_head = nn.Sequential(
            nn.Linear(feat_c + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        if TORCH_AVAILABLE:
            nn.init.zeros_(self.beta_head[-1].weight)
            self.beta_head[-1].bias.data.fill_(2.0)

    def _fit_cantilever_deflection(self, centerline, confidence, L_ref):
        """
        Ajuste parabólico analítico ponderado en voladizo (x'(z) = c_x * z^2, y'(z) = c_y * z^2)
        sobre la línea central detectada por corte. Exactamente equivariante a rotación acimutal phi.
        """
        B, D, _ = centerline.shape
        z = self.z_grid.to(device=centerline.device, dtype=torch.float32).view(1, D)
        # Excluir entrada metálica inmediata (z < 4 mm) y cortes más allá de la punta L_ref
        mask_in = torch.sigmoid((z - 4.0) / 1.5) * torch.sigmoid((L_ref.float().unsqueeze(-1) - z) / 2.0)
        w = confidence.float().clamp(min=0.05) * mask_in
        z2 = z ** 2
        denom = (w * (z2 ** 2)).sum(dim=1).clamp_min(1e-4)  # (B,)
        cx = (w * z2 * centerline[:, :, 0].float()).sum(dim=1) / denom
        cy = (w * z2 * centerline[:, :, 1].float()).sum(dim=1) / denom
        L_sq = (L_ref.float() ** 2).unsqueeze(-1)
        d_tip = torch.stack([cx, cy], dim=-1) * L_sq
        return d_tip

    def forward(
        self,
        x,
        lengths_mm,
        tool_available_mask=None,
        connectors_SE3=None,
        enforce_tangency=None,
        sigma_tool=None,
        slice_uncertainty_mm=None
    ):
        """
        x: Tensor de entrada rectificado (B, C, 32, 32, 32) con C=1 o C=2
        lengths_mm: Tensor (B,) con longitudes de entrada (L_tool) en mm
        tool_available_mask: Tensor (B,) con 1.0 si L_tool está disponible, 0.0 si dropout
        connectors_SE3: Tensor opcional (B, 4, 4) para proyectar puntos a espacio de imagen
        """
        B, C_in, H_in, W_in, D_in = x.shape
        device = x.device
        dtype = x.dtype

        if tool_available_mask is None:
            tool_available_mask = torch.ones(B, device=device, dtype=dtype)
        if sigma_tool is None:
            sigma_tool = torch.full((B,), self.sigma_tool_default, device=device, dtype=dtype)
        elif not isinstance(sigma_tool, torch.Tensor):
            sigma_tool = torch.full((B,), float(sigma_tool), device=device, dtype=dtype)

        mri_in = x[:, 0:1]
        prior_in = x[:, 1:2] if C_in > 1 else torch.zeros_like(mri_in)

        # 1. Extracción de características 3D anisotrópicas
        feat = self.stem(mri_in)
        feat = self.pool1(feat)
        feat = self.layer1(feat)
        feat = self.layer2(feat)  # (B, C_f, 16, 16, D)

        # 2. Línea central sub-píxel por corte via Soft-Argmax 2D
        centerline, confidence, probs_2d = self.soft_argmax(feat)  # (B, D, 2), (B, D), (B, 16, 16, D)

        # 3. Perfil longitudinal 1D atendido en la línea central detectada (resolución 32x32 para i_ctr)
        feat_prof = torch.einsum("bhwd,bchwd->bcd", probs_2d, feat)  # (B, C_f, D)
        probs_full = F.interpolate(
            probs_2d.unsqueeze(1), size=(H_in, W_in, D_in), mode="trilinear", align_corners=False
        ).squeeze(1)
        probs_full = probs_full / probs_full.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        i_ctr = (probs_full * mri_in.squeeze(1)).sum(dim=(1, 2)).unsqueeze(1)  # (B, 1, D)
        i_mean = mri_in.mean(dim=(2, 3))                                       # (B, 1, D)
        i_contrast = i_mean - i_ctr                                            # (>0 donde el catéter es oscuro)
        # Gradiente axial central dI/dz (>0 en la transición vacío oscuro -> tejido)
        i_pad = F.pad(i_ctr, (1, 1), mode="replicate")
        di_dz = 0.5 * (i_pad[:, :, 2:] - i_pad[:, :, :-2])                     # (B, 1, D)
        prior_prof_masked = prior_in.mean(dim=(1, 2, 3)).unsqueeze(1) * tool_available_mask.view(B, 1, 1)

        prof_in = torch.cat([feat_prof, i_ctr, i_contrast, di_dz, prior_prof_masked], dim=1)  # (B, C_f+4, D)

        tip_temp = self.tip_temp.clamp(0.3, 5.0).to(dtype=dtype)
        tip_z_logits = self.tip_head_1d(prof_in).squeeze(1) / tip_temp  # (B, D)
        tip_z_log_probs = F.log_softmax(tip_z_logits.float(), dim=-1)
        tip_z_probs = torch.exp(tip_z_log_probs)

        z_grid = self.z_grid.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, D)
        L_visual = (tip_z_probs * z_grid).sum(dim=-1)  # (B,) mm
        var_z = (tip_z_probs * ((z_grid - L_visual.unsqueeze(-1)) ** 2)).sum(dim=-1).clamp(min=0.25)

        scale_factor = torch.exp(self.log_s_scale.float().clamp(-2.0, 2.0))
        sigma_net_sq = (var_z * scale_factor).clamp(min=0.25, max=400.0)
        pred_delta_L = (L_visual - lengths_mm.float()).clamp(-self.max_delta_L_mm, self.max_delta_L_mm)
        pred_s_L = torch.log(sigma_net_sq).clamp(-6.0, 6.0)

        # 4. Fusión Bayesiana MAP de longitud (con cota inferior física PVE)
        sigma_net_sq_eff = sigma_net_sq
        if slice_uncertainty_mm is not None:
            sigma_pve_sq = (slice_uncertainty_mm.to(device=device, dtype=torch.float32) / np.sqrt(12.0)) ** 2
            sigma_net_sq_eff = torch.maximum(sigma_net_sq_eff, sigma_pve_sq)
        sigma_tool_sq = (sigma_tool.float() ** 2).clamp_min(1e-2)

        L_vis_clamped = lengths_mm.float() + pred_delta_L
        prec_tool = tool_available_mask.float() / sigma_tool_sq
        prec_net = 1.0 / sigma_net_sq_eff
        L_map = (prec_tool * lengths_mm.float() + prec_net * L_vis_clamped) / (prec_tool + prec_net)
        L_fused = torch.where(tool_available_mask.float() > 0.5, L_map, L_vis_clamped)
        L_fused = L_fused.clamp(5.0, self.max_depth_mm).to(dtype=dtype)

        # 5. Deflexión transversal mediante ajuste parabólico en voladizo sobre la línea central
        d_tip_raw = self._fit_cantilever_deflection(centerline, confidence, L_fused)
        d_tip_mag = torch.norm(d_tip_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        d_tip_clamped_mag = torch.tanh(d_tip_mag / self.max_deflection_mm) * self.max_deflection_mm
        d_tip = (d_tip_raw * (d_tip_clamped_mag / d_tip_mag)).to(dtype=dtype)

        # Coeficiente beta (solo activo si enforce_tangency=False)
        global_feat = (feat_prof * confidence.unsqueeze(1)).sum(dim=-1) / confidence.sum(dim=-1, keepdim=True).clamp_min(1e-4)
        l_norm = ((lengths_mm.float() - 35.0) / 10.0).unsqueeze(-1).to(dtype=dtype)
        beta_in = torch.cat([global_feat, l_norm, tool_available_mask.unsqueeze(-1)], dim=-1)
        beta = torch.sigmoid(self.beta_head(beta_in))

        # 6. Conversión a parámetros de grado 2 (a2, a1, phi)
        phi = torch.atan2(d_tip[:, 1].float(), d_tip[:, 0].float()).to(dtype=dtype)
        deflection_mag = torch.norm(d_tip.float(), p=2, dim=-1)
        l_sq = L_fused.float() ** 2 + 1e-6
        l_lin = L_fused.float() + 1e-6

        use_tangency = self.enforce_tangency if enforce_tangency is None else enforce_tangency
        if use_tangency:
            a2 = (deflection_mag / l_sq).to(dtype=dtype)
            a1 = torch.zeros_like(a2)
            beta = torch.ones_like(beta)
        else:
            bs = beta.squeeze(-1).float()
            a2 = (bs * (deflection_mag / l_sq)).to(dtype=dtype)
            a1 = ((1.0 - bs) * (deflection_mag / l_lin)).to(dtype=dtype)

        # 7. Decodificador analítico de longitud de arco
        sampled_pts_local, z_end = sample_needle_trajectory_torch(
            a2=a2.float(), a1=a1.float(), phi=phi.float(), L=L_fused.float(), num_points=20
        )
        sampled_pts_local = sampled_pts_local.to(dtype=dtype)
        z_end = z_end.to(dtype=dtype)

        sampled_pts_img = None
        if connectors_SE3 is not None:
            ones = torch.ones_like(sampled_pts_local[..., :1])
            pts_h = torch.cat([sampled_pts_local, ones], dim=-1)
            sampled_pts_img = torch.bmm(connectors_SE3, pts_h.transpose(1, 2)).transpose(1, 2)[..., :3]

        return {
            "d_tip_mm": d_tip,
            "d_tip": d_tip,
            "beta": beta,
            "pred_delta_L": pred_delta_L.to(dtype=dtype),
            "pred_s_L": pred_s_L.to(dtype=dtype),
            "L_visual_mm": L_visual.to(dtype=dtype),
            "L_fused_mm": L_fused,
            "L_fused": L_fused,
            "tip_z_logits": tip_z_logits,
            "tip_z_log_probs": tip_z_log_probs,
            "tip_z_probs": tip_z_probs,
            "a2": a2,
            "a1": a1,
            "phi": phi,
            "z_end_mm": z_end,
            "z_end": z_end,
            "sampled_pts_local": sampled_pts_local,
            "sampled_pts_img": sampled_pts_img,
            "centerline_detected": centerline,
            "slice_confidence": confidence,
        }
