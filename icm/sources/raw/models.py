"""
Fase 4: Arquitectura Híbrida Convolucional 3D (MONAI) + Cabeza Riemaniana (Geomstats).

Este módulo define la red neuronal ApplicatorPoseRiemannianNet que extrae características
del volumen de RM pélvica y predice la pose 6D canónica en SE(3)/SO(3) del aplicador
Utrecht, los ángulos de apertura de bisagra de ambos ovoides y los avances de punta.
"""

import os
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

try:
    from monai.networks.nets import ResNet, DenseNet121
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False

os.environ["GEOMSTATS_BACKEND"] = "pytorch"
try:
    import geomstats.backend as gs
    from geomstats.geometry.special_orthogonal import SpecialOrthogonal
    from geomstats.geometry.special_euclidean import SpecialEuclidean
    GEOMSTATS_AVAILABLE = True
except ImportError:
    GEOMSTATS_AVAILABLE = False


def rotation_6d_to_matrix(d6):
    """
    Convierte una representación continua de 6 dimensiones (Zhou et al., CVPR 2019)
    en una matriz de rotación 3x3 en SO(3) mediante ortogonalización de Gram-Schmidt.
    Garantiza continuidad topológica estricta en R^6 sin singularidades.
    d6: Tensor de forma (B, 6)
    Retorna: Tensor de forma (B, 3, 3) con det(R) = +1 y R^T R = I.
    """
    x_raw = d6[:, 0:3]
    y_raw = d6[:, 3:6]

    x = F.normalize(x_raw, p=2, dim=-1, eps=1e-8)
    z = torch.cross(x, y_raw, dim=-1)
    z = F.normalize(z, p=2, dim=-1, eps=1e-8)
    y = torch.cross(z, x, dim=-1)

    matrix = torch.stack([x, y, z], dim=-1)
    return matrix


def kabsch_align_so3(q_local, p_world, weights=None, fallback_R=None):
    """
    Alineación rígida analítica de Kabsch (Procrustes / SVD) en SO(3).

    Calcula R in SO(3) por lote que minimiza:
        sum_k w_k * || R @ (q_local[k] - q_bar) - (p_world[b, k] - p_bar[b]) ||^2

    Args:
        q_local: (K, 3) o (B, K, 3) puntos canónicos en el marco local.
        p_world: (B, K, 3) puntos predichos en el marco destino (RAS centrado).
        weights: opcional (K,) pesos no negativos. Si es None, ponderación uniforme.
        fallback_R: opcional (3, 3) o (B, 3, 3) rotación de respaldo si SVD degenera.
    Returns:
        R: (B, 3, 3) matriz de rotación propia en SO(3) (det=+1) en float32.
    """
    p = p_world.float()
    B, K, _ = p.shape
    q = q_local.float()
    if q.dim() == 2:
        q = q.unsqueeze(0).expand(B, -1, -1)

    if weights is None:
        w = torch.full((K,), 1.0 / float(K), device=p.device, dtype=torch.float32)
    else:
        w = weights.float()
        w = w / w.sum().clamp_min(1e-8)

    w_col = w.view(1, K, 1)
    q_bar = (w_col * q).sum(dim=1, keepdim=True)
    p_bar = (w_col * p).sum(dim=1, keepdim=True)
    qc = q - q_bar
    pc = p - p_bar

    H = torch.bmm((w_col * qc).transpose(1, 2), pc)  # (B, 3, 3)
    try:
        U, _, Vh = torch.linalg.svd(H)
        V = Vh.transpose(1, 2)
        Ut = U.transpose(1, 2)
        det = torch.linalg.det(torch.bmm(V, Ut))
        signs = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
        D = torch.diag_embed(torch.stack([torch.ones_like(signs), torch.ones_like(signs), signs], dim=-1))
        R = torch.bmm(torch.bmm(V, D), Ut)
        bad = ~torch.isfinite(R).all(dim=(1, 2))
    except RuntimeError:
        R = torch.eye(3, device=p.device, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
        bad = torch.ones(B, device=p.device, dtype=torch.bool)

    if bad.any():
        if fallback_R is not None:
            fb = fallback_R.float()
            if fb.dim() == 2:
                fb = fb.unsqueeze(0).expand(B, -1, -1)
        else:
            fb = torch.eye(3, device=p.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
        R = torch.where(bad.view(B, 1, 1), fb, R)
    return R


def so3_exponential_map(w):
    """
    Aplica la fórmula exponencial de Rodrigues para mapear el vector eje-ángulo
    w en so(3) a una matriz R en SO(3) de forma diferenciable en PyTorch.
    w: Tensor de forma (B, 3)
    Retorna: Tensor de forma (B, 3, 3)
    """
    theta = torch.norm(w, p=2, dim=-1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
    theta_sq = theta ** 2

    # Matriz antisimétrica hat(w)
    B = w.shape[0]
    zeros = torch.zeros(B, 1, device=w.device, dtype=w.dtype)
    wx = w[:, 0:1]
    wy = w[:, 1:2]
    wz = w[:, 2:3]

    row1 = torch.cat([zeros, -wz, wy], dim=-1)
    row2 = torch.cat([wz, zeros, -wx], dim=-1)
    row3 = torch.cat([-wy, wx, zeros], dim=-1)
    K = torch.stack([row1, row2, row3], dim=1)  # (B, 3, 3)

    I = torch.eye(3, device=w.device, dtype=w.dtype).unsqueeze(0).expand(B, -1, -1)
    K_sq = torch.bmm(K, K)

    # Desarrollo de Taylor para theta < 1e-3 para estabilidad en autograd
    small_mask = (theta < 1e-3).squeeze(-1)
    coeff_sin = torch.where(
        theta < 1e-3,
        1.0 - theta_sq / 6.0 + (theta_sq ** 2) / 120.0,
        torch.sin(theta) / (theta + 1e-8)
    )
    coeff_cos = torch.where(
        theta < 1e-3,
        0.5 - theta_sq / 24.0 + (theta_sq ** 2) / 720.0,
        (1.0 - torch.cos(theta)) / (theta_sq + 1e-8)
    )

    R = I + coeff_sin * K + coeff_cos * K_sq
    return R


class SpatialCoordAttention3D(nn.Module if TORCH_AVAILABLE else object):
    """
    Capa de Pooling de Atención Espacial 3D:
    Aprende un mapa de atención tridimensional sobre el mapa de características
    y extrae simultáneamente el vector de contexto promediado y el centroide
    espacial ponderado del aplicador dentro del volumen.
    """
    def __init__(self, in_channels, hidden_channels=64):
        super().__init__()
        self.conv_att = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, 1, kernel_size=1)
        )

    def forward(self, x):
        # x: (B, C, H, W, D)
        B, C, H, W, D = x.shape
        logits = self.conv_att(x).view(B, -1)  # (B, H*W*D)
        att_weights = F.softmax(logits, dim=-1).view(B, 1, H, W, D)

        # Contexto agregado
        feat_weighted = torch.sum(x * att_weights, dim=(2, 3, 4))  # (B, C)

        # Centroide espacial normalizado [-1, 1]^3
        grid_x, grid_y, grid_z = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, D, device=x.device, dtype=x.dtype),
            indexing="ij"
        )
        coords = torch.stack([grid_x, grid_y, grid_z], dim=0).unsqueeze(0)  # (1, 3, H, W, D)
        centroid = torch.sum(coords * att_weights, dim=(2, 3, 4))            # (B, 3)

        return feat_weighted, centroid


class SimpleResNet3DBackbone(nn.Module if TORCH_AVAILABLE else object):
    """
    Backbone convolucional 3D ligero puro en PyTorch para entornos donde
    MONAI no esté instalado o para pruebas rápidas sin dependencias externas.
    """
    def __init__(self, in_channels=4, base_channels=32, out_features=512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self._make_block(base_channels, base_channels * 2, stride=2)
        self.layer2 = self._make_block(base_channels * 2, base_channels * 4, stride=2)
        self.layer3 = self._make_block(base_channels * 4, out_features, stride=2)

    def _make_block(self, in_c, out_c, stride=2):
        return nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class ResBlock3DGroupNorm(nn.Module if TORCH_AVAILABLE else object):
    """Bloque residual 3D con GroupNorm (estable con batch_size=1..2) y activación SiLU."""
    def __init__(self, in_ch, out_ch, groups=8, dropout=0.05):
        super().__init__()
        g1 = min(groups, out_ch)
        while out_ch % g1 != 0 and g1 > 1:
            g1 -= 1
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g1, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g1, out_ch)
        self.proj = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.GroupNorm(g1, out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x):
        h = self.act(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return self.act(h + self.proj(x))


class KeypointHeatmapUNet3D(nn.Module if TORCH_AVAILABLE else object):
    """
    UNet 3D Residual estrictamente equivariante a traslaciones para localización de
    puntos clave intracavitarios por DSNT (Differentiable Spatial Soft-Argmax).
    Opera sobre canales físicos locales derivados exclusivamente de la intensidad RM
    (sin CoordConv absoluto) para generalizar ante desplazamientos pélvicos de 30-45 mm.
    """
    def __init__(self, in_phys_channels=4, num_keypoints=6, base_ch=24, feat_ch=32):
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.feat_ch = int(feat_ch)
        self.enc1 = ResBlock3DGroupNorm(in_phys_channels, base_ch, dropout=0.0)
        self.enc2 = ResBlock3DGroupNorm(base_ch, base_ch * 2, dropout=0.05)
        self.enc3 = ResBlock3DGroupNorm(base_ch * 2, base_ch * 4, dropout=0.05)
        self.bot = ResBlock3DGroupNorm(base_ch * 4, base_ch * 6, dropout=0.10)

        self.dec3 = ResBlock3DGroupNorm(base_ch * 6 + base_ch * 4, base_ch * 4, dropout=0.05)
        self.dec2 = ResBlock3DGroupNorm(base_ch * 4 + base_ch * 2, base_ch * 2, dropout=0.05)
        self.dec1 = ResBlock3DGroupNorm(base_ch * 2 + base_ch, feat_ch, dropout=0.0)

        self.head_heatmaps = nn.Conv3d(feat_ch, num_keypoints, kernel_size=1, bias=True)
        if TORCH_AVAILABLE:
            nn.init.zeros_(self.head_heatmaps.weight)
            nn.init.zeros_(self.head_heatmaps.bias)

    @staticmethod
    def extract_equivariant_channels(x):
        """Extrae 4 canales locales invariantes a la posición absoluta a partir de `x[:, 0:1]`."""
        mri = x[:, 0:1].clamp(0.0, 1.0)
        dark = ((0.35 - mri).clamp(min=0.0) / 0.35).clamp(0.0, 1.0)
        bright = ((mri - 0.65).clamp(min=0.0) / 0.35).clamp(0.0, 1.0)
        gx = F.pad(mri[:, :, 1:, :, :] - mri[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
        gy = F.pad(mri[:, :, :, 1:, :] - mri[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0))
        gz = F.pad(mri[:, :, :, :, 1:] - mri[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0))
        grad = (torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-6) * 2.5).clamp(0.0, 1.0)
        return torch.cat([mri, dark, bright, grad], dim=1)

    def forward(self, x):
        x_eq = self.extract_equivariant_channels(x)
        # Submuestreo simétrico por bloques 2x2x2 (preserva el centro físico exacto del volumen)
        s1 = F.avg_pool3d(x_eq, kernel_size=2, stride=2)
        e1 = self.enc1(s1)
        e2 = self.enc2(F.avg_pool3d(e1, kernel_size=2, stride=2))
        e3 = self.enc3(F.avg_pool3d(e2, kernel_size=2, stride=2))
        b = self.bot(F.avg_pool3d(e3, kernel_size=2, stride=2))

        u3 = F.interpolate(b, size=e3.shape[2:], mode="trilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False)
        feat_map = self.dec1(torch.cat([u1, e1], dim=1))
        hm_logits = self.head_heatmaps(feat_map)
        bot_pool = b.mean(dim=(2, 3, 4))
        return hm_logits, feat_map, bot_pool


class ApplicatorPoseRiemannianNet(nn.Module if TORCH_AVAILABLE else object):
    """
    Red 3D Equivariante por Heatmaps DSNT + Anclaje Intracavitario SE(3) + Cabezas Riemanianas.

    Sustituye el antiguo banco de plantillas (`proto_bank`) por localización 3D densa de
    6 puntos físicos del aplicador visibles dentro del FOV de la RM (ambos ovoides, ambos
    tallos colpostatos y dos estaciones del tándem IU) mediante Spatial Soft-Argmax
    diferenciable (DSNT), estimación continua Ortho6D invariante a traslación sobre
    características muestreadas en los puntos clave y anclaje analítico del pivote sin
    error de brazo de palanca (174.5 mm).
    """
    # 6 puntos físicos situados directamente sobre las estructuras del aplicador dentro del FOV RM
    CANONICAL_KPS_SPT_MM = (
        (174.5, 0.0, -21.0),   # KP0: Centro físico ovoide derecho (OV1)
        (174.5, 0.0, 0.8),     # KP1: Centro físico ovoide izquierdo (OV2)
        (150.5, 2.5, -20.0),   # KP2: Tallo colpostato derecho (24 mm caudal)
        (150.5, 2.5, -0.2),    # KP3: Tallo colpostato izquierdo (24 mm caudal)
        (186.5, -1.5, -10.1),  # KP4: Base cervical de sonda intrauterina (IU)
        (216.5, -6.5, -10.1),  # KP5: Tramo uterino medio de sonda intrauterina (IU)
    )
    ANCHOR_WEIGHTS = (0.30, 0.30, 0.15, 0.15, 0.07, 0.03)
    PIVOT_LOCAL_SPT_MM = (0.0, 14.0, 0.0)

    def __init__(
        self,
        in_channels=4,          # 1 imagen MRI + 3 canales CoordConv
        feature_dim=256,
        rotation_mode="ortho6d", # 'ortho6d' o 'rotvec'
        backbone_type="heatmap_kabsch",
        enable_iu_kinematics_head=True,
        max_iu_pitch_delta_deg=5.0,
        detach_iu_head=False,
        target_spacing=(1.0, 1.0, 2.25),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        self.rotation_mode = rotation_mode
        self.backbone_type = backbone_type
        self.enable_iu_kinematics_head = bool(enable_iu_kinematics_head)
        self.max_iu_pitch_delta_rad = float(math.radians(max_iu_pitch_delta_deg))
        self.detach_iu_head = bool(detach_iu_head)
        self.target_spacing = tuple(float(s) for s in target_spacing)
        self.use_heatmap_kabsch = (backbone_type == "heatmap_kabsch")

        num_kps = len(self.CANONICAL_KPS_SPT_MM)
        if TORCH_AVAILABLE:
            kps_spt = torch.tensor(self.CANONICAL_KPS_SPT_MM, dtype=torch.float32)
            piv_spt = torch.tensor(self.PIVOT_LOCAL_SPT_MM, dtype=torch.float32)
            self.register_buffer("canonical_kps_rel_pivot", kps_spt - piv_spt.unsqueeze(0))
            self.register_buffer("kabsch_weights", torch.tensor(self.ANCHOR_WEIGHTS, dtype=torch.float32))
            r_fb = torch.tensor(
                [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32
            )
            self.register_buffer("R_fallback", r_fb)
            # Primeras dos columnas de R_fallback para warm-start exacto en Ortho6D: [col0, col1]
            r_fb_6d = torch.cat([r_fb[:, 0], r_fb[:, 1]], dim=0)
            self.register_buffer("R_fallback_6d", r_fb_6d)

        # 1. Backbone 3D: UNet DSNT equivariante (por defecto) o backbones globales legados
        if self.use_heatmap_kabsch:
            hm_feat_ch = 32
            hm_base_ch = 24
            self.backbone = KeypointHeatmapUNet3D(
                in_phys_channels=4,
                num_keypoints=num_kps,
                base_ch=hm_base_ch,
                feat_ch=hm_feat_ch,
            )
            self.use_spatial_att = False
            if TORCH_AVAILABLE:
                self.log_dsnt_temp = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))
            # Solo características muestreadas en los keypoints + vectores relativos (100% invariantes a traslación)
            local_in_dim = num_kps * hm_feat_ch + num_kps * 3
            self.local_feat_proj = nn.Sequential(
                nn.Linear(local_in_dim, feature_dim),
                nn.LayerNorm(feature_dim),
                nn.Dropout(p=0.10),
                nn.SiLU(inplace=True),
            )
            self.head_rot6d_delta = nn.Sequential(
                nn.Linear(feature_dim + num_kps * 3, 128),
                nn.LayerNorm(128),
                nn.Dropout(p=0.10),
                nn.SiLU(inplace=True),
                nn.Linear(128, 6),
            )
            self.head_centroid_residual = nn.Sequential(
                nn.Linear(feature_dim, 64),
                nn.LayerNorm(64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 3),
            )
            if TORCH_AVAILABLE:
                nn.init.zeros_(self.head_rot6d_delta[-1].weight)
                nn.init.zeros_(self.head_rot6d_delta[-1].bias)
                nn.init.zeros_(self.head_centroid_residual[-1].weight)
                nn.init.zeros_(self.head_centroid_residual[-1].bias)
            self.head_rotation = None
            self.head_translation = None
        else:
            if MONAI_AVAILABLE and backbone_type.startswith("monai"):
                self.backbone = ResNet(
                    block="basic",
                    layers=[2, 2, 2, 2],
                    block_inplanes=[8, 16, 32, 64],
                    spatial_dims=3,
                    n_input_channels=in_channels,
                    num_classes=feature_dim
                )
                self.use_spatial_att = False
            else:
                self.backbone = SimpleResNet3DBackbone(
                    in_channels=in_channels,
                    base_channels=32,
                    out_features=feature_dim
                )
                self.use_spatial_att = True
                self.spatial_att = SpatialCoordAttention3D(in_channels=feature_dim)

            rot_out_dim = 6 if rotation_mode == "ortho6d" else 3
            self.head_rotation = nn.Sequential(
                nn.Linear(feature_dim + (3 if self.use_spatial_att else 0), 256),
                nn.LayerNorm(256),
                nn.ReLU(inplace=True),
                nn.Linear(256, rot_out_dim)
            )
            self.head_translation = nn.Sequential(
                nn.Linear(feature_dim + (3 if self.use_spatial_att else 0), 256),
                nn.LayerNorm(256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 3)
            )

        # 4. Cabeza de Bisagras de Ovoides (theta1, theta2 en radianes)
        self.head_hinges = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )

        # 5. Cabeza de Avances de Punta legada (TipO1, TipO2, TipIU)
        self.head_tips = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3)
        )

        # 5b. Cabeza opcional de Cinemática Restringida IU (slide_mm, roll_rad, pitch_delta_rad)
        if self.enable_iu_kinematics_head:
            iu_in_dim = feature_dim + (num_kps * 3 if self.use_heatmap_kabsch else 0)
            self.head_iu_kinematics = nn.Sequential(
                nn.Linear(iu_in_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 3)
            )
            if TORCH_AVAILABLE:
                nn.init.zeros_(self.head_iu_kinematics[-1].weight)
                nn.init.zeros_(self.head_iu_kinematics[-1].bias)
        else:
            self.head_iu_kinematics = None

        # 6. Cabeza Auxiliar de Clasificación de Dummies (1 logit)
        self.head_dummy = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

        # 7. FiLM Modulation para condicionamiento explícito de Dummies
        self.film_gamma = nn.Linear(1, feature_dim)
        self.film_beta = nn.Linear(1, feature_dim)
        if TORCH_AVAILABLE:
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight)
            nn.init.zeros_(self.film_beta.bias)
            nn.init.zeros_(self.head_hinges[-1].weight)
            nn.init.zeros_(self.head_hinges[-1].bias)

            if not self.use_heatmap_kabsch:
                if rotation_mode == 'ortho6d':
                    nn.init.zeros_(self.head_rotation[-1].weight)
                    self.head_rotation[-1].bias.data = torch.tensor(
                        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32
                    )
                nn.init.zeros_(self.head_translation[-1].weight)
                self.head_translation[-1].bias.data = torch.tensor(
                    [0.0, -5.0, -188.0], dtype=torch.float32
                ) / 20.0

        if GEOMSTATS_AVAILABLE:
            self.SO3 = SpecialOrthogonal(n=3, point_type="matrix")

    def _solve_weighted_kabsch_se3(self, pred_kps_mm):
        """
        Resuelve en forma cerrada y diferenciable (float32) la rotación R_kabsch in SO(3)
        y el centroide intracavitario ponderado `p_bar` a partir de los K puntos clave 3D.
        """
        orig_dtype = pred_kps_mm.dtype
        with torch.amp.autocast("cuda", enabled=False):
            p = pred_kps_mm.float()
            q = self.canonical_kps_rel_pivot.float()
            w = self.kabsch_weights.float()
            w = w / w.sum()

            q_bar = (w.unsqueeze(-1) * q).sum(dim=0)               # (3,)
            p_bar = (w.view(1, -1, 1) * p).sum(dim=1)              # (B, 3)
            q_c = q - q_bar.unsqueeze(0)                           # (K, 3)
            p_c = p - p_bar.unsqueeze(1)                           # (B, K, 3)

            # H_b = sum_k w_k * p_c[b, k] @ q_c[k]^T  => polar(H_b) = R_SO3
            H = torch.einsum("k,bki,kj->bij", w, p_c, q_c)         # (B, 3, 3)
            prior_scales = torch.diag(torch.tensor([1.00, 1.03, 1.07], device=p.device, dtype=torch.float32))
            H_prior = torch.matmul(self.R_fallback.float(), prior_scales).unsqueeze(0)
            H_reg = H + 1.0 * H_prior

            U, _, Vh = torch.linalg.svd(H_reg)
            V = Vh.transpose(-2, -1)
            Ut = U.transpose(-2, -1)
            det = torch.linalg.det(torch.bmm(U, Vh))
            sign = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
            B = p.shape[0]
            D_mat = torch.eye(3, device=p.device, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
            D_mat[:, 2, 2] = sign
            R_kabsch = torch.bmm(torch.bmm(U, D_mat), Vh)

            # Residuos geométricos invariantes a SE(3) en el marco local de SpT
            p_c_local = torch.bmm(p_c, R_kabsch)                   # R^T @ p_c[b, k] -> (B, K, 3)
            local_res = (p_c_local - q_c.unsqueeze(0)).reshape(B, -1)

        return (
            R_kabsch.to(dtype=orig_dtype),
            p_bar.to(dtype=orig_dtype),
            q_bar.to(dtype=orig_dtype),
            local_res.to(dtype=orig_dtype),
        )

    def forward(self, x, image_extent_mm=None, has_dummies=None):
        """
        x: Tensor de entrada (B, C_in, H, W, D)
        image_extent_mm: Tensor opcional de dimensiones físicas en mm (B, 3)
        has_dummies: Tensor opcional con indicador binario de dummies (B, 1) o (B,)
        """
        B, _, H, W, D = x.shape
        extra_outputs = {}

        if self.use_heatmap_kabsch:
            hm_logits, feat_map, _ = self.backbone(x)
            _, K, Hh, Wh, Dh = hm_logits.shape
            tau = torch.exp(self.log_dsnt_temp).clamp(0.5, 10.0)
            flat_scaled = (hm_logits.float() * tau.float()).flatten(2)
            log_prob = F.log_softmax(flat_scaled, dim=-1).view(B, K, Hh, Wh, Dh)
            prob = torch.exp(log_prob)

            # Escala física exacta (mm) de cada celda del volumen submuestreado por factor 2
            sx = float(H) / float(Hh) * self.target_spacing[0]
            sy = float(W) / float(Wh) * self.target_spacing[1]
            sz = float(D) / float(Dh) * self.target_spacing[2]
            gx = (torch.arange(Hh, device=x.device, dtype=torch.float32) - (Hh - 1.0) * 0.5) * sx
            gy = (torch.arange(Wh, device=x.device, dtype=torch.float32) - (Wh - 1.0) * 0.5) * sy
            gz = (torch.arange(Dh, device=x.device, dtype=torch.float32) - (Dh - 1.0) * 0.5) * sz

            px = (prob.sum(dim=(3, 4)) * gx.view(1, 1, -1)).sum(dim=-1)
            py = (prob.sum(dim=(2, 4)) * gy.view(1, 1, -1)).sum(dim=-1)
            pz = (prob.sum(dim=(2, 3)) * gz.view(1, 1, -1)).sum(dim=-1)
            pred_kps_mm = torch.stack([px, py, pz], dim=-1)  # float32 (B, K, 3)

            # Centroide intracavitario ponderado (90% ovoides + tallos, 10% base/medio IU)
            w = (self.kabsch_weights.float() / self.kabsch_weights.float().sum())
            q_rel = self.canonical_kps_rel_pivot.float()
            q_bar = (w.unsqueeze(-1) * q_rel).sum(dim=0)          # (3,)
            p_bar = (w.view(1, -1, 1) * pred_kps_mm).sum(dim=1)   # (B, 3)
            q_c = q_rel - q_bar.unsqueeze(0)                      # (K, 3)
            p_c = pred_kps_mm - p_bar.unsqueeze(1)                # (B, K, 3)
            p_c_norm = (p_c.detach() / 30.0).reshape(B, -1).to(dtype=feat_map.dtype)

            # Pooling de atención sobre características locales en cada punto clave (invariante a traslación)
            kp_pooled = torch.einsum("bkhwd,bchwd->bkc", prob.detach().to(dtype=feat_map.dtype), feat_map).reshape(B, -1)
            feat = self.local_feat_proj(torch.cat([kp_pooled, p_c_norm], dim=-1))

            pred_dummy_logit = self.head_dummy(feat)
            pred_has_dummies = torch.sigmoid(pred_dummy_logit)
            if has_dummies is not None:
                dummy_cond = has_dummies.view(-1, 1).to(device=feat.device, dtype=feat.dtype)
            else:
                dummy_cond = pred_has_dummies

            gamma = self.film_gamma(dummy_cond)
            beta = self.film_beta(dummy_cond)
            feat_mod = feat * (1.0 + gamma) + beta

            # Orientación analítica Kabsch SVD sobre los 6 puntos clave predichos (ponderación uniforme)
            # Mantiene head_rot6d_delta solo para compatibilidad de state_dict y diagnóstico
            rot6d_delta = self.head_rot6d_delta(torch.cat([feat_mod, p_c_norm], dim=-1)).float()
            raw_rot6d = self.R_fallback_6d.float().unsqueeze(0) + 0.5 * rot6d_delta
            R_rot6d = rotation_6d_to_matrix(raw_rot6d)
            R_kabsch = kabsch_align_so3(
                q_rel,
                pred_kps_mm.float().detach(),
                weights=None,
                fallback_R=self.R_fallback,
            )
            R_SO3 = R_kabsch
            rotvec = raw_rot6d[:, :3]

            # Residuos geométricos en el marco local de SpT para la cabeza IU
            p_c_local = torch.bmm(p_c.float(), R_SO3)             # (B, K, 3)
            local_res = (p_c_local - q_c.unsqueeze(0)).reshape(B, -1)

            # Traslación analítica del pivote coherente con Kabsch uniforme (sin sesgo de brazo de palanca)
            # Desacopla los heatmaps 3D de L_trans exterior (Z=-188 mm) usando detach()
            q_bar_u = q_rel.mean(dim=0)                                    # (3,)
            p_bar_u = pred_kps_mm.float().mean(dim=1).detach()             # (B, 3)
            delta_p_local = torch.tanh(self.head_centroid_residual(feat_mod).float()) * 3.0
            p_bar_anchor = p_bar_u + torch.bmm(R_SO3, delta_p_local.unsqueeze(-1)).squeeze(-1)

            trans_mm = p_bar_anchor - torch.bmm(
                R_SO3, q_bar_u.view(1, 3, 1).expand(B, -1, -1)
            ).squeeze(-1)
            trans_norm = trans_mm / 100.0

            pred_kps_mm = pred_kps_mm.to(dtype=R_SO3.dtype)
            extra_outputs = {
                "pred_keypoints_mm": pred_kps_mm,
                "pred_keypoint_log_probs": log_prob,
                "canonical_kps_rel_pivot_mm": self.canonical_kps_rel_pivot,
                "heatmap_grid_x_mm": gx,
                "heatmap_grid_y_mm": gy,
                "heatmap_grid_z_mm": gz,
                "R_kabsch": R_kabsch,
                "R_rot6d_delta": R_rot6d,
            }
        else:
            if self.use_spatial_att:
                feat_map = self.backbone(x)
                feat, centroid = self.spatial_att(feat_map)
            else:
                feat = self.backbone(x)
                centroid = None

            pred_dummy_logit = self.head_dummy(feat)
            pred_has_dummies = torch.sigmoid(pred_dummy_logit)
            if has_dummies is not None:
                dummy_cond = has_dummies.view(-1, 1).to(device=feat.device, dtype=feat.dtype)
            else:
                dummy_cond = pred_has_dummies

            gamma = self.film_gamma(dummy_cond)
            beta = self.film_beta(dummy_cond)
            feat_mod = feat * (1.0 + gamma) + beta
            feat_combined = torch.cat([feat_mod, centroid], dim=-1) if self.use_spatial_att else feat_mod

            raw_rot = self.head_rotation(feat_combined)
            if self.rotation_mode == "ortho6d":
                R_SO3 = rotation_6d_to_matrix(raw_rot)
                rotvec = raw_rot[:, :3]
            else:
                rotvec = raw_rot
                R_SO3 = self.SO3.exp_from_identity(rotvec) if GEOMSTATS_AVAILABLE else so3_exponential_map(rotvec)

            trans_mm = self.head_translation(feat_combined) * 20.0
            trans_norm = trans_mm / 100.0

        # 3. Bisagras y puntas moduladas
        hinge_angles_rad = self.head_hinges(feat_mod)
        tip_shifts = self.head_tips(feat_mod)

        out = {
            "rotvec_so3": rotvec,
            "R_SO3": R_SO3,
            "trans_norm": trans_norm,
            "trans_mm": trans_mm,
            "hinge_angles_rad": hinge_angles_rad,
            "tip_shifts": tip_shifts,
            "pred_dummy_logit": pred_dummy_logit,
            "pred_has_dummies": pred_has_dummies,
        }
        out.update(extra_outputs)
        if self.head_iu_kinematics is not None:
            iu_feat = feat_mod.detach() if self.detach_iu_head else feat_mod
            if self.use_heatmap_kabsch:
                lr_feat = (local_res.detach() if self.detach_iu_head else local_res).to(dtype=iu_feat.dtype)
                iu_feat = torch.cat([iu_feat, lr_feat], dim=-1)
            raw_iu = self.head_iu_kinematics(iu_feat)
            iu_slide_mm = raw_iu[:, 0] * 15.0
            iu_roll_rad = raw_iu[:, 1] * (math.pi / 4.0)
            iu_pitch_delta_rad = torch.tanh(raw_iu[:, 2]) * self.max_iu_pitch_delta_rad
            rad_to_deg = 180.0 / math.pi
            out.update({
                "iu_slide_mm": iu_slide_mm,
                "iu_roll_rad": iu_roll_rad,
                "iu_pitch_delta_rad": iu_pitch_delta_rad,
                "iu_kinematics_rad": torch.stack([iu_slide_mm, iu_roll_rad, iu_pitch_delta_rad], dim=-1),
                "iu_kinematics_mm_deg": torch.stack(
                    [iu_slide_mm, iu_roll_rad * rad_to_deg, iu_pitch_delta_rad * rad_to_deg],
                    dim=-1,
                ),
            })
        return out

    @staticmethod
    def _rot_y_batch(theta):
        """Matriz de rotación batcheada (B, 3, 3) alrededor del eje +Y (bisagras ovoides)."""
        c = torch.cos(theta)
        s = torch.sin(theta)
        z = torch.zeros_like(c)
        o = torch.ones_like(c)
        return torch.stack([
            torch.stack([c, z, s], dim=-1),
            torch.stack([z, o, z], dim=-1),
            torch.stack([-s, z, c], dim=-1),
        ], dim=-2)

    @staticmethod
    def _rot_z_batch(theta):
        """Matriz de rotación batcheada (B, 3, 3) alrededor del eje +Z (pinza sagital IUBRAKES)."""
        c = torch.cos(theta)
        s = torch.sin(theta)
        z = torch.zeros_like(c)
        o = torch.ones_like(c)
        return torch.stack([
            torch.stack([c, -s, z], dim=-1),
            torch.stack([s, c, z], dim=-1),
            torch.stack([z, z, o], dim=-1),
        ], dim=-2)

    def decode_forward_kinematics(
        self,
        R_SO3,
        trans_mm,
        hinge_angles_rad,
        canonical_landmarks_dict,
        iu_kinematics=None,
    ):
        """
        Decodificador Cinemático Diferenciable:
        A partir de la pose del soporte, los ángulos de apertura de bisagras de los ovoides
        y (opcionalmente) la cinemática restringida IU `(slide_mm, roll_rad, pitch_delta_rad)`,
        calcula las posiciones 3D en el marco de imagen de los puntos clave del aplicador:
        - Pivote anatómico (`pivot`)
        - Puntas de ambos ovoides rotadas sobre `OVOID1FIX`/`OVOID2FIX` (`ovoid1_tip`, `ovoid2_tip`)
        - Punta de la sonda IU acoplada a `IUBRAKES`/`IUFIX` (`iu_tip`)
        """
        B = R_SO3.shape[0]
        device = R_SO3.device
        dtype = R_SO3.dtype

        p_pivot = trans_mm  # (B, 3)

        # Bisagras de ovoides sobre sus ejes físicos (+Y en el marco del soporte)
        theta1 = hinge_angles_rad[:, 0]
        theta2 = hinge_angles_rad[:, 1]
        ov1_hinge = torch.tensor([0.0, 11.75, 0.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
        ov2_hinge = torch.tensor([0.0, 16.25, 0.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
        ov1_nom = torch.tensor([0.0, 15.0, 30.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
        ov2_nom = torch.tensor([0.0, -15.0, 30.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)

        ov1_local = ov1_hinge + torch.bmm(self._rot_y_batch(theta1), (ov1_nom - ov1_hinge).unsqueeze(-1)).squeeze(-1)
        ov2_local = ov2_hinge + torch.bmm(self._rot_y_batch(theta2), (ov2_nom - ov2_hinge).unsqueeze(-1)).squeeze(-1)

        # Sonda intrauterina: cinemática cilíndrica en IUFIX + pitch sagital en IUBRAKES (si se provee)
        iu_nom = torch.tensor([0.0, 0.0, 50.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
        if iu_kinematics is not None:
            iu_kin = iu_kinematics.to(device=device, dtype=dtype)
            slide_mm = iu_kin[:, 0]
            roll_rad = iu_kin[:, 1]
            pitch_delta_rad = iu_kin[:, 2]
            iubrakes_center = torch.tensor([0.0, -2.25, 0.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
            iu_fix_y = 0.0
            if isinstance(canonical_landmarks_dict, dict) and "iu_fix_y_mm" in canonical_landmarks_dict:
                iu_fix_y = float(canonical_landmarks_dict["iu_fix_y_mm"])
            iu_axis_origin = torch.tensor([0.0, iu_fix_y, 0.0], device=device, dtype=dtype).unsqueeze(0).expand(B, -1)

            # Desplazamiento longitudinal a lo largo del eje del vástago (+Z en marco local) y giro axial
            rel_fix = iu_nom - iu_axis_origin
            rot_roll = self._rot_z_batch(roll_rad)
            iu_after_fix = iu_axis_origin + torch.bmm(rot_roll, rel_fix.unsqueeze(-1)).squeeze(-1)
            iu_after_fix = iu_after_fix + torch.stack(
                [torch.zeros_like(slide_mm), torch.zeros_like(slide_mm), slide_mm], dim=-1
            )
            # Inclinación sagital en IUBRAKES (axisDirection = [0, 0, -1] => Rz(-pitch_delta))
            iu_local = iubrakes_center + torch.bmm(
                self._rot_z_batch(-pitch_delta_rad), (iu_after_fix - iubrakes_center).unsqueeze(-1)
            ).squeeze(-1)
        else:
            iu_local = iu_nom

        # Rotar con R_SO3 y traslación
        p_ov1 = torch.bmm(R_SO3, ov1_local.unsqueeze(-1)).squeeze(-1) + p_pivot
        p_ov2 = torch.bmm(R_SO3, ov2_local.unsqueeze(-1)).squeeze(-1) + p_pivot
        p_iu = torch.bmm(R_SO3, iu_local.unsqueeze(-1)).squeeze(-1) + p_pivot

        return {
            "pivot": p_pivot,
            "ovoid1_tip": p_ov1,
            "ovoid2_tip": p_ov2,
            "iu_tip": p_iu
        }
