import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _ensure_sam2_path():
    env_p = os.environ.get("SAM2_REPO_PATH", "")
    candidates = [p for p in (env_p, "./third_party/sam2", "../sam2", "/content/refs/sam2") if p]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


BACKBONE_SPECS = {
    "sam2_b+": {
        "cfg": "configs/sam2/sam2_hiera_b+.yaml",
        "filename": "sam2_hiera_base_plus.pt",
        "channels": (112, 224, 448, 896),
    },
    "sam2_l": {
        "cfg": "configs/sam2/sam2_hiera_l.yaml",
        "filename": "sam2_hiera_large.pt",
        "channels": (144, 288, 576, 1152),
    },
    "sam2.1_b+": {
        "cfg": "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "filename": "sam2.1_hiera_base_plus.pt",
        "channels": (112, 224, 448, 896),
    },
    "sam2.1_l": {
        "cfg": "configs/sam2.1/sam2.1_hiera_l.yaml",
        "filename": "sam2.1_hiera_large.pt",
        "channels": (144, 288, 576, 1152),
    },
}


def resolve_backbone_ckpt(backbone: str, checkpoint_path: str = None, weights_root: str = None) -> str:
    if checkpoint_path and os.path.exists(checkpoint_path):
        return checkpoint_path
    fname = BACKBONE_SPECS[backbone]["filename"]
    roots = [
        weights_root,
        os.environ.get("RGSF_WEIGHTS_ROOT"),
        "./weights",
        "/content/weights",
    ]
    for r in roots:
        if r:
            cand = os.path.join(r, fname)
            if os.path.exists(cand):
                return cand
    return os.path.join(weights_root or "./weights", fname)


class StaticAdapterBlock(nn.Module):
    """Frame-independent bottleneck MLP adapter."""

    def __init__(self, blk: nn.Module, rank: int = 32, use_checkpoint: bool = False):
        super().__init__()
        self.block = blk
        self.use_checkpoint = use_checkpoint
        dim = blk.attn.qkv.in_features
        self.down = nn.Linear(dim, rank)
        self.act = nn.GELU()
        self.up = nn.Linear(rank, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.up(self.act(self.down(x)))
        if self.use_checkpoint and self.training:
            return checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


class MSTAAdapterBlock(nn.Module):
    """Multi-Scale Spatio-Temporal Adapter (MSTA) wrapping a frozen Hiera block.

    Input x has NHWC shape (B*T, H, W, C).
    Applies bottleneck down-projection -> parallel 3D DWConv (d_t=1 and d_t=2) ->
    zero-initialized up-projection before the frozen Hiera block.
    """

    def __init__(
        self,
        blk: nn.Module,
        state_ref: dict,
        rank: int = 32,
        dual_dilation: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.block = blk
        self.state_ref = state_ref
        self.dual_dilation = dual_dilation
        self.use_checkpoint = use_checkpoint
        dim = blk.attn.qkv.in_features

        self.down = nn.Linear(dim, rank)
        self.act = nn.GELU()
        self.dwconv_d1 = nn.Conv3d(
            rank,
            rank,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1),
            dilation=(1, 1, 1),
            groups=rank,
            padding_mode="replicate",
        )
        if dual_dilation:
            self.dwconv_d2 = nn.Conv3d(
                rank,
                rank,
                kernel_size=(3, 3, 3),
                padding=(2, 1, 1),
                dilation=(2, 1, 1),
                groups=rank,
                padding_mode="replicate",
            )
        self.up = nn.Linear(rank, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bt, h, w, c = x.shape
        t = self.state_ref["T"]
        b = bt // t

        z = self.act(self.down(x))
        z_5d = z.view(b, t, h, w, -1).permute(0, 4, 1, 2, 3).contiguous()
        if t > 1:
            if self.dual_dilation:
                z_st = z_5d + 0.5 * (self.dwconv_d1(z_5d) + self.dwconv_d2(z_5d))
            else:
                z_st = z_5d + self.dwconv_d1(z_5d)
        else:
            z_st = z_5d
        z_out = z_st.permute(0, 2, 3, 4, 1).contiguous().view(bt, h, w, -1)
        x_hat = x + self.up(self.act(z_out))

        if self.use_checkpoint and self.training:
            return checkpoint(self.block, x_hat, use_reentrant=False)
        return self.block(x_hat)


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class RFB(nn.Module):
    """Multi-scale Receptive Field Block projecting stage features to unified channels."""

    def __init__(self, in_channel: int, out_channel: int = 64):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.branch0 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, (1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, (3, 1), padding=(1, 0)),
            nn.Conv2d(out_channel, out_channel, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, (1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, (5, 1), padding=(2, 0)),
            nn.Conv2d(out_channel, out_channel, 3, padding=5, dilation=5, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, (1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, (7, 1), padding=(3, 0)),
            nn.Conv2d(out_channel, out_channel, 3, padding=7, dilation=7, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.conv_cat = nn.Sequential(
            nn.Conv2d(4 * out_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.conv_res = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.drop = nn.Dropout2d(0.15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cat = self.conv_cat(
            torch.cat([self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)
        )
        return self.drop(self.relu(x_cat + self.conv_res(x)))


class CoarseTemporalAttention(nn.Module):
    """Lightweight cross-frame spatio-temporal self-attention on coarse semantic scales."""

    def __init__(self, channels: int, num_heads: int = 4, max_frames: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.t_pos = nn.Parameter(torch.zeros(1, max_frames, channels, 1, 1))
        nn.init.trunc_normal_(self.t_pos, std=0.02)
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x_seq.shape
        if t <= self.t_pos.shape[1]:
            x_seq = x_seq + self.t_pos[:, :t]
        n = t * h * w
        tokens = x_seq.permute(0, 1, 3, 4, 2).reshape(b, n, c)
        normed = self.norm(tokens)
        qkv = self.qkv(normed).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        out = self.proj(out)
        return out.reshape(b, t, h, w, c).permute(0, 1, 4, 2, 3).contiguous()


class MRGAModule(nn.Module):
    """Motion-Reliability Gated Aggregation (MRGA)."""

    def __init__(
        self,
        channels: int = 64,
        mode: str = "mrga_v2",
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.mode = mode
        self.use_cross_attn = use_cross_attn and (mode == "mrga_v2")

        if mode == "none":
            return

        if mode == "diff_add":
            self.mot_enc = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            self.psi_out = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            return

        in_diff_ch = channels if mode == "mrga_d1" else channels * 2
        self.psi_mot = nn.Sequential(
            nn.Conv2d(in_diff_ch, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.chan_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 2, channels),
        )
        self.spat_conv = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        nn.init.constant_(self.chan_mlp[-1].bias, -1.0)
        nn.init.constant_(self.spat_conv.bias, -1.0)

        self.temporal_dwconv = nn.Conv3d(
            channels,
            channels,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1),
            groups=channels,
            padding_mode="replicate",
        )
        if self.use_cross_attn:
            self.cross_attn = CoarseTemporalAttention(channels, num_heads=4)

        self.psi_out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.10),
        )

    def forward(self, f_seq: torch.Tensor, return_aux: bool = False):
        if self.mode == "none" or f_seq.shape[1] == 1:
            return (f_seq, {}) if return_aux else f_seq

        b, t, c, h, w = f_seq.shape
        f_prev = torch.cat([f_seq[:, :1], f_seq[:, :-1]], dim=1)
        f_next = torch.cat([f_seq[:, 1:], f_seq[:, -1:]], dim=1)

        d1 = 0.5 * (torch.abs(f_seq - f_prev) + torch.abs(f_next - f_seq))
        d2 = torch.abs(f_next - 2.0 * f_seq + f_prev)

        if self.mode == "diff_add":
            mot = self.mot_enc(d1.reshape(b * t, c, h, w)).reshape(b, t, c, h, w)
            out = self.psi_out((f_seq + mot).reshape(b * t, c, h, w)).reshape(b, t, c, h, w)
            aux = {"raw_diff": d1.mean(dim=2, keepdim=True)} if return_aux else {}
            return (out, aux) if return_aux else out

        if self.mode == "mrga_d1":
            diff_in = d1.reshape(b * t, c, h, w)
        else:
            diff_in = torch.cat([d1, d2], dim=2).reshape(b * t, 2 * c, h, w)

        m = self.psi_mot(diff_in)

        m_fp32 = m.float()
        mu = m_fp32.mean(dim=(2, 3))
        var = ((m_fp32 - mu[:, :, None, None]) ** 2).mean(dim=(2, 3))
        sigma = torch.sqrt(var + 1e-6)
        stats = torch.cat([mu, sigma], dim=1).to(m.dtype)

        g_chan = torch.sigmoid(self.chan_mlp(stats)).unsqueeze(-1).unsqueeze(-1)
        g_spat = torch.sigmoid(self.spat_conv(m))

        f_5d = f_seq.permute(0, 2, 1, 3, 4).contiguous()
        t_agg = self.temporal_dwconv(f_5d).permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, h, w)

        motion_term = m + t_agg
        if self.use_cross_attn:
            ca = self.cross_attn(f_seq).reshape(b * t, c, h, w)
            motion_term = motion_term + ca

        f_flat = f_seq.reshape(b * t, c, h, w)
        gated = f_flat + (g_chan * g_spat) * motion_term
        out = self.psi_out(gated).reshape(b, t, c, h, w)

        aux = {}
        if return_aux:
            aux = {
                "raw_diff": d1.mean(dim=2, keepdim=True).detach(),
                "d2_diff": d2.mean(dim=2, keepdim=True).detach(),
                "g_spat": g_spat.reshape(b, t, 1, h, w).detach(),
                "g_chan": g_chan.reshape(b, t, c, 1, 1).detach(),
            }
        return (out, aux) if return_aux else out


def haar_dwt_2d(x: torch.Tensor):
    """Zero-parameter orthogonal 2D Haar Discrete Wavelet Transform."""
    if x.shape[2] % 2 != 0 or x.shape[3] % 2 != 0:
        x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 + x01 - x10 - x11) * 0.5
    hl = (x00 - x01 + x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5
    return ll, lh, hl, hh


def haar_idwt_2d(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Zero-parameter orthogonal 2D Haar Inverse Discrete Wavelet Transform."""
    n, c, h, w = ll.shape
    out = ll.new_empty((n, c, h * 2, w * 2))
    out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[:, :, 0::2, 1::2] = (ll + lh - hl - hh) * 0.5
    out[:, :, 1::2, 0::2] = (ll - lh + hl - hh) * 0.5
    out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return out


class WHBDModule(nn.Module):
    """Wavelet High-Frequency Boundary Decoder (WHBD) refinement block."""

    def __init__(self, channels: int = 64, mode: str = "whbd_idwt"):
        super().__init__()
        self.mode = mode
        self.channels = channels
        self.psi_lf = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        if mode == "whbd_idwt":
            self.psi_hf = nn.Sequential(
                nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3, bias=False),
                nn.BatchNorm2d(3 * channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(3 * channels, 3 * channels, 1, bias=False),
                nn.BatchNorm2d(3 * channels),
            )
            self.post = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.psi_hf = nn.Sequential(
                nn.Conv2d(3 * channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            self.psi_fuse = nn.Sequential(
                nn.Conv2d(2 * channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

    def forward(self, feat: torch.Tensor, coarse_logits: torch.Tensor, return_aux: bool = False):
        ll, lh, hl, hh = haar_dwt_2d(feat)
        p = torch.sigmoid(coarse_logits)
        if p.shape[-2:] != ll.shape[-2:]:
            p = F.interpolate(p, size=ll.shape[-2:], mode="bilinear", align_corners=False)

        u = 4.0 * p * (1.0 - p)
        hf_in = torch.cat([lh, hl, hh], dim=1)

        if self.mode == "whbd_no_u":
            f_hf = self.psi_hf(hf_in)
            f_lf = self.psi_lf(ll)
            fused = self.psi_fuse(torch.cat([f_lf, f_hf], dim=1))
            up = F.interpolate(fused, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            out = feat + up
        elif self.mode == "whbd_idwt":
            f_lf = self.psi_lf(ll) * (0.5 + p)
            f_hf3 = self.psi_hf(hf_in) * (0.5 + u)
            lh_e, hl_e, hh_e = torch.chunk(f_hf3, 3, dim=1)
            recon = haar_idwt_2d(f_lf, lh_e, hl_e, hh_e)
            if recon.shape[-2:] != feat.shape[-2:]:
                recon = F.interpolate(recon, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            out = feat + self.post(recon)
            f_hf = f_hf3
        else:
            f_hf = self.psi_hf(hf_in) * (0.5 + u)
            f_lf = self.psi_lf(ll) * (0.5 + p)
            fused = self.psi_fuse(torch.cat([f_lf, f_hf], dim=1))
            up = F.interpolate(fused, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            out = feat + up

        aux = {}
        if return_aux:
            aux = {
                "uncertainty": u.detach(),
                "hf_energy": torch.abs(f_hf).mean(dim=1, keepdim=True).detach(),
            }
        return (out, aux) if return_aux else out


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch, in_ch // 2)

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x_deep, size=x_skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x_skip, x_up], dim=1))


class RGSFNet(nn.Module):
    """RGSF-Net++: Reliability-Gated Spatio-Temporal Adaptation and Orthogonal Wavelet
    Boundary Decoding with SAM 2.1 for Video Camouflaged Object Detection.
    """

    def __init__(
        self,
        backbone: str = "sam2.1_l",
        checkpoint_path: str = None,
        weights_root: str = None,
        adapter_type: str = "msta",
        adapter_rank: int = 48,
        motion_type: str = "mrga_v2",
        decoder_type: str = "whbd_idwt",
        mid_channels: int = 96,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        _ensure_sam2_path()
        from sam2.build_sam import build_sam2

        spec = BACKBONE_SPECS[backbone]
        ckpt = resolve_backbone_ckpt(backbone, checkpoint_path=checkpoint_path, weights_root=weights_root)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"SAM2 backbone checkpoint not found at '{ckpt}'. "
                f"Run 'bash scripts/download_weights.sh' or pass --weights_root /path/to/weights."
            )
        sam2_model = build_sam2(spec["cfg"], ckpt, device="cpu")
        self.encoder = sam2_model.image_encoder.trunk
        del sam2_model

        for p in self.encoder.parameters():
            p.requires_grad = False

        self._state_ref = {"T": 1}
        wrapped = []
        for blk in self.encoder.blocks:
            if adapter_type == "static":
                wrapped.append(StaticAdapterBlock(blk, rank=adapter_rank, use_checkpoint=grad_checkpoint))
            elif adapter_type == "msta_d1":
                wrapped.append(
                    MSTAAdapterBlock(
                        blk, self._state_ref, rank=adapter_rank, dual_dilation=False, use_checkpoint=grad_checkpoint
                    )
                )
            elif adapter_type == "msta":
                wrapped.append(
                    MSTAAdapterBlock(
                        blk, self._state_ref, rank=adapter_rank, dual_dilation=True, use_checkpoint=grad_checkpoint
                    )
                )
            else:
                raise ValueError(f"Unknown adapter_type: {adapter_type}")
        self.encoder.blocks = nn.Sequential(*wrapped)

        c1, c2, c3, c4 = spec["channels"]
        self.mid_channels = mid_channels
        self.decoder_type = decoder_type
        self.motion_type = motion_type

        self.rfb1 = RFB(c1, mid_channels)
        self.rfb2 = RFB(c2, mid_channels)
        self.rfb3 = RFB(c3, mid_channels)
        self.rfb4 = RFB(c4, mid_channels)

        self.mrga1 = MRGAModule(mid_channels, mode=motion_type, use_cross_attn=False)
        self.mrga2 = MRGAModule(mid_channels, mode=motion_type, use_cross_attn=False)
        self.mrga3 = MRGAModule(mid_channels, mode=motion_type, use_cross_attn=(motion_type == "mrga_v2"))
        self.mrga4 = MRGAModule(mid_channels, mode=motion_type, use_cross_attn=(motion_type == "mrga_v2"))

        self.up3 = UpBlock(mid_channels * 2, mid_channels)
        self.up2 = UpBlock(mid_channels * 2, mid_channels)
        self.up1 = UpBlock(mid_channels * 2, mid_channels)

        if decoder_type != "unet":
            self.whbd2 = WHBDModule(mid_channels, mode=decoder_type)
            self.whbd1 = WHBDModule(mid_channels, mode=decoder_type)
        else:
            self.whbd2 = None
            self.whbd1 = None

        self.head3 = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.head2 = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.head1 = nn.Conv2d(mid_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        squeezed = False
        if x.ndim == 4:
            x = x.unsqueeze(1)
            squeezed = True

        b, t, _, h, w = x.shape
        self._state_ref["T"] = t
        x_flat = x.reshape(b * t, 3, h, w)

        e1, e2, e3, e4 = self.encoder(x_flat)

        f1 = self.rfb1(e1).reshape(b, t, self.mid_channels, *e1.shape[-2:])
        f2 = self.rfb2(e2).reshape(b, t, self.mid_channels, *e2.shape[-2:])
        f3 = self.rfb3(e3).reshape(b, t, self.mid_channels, *e3.shape[-2:])
        f4 = self.rfb4(e4).reshape(b, t, self.mid_channels, *e4.shape[-2:])

        aux = {}
        if return_aux:
            f1, aux["mrga1"] = self.mrga1(f1, return_aux=True)
            f2, aux["mrga2"] = self.mrga2(f2, return_aux=True)
            f3, aux["mrga3"] = self.mrga3(f3, return_aux=True)
            f4, aux["mrga4"] = self.mrga4(f4, return_aux=True)
        else:
            f1 = self.mrga1(f1)
            f2 = self.mrga2(f2)
            f3 = self.mrga3(f3)
            f4 = self.mrga4(f4)

        f1_flat = f1.reshape(b * t, self.mid_channels, *f1.shape[-2:])
        f2_flat = f2.reshape(b * t, self.mid_channels, *f2.shape[-2:])
        f3_flat = f3.reshape(b * t, self.mid_channels, *f3.shape[-2:])
        f4_flat = f4.reshape(b * t, self.mid_channels, *f4.shape[-2:])

        d3 = self.up3(f4_flat, f3_flat)
        s3_low = self.head3(d3)

        if self.whbd2 is not None:
            if return_aux:
                f2_enh, aux["whbd2"] = self.whbd2(f2_flat, s3_low, return_aux=True)
            else:
                f2_enh = self.whbd2(f2_flat, s3_low)
        else:
            f2_enh = f2_flat
        d2 = self.up2(d3, f2_enh)
        s2_low = self.head2(d2)

        if self.whbd1 is not None:
            if return_aux:
                f1_enh, aux["whbd1"] = self.whbd1(f1_flat, s2_low, return_aux=True)
            else:
                f1_enh = self.whbd1(f1_flat, s2_low)
        else:
            f1_enh = f1_flat
        d1 = self.up1(d2, f1_enh)
        s1_low = self.head1(d1)

        s1 = F.interpolate(s1_low, size=(h, w), mode="bilinear", align_corners=False).reshape(b, t, 1, h, w)
        s2 = F.interpolate(s2_low, size=(h, w), mode="bilinear", align_corners=False).reshape(b, t, 1, h, w)
        s3 = F.interpolate(s3_low, size=(h, w), mode="bilinear", align_corners=False).reshape(b, t, 1, h, w)

        if squeezed:
            s1, s2, s3 = s1.squeeze(1), s2.squeeze(1), s3.squeeze(1)

        if return_aux:
            return (s1, s2, s3), aux
        return (s1, s2, s3)

    def parameter_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "total_M": total / 1e6,
            "trainable_M": trainable / 1e6,
            "trainable_pct": 100.0 * trainable / max(total, 1),
        }


def build_rgsf_net(**kwargs) -> RGSFNet:
    return RGSFNet(**kwargs)
