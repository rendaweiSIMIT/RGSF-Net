import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def structure_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Boundary-weighted BCE + boundary-weighted IoU loss.

    Args:
        pred: logits of shape (N, 1, H, W)
        mask: ground-truth binary mask in [0, 1] of shape (N, 1, H, W)
    """
    pred = pred.float()
    mask = mask.float()
    weit = 1.0 + 5.0 * torch.abs(
        F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask
    )
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / (weit.sum(dim=(2, 3)) + 1e-6)

    prob = torch.sigmoid(pred)
    inter = ((prob * mask) * weit).sum(dim=(2, 3))
    union = ((prob + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


class SobelEdgeLoss(nn.Module):
    """Sobel gradient L1 boundary loss ||nabla(sigma(S)) - nabla(G)||_1."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _grad(self, x: torch.Tensor):
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return gx, gy

    def forward(self, pred_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(pred_logits.float())
        mask = mask.float()
        px, py = self._grad(prob)
        gx, gy = self._grad(mask)
        return (torch.abs(px - gx) + torch.abs(py - gy)).mean()


def ual_loss(pred_logits: torch.Tensor) -> torch.Tensor:
    """Uncertainty-Aware Loss: 1 - |2*p - 1|^2 = 4*p*(1-p)."""
    prob = torch.sigmoid(pred_logits.float())
    return (1.0 - torch.pow(2.0 * prob - 1.0, 2)).mean()


def temporal_consistency_loss(pred_logits_seq: torch.Tensor, mask_seq: torch.Tensor) -> torch.Tensor:
    """Supervises frame-to-frame temporal prediction gradient against ground-truth temporal gradient."""
    if pred_logits_seq.shape[1] < 2:
        return pred_logits_seq.new_tensor(0.0)
    prob = torch.sigmoid(pred_logits_seq.float())
    gt = mask_seq.float()
    dp = prob[:, 1:] - prob[:, :-1]
    dg = gt[:, 1:] - gt[:, :-1]
    return torch.sqrt(((dp - dg) ** 2).mean(dim=(2, 3, 4)) + 1e-6).mean()


class RGSFCompositeLoss(nn.Module):
    """Multi-scale composite supervision objective for RGSF-Net++."""

    def __init__(
        self,
        lambdas=(1.0, 0.5, 0.25),
        gamma_edge: float = 0.5,
        gamma_ual: float = 0.2,
        gamma_temp: float = 0.0,
        ual_ramp_ratio: float = 0.25,
    ):
        super().__init__()
        self.lambdas = lambdas
        self.gamma_edge = gamma_edge
        self.gamma_ual = gamma_ual
        self.gamma_temp = gamma_temp
        self.ual_ramp_ratio = ual_ramp_ratio
        self.sobel = SobelEdgeLoss()

    def _ual_weight(self, progress: float) -> float:
        if self.gamma_ual <= 0:
            return 0.0
        if self.ual_ramp_ratio <= 0 or progress >= self.ual_ramp_ratio:
            return self.gamma_ual
        ratio = max(0.0, min(1.0, progress / self.ual_ramp_ratio))
        return self.gamma_ual * 0.5 * (1.0 - math.cos(math.pi * ratio))

    def forward(self, preds: tuple, masks: torch.Tensor, progress: float = 1.0):
        b, t, c, h, w = masks.shape
        masks_flat = masks.reshape(b * t, c, h, w)
        s1_flat = preds[0].reshape(b * t, c, h, w)

        total = 0.0
        details = {}
        for k, (pred_k, lam) in enumerate(zip(preds, self.lambdas), start=1):
            pk_flat = pred_k.reshape(b * t, c, h, w)
            lk = structure_loss(pk_flat, masks_flat)
            total = total + lam * lk
            details[f"struct_{k}"] = float(lk.detach())

        if self.gamma_edge > 0:
            l_edge = self.sobel(s1_flat, masks_flat)
            total = total + self.gamma_edge * l_edge
            details["edge"] = float(l_edge.detach())

        w_ual = self._ual_weight(progress)
        if w_ual > 0:
            l_ual = ual_loss(s1_flat)
            total = total + w_ual * l_ual
            details["ual"] = float(l_ual.detach())

        if self.gamma_temp > 0 and t > 1:
            l_temp = temporal_consistency_loss(preds[0], masks)
            total = total + self.gamma_temp * l_temp
            details["temp"] = float(l_temp.detach())

        details["total"] = float(total.detach())
        return total, details
