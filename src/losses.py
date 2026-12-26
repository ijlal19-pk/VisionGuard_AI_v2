import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, cls_weight=1.0, seg_weight=1.0, label_smoothing=0.05):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.cls_weight = cls_weight
        self.seg_weight = seg_weight

    def forward(self, pred_cls, target_cls, pred_seg, target_seg, has_mask):
        loss_cls = self.ce(pred_cls, target_cls)
        # Compute Dice + BCE strictly over samples that include ground-truth masks.
        mask_idx = has_mask.nonzero(as_tuple=True)[0]
        if mask_idx.numel() > 0:
            ps = pred_seg[mask_idx]
            ts = target_seg[mask_idx]
            loss_seg = self.dice(ps, ts) + self.bce(ps, ts)
        else:
            loss_seg = pred_cls.new_tensor(0.0)
        total = self.cls_weight * loss_cls + self.seg_weight * loss_seg
        return total, loss_cls, loss_seg


class DistillationLoss(nn.Module):
    def __init__(self, temp=4.0, kd_cls_weight=0.5, kd_seg_weight=0.5, label_smoothing=0.05):
        super().__init__()
        self.temp = temp
        self.kd_cls_weight = kd_cls_weight
        self.kd_seg_weight = kd_seg_weight
        self.gt_loss = MultiTaskLoss(cls_weight=1.0, seg_weight=1.0, label_smoothing=label_smoothing)
        self.dice = DiceLoss()

    def forward(self, s_cls, s_seg, t_cls, t_seg, target_cls, target_seg, has_mask):
        loss_gt, loss_cls, loss_seg = self.gt_loss(s_cls, target_cls, s_seg, target_seg, has_mask)
        t_prob = F.softmax(t_cls / self.temp, dim=1)
        s_log_prob = F.log_softmax(s_cls / self.temp, dim=1)
        # Multiply KL divergence by T^2 so soft-target gradient magnitudes remain temperature-invariant.
        loss_kd_cls = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (self.temp ** 2)

        mask_idx = has_mask.nonzero(as_tuple=True)[0]
        if mask_idx.numel() > 0:
            loss_kd_seg = self.dice(s_seg[mask_idx], torch.sigmoid(t_seg[mask_idx]))
        else:
            loss_kd_seg = s_cls.new_tensor(0.0)

        total = loss_gt + self.kd_cls_weight * loss_kd_cls + self.kd_seg_weight * loss_kd_seg
        return total, loss_cls, loss_seg, loss_kd_cls, loss_kd_seg
