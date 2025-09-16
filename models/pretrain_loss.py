import torch
from torch import nn
from torch.nn import functional as F


class PretrainLoss(nn.Module):

    def __init__(self, num_patch, eps: float = 1.0, threshold=0.5) -> None:
        super().__init__()
        self.eps = eps
        self.num_patch = num_patch
        self.threshold = threshold

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        logits = gt["pred_logits"]
        logits = F.softmax(logits, dim=-1)[:, :, 1]
        indices = logits > self.threshold
        labels = indices.sum(1).reshape(-1, self.num_patch)
        pred = pred.squeeze()
        bs, h, w = pred.shape
        pred = pred.reshape(bs // self.num_patch, self.num_patch, h, w)
        pred = pred.flatten(2).sum(2)
        return (torch.pow(labels - pred, 2) / (labels + self.eps)).sum(1).mean()

