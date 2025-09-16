import torch
from torch import nn
from torch.nn import functional as F
from .vmamba import build_vssm_model
from .LCAFPN import LCAFPN


class DenseHead(nn.Module):
    """Lightweight density/regression head.

    This head takes a single high-resolution feature map and predicts a
    1-channel map (e.g., density or score map). A simple two-layer conv stack
    is used to fuse channels and project to 1 channel, followed by upsampling
    to the desired output stride.

    Args:
        in_channels: Number of channels in the input feature map.
        scale: Spatial upsample factor applied at the end of the head.
    """

    def __init__(self, in_channels: int, scale: int) -> None:
        super().__init__()
        # Channel fusion and projection to 1 channel
        self.fusion_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
        )
        # Final upsample factor to match the expected output stride
        self.scale = scale

    def forward(self, feats) -> torch.Tensor:
        # Fuse channels then upsample to the target resolution
        feats = self.fusion_head(feats)
        return F.interpolate(feats, scale_factor=self.scale)


class VMambaCC(nn.Module):
    """VMambaCC model with VMamba backbone and LCA-FPN neck.

    Pipeline:
      1) Backbone extracts multi-scale feature pyramid.
      2) LCA-FPN (LCAFPN) fuses pyramid into a single high-resolution map.
      3) DenseHead produces the final 1-channel prediction, upsampled to output stride.

    This module is intentionally minimal to keep responsibilities clear:
    backbone (feature extraction), neck (multi-scale fusion), head (prediction).
    """

    def __init__(self, backbone, neck, head) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1) Extract multi-scale pyramid features from the backbone
        feats = self.backbone(x)
        # 2) Fuse features to a single high-resolution map via neck
        feats = self.neck(feats)
        # 3) Predict final 1-channel map from fused features
        return self.head(feats)



def build(args, training: bool=False) -> nn.Module:
    """Factory function to build VMambaCC with LCA-FPN neck.

    Args:
        args: Namespace containing at least backbone_name, backbone_cfg, backbone_weight.
        training: Unused flag kept for external API compatibility.

    Returns:
        An initialized VMambaCC model.
    """
    # Build backbone (VMamba). Other names can be routed here if needed.
    if getattr(args, "backbone_name", "vmamba").lower() == "vmamba":
        backbone = build_vssm_model(args.backbone_cfg, args.backbone_weight)
    else:
        backbone = build_vssm_model(args.backbone_cfg, args.backbone_weight)

    # Define the expected pyramid channels and strides produced by the backbone
    out_channels = [192, 384, 768]
    strides = [8, 16, 32]

    # LCA-FPN neck performs multi-scale fusion guided by ImprovedLCAM attention
    neck = LCAFPN(out_channels, strides)

    # Head predicts a 1-channel map at desired output stride
    head = DenseHead(out_channels[0], strides[0])

    return VMambaCC(backbone, neck, head)


def build_densenet(args) -> nn.Module:
    # Backward-compat wrapper
    return build(args, False)
