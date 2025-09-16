import torch
from torch import nn
from torch.nn import functional as F
from typing import List, Union, Optional, Tuple, Callable
from .vmamba import VSSBlock


class Conv2d(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, ...]] = 3,
                 stride: Union[int, Tuple[int, ...]] = 1,
                 padding: Optional[Union[int, Tuple[int, ...], str]] = None,
                 groups: int = 1,
                 norm_layer: Optional[Callable[...,
                                               torch.nn.Module]] = torch.nn.BatchNorm2d,
                 activation_layer: Optional[Callable[...,
                                                     torch.nn.Module]] = torch.nn.ReLU,
                 dilation: Union[int, Tuple[int, ...]] = 1,
                 inplace: Optional[bool] = True,
                 bias: Optional[bool] = None,
                 conv_layer: Callable[..., torch.nn.Module] = torch.nn.Conv2d,
                 ) -> None:
        super().__init__()
        self.conv = conv_layer(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            dilation=dilation,
            bias=bias
        )
        self.norm = norm_layer(
            out_channels) if norm_layer is not None else nn.Identity()
        self.act = activation_layer() if activation_layer is not None else nn.Identity()

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(feats)))


class CARAFE(nn.Module):
    def __init__(self, c, k_enc=3, k_up=5, c_mid=64, scale=2):
        """ The unofficial implementation of the CARAFE module.
        The details are in "https://arxiv.org/abs/1905.02188".
        Args:
            c: The channel number of the input and the output.
            c_mid: The channel number after compression.
            scale: The expected upsample scale.
            k_up: The size of the reassembly kernel.
            k_enc: The kernel size of the encoder.
        Returns:
            X: The upsampled feature map.
        """
        super().__init__()
        self.scale = scale

        self.comp = Conv2d(c, c_mid, kernel_size=1, padding=0, inplace=False)
        self.enc = Conv2d(c_mid, (scale*k_up)**2, kernel_size=k_enc,
                          padding=k_enc // 2, activation_layer=None, inplace=False)
        self.pix_shf = nn.PixelShuffle(scale)

        self.upsmp = nn.Upsample(scale_factor=scale, mode='nearest')
        self.unfold = nn.Unfold(kernel_size=k_up, dilation=scale,
                                padding=k_up//2*scale)

    def forward(self, X):
        b, c, h, w = X.size()
        h_, w_ = h * self.scale, w * self.scale

        W = self.comp(X)                                # b * m * h * w
        W = self.enc(W)                                 # b * 100 * h * w
        W = self.pix_shf(W)                             # b * 25 * h_ * w_
        W = torch.softmax(W, dim=1)                         # b * 25 * h_ * w_

        X = self.upsmp(X)                               # b * c * h_ * w_
        X = self.unfold(X)                              # b * 25c * h_ * w_
        X = X.view(b, c, -1, h_, w_)                    # b * 25 * c * h_ * w_

        X = torch.einsum('bkhw,bckhw->bchw', [W, X])    # b * c * h_ * w_
        return X


 


class CSPConvLayer(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 expansion: float = 1.,
                 blocks: int = 3
                 ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = Conv2d(in_channels, hidden_channels,
                            kernel_size=1, padding=0, inplace=False)
        self.conv2 = Conv2d(in_channels, hidden_channels,
                            kernel_size=1, padding=0, inplace=False)
        self.blocks = nn.Sequential(
            *(Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, inplace=False) for i in range(blocks))
        )
        if hidden_channels != out_channels:
            self.conv3 = Conv2d(hidden_channels, out_channels,
                                kernel_size=1, padding=0, inplace=False)
        else:
            self.conv3 = nn.Identity()

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        feats1 = self.blocks(self.conv1(feats))
        feats2 = self.conv2(feats)
        return self.conv3(feats1 + feats2)


class LCAM(nn.Module):
    """
    Improved Linear Cross-Attention Module.

    This module enhances high-level feature maps by combining:
    - Depthwise separable convolution (on Q) to refine local patterns
    - Squeeze-and-Excitation (SE) channel attention to reweight channels
    - Channel Shuffle to promote cross-group interaction
    - Group-wise average/max pooling to construct K and V, which are fused
      via a 1x1 convolution into a single spatial attention map

    The final attention map modulates the refined Q and is followed by dropout.

    Args:
        dim_low: Channels of low-level feature (Q path).
        dim_high: Channels of high-level feature (K/V path).
        groups: Number of channel groups for grouping and shuffle (on high feature).
        reduction: SE reduction ratio on high feature.
        dropout: Dropout rate after attention application.
    """
    def __init__(self, dim_low, dim_high, groups=8, reduction=16, dropout=0.1):
        super().__init__()
        self.dim_low = dim_low
        self.dim_high = dim_high
        self.groups = groups
        self.channels_per_group = dim_high // groups

        
        self.dw_conv = nn.Sequential(
            nn.Conv2d(dim_low, dim_low, kernel_size=3, padding=1, groups=dim_low, bias=False),
            nn.BatchNorm2d(dim_low),
            nn.ReLU(inplace=True)
        )

        # SE通道注意力模块
        self.cem = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim_high, dim_high // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_high // reduction, dim_high, 1, bias=False),
            nn.Sigmoid()
        )

        # KV处理：1x1卷积 + Sigmoid
        self.kv_attention = nn.Sequential(
            nn.Conv2d(2 * groups, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)

    def _channel_shuffle(self, x, groups):
        """Channel shuffle operation to mix channel groups.

        Reshape to (B, G, C//G, H, W), transpose group and channel dims,
        then flatten back to (B, C, H, W).
        """
        batch_size, channels, height, width = x.shape
        channels_per_group = channels // groups

        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, channels, height, width)
        return x

    def forward(self, feature_low: torch.Tensor, feature_high: torch.Tensor) -> torch.Tensor:
        """Forward pass with separate low/high features.

        Args:
            feature_low: Low-level feature used as Q, shape [B, C, H_l, W_l].
            feature_high: High-level feature used to build K/V, shape [B, C, H_h, W_h].

        Returns:
            Single-channel spatial attention aligned to feature_low: [B, 1, H_l, W_l].
        """
        B, C_l, H_l, W_l = feature_low.shape
        B2, C_h, H_h, W_h = feature_high.shape
        assert B == B2 and C_l == self.dim_low and C_h == self.dim_high

        # Optional Q refinement (kept for extensibility)
        Q = self.dw_conv(feature_low)

        # Build attention from high-level feature
        cem_weights = self.cem(feature_high)                 # [B, C, 1, 1]
        x_se = feature_high * cem_weights                    # [B, C, H_h, W_h]
        shuffled_x = self._channel_shuffle(x_se, self.groups)
        grouped_x = shuffled_x.view(B, self.groups, self.channels_per_group, H_h, W_h)

        K = grouped_x.mean(dim=2)                           # [B, G, H_h, W_h]
        V = grouped_x.max(dim=2)[0]                         # [B, G, H_h, W_h]
        KV_concat = torch.cat([K, V], dim=1)                # [B, 2G, H_h, W_h]
        attention = self.kv_attention(KV_concat)            # [B, 1, H_h, W_h]

        # Upsample to match low-level resolution
        attention = F.interpolate(attention, size=(H_l, W_l), mode='bilinear', align_corners=False)
        out = Q * attention + Q
        return out


class VSSBlock2D(nn.Module):
    """Adapter to use VSSBlock on 4D NCHW tensors.

    It permutes to NHWC, applies VSSBlock (channel_first=False), and permutes back.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.block = VSSBlock(hidden_dim=channels, channel_first=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, H, W, C]
        x_perm = x.permute(0, 2, 3, 1).contiguous()
        y = self.block(x_perm)
        return y.permute(0, 3, 1, 2).contiguous()


class LCAFPN(nn.Module):
    """
    LCA-FPN Neck.

    Top-down feature pyramid fusion with lateral connections and CARAFE
    upsampling. It uses ASFF for level fusion and CSP-like conv blocks for
    feature processing. A high-level attention (LCAM) on the top pyramid
    feature is turned into a single-channel spatial mask to guide fusion.

    Args:
        in_channels: Channels of the backbone pyramid (low -> high levels).
        strides: Strides of each level corresponding to in_channels.
        depth_multi: Multiplier for the number of conv blocks in CSP layers.
        num_blocks: Base number of conv blocks in CSP layers.
        spatial_k: Kernel size used inside attention submodules.
    """

    def __init__(self,
                 in_channels: List[int],
                 strides: List[int],
                 depth_multi: float = 1.0,
                 num_blocks: int = 3,
                 spatial_k: int = 7,
                 fuse_block: str = "csp"
                 ) -> None:
        super().__init__()
        assert len(in_channels) == len(strides), \
            f"{len(in_channels)=} not equal {len(strides)=}"
        self.in_channels = in_channels
        self.num_blocks = num_blocks
        self.num_levels = len(in_channels)
        # 1x1 lateral projections to align channels between adjacent levels
        self.lateral_convs = nn.ModuleList([
            Conv2d(in_channels[i + 1], in_channels[i],
                   kernel_size=1, stride=1, padding=0, inplace=False)
            for i in range(0, len(in_channels)-1,)
        ])
        # Level processing block: choose between CSPConvLayer and VSSBlock
        fuse_block = fuse_block.lower()
        if fuse_block not in ("csp", "vss"):
            raise ValueError(f"Unsupported fuse_block: {fuse_block}")
        if fuse_block == "csp":
            self.fpns = nn.ModuleList(
                CSPConvLayer(channels, channels, int(num_blocks * depth_multi))
                for channels in in_channels[:-1]
            )
        else:
            self.fpns = nn.ModuleList(
                VSSBlock2D(channels) for channels in in_channels[:-1]
            )
        # CARAFE learned upsampling between levels
        self.up_samples = nn.ModuleList([
            CARAFE(channels, c_mid=channels // 4)
            for channels in in_channels[:-1]
        ])

        # High-level attention using low/high channel dims
        self.lcam = LCAM(in_channels[0], in_channels[-1])
        # Final fusion on the highest-resolution fused map
        self.output_fusion = CSPConvLayer(
            in_channels[0], in_channels[0], int(num_blocks * depth_multi))
        self.up_scale = strides[-1] // strides[0]
        self.out_stride = strides[-1]
        self.out_channels = in_channels[0]

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """Fuse the feature pyramid into a high-resolution map.

        Args:
            feats: List of tensors [P3, P4, P5, ...], last one is the top level.

        Returns:
            Tensor of shape [B, in_channels[0], H_low, W_low].
        """
        assert len(feats) == len(
            self.in_channels), f"{len(feats)=} not equal {len(self.in_channels)}."
        num_lvls = len(feats)
        pre_out = feats[-1]  # start from the top-most (lowest-res) feature (high-level)
        for i in range(num_lvls - 2, -1, -1):
            high_feat = pre_out                                # keep current high-level before proj/upsample
            # project and upsample high-level feature to match current low level
            high_up = self.lateral_convs[i](pre_out)
            high_up = self.up_samples[i](high_up)
            low_feat = feats[i]
            # enhance low-level feature using LCAM guided by the high-level feature
            enhanced_low = self.lcam(low_feat, high_feat)      # shape matches low_feat
            # fuse by residual addition (enhanced shallow + aligned high)
            fused = enhanced_low + high_up
            # local processing at this level (CSP or VSS)
            pre_out = self.fpns[i](fused)
        return self.output_fusion(pre_out)


if __name__ == '__main__':
    # Minimal smoke test for LCAFPN
    torch.manual_seed(0)
    in_channels = [192, 384, 768]
    strides = [8, 16, 32]

    neck = LCAFPN(in_channels, strides)
    neck.eval()

    # Create a fake pyramid with spatial sizes consistent with strides
    feats = [
        torch.randn(1, in_channels[0], 64, 64),  # stride 8
        torch.randn(1, in_channels[1], 32, 32),  # stride 16
        torch.randn(1, in_channels[2], 16, 16),  # stride 32
    ]

    with torch.no_grad():
        out = neck(feats)

    print('LCAFPN forward OK')
    print('out shape:', tuple(out.shape))
    print('out stats: min=', float(out.min()), ' max=', float(out.max()))