import sys
from os import getcwd
sys.path.append(getcwd())
import torch
from models.FGENet import build_FEGNET
from models.FGEDenseNet import build_densenet
from argparse import Namespace

BACKBONE_CFG = "configs/vmamba_tiny_0220.yaml"
BACKBONE_WEIGHT = "weights/vssmtiny_dp02_ckpt_epoch_258.pth"
PRETRAIN_WEIGHT = "logs/pretrain_neck_lr_1e-4/best_mae.pth"
OUTWEIGHT = "weights/pretrain_neck.pth"


if __name__ == '__main__':
    args = Namespace()
    args.backbone_name = "vmamba"
    args.backbone_weight = BACKBONE_WEIGHT
    args.backbone_cfg = BACKBONE_CFG
    args.row = 2
    args.line = 2
    target_model = build_FEGNET(args)
    src_model = build_densenet(args)
    state_dict = torch.load(PRETRAIN_WEIGHT, map_location="cpu")
    src_model.load_state_dict(state_dict["model"])

    target_model.cfp = src_model.neck

    device = torch.device("cuda")
    image = torch.randn((1, 3, 1024, 1024), device=device)
    target_model.to(device)
    ret = target_model(image)
    print(f"{ret["pred_points"].shape=}")

    state_dict = dict(
        model=target_model.state_dict()
    )
    torch.save(state_dict, OUTWEIGHT)