import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard.writer import SummaryWriter
from argparse import ArgumentParser, Namespace
from models.FGEDenseNet import build_densenet
from models.FGENet import build
from util.misc import freeze_weights
from models.pretrain_loss import PretrainLoss
from crowd_datasets.UCC import get_loader
from crowd_datasets.SHHA import get_val_loader
from util.logger_utils import create_logger
from pathlib import Path
import random
import numpy as np
import time
from typing import Tuple


def parse_args() -> Namespace:
    parser = ArgumentParser("Init weight of neck")
    # student model
    parser.add_argument('--backbone-cfg', default='configs/vmamba_tiny_0220.yaml', type=str,
                        help="backbone config path") 
    parser.add_argument('--backbone-name', default='vmamba', type=str,
                        help="backbone name") 
    parser.add_argument('--backbone-weight', default='weights/vssmtiny_dp02_ckpt_epoch_258.pth', type=str,
                        help="backbone weight path")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Whether freeze weights of backbone.")

    # target model
    parser.add_argument("--row", type=int, default=2)
    parser.add_argument("--line", type=int, default=2)
    parser.add_argument("--target-weight", type=str, default="weights/vmambatiny_hssmhse1.pth")

    # data loader
    parser.add_argument("--train-data-root", type=str,
                        default="../data/FUDAN-UCC")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-row", type=int, default=3)
    parser.add_argument("--patch-col", type=int, default=3)
    parser.add_argument("--jitter", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-data-root", type=str,
                        default="../data/shanghai/part_A_final/")
    # experiment
    parser.add_argument("--out-dir", type=str, default="logs")
    parser.add_argument("--experiment", type=str, default="pretrain_neck")
    parser.add_argument("--seed", type=int, default=11)
    # train
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lr-drop-step", type=int, default=20)
    parser.add_argument("--tensorboard", action="store_true", default=False)
    # val
    parser.add_argument("--val-freq", type=int, default=1)
    return parser.parse_args()


def main(args):
    # prepare
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = str(out_dir)
    logger = create_logger(out_dir)
    writer = None
    if args.tensorboard:
        writer = SummaryWriter(log_dir=str(out_dir))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # build model
    logger.debug(f"Build student model.")
    model = build_densenet(args)
    model.to(device)
    if args.freeze_backbone:
        backbone = model.backbone
        freeze_weights(backbone)
        model.backbone = backbone
    # build target model
    logger.debug(f"Build target model.")
    target_model = build(args, False)
    target_state = torch.load(args.target_weight, map_location="cpu")["model"]
    target_model.load_state_dict(target_state)
    target_model.to(device)
    freeze_weights(target_model)
    target_model.eval()

    criterion = PretrainLoss(args.patch_row * args.patch_col)
    train_loader = get_loader(args.train_data_root, args.batch_size, args.patch_row, args.patch_col,
                              args.jitter, (768, 768), args.num_workers)
    val_loader = get_val_loader(
        args.val_data_root, args.batch_size, args.num_workers)
    optimizer = Adam(filter(lambda p: p.requires_grad,
                     model.parameters()), args.lr)
    lr_scheduler = StepLR(optimizer, args.lr_drop_step, gamma=0.5)

    # resume
    if args.resume:
        logger.debug(f"Resume {args.resume}")
        state_dict = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state_dict=state_dict["model"])
        args.start_epoch = state_dict["epoch"] + 1
        for i in range(args.start_epoch):
            lr_scheduler.step()
    logger.debug(
        f"Train start from {args.start_epoch + 1}, total: {args.epochs - args.start_epoch}")
    # main loop
    min_mae = None
    for i in range(args.start_epoch, args.epochs):
        train_loss = train_one_epoch(i + 1, model, target_model, train_loader,
                                     criterion, optimizer, lr_scheduler, 
                                      device, logger)
        if writer is not None:
            writer.add_scalar("train loss", train_loss, i + 1)
            for j, p in enumerate(optimizer.param_groups):
                logger.debug(f"lr {j}: {p['lr']}")
                writer.add_scalar(f"lr {j}", p["lr"], i + 1)
        checkpoint(out_dir, "latest.pth", model,
                   optimizer, lr_scheduler, i)
        logger.info(f"[{i + 1}/{args.epochs}] train loss: {train_loss}")

        if (i + 1) % args.val_freq == 0:
            start = time.time()
            mae, mse = eval_one_epoch(model, val_loader, device)
            end = time.time()
            logger.info(
                f"epoch: {i + 1}, mae: {mae:.3f}, mse: {mse:.3f}, consume: {end - start: .2f}s.")
            if writer is not None:
                writer.add_scalar("mae", mae, i + 1)
                writer.add_scalar("mse", mse, i + 1)
            if min_mae is None or min_mae > mae:
                min_mae = mae
                checkpoint(out_dir, "best_mae.pth", model, 
                           optimizer, lr_scheduler, i)
                logger.debug(f"Save best weights")
    if writer is not None:
        writer.close()


def checkpoint(out_dir, name, model, optimizer, lr_scheduler, epoch):
    state = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=lr_scheduler.state_dict(),
        epoch=epoch
    )
    torch.save(state, str(Path(out_dir) / name))


def train_one_epoch(
        epoch,
        model: nn.Module,
        target_model: nn.Module,
        dataloader,
        criterion: nn.Module,
        optimizer: Adam,
        scheduler: StepLR,
        device: torch.device,
        logger,
):
    model.train()
    train_loss = []
    for i, images in enumerate(dataloader):
        if i % 100 == 0:
            logger.debug(f"epoch:{epoch} [{i + 1}/{len(dataloader)}]")
        images = images.to(device)
        optimizer.zero_grad()
        pred = model(images)
        with torch.no_grad():
            label = target_model(images)
        loss = criterion(pred, label)
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())
    scheduler.step()
    return float(np.mean(train_loss))

@torch.no_grad()
def eval_one_epoch(model: nn.Module,
                   dataloader,
                   device,
                   ) -> Tuple[int, int]:
    mae = []
    mse = []
    for images, labels in dataloader:
        images = images.to(device)
        pred = model(images)
        pred_cnt = pred.flatten(1).sum(1)
        target_cnt = torch.tensor([len(l["point"]) for l in labels], device=pred_cnt.device)
        mae.extend(torch.abs(target_cnt - pred_cnt).tolist())
        mse.extend(torch.pow(target_cnt - pred_cnt, 2).tolist())
    return float(np.mean(mae)), float(np.sqrt(np.mean(mse)))
    


if __name__ == '__main__':
    args = parse_args()
    main(args)
