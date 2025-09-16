import torch
import torchvision.transforms as standard_transforms
from .jhu_dataset import JHUDataset


def loading_data(data_root):
    # the pre-proccssing transform

    # create the training dataset
    train_set = JHUDataset(data_root, mode="train")
    # create the validation dataset
    val_set = JHUDataset(data_root, mode="val")

    return train_set, val_set
