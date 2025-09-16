import torch
import torchvision.transforms as standard_transforms
from torch.utils.data import DataLoader
from crowd_datasets.SHHA.SHHA import SHHA
from util.misc import collate_fn_crowd

# # DeNormalize used to get original images
# class DeNormalize(object):
#     def __init__(self, mean, std):
#         self.mean = mean
#         self.std = std

#     def __call__(self, tensor):
#         for t, m, s in zip(tensor, self.mean, self.std):
#             t.mul_(s).add_(m)
#         return tensor

transform = standard_transforms.Compose([
    standard_transforms.ToTensor(),
    standard_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
])


def loading_data(data_root):
    # the pre-proccssing transform

    # create the training dataset
    train_set = SHHA(data_root, train=True, transform=transform, patch=True, flip=True)
    # create the validation dataset
    val_set = SHHA(data_root, train=False, transform=transform)

    return train_set, val_set


def get_val_loader(data_root, batch_size, num_workers):
    ds = SHHA(data_root, train=False, transform=transform)
    val_loader = DataLoader(ds, batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn_crowd)
    return val_loader
