from .ucf_dataset import UCFDataset
from torchvision import transforms


def loading_data(data_root):
    train_set = UCFDataset(data_root, train=True)
    val_set = UCFDataset(data_root, train=False)
    return train_set, val_set
