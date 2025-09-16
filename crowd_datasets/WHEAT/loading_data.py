from .wheat_dataset import WheatDataset


def loading_data(data_root):
    train_set = WheatDataset(data_root, imgsz=640, train=True)
    val_set = WheatDataset(data_root, imgsz=640, train=False)
    return train_set, val_set
