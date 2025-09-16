from torch.utils.data import DataLoader
from .ucc_dataset import UCCDataset
from util.misc import ucc_collate_fn


def get_loader(root_dir: str, 
               bs: int, 
               num_row: int, 
               num_col: int,
               jitter: float,
               outsize,
               num_workers: int,
               ) -> DataLoader:
    ds = UCCDataset(root_dir, num_row, num_col, jitter, outsize)
    return DataLoader(ds, bs, shuffle=True, 
                      collate_fn=ucc_collate_fn, num_workers=num_workers)


