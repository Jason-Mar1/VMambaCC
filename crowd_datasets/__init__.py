# build dataset according to given 'dataset_file'
# from torch.utils.data import DataLoader
from crowd_datasets.SHHA.loading_data import loading_data as shha
from crowd_datasets.UCF.loading_data import loading_data as ucf
from crowd_datasets.WHEAT.loading_data import loading_data as wheat
from crowd_datasets.JHU.loading_data import loading_data as jhu

def build_dataset(args):
    if args.dataset_file == 'SHHA':
        return shha
    elif args.dataset_file == "UCF":
        return ucf
    elif args.dataset_file == "WHEAT":
        return wheat
    elif args.dataset_file == "JHU":
        return jhu
    return None

