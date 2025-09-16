from torch.utils.data import Dataset
from pathlib import Path
from scipy.io import loadmat
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import cv2


class WheatDataset(Dataset):
    def __init__(self,
                 data_root: str,
                 imgsz: int,
                 train: bool = True,
                 ) -> None:
        super().__init__()
        self.data_root = Path(data_root)

        self.train = train
        if self.train:
            self.T = A.Compose([
                A.SmallestMaxSize(imgsz),
                A.RandomScale((-0.3, .3)),
                A.HorizontalFlip(),
                A.HueSaturationValue(),
                A.GaussNoise(),
                A.RandomContrast(),
                A.GaussianBlur(),
                A.Normalize(),
                ToTensorV2(),
            ], keypoint_params=A.KeypointParams(format="xy"))
        else:
            self.T = A.Compose([
                A.SmallestMaxSize(imgsz),
                A.Normalize(),
                ToTensorV2(),
            ], keypoint_params=A.KeypointParams(format="xy"))
        image_list = []
        label_list = []
        ds_split = self.data_root / "train.txt" if train else self.data_root / "val.txt"
        with ds_split.open() as f:
            lines = f.readlines()

        for s in lines:
            s = s.strip()
            img_path, label_path = s.split(",")
            image_list.append(self.data_root / img_path)
            label_list.append(self.data_root / label_path)
        self.image_list = image_list
        self.label_list = label_list

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        img_path = self.image_list[index]
        label_path = self.label_list[index]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = loadmat(str(label_path))["annotation"][0][0][1]
        label = label.astype(np.float32)
        h, w = image.shape[:2]
        if len(label) != 0:
            label = label[(label[:, 0] <= w) & (label[:, 1] <= h)]
        else:
            label = np.zeros((0, 2), dtype=np.float32)
        transform_result = self.T(image=image, keypoints=label)
        images = [transform_result["image"]]
        points = [torch.tensor(transform_result["keypoints"], dtype=torch.float32)]
        images = torch.stack(images, dim=0)
        targets = []
        for i in range(len(points)):
            target = dict()
            target["point"] = points[i]
            image_id = int(str(img_path.stem).split("_")[2])
            target["image_id"] = torch.tensor([image_id], dtype=torch.int64)
            target["labels"] = torch.ones(
                points[i].shape[0], dtype=torch.int64)
            targets.append(target)
        return images, targets
