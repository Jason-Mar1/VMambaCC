import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from scipy.io import loadmat
import torch
from albumentations.pytorch import ToTensorV2
import albumentations as A
import cv2


class UCFDataset(Dataset):
    def __init__(self, data_root: str,
                 scale_range: tuple = (-.3, .3),
                 cropsz: int = 128,
                 numcrops: int = 4,
                 train: bool = True,
                 imgsz: int = 640,
                 valsz: int=1024,
                 ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.cropsz = cropsz
        self.numcrops = numcrops
        self.train = train
        self.valsz = valsz
        if self.train:
            self.T = A.Compose([
                A.SmallestMaxSize(imgsz),
                A.RandomCrop(cropsz, cropsz),
                A.RandomScale(scale_range),
                A.HorizontalFlip(),
                A.HueSaturationValue(),
                A.GaussNoise(),
                A.RandomBrightnessContrast(),
                A.GaussianBlur(),
                A.Normalize(),
                ToTensorV2()], keypoint_params=A.KeypointParams(format="xy"))
        else:
            self.T = A.Compose([
                A.SmallestMaxSize(valsz),
                A.Normalize(),
                ToTensorV2()
            ],  keypoint_params=A.KeypointParams(format="xy"))
        if train:
            self.image_list = list((self.data_root / "Train").glob("*.jpg"))
        else:
            self.image_list = list((self.data_root / "Test").glob("*.jpg"))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        img_path = self.image_list[index]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = loadmat(str(img_path.parent / f"{img_path.stem}_ann.mat"))["annPoints"]
        label = label.astype(np.float32)
        if self.train:
            images = []
            points = []
            for i in range(self.numcrops):
                transformed = self.T(image=image, keypoints=label)
                images.append(transformed["image"])
                points.append(torch.tensor(transformed["keypoints"], dtype=torch.float32))
        else:
            images = [self.T(image)]
            points = [torch.from_numpy(label).type(torch.float32)]
        images = torch.stack(images, dim=0)
        targets = []
        for i in range(len(points)):
            target = dict()
            target["point"] = points[i]
            image_id = int(str(img_path.stem).split("_")[1])
            target["image_id"] = torch.tensor([image_id], dtype=torch.int64)
            target["labels"] = torch.ones(points[i].shape[0], dtype=torch.int64)
            targets.append(target)
        return images, targets
