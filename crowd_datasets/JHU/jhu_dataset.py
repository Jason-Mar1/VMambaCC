import cv2
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
from util.transutils import aug_image
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


class JHUDataset(Dataset):
    def __init__(self,
                 data_root: str,
                 scale_range: tuple = (-.3, .3),
                 cropsz: int = 128,
                 numcrops: int = 4,
                 imgsz: int = 640,
                 valsz: int = 1024,
                 mode: str = "train",
                 ) -> None:
        super().__init__()
        assert mode in ("train", "val", "test"), f"Unknow mode {mode} only support (train, val, test)."
        self.data_root = Path(data_root)
        self.scale_range = scale_range
        self.cropsz = cropsz
        self.numcrops = numcrops
        self.mode = mode
        self.image_list = list((self.data_root / mode / "images").glob("*.jpg"))
        self.valsz = valsz
        if self.mode == "train":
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

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        img_path = self.image_list[index]
        label_path = self.data_root / self.mode / "gt" / f"{img_path.stem}.txt"
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with label_path.open() as f:
            label_str = f.readlines()
        label = []
        for l in label_str:
            loc = l.strip().split(" ")[:2]
            label.append(list(map(int, loc)))
        label = np.array(label, dtype=np.float32)
        if self.mode == "train":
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
            image_id = int(str(img_path.stem))
            target["image_id"] = torch.tensor([image_id], dtype=torch.int64)
            target["labels"] = torch.ones(points[i].shape[0], dtype=torch.int64)
            targets.append(target)
        return images, targets
