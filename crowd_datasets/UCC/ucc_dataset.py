from torch.utils.data import Dataset
from pathlib import Path
from typing import Union
import random
from itertools import chain
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np


class UCCDataset(Dataset):

    def __init__(self,
                 root_dir: Union[str, Path],
                 num_row,
                 num_col,
                 jitter=0.3,
                 outsize=(768, 768)
                 ) -> None:
        super().__init__()
        root_dir = Path(root_dir)
        self.root_dir = root_dir
        self.num_row = num_row
        self.num_col = num_col
        self.outsize = outsize
        self.jitter = jitter
        part1 = root_dir / "part1"
        part2 = root_dir / "part2"
        self.img_list = list(chain(
            part1.glob("*.jpg"),
            part2.glob("*.jpg")
        ))
        self.T = A.Compose([
            A.RandomScale((-0.3, -.3)),
            A.HorizontalFlip(),
            A.HueSaturationValue(),
            A.GaussNoise(),
            A.RandomContrast(),
            A.GaussianBlur(),
            A.Normalize(),
        ])
        self.to_tensor = ToTensorV2()

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        images = []
        for i in range(4):
            if i == 0:
                img_path = self.img_list[index]
            else:
                img_path = random.choice(self.img_list)
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(self.T(image=img)["image"])
        image = mosaic(images, self.jitter, self.outsize[0], self.outsize[1])
        images = np.concatenate(np.split(image, self.num_col, axis=0), axis=1)
        images = np.split(images, self.num_col * self.num_row, axis=1)
        return [self.to_tensor(image=im)["image"] for im in images]


def blend_mosaic(out_img, img,  w, h, cut_x, cut_y, i_mixup,
                       left_shift, right_shift, top_shift, bot_shift):
    left_shift = min(left_shift, w - cut_x)
    top_shift = min(top_shift, h - cut_y)
    right_shift = min(right_shift, cut_x)
    bot_shift = min(bot_shift, cut_y)

    if i_mixup == 0:
        out_img[:cut_y, :cut_x] = img[top_shift:top_shift + cut_y, left_shift:left_shift + cut_x]
    if i_mixup == 1:
        out_img[:cut_y, cut_x:] = img[top_shift:top_shift + cut_y, cut_x - right_shift:w - right_shift]
    if i_mixup == 2:
        out_img[cut_y:, :cut_x] = img[cut_y - bot_shift:h - bot_shift, left_shift:left_shift + cut_x]
    if i_mixup == 3:
        out_img[cut_y:, cut_x:] = img[cut_y - bot_shift:h - bot_shift, cut_x - right_shift:w - right_shift]

    return out_img


def mosaic(images, jitter, width, height):
    min_offset = 0.2
    cut_x = random.randint(int(width * min_offset), int(width * (1 - min_offset)))
    cut_y = random.randint(int(height * min_offset), int(height * (1 - min_offset)))

    out_img = np.zeros([height, width, 3], dtype=np.float32)

    for i, img in enumerate(images):
        if img is None:
            continue
        oh, ow, _ = img.shape
        dh, dw = np.array(np.array([oh, ow]) * jitter, dtype=np.int32)
        img = cv2.resize(img, (width, height))
        pleft = random.randint(-dw, dw)
        pright = random.randint(-dw, dw)
        ptop = random.randint(-dh, dh)
        pbot = random.randint(-dh, dh)
        swidth = ow - pleft - pright
        sheight = oh - ptop - pbot
        left_shift = int(min(cut_x, max(0, (-int(pleft) * width / swidth))))
        top_shift = int(min(cut_y, max(0, (-int(ptop) * height / sheight))))

        right_shift = int(min((width - cut_x), max(0, (-int(pright) * width / swidth))))
        bot_shift = int(min(width - cut_y, max(0, (-int(pbot) * height / sheight))))

        out_img = blend_mosaic(out_img, img, width, height, cut_x,
                                                cut_y, i, left_shift, right_shift, top_shift, bot_shift)

    return out_img
