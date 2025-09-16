from PIL import Image
from torchvision import transforms as T
import numpy as np
from typing import List, Tuple
import random


def aug_image(image: Image.Image,
              points: np.array,
              scale_range: Tuple,
              cropsz,
              num_crops, flip: bool = True
              ) -> Tuple[List[Image.Image], List[np.ndarray]]:
    if isinstance(scale_range, tuple) and len(scale_range) == 2:
        scale = random.uniform(*scale_range)
        mins = min(image.size)
        if mins * scale > cropsz:
            image = image.resize((int(image.width * scale), int(image.height * scale)))
    w, h = image.width, image.height
    crop_images = []
    crop_points = []
    if cropsz < w and cropsz < h:
        for i in range(num_crops):
            x, y = random.randint(0, w - cropsz), random.randint(0, h - cropsz)
            crop_img = image.crop((x, y, x + cropsz, y + cropsz))
            if len(points) > 0:
                indices = (points[:, 0] >= x) & (points[:, 1] >= y) & \
                          (points[:, 0] <= (x + cropsz)) & (points[:, 1] <= (y + cropsz))
                p = points[indices]
                p[:, 0] = p[:, 0] - x
                p[:, 1] = p[:, 1] - y
            else:
                p = np.zeros((0, 2), dtype=np.float32)
            if flip and random.random() > 0.5:
                crop_img = crop_img.transpose(Image.FLIP_LEFT_RIGHT)
                if len(p) > 0:
                    p[:, 0] = cropsz - p[:, 0]
            crop_images.append(crop_img)
            crop_points.append(p)
    else:
        if flip and random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if len(points) > 0:
                points[:, 0] = w - points[:, 0]
        crop_images.append(image)
        crop_points.append(points)
    return crop_images, crop_points
