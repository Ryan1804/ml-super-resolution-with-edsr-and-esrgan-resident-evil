from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset
from torchvision.transforms import ToTensor
from src.config import image_files, HR_SIZE, LR_SIZE


class SuperResolutionDataset(Dataset):

    def __init__(self, lr_dir, hr_dir, scale=4):

        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)
        self.scale = scale

        self.to_tensor = ToTensor()

        self.lr_images = image_files(self.lr_dir)

        if not self.lr_images:
            raise RuntimeError(
                f"No LR images found in {self.lr_dir}"
            )

        lr_names = {
            p.name for p in self.lr_images
        }

        hr_names = {
            p.name for p in image_files(self.hr_dir)
        }

        if lr_names != hr_names:
            raise ValueError(
                "HR and LR files do not match."
            )

    def __len__(self):

        return len(self.lr_images)

    def __getitem__(self, index):

        lr_path = self.lr_images[index]

        hr_path = (
            self.hr_dir / lr_path.name
        )

        with Image.open(lr_path) as image:
            lr = self.to_tensor(
                image.convert("RGB")
            )

        with Image.open(hr_path) as image:
            hr = self.to_tensor(
                image.convert("RGB")
            )

        expected_size = (
            lr.shape[-2] * self.scale,
            lr.shape[-1] * self.scale
        )

        if hr.shape[-2:] != expected_size or (self.scale == 4 and (tuple(lr.shape[-2:]) != LR_SIZE[::-1] or tuple(hr.shape[-2:]) != HR_SIZE[::-1])):
            raise ValueError(
                f"Invalid pair: {lr_path.name}"
            )

        return lr, hr
