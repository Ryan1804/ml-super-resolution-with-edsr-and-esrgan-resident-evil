import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint_sequential

from torchvision.models import (
    vgg19,
    VGG19_Weights
)


class PerceptualLoss(nn.Module):

    def __init__(self, gradient_checkpointing=True, weights=VGG19_Weights.IMAGENET1K_V1):

        super().__init__()

        network = vgg19(
            weights=weights
        )

        self.features = network.features[:35]
        self.gradient_checkpointing = gradient_checkpointing
        for module in self.features.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False

        self.features.eval()
        self.features.requires_grad_(False)

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)
        )

        self.criterion = nn.L1Loss()

    def forward(self, sr, hr):

        sr = (sr - self.mean) / self.std
        hr = (hr - self.mean) / self.std

        with torch.no_grad():

            hr_features = self.features(hr)

        if self.gradient_checkpointing and torch.is_grad_enabled():
            sr_features = checkpoint_sequential(self.features, 7, sr, use_reentrant=False)
        else:
            sr_features = self.features(sr)

        return self.criterion(
            sr_features,
            hr_features
        )


bce = nn.BCEWithLogitsLoss()


def discriminator_loss(real, fake):

    real_relative = real - fake.mean()
    fake_relative = fake - real.mean()

    loss_real = bce(
        real_relative,
        torch.ones_like(real_relative)
    )

    loss_fake = bce(
        fake_relative,
        torch.zeros_like(fake_relative)
    )

    return (loss_real + loss_fake) / 2


def generator_adversarial_loss(real, fake):

    real_relative = real - fake.mean()
    fake_relative = fake - real.mean()

    loss_real = bce(
        real_relative,
        torch.zeros_like(real_relative)
    )

    loss_fake = bce(
        fake_relative,
        torch.ones_like(fake_relative)
    )

    return (loss_real + loss_fake) / 2
