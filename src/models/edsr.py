import torch
import torch.nn as nn


def conv(in_channels, out_channels):

    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1
    )


class MeanShift(nn.Conv2d):

    def __init__(self, sign):

        super().__init__(3, 3, kernel_size=1)

        mean = torch.tensor([
            0.4488,
            0.4371,
            0.4040
        ])

        with torch.no_grad():

            self.weight.copy_(
                torch.eye(3).reshape(3, 3, 1, 1)
            )

            self.bias.copy_(
                sign * 255.0 * mean
            )

        self.requires_grad_(False)


class ResidualBlock(nn.Module):

    def __init__(self, channels=64):

        super().__init__()

        self.body = nn.Sequential(
            conv(channels, channels),
            nn.ReLU(inplace=True),
            conv(channels, channels)
        )

    def forward(self, x):

        return x + self.body(x)


class EDSR(nn.Module):

    def __init__(
        self,
        scale=4,
        channels=64,
        num_blocks=16
    ):

        super().__init__()

        if scale != 4:
            raise ValueError(
                "This model supports scale x4."
            )

        self.sub_mean = MeanShift(sign=-1)
        self.add_mean = MeanShift(sign=1)

        self.head = nn.Sequential(
            conv(3, channels)
        )

        self.body = nn.Sequential(
            *[
                ResidualBlock(channels)
                for _ in range(num_blocks)
            ],
            conv(channels, channels)
        )

        self.tail = nn.Sequential(

            nn.Sequential(
                conv(channels, channels * 4),
                nn.PixelShuffle(2),
                conv(channels, channels * 4),
                nn.PixelShuffle(2)
            ),

            conv(channels, 3)

        )

    def forward(self, x):

        x = x * 255.0

        features = self.head(
            self.sub_mean(x)
        )

        residual = self.body(features)

        output = self.tail(
            features + residual
        )

        output = self.add_mean(output)

        return output / 255.0