import torch.nn as nn

from NetworkComponents.DownsampleBlock import DownsampleBlock
from NetworkComponents.ResidualBlock import ResidualBlock
from NetworkComponents.StemBlock import StemBlock


def projection(n_channels_in: int, n_channels_out: int) -> nn.Module:
    return nn.Conv2d(n_channels_in, n_channels_out, 1)


class NeuralNetwork(nn.Module):
    def __init__(self, n_classes: int, n_in_channels: int):
        super().__init__()

        self.n_classes = n_classes

        self.residual_network = nn.Sequential(
            StemBlock(n_in_channels, 64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            DownsampleBlock(64, 128),
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128),
            DownsampleBlock(128, 256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            DownsampleBlock(256, 512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            nn.AdaptiveAvgPool2d(1),
        )

        self.clf = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, n_classes)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        feats = self.residual_network(x)
        return self.clf(feats)