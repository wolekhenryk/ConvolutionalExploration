import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(n_channels, n_channels, 3, 1, 1),
            nn.BatchNorm2d(n_channels), nn.ReLU(),
            nn.Conv2d(n_channels, n_channels, 3, 1, 1),
            nn.BatchNorm2d(n_channels),
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.block(x) + x)