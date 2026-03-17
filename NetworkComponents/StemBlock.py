import torch.nn as nn

class StemBlock(nn.Module):
    def __init__(self, n_channels_in: int, n_channels_out: int) -> None:
        super().__init__()
        self.stem_block = nn.Sequential(
            nn.Conv2d(n_channels_in, n_channels_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_channels_out),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.stem_block(x)