import torch
from torch import nn


def block(a,b):
    return nn.Sequential(
        nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
        nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
        nn.MaxPool2d(2),
    )


class CameraCNNv2(nn.Module):
    """CNN from scratch. Input: grayscale [N,1,32,32] in [0,1]."""
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(block(1,24),block(24,48),block(48,80),nn.AdaptiveAvgPool2d(2))
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.18),nn.Linear(320,4))

    def expression_features(self,x):
        centered=x-x.mean((2,3),keepdim=True)
        scaled=centered/(centered.square().mean((2,3),keepdim=True)+.0144).sqrt()
        return self.features(scaled)

    def forward(self,x):
        return self.head(self.expression_features(x))
