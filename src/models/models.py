"""
Model Architectures for Experiments
Author: Monika

This file includes a small MLP and a compact ResNet variant used
for loss landscape experiments and baseline comparisons.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Feedforward Network (Simple MLP)

class SimpleMLP(nn.Module):
    """A lightweight multi-layer perceptron with flexible depth/width."""

    def __init__(self, input_dim=3072, hidden_layers=[512, 256], num_classes=10, dropout=0.0):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())  # could later allow custom activation
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        x = x.reshape(x.size(0), -1)
        return self.mlp(x)
# Modified Basic Block for ResNet


class ResidualBlock(nn.Module):
    """
    Basic residual block with two conv layers.
    Behavior is similar to ResNet paper, but naming was simplified.
    """
    scale = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        # Shortcut mapping only if channel size or stride changes
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            if stride != 1 or in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(x)
        return F.relu(out)
# Mini ResNet Model


class MiniResNet(nn.Module):
    """A compact ResNet family model designed for CIFAR-scale images."""

    def __init__(self, block=ResidualBlock, layers=(3, 3, 3), num_classes=10):
        super().__init__()

        self.channels = 16

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True)
        )

        self.layer1 = self._make_stage(block, 16, layers[0], stride=1)
        self.layer2 = self._make_stage(block, 32, layers[1], stride=2)
        self.layer3 = self._make_stage(block, 64, layers[2], stride=2)

        self.fc = nn.Linear(64, num_classes)

    def _make_stage(self, block, out_channels, blocks, stride):
        strides = [stride] + [1] * (blocks - 1)
        modules = []
        for s in strides:
            modules.append(block(self.channels, out_channels, s))
            self.channels = out_channels
        return nn.Sequential(*modules)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = F.avg_pool2d(x, kernel_size=8)
        x = torch.flatten(x, 1)
        return self.fc(x)
# Factory Function
def TinyResNet20(num_classes=10):
    """Convenience constructor for 20-layer MiniResNet."""
    return MiniResNet(ResidualBlock, layers=(3, 3, 3), num_classes=num_classes)
