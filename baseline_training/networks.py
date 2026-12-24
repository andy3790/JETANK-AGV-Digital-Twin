import torch
from torch import nn
from torchvision.models import AlexNet_Weights, ResNet18_Weights, alexnet, resnet18

from .contract import MEAN, STD


def make_model(task, pretrained=True):
    if task == "collision":
        model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
    elif task == "road":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        raise ValueError(task)
    return model


class Bundle(nn.Module):
    def __init__(self, collision, road):
        super().__init__()
        self.collision, self.road = collision, road
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, rgb01):
        return self.collision((rgb01 - self.mean) / self.std), self.road((rgb01[:, [2, 1, 0]] - self.mean) / self.std)
