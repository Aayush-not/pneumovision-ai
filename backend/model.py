import torch.nn as nn
from torchvision import models


def create_model(pretrained: bool = True):
    """Create a two-class ResNet18 classifier.

    Class index 0 = NORMAL; class index 1 = PNEUMONIA.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
