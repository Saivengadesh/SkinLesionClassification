import torch
import torch.nn as nn
from torchvision.models import convnext_tiny  # adjust if different

class SkinCancerNet(nn.Module):
    def __init__(self, num_classes=7):
        super(SkinCancerNet, self).__init__()
        self.backbone = convnext_tiny(pretrained=False)
        self.backbone.classifier = nn.Identity()
        self.fsa = nn.Identity()  # optional, matches checkpoint
        self.fc = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        x = self.fsa(x)
        x = self.fc(x)
        return x
