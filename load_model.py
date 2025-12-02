import torch
import torch.nn as nn
from torchvision.models import convnext_tiny  # assuming you used ConvNeXt tiny

# Define model exactly like checkpoint
class SkinCancerNet(nn.Module):
    def __init__(self, num_classes=8):  # checkpoint has 8 classes
        super().__init__()
        self.backbone = convnext_tiny(pretrained=False)  # match checkpoint
        self.backbone.classifier = nn.Identity()  # remove default classifier
        self.fc = nn.Linear(1024, num_classes)   # checkpoint fc layer

    def forward(self, x):
        x = self.backbone(x)
        x = self.fc(x)
        return x

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = SkinCancerNet().to(device)

# Load checkpoint
checkpoint = torch.load("D:/Mini Project/SaiskinCancerUI/hybrid.pth", map_location=device)

# If your checkpoint is a state_dict
if 'state_dict' in checkpoint:
    checkpoint = checkpoint['state_dict']

# Load weights
model.load_state_dict(checkpoint, strict=True)

print("✅ Model loaded successfully!")
