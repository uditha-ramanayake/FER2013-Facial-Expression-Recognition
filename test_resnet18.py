
import torch
import torch.nn as nn
from torchvision import models

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

# Load pretrained ResNet18
weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

# Replace the original 1000-class classifier
model.fc = nn.Linear(
    model.fc.in_features,
    7
)

model = model.to(DEVICE)

# Simulate 32 grayscale images converted to 3 channels
dummy_images = torch.randn(
    32, 3, 48, 48
).to(DEVICE)

outputs = model(dummy_images)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("Input shape:", dummy_images.shape)
print("Output shape:", outputs.shape)
print("Total parameters:", f"{parameters:,}")
print("ResNet18 test successful!")
