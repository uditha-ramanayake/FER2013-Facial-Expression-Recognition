
import torch
from advanced_cnn import AdvancedFERNet

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = AdvancedFERNet(num_classes=7).to(DEVICE)

# Simulate a batch of 32 grayscale FER2013 images
dummy_images = torch.randn(32, 1, 48, 48).to(DEVICE)

outputs = model(dummy_images)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Device:", DEVICE)
print("Input shape:", dummy_images.shape)
print("Output shape:", outputs.shape)
print("Total parameters:", f"{total_parameters:,}")
print("Model test successful!")
