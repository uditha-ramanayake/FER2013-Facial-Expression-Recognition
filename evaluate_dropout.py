import os
import numpy as np

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. DROPOUT CNN ARCHITECTURE
# ==========================================

class DropoutCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(DropoutCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.relu4 = nn.ReLU()

        self.dropout = nn.Dropout(p=0.3)

        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):

        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))

        x = torch.flatten(x, start_dim=1)

        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# ==========================================
# 3. LOAD SAVED MODEL
# ==========================================

model = DropoutCNN(num_classes=7).to(DEVICE)

checkpoint = torch.load(
    "models/best_dropout_cnn.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Dropout model loaded successfully!")
print("Using device:", DEVICE)

# ==========================================
# 4. LOAD VALIDATION DATASET
# ==========================================

TRAIN_DIR = "dataset/train"
BATCH_SIZE = 64

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

full_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

classes = full_dataset.classes

indices = list(range(len(full_dataset)))
labels = full_dataset.targets

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

val_dataset = Subset(full_dataset, val_indices)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Validation images:", len(val_dataset))
print("Classes:", classes)

# ==========================================
# 5. MODEL EVALUATION
# ==========================================

all_predictions = []
all_labels = []

model.eval()

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())


# ==========================================
# 6. CALCULATE PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels, all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels, all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels, all_predictions,
    average="macro",
    zero_division=0
)

print("\n===== DROPOUT MODEL RESULTS =====")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=classes,
    zero_division=0
))

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted Expression")
plt.ylabel("Actual Expression")
plt.title("Dropout CNN - Confusion Matrix")

plt.tight_layout()

os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/dropout_confusion_matrix.png"
)

plt.show()

