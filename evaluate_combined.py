
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

DATA_DIR = "dataset/train"
CHECKPOINT_PATH = "models/best_combined_cnn.pth"
RESULTS_DIR = "results"

BATCH_SIZE = 64
NUM_CLASSES = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)


# --------------------------------------------------
# 2. Combined CNN architecture
# --------------------------------------------------

class CombinedCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(CombinedCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):

        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))

        x = torch.flatten(x, start_dim=1)

        x = self.relu4(self.fc1(x))
        x = self.fc2(x)

        return x


# --------------------------------------------------
# 3. Validation preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=transform
)

class_names = dataset.classes

print("Classes:", class_names)


# --------------------------------------------------
# 4. Recreate validation split
# --------------------------------------------------

indices = np.arange(len(dataset))
labels = np.array(dataset.targets)

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

val_dataset = Subset(dataset, val_indices)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Validation images:", len(val_dataset))


# --------------------------------------------------
# 5. Load best combined checkpoint
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = CombinedCNN(num_classes=NUM_CLASSES).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint validation accuracy:", checkpoint["val_accuracy"])


# --------------------------------------------------
# 6. Generate predictions
# --------------------------------------------------

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels_batch in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels_batch.numpy())


# --------------------------------------------------
# 7. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(all_labels, all_predictions)

macro_precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

print("\n========== COMBINED MODEL RESULTS ==========")

print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1:        {macro_f1:.4f}")
print(f"Weighted F1:     {weighted_f1:.4f}")


# --------------------------------------------------
# 8. Classification report
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    zero_division=0
))


# --------------------------------------------------
# 9. Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(all_labels, all_predictions)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Combined Model - Confusion Matrix")
plt.xlabel("Predicted Expression")
plt.ylabel("Actual Expression")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "combined_confusion_matrix.png")
)

plt.show()

print("\nEvaluation completed!")
