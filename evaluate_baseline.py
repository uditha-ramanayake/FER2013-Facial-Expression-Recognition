
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from baseline_cnn import BaselineCNN


# ======================================
# 1. DEVICE
# ======================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ======================================
# 2. PREPROCESSING
# ======================================

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ======================================
# 3. LOAD VALIDATION DATASET
# ======================================

dataset = datasets.ImageFolder(
    root="dataset/train",
    transform=transform
)

class_names = dataset.classes

labels = np.array(dataset.targets)
indices = np.arange(len(dataset))

_, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

val_dataset = Subset(dataset, val_indices)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print("Validation images:", len(val_dataset))


# ======================================
# 4. LOAD BASELINE MODEL
# ======================================

model = BaselineCNN(num_classes=7).to(DEVICE)

checkpoint = torch.load(
    "models/best_baseline_cnn.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Baseline model loaded successfully!")
print("Best epoch:", checkpoint["epoch"])
print("Best validation accuracy:", checkpoint["val_accuracy"])


# ======================================
# 5. MAKE PREDICTIONS
# ======================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, batch_labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(
            predicted.cpu().numpy()
        )

        all_labels.extend(
            batch_labels.numpy()
        )


# ======================================
# 6. CALCULATE METRICS
# ======================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

print("\n===== BASELINE MODEL RESULTS =====")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")


# ======================================
# 7. CLASSIFICATION REPORT
# ======================================

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    zero_division=0
))


# ======================================
# 8. CONFUSION MATRIX
# ======================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Baseline CNN - Validation Confusion Matrix")
plt.tight_layout()

os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/baseline_confusion_matrix.png",
    dpi=300
)

plt.show()

