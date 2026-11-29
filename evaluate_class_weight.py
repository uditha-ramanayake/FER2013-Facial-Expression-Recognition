
import os
import torch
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

from baseline_cnn import BaselineCNN


# 1. Settings

DATA_DIR = "dataset/train"
CHECKPOINT_PATH = "models/best_class_weight_cnn.pth"
RESULTS_DIR = "results"

BATCH_SIZE = 64
NUM_CLASSES = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)


# 2. Preprocessing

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

# Recreate the same validation split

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


# 3. Load the best checkpoint

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = BaselineCNN(num_classes=NUM_CLASSES).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint validation accuracy:", checkpoint["val_accuracy"])


# 4. Make predictions

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels_batch in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels_batch.numpy())


# 5. Calculate evaluation metrics

accuracy = accuracy_score(all_labels, all_predictions)

macro_precision = precision_score(
    all_labels, all_predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    all_labels, all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels, all_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    all_labels, all_predictions,
    average="weighted",
    zero_division=0
)

print("\n========== CLASS WEIGHTING RESULTS ==========")

print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1:        {macro_f1:.4f}")
print(f"Weighted F1:     {weighted_f1:.4f}")


# 6. Classification report

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    zero_division=0
))


# 7. Confusion matrix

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

plt.title("Class Weighting - Confusion Matrix")
plt.xlabel("Predicted Expression")
plt.ylabel("Actual Expression")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "class_weight_confusion_matrix.png")
)

plt.show()

print("\nEvaluation completed!")
