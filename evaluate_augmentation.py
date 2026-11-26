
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


# ==========================================
# 1. AUGMENTATION CNN ARCHITECTURE
# ==========================================

class AugmentationCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(AugmentationCNN, self).__init__()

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

        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):

        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))

        x = torch.flatten(x, start_dim=1)

        x = self.relu4(self.fc1(x))
        x = self.fc2(x)

        return x


# ==========================================
# 2. MAIN EVALUATION FUNCTION
# ==========================================

def main():

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", DEVICE)

    # ======================================
    # 3. VALIDATION PREPROCESSING
    # ======================================

    val_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # ======================================
    # 4. LOAD VALIDATION DATASET
    # ======================================

    full_dataset = datasets.ImageFolder(
        "dataset/train",
        transform=val_transform
    )

    classes = full_dataset.classes
    NUM_CLASSES = len(classes)

    indices = list(range(len(full_dataset)))
    labels = full_dataset.targets

    _, val_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    val_dataset = Subset(
        full_dataset,
        val_indices
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    print("Validation images:", len(val_dataset))
    print("Classes:", classes)

    # ======================================
    # 5. LOAD BEST MODEL CHECKPOINT
    # ======================================

    model = AugmentationCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    checkpoint = torch.load(
        "models/best_augmentation_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Best checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint validation accuracy:",
          checkpoint["val_accuracy"])

    # ======================================
    # 6. MAKE PREDICTIONS
    # ======================================

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(
                predicted.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    # ======================================
    # 7. CALCULATE METRICS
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

    print("\n========== AUGMENTATION RESULTS ==========")

    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Macro Precision:{precision:.4f}")
    print(f"Macro Recall:   {recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1:    {weighted_f1:.4f}")

    # ======================================
    # 8. CLASSIFICATION REPORT
    # ======================================

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=classes,
            zero_division=0
        )
    )

    # ======================================
    # 9. CONFUSION MATRIX
    # ======================================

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

    plt.title("Augmentation CNN - Confusion Matrix")
    plt.xlabel("Predicted Expression")
    plt.ylabel("Actual Expression")

    plt.tight_layout()

    os.makedirs("results", exist_ok=True)

    plt.savefig(
        "results/augmentation_confusion_matrix.png",
        dpi=300
    )

    plt.show()

    print("\nConfusion matrix saved successfully!")


if __name__ == "__main__":
    main()
