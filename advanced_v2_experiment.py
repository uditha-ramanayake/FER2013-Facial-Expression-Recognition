import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from advanced_cnn import AdvancedFERNet


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TRAIN_DIR = "dataset/train"

MODEL_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 40

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001

PATIENCE = 8

NUM_CLASSES = 7

CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

print("Training device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),

    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# Validation transformations
# No random augmentation during validation
val_transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# Separate datasets allow different transformations
train_dataset = datasets.ImageFolder(
    root=TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=TRAIN_DIR,
    transform=val_transform
)

print("\nClass mapping:")
print(train_dataset.class_to_idx)

assert len(train_dataset.classes) == NUM_CLASSES
assert train_dataset.class_to_idx == val_dataset.class_to_idx

# Original labels for stratified splitting
labels = np.array(train_dataset.targets)

indices = np.arange(len(labels))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=SEED,
    stratify=labels
)

train_subset = Subset(
    train_dataset,
    train_indices
)

val_subset = Subset(
    val_dataset,
    val_indices
)

print("\nTraining images:", len(train_subset))
print("Validation images:", len(val_subset))


# ==========================================
# 3. DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ==========================================
# 4. INITIALISE MODEL
# ==========================================

model = AdvancedFERNet(
    num_classes=NUM_CLASSES
).to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=0.000001
)

# Mixed precision for CUDA training
use_amp = DEVICE.type == "cuda"

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_amp
)

print("\nModel parameters:",
      f"{sum(p.numel() for p in model.parameters()):,}")

print("Mixed precision enabled:", use_amp)


# ==========================================
# 5. TRAINING HISTORY
# ==========================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_macro_f1": [],
    "learning_rate": []
}

best_val_accuracy = 0.0
epochs_without_improvement = 0

best_model_path = os.path.join(
    MODEL_DIR,
    "best_advanced_label_smoothing.pth"
)


# ==========================================
# 6. TRAINING LOOP
# ==========================================

for epoch in range(EPOCHS):

    # ------------------------------
    # TRAINING
    # ------------------------------

    model.train()

    running_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels_batch in train_loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels_batch = labels_batch.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=use_amp
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels_batch
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        train_correct += (
            predictions == labels_batch
        ).sum().item()

        train_total += labels_batch.size(0)

    train_loss = running_loss / train_total

    train_accuracy = (
        train_correct / train_total
    ) * 100


    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    val_running_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels_batch in val_loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels_batch = labels_batch.to(
                DEVICE,
                non_blocking=True
            )

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=use_amp
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels_batch
                )

            val_running_loss += (
                loss.item() * images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels_batch.cpu().numpy()
            )

    val_loss = (
        val_running_loss / len(val_subset)
    )

    val_accuracy = accuracy_score(
        all_labels,
        all_predictions
    ) * 100

    val_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    ) * 100


    # ------------------------------
    # LEARNING RATE SCHEDULER
    # ------------------------------

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]


    # ------------------------------
    # SAVE HISTORY
    # ------------------------------

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_accuracy"].append(
        val_accuracy
    )

    history["val_macro_f1"].append(
        val_macro_f1
    )

    history["learning_rate"].append(
        current_lr
    )


    # ------------------------------
    # DISPLAY RESULTS
    # ------------------------------

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}]"
    )

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    print(
        f"Val Macro F1: {val_macro_f1:.2f}%"
    )

    print(
        f"Learning Rate: {current_lr:.7f}"
    )


    # ------------------------------
    # SAVE BEST MODEL
    # ------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1
            },
            best_model_path
        )

        print("Best label-smoothing model saved!")

    else:

        epochs_without_improvement += 1

    # ------------------------------
    # EARLY STOPPING
    # ------------------------------

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")

        break


# ==========================================
# 7. SAVE TRAINING HISTORY
# ==========================================

history_path = os.path.join(
    RESULTS_DIR,
    "advanced_label_smoothing_history.pth"
)

torch.save(history, history_path)


# ==========================================
# 8. LOAD BEST CHECKPOINT
# ==========================================

checkpoint = torch.load(
    best_model_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nBest epoch:", checkpoint["epoch"])

print(
    "Best validation accuracy:",
    f"{checkpoint['val_accuracy']:.2f}%"
)


# ==========================================
# 9. FINAL VALIDATION METRICS
# ==========================================

final_predictions = []
final_labels = []

with torch.no_grad():

    for images, labels_batch in val_loader:

        images = images.to(DEVICE)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=use_amp
        ):

            outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        final_predictions.extend(
            predictions.cpu().numpy()
        )

        final_labels.extend(
            labels_batch.numpy()
        )


print("\nFINAL VALIDATION RESULTS")

print(
    "Accuracy:",
    f"{accuracy_score(final_labels, final_predictions) * 100:.2f}%"
)

print(
    "Macro Precision:",
    f"{precision_score(final_labels, final_predictions, average='macro', zero_division=0) * 100:.2f}%"
)

print(
    "Macro Recall:",
    f"{recall_score(final_labels, final_predictions, average='macro', zero_division=0) * 100:.2f}%"
)

print(
    "Macro F1:",
    f"{f1_score(final_labels, final_predictions, average='macro', zero_division=0) * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        final_labels,
        final_predictions,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ==========================================
# 10. SAVE TRAINING CURVES
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs_completed = range(
    1,
    len(history["train_loss"]) + 1
)

axes[0].plot(
    epochs_completed,
    history["train_accuracy"],
    label="Training Accuracy"
)

axes[0].plot(
    epochs_completed,
    history["val_accuracy"],
    label="Validation Accuracy"
)

axes[0].set_title("Advanced CNN + Label Smoothing Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    epochs_completed,
    history["train_loss"],
    label="Training Loss"
)

axes[1].plot(
    epochs_completed,
    history["val_loss"],
    label="Validation Loss"
)

axes[1].set_title("Advanced CNN + Label Smoothing Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "advanced_label_smoothing_training_curves.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 11. SAVE VALIDATION CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    final_labels,
    final_predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(9, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Advanced CNN + Label Smoothing Validation Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "advanced_label_smoothing_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

print("\nTraining completed successfully!")
print("Best model:", best_model_path)
print("History:", history_path)
print("Results saved in:", RESULTS_DIR)
