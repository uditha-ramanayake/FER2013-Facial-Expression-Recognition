
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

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
MAX_EPOCHS = 35

WARMUP_EPOCHS = 3
PATIENCE = 10

BACKBONE_LR = 0.00001
CLASSIFIER_LR = 0.0003

WEIGHT_DECAY = 0.0001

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

# ImageNet normalisation values
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=3),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),

    transforms.ToTensor(),

    transforms.Normalize(
        IMAGENET_MEAN,
        IMAGENET_STD
    )
])


# Validation transformations
val_transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=3),

    transforms.ToTensor(),

    transforms.Normalize(
        IMAGENET_MEAN,
        IMAGENET_STD
    )
])


# ==========================================
# 3. LOAD DATASETS
# ==========================================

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
# 4. DATA LOADERS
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
# 5. LOAD PRETRAINED RESNET18
# ==========================================

print("\nLoading pretrained ResNet18...")

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(
    weights=weights
)

# Replace original 1000-class classifier
model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

print("ResNet18 loaded successfully.")


# ==========================================
# 6. STAGE 1: FREEZE BACKBONE
# ==========================================

for parameter in model.parameters():
    parameter.requires_grad = False

# Only train the new classification layer
for parameter in model.fc.parameters():
    parameter.requires_grad = True

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.fc.parameters(),
    lr=CLASSIFIER_LR,
    weight_decay=WEIGHT_DECAY
)

print("\nStage 1: Training classification head")
print("Frozen pretrained layers.")
print("Trainable parameters:", sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
))


# ==========================================
# 7. MIXED PRECISION
# ==========================================

use_amp = DEVICE.type == "cuda"

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_amp
)

print("Mixed precision enabled:", use_amp)


# ==========================================
# 8. TRAINING HISTORY
# ==========================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_macro_f1": [],
    "learning_rate": []
}

best_accuracy = 0.0
best_macro_f1 = 0.0

epochs_without_f1_improvement = 0

best_accuracy_path = os.path.join(
    MODEL_DIR,
    "best_resnet18_accuracy.pth"
)

best_f1_path = os.path.join(
    MODEL_DIR,
    "best_resnet18_f1.pth"
)

backbone_unfrozen = False


# ==========================================
# 9. TRAINING LOOP
# ==========================================

for epoch in range(MAX_EPOCHS):

    # --------------------------------------
    # TRANSITION TO STAGE 2
    # --------------------------------------

    if epoch == WARMUP_EPOCHS:

        print("\n" + "=" * 50)
        print("STAGE 2: FINE-TUNING RESNET18")
        print("=" * 50)

        # Unfreeze the complete model
        for parameter in model.parameters():
            parameter.requires_grad = True

        # Use different learning rates
        optimizer = optim.AdamW(
            [
                {
                    "params": [
                        p for name, p in model.named_parameters()
                        if not name.startswith("fc.")
                    ],
                    "lr": BACKBONE_LR
                },
                {
                    "params": model.fc.parameters(),
                    "lr": CLASSIFIER_LR
                }
            ],
            weight_decay=WEIGHT_DECAY
        )

        backbone_unfrozen = True

        print("All ResNet18 layers are now trainable.")


    # --------------------------------------
    # TRAINING
    # --------------------------------------

    model.train()

    # During warm-up, keep the pretrained backbone
    # in evaluation mode to freeze BatchNorm statistics.
    if not backbone_unfrozen:

        model.conv1.eval()
        model.bn1.eval()
        model.layer1.eval()
        model.layer2.eval()
        model.layer3.eval()
        model.layer4.eval()

        model.fc.train()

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

        running_loss += (
            loss.item() * images.size(0)
        )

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


    # --------------------------------------
    # VALIDATION
    # --------------------------------------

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


    # --------------------------------------
    # LEARNING RATE SCHEDULER
    # --------------------------------------

    # Create a scheduler for each training stage.
    # It monitors validation loss.

    if epoch == 0 or epoch == WARMUP_EPOCHS:

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=0.0000001
        )

    scheduler.step(val_loss)


    # --------------------------------------
    # SAVE HISTORY
    # --------------------------------------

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
        optimizer.param_groups[-1]["lr"]
    )


    # --------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------

    stage = (
        "Classifier warm-up"
        if not backbone_unfrozen
        else "Full fine-tuning"
    )

    print(f"\nEpoch [{epoch + 1}/{MAX_EPOCHS}] - {stage}")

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
        "Classifier LR:",
        f"{optimizer.param_groups[-1]['lr']:.7f}"
    )


    # --------------------------------------
    # SAVE BEST ACCURACY CHECKPOINT
    # --------------------------------------

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1
            },
            best_accuracy_path
        )

        print("Best accuracy checkpoint saved!")


    # --------------------------------------
    # SAVE BEST MACRO F1 CHECKPOINT
    # --------------------------------------

    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = val_macro_f1

        epochs_without_f1_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1
            },
            best_f1_path
        )

        print("Best macro F1 checkpoint saved!")

    else:

        epochs_without_f1_improvement += 1


    # --------------------------------------
    # EARLY STOPPING
    # --------------------------------------

    if (
        epoch + 1 >= WARMUP_EPOCHS + 1
        and epochs_without_f1_improvement >= PATIENCE
    ):

        print("\nEarly stopping activated.")

        break


# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

torch.save(
    history,
    os.path.join(
        RESULTS_DIR,
        "resnet18_history.pth"
    )
)


# ==========================================
# 11. EVALUATE BEST CHECKPOINTS
# ==========================================

def evaluate_checkpoint(checkpoint_path, checkpoint_name):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    predictions_list = []
    labels_list = []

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

            predictions_list.extend(
                predictions.cpu().numpy()
            )

            labels_list.extend(
                labels_batch.numpy()
            )

    print("\n" + "=" * 45)
    print(checkpoint_name)
    print("=" * 45)

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"]
    )

    print(
        "Accuracy:",
        f"{accuracy_score(labels_list, predictions_list) * 100:.2f}%"
    )

    print(
        "Macro Precision:",
        f"{precision_score(labels_list, predictions_list, average='macro', zero_division=0) * 100:.2f}%"
    )

    print(
        "Macro Recall:",
        f"{recall_score(labels_list, predictions_list, average='macro', zero_division=0) * 100:.2f}%"
    )

    print(
        "Macro F1:",
        f"{f1_score(labels_list, predictions_list, average='macro', zero_division=0) * 100:.2f}%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            labels_list,
            predictions_list,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    return labels_list, predictions_list


# Evaluate the accuracy-selected checkpoint
accuracy_labels, accuracy_predictions = evaluate_checkpoint(
    best_accuracy_path,
    "BEST ACCURACY CHECKPOINT"
)

# Evaluate the macro-F1-selected checkpoint
f1_labels, f1_predictions = evaluate_checkpoint(
    best_f1_path,
    "BEST MACRO F1 CHECKPOINT"
)


# ==========================================
# 12. SAVE TRAINING CURVES
# ==========================================

completed_epochs = range(
    1,
    len(history["train_loss"]) + 1
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(
    completed_epochs,
    history["train_accuracy"],
    label="Training Accuracy"
)

axes[0].plot(
    completed_epochs,
    history["val_accuracy"],
    label="Validation Accuracy"
)

axes[0].set_title("ResNet18 Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    completed_epochs,
    history["train_loss"],
    label="Training Loss"
)

axes[1].plot(
    completed_epochs,
    history["val_loss"],
    label="Validation Loss"
)

axes[1].set_title("ResNet18 Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "resnet18_training_curves.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# 13. SAVE BEST F1 CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    f1_labels,
    f1_predictions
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

plt.title("ResNet18 Best Macro F1 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "resnet18_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

print("\nResNet18 training completed!")
print("Best accuracy checkpoint:", best_accuracy_path)
print("Best F1 checkpoint:", best_f1_path)
print("Results saved in:", RESULTS_DIR)
