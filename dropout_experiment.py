
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_DIR = "dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("Using device:", DEVICE)


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ==========================================
# 3. LOAD DATASET
# ==========================================

full_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

classes = full_dataset.classes
NUM_CLASSES = len(classes)

indices = list(range(len(full_dataset)))
labels = full_dataset.targets

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

train_dataset = Subset(full_dataset, train_indices)
val_dataset = Subset(full_dataset, val_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Classes:", classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ==========================================
# 4. DROPOUT CNN ARCHITECTURE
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

        # Dropout regularisation
        self.dropout = nn.Dropout(p=DROPOUT_RATE)

        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):

        x = self.pool1(self.relu1(self.conv1(x)))

        x = self.pool2(self.relu2(self.conv2(x)))

        x = self.pool3(self.relu3(self.conv3(x)))

        x = torch.flatten(x, start_dim=1)

        x = self.relu4(self.fc1(x))

        # Apply dropout during training
        x = self.dropout(x)

        x = self.fc2(x)

        return x


# ==========================================
# 5. CREATE MODEL, LOSS AND OPTIMISER
# ==========================================

model = DropoutCNN(num_classes=NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nDropout CNN created successfully!")
print("Dropout rate:", DROPOUT_RATE)
print("Loss function:", criterion)
print("Optimiser:", optimizer)


# ==========================================
# 6. TRAINING HISTORY
# ==========================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0


# ==========================================
# 7. TRAINING LOOP
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_train_loss = running_loss / total
    epoch_train_accuracy = 100 * correct / total


    # ======================================
    # 8. VALIDATION LOOP
    # ======================================

    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    epoch_val_loss = val_running_loss / val_total
    epoch_val_accuracy = 100 * val_correct / val_total


    # ======================================
    # 9. SAVE BEST MODEL CHECKPOINT
    # ======================================

    if epoch_val_accuracy > best_val_accuracy:

        best_val_accuracy = epoch_val_accuracy

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "val_accuracy": epoch_val_accuracy,
            "dropout_rate": DROPOUT_RATE
        }, "models/best_dropout_cnn.pth")

        print("Best dropout model saved!")


    # ======================================
    # 10. SAVE EPOCH RESULTS
    # ======================================

    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)

    train_accuracies.append(epoch_train_accuracy)
    val_accuracies.append(epoch_val_accuracy)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {epoch_train_loss:.4f} "
        f"Train Accuracy: {epoch_train_accuracy:.2f}% "
        f"Val Loss: {epoch_val_loss:.4f} "
        f"Val Accuracy: {epoch_val_accuracy:.2f}%"
    )


# ==========================================
# 11. SAVE FINAL MODEL
# ==========================================

torch.save(
    model.state_dict(),
    "models/dropout_cnn.pth"
)

print("\nFinal dropout model saved successfully!")


# ==========================================
# 12. SAVE TRAINING HISTORY
# ==========================================

history = {
    "train_losses": train_losses,
    "val_losses": val_losses,
    "train_accuracies": train_accuracies,
    "val_accuracies": val_accuracies
}

torch.save(
    history,
    "results/dropout_history.pth"
)


# ==========================================
# 13. PLOT TRAINING GRAPHS
# ==========================================

epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(epochs_range, train_losses, label="Training Loss")
plt.plot(epochs_range, val_losses, label="Validation Loss")

plt.title("Dropout CNN - Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)

plt.plot(epochs_range, train_accuracies, label="Training Accuracy")
plt.plot(epochs_range, val_accuracies, label="Validation Accuracy")

plt.title("Dropout CNN - Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/dropout_training_curves.png",
    dpi=300
)

plt.show()

print("\nDropout experiment completed!")
print("Best validation accuracy:", best_val_accuracy)
