
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ==========================================
# 1. CNN ARCHITECTURE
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
# 2. MAIN TRAINING FUNCTION
# ==========================================

def main():

    # ======================================
    # CONFIGURATION
    # ======================================

    TRAIN_DIR = "dataset/train"

    BATCH_SIZE = 64
    EPOCHS = 20
    LEARNING_RATE = 0.001

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", DEVICE)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # ======================================
    # 3. IMAGE TRANSFORMATIONS
    # ======================================

    # Training images receive augmentation
    train_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Validation images remain unchanged
    val_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # ======================================
    # 4. LOAD DATASETS
    # ======================================

    train_full_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    val_full_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=val_transform
    )

    classes = train_full_dataset.classes
    NUM_CLASSES = len(classes)

    print("Classes:", classes)
    print("Number of classes:", NUM_CLASSES)

    indices = list(range(len(train_full_dataset)))
    labels = train_full_dataset.targets

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    train_dataset = Subset(
        train_full_dataset,
        train_indices
    )

    val_dataset = Subset(
        val_full_dataset,
        val_indices
    )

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

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    # ======================================
    # 5. CREATE MODEL
    # ======================================

    model = AugmentationCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nModel created successfully!")
    print("Loss function:", criterion)
    print("Optimiser:", optimizer)

    # ======================================
    # 6. TRAINING HISTORY
    # ======================================

    train_losses = []
    val_losses = []

    train_accuracies = []
    val_accuracies = []

    best_val_accuracy = 0.0

    # ======================================
    # 7. TRAINING LOOP
    # ======================================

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

        # ==================================
        # 8. VALIDATION LOOP
        # ==================================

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

        # ==================================
        # 9. SAVE BEST MODEL
        # ==================================

        if epoch_val_accuracy > best_val_accuracy:

            best_val_accuracy = epoch_val_accuracy

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_accuracy": epoch_val_accuracy
            }, "models/best_augmentation_cnn.pth")

            print("Best augmentation model saved!")

        # ==================================
        # 10. SAVE EPOCH RESULTS
        # ==================================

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

    # ======================================
    # 11. SAVE FINAL MODEL
    # ======================================

    torch.save(
        model.state_dict(),
        "models/augmentation_cnn.pth"
    )

    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies
    }

    torch.save(
        history,
        "results/augmentation_history.pth"
    )

    # ======================================
    # 12. PLOT TRAINING GRAPHS
    # ======================================

    epochs_range = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(epochs_range, train_losses, label="Training Loss")
    plt.plot(epochs_range, val_losses, label="Validation Loss")

    plt.title("Augmentation: Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)

    plt.plot(epochs_range, train_accuracies, label="Training Accuracy")
    plt.plot(epochs_range, val_accuracies, label="Validation Accuracy")

    plt.title("Augmentation: Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "results/augmentation_training_curves.png",
        dpi=300
    )

    plt.show()

    print("\nAugmentation experiment completed!")
    print("Best validation accuracy:", best_val_accuracy)


if __name__ == "__main__":
    main()

