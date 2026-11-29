
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image


# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "models/best_combined_cnn.pth"

CLASSES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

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
# 3. Load trained model
# --------------------------------------------------

model = CombinedCNN(num_classes=7).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Trained facial expression model loaded!")


# --------------------------------------------------
# 4. Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# --------------------------------------------------
# 5. Face detector
# --------------------------------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Could not load Haar face detector.")


# --------------------------------------------------
# 6. Open webcam
# --------------------------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not access webcam.")

print("Real-time facial expression detection started!")
print("Press Q to quit.")


# --------------------------------------------------
# 7. Real-time prediction loop
# --------------------------------------------------

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to capture webcam image.")
        break

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:

        # Extract face region
        face = frame[y:y+h, x:x+w]

        if face.size == 0:
            continue

        # Convert OpenCV image to PIL
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_rgb)

        # Apply training preprocessing
        face_tensor = transform(face_pil).unsqueeze(0).to(DEVICE)

        # Predict expression
        with torch.no_grad():

            outputs = model(face_tensor)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        expression = CLASSES[predicted.item()]
        confidence_value = confidence.item() * 100

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display prediction
        label = f"{expression}: {confidence_value:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display webcam
    cv2.imshow(
        "FER2013 Real-Time Facial Expression Recognition",
        frame
    )

    # Quit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# 8. Release resources
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()

print("Application closed.")
