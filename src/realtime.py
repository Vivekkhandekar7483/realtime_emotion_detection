import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import os

# Emotion labels
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# CNN Model
class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Linear(64*10*10, 128),
            nn.ReLU(),
            nn.Linear(128, 7)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# Load model safely
model = EmotionCNN()

current_dir = os.path.dirname(__file__)
model_path = os.path.join(current_dir, '..', 'model', 'emotion_model.pth')

if not os.path.exists(model_path):
    print("❌ Model file NOT found!")
    print("👉 Run train.py first or check model folder")
    exit()

try:
    model.load_state_dict(torch.load(model_path))
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    exit()

model.eval()

# Face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Transform
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize((48,48)),
    transforms.ToTensor()
])

# Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not working")
    exit()

print("🎥 Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            face = cv2.resize(face, (48,48))
        except:
            continue

        face = transform(face).unsqueeze(0)

        with torch.no_grad():
            output = model(face)

            probs = F.softmax(output, dim=1)
            confidence, pred = torch.max(probs, 1)

            emotion = emotion_labels[pred.item()]
            confidence = confidence.item()

        # Draw rectangle
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)

        # Show emotion + confidence
        text = f"{emotion} ({confidence:.2f})"
        cv2.putText(frame, text, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()