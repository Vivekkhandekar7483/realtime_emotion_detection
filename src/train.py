import torch
import os
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# 👉 JUST EDIT THIS IF FOLDER NAME CHANGES
train_path = "C:\\Users\\Asus\\Desktop\\emotion_detector\\dataset\\archive\\test"
test_path = "C:\\Users\\Asus\\Desktop\\emotion_detector\\dataset\\archive\\train"

# Transform
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor()
])

# Load dataset
train_data = datasets.ImageFolder(train_path, transform=transform)
test_data = datasets.ImageFolder(test_path, transform=transform)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=32)

print("✅ Dataset loaded successfully")

# Model
class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2)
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

model = EmotionCNN()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
for epoch in range(15):
    total_loss = 0

    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# Save model
#torch.save(model.state_dict(), "../model/emotion_model.pth")
current_dir = os.path.dirname(__file__)

model_dir = os.path.join(current_dir, "..", "model")
os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(model_dir, "emotion_model.pth")

torch.save(model.state_dict(), model_path)

print(f"✅ Model saved to: {model_path}")

print("🎉 Training complete!")