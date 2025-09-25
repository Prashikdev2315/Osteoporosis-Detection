import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torchvision.models import resnet18
from PIL import Image
import os
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch.nn.functional as F

# === 1. CONFIGURATION ===
DATASET_PATH = './UnlabeledDataAugmented'
TEST_IMAGE_PATH = './static/N2.JPEG'
MODEL_SAVE_PATH = './model/resnet_after_gradcam++.pth'
GRADCAM_SAVE_PATH = './static/gradcam_output.jpg'
PATIENCE = 4
EPOCHS = 20
# === 2. IMAGE TRANSFORMS ==
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# === 3. LOAD DATASET ===
dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)
print("Classes found:", dataset.classes)
print("Class to index:", dataset.class_to_idx)

# === 4. TRAIN-VAL SPLIT ===
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

# === 5. DEFINE GRAYSCALE RESNET-18 MODEL ===
class GrayscaleResNet18(nn.Module):
    def __init__(self, num_classes=2):
        super(GrayscaleResNet18, self).__init__()
        self.model = resnet18(pretrained=True)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# === 6. SETUP TRAINING ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
model = GrayscaleResNet18(num_classes=len(dataset.classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# === 7. TRAINING LOOP WITH EARLY STOPPING ===
train_losses, val_losses, val_accuracies = [], [], []
best_val_acc = 0.0
patience_counter = 0

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    train_accuracy = 100 * correct / total
    train_losses.append(running_loss)

    # === VALIDATION ===
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = 100 * correct / total
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)

    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {running_loss:.4f} | Train Acc: {train_accuracy:.2f}% | Val Acc: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"✅ Model improved (val acc). Saved to: {MODEL_SAVE_PATH}")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("⏹️ Early stopping triggered (val accuracy stopped improving).")
            break

# === 8. PLOT LOSS AND ACCURACY ===
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Training Loss", color='blue')
plt.plot(val_losses, label="Validation Loss", color='red')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(val_accuracies, label="Validation Accuracy", color='green')
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Validation Accuracy over Epochs")
plt.legend()
plt.tight_layout()
plt.savefig("training_plots.png")
plt.show()

# === 9. CLASSIFICATION REPORT ===
print("\n📊 Classification Report:\n")
print(classification_report(all_labels, all_preds, target_names=dataset.classes))

# === 9.1 CONFUSION MATRIX ===
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=dataset.classes)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# === 10. TEST PREDICTION ===
def predict_image(image_path, model, transform):
    model.eval()
    image = Image.open(image_path).convert('L')
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    return dataset.classes[predicted.item()]

prediction = predict_image(TEST_IMAGE_PATH, model, transform)
print(f"\n📷 Prediction for test image: {prediction}")

# === 11. GRAD-CAM++ CLASSES ===
class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax().item()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        self.model.zero_grad()
        output.backward(gradient=one_hot, retain_graph=True)
        grads = self.gradients[0]
        acts = self.activations[0]
        alpha_num = grads.pow(2)
        alpha_denom = 2 * grads.pow(2) + acts * grads.pow(3).sum(dim=[1, 2], keepdim=True)
        alpha = alpha_num / (alpha_denom + 1e-8)
        weights = (alpha * grads).sum(dim=[1, 2])
        cam = (weights[:, None, None] * acts).sum(dim=0)
        cam = torch.relu(cam)
        cam -= cam.min()
        cam /= cam.max()
        return cam.cpu().numpy()

# === 12. GENERATE AND SAVE GRAD-CAM++ IMAGE ===
def generate_gradcampp(model, image_path, save_path):
    model.eval()
    image = Image.open(image_path).convert('L')
    input_tensor = transform(image).unsqueeze(0).to(device)
    target_layer = model.model.layer4[1].conv2
    gradcam_pp = GradCAMPlusPlus(model, target_layer)
    cam = gradcam_pp.generate_cam(input_tensor)
    heatmap = cv2.resize(cam, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    original = cv2.imread(image_path)
    if original is None:
        print("⚠️ Error: Cannot read test image.")
        return
    original = cv2.resize(original, (224, 224))
    superimposed = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(save_path, superimposed)
    print(f"✅ Grad-CAM++ image saved to: {save_path}")

generate_gradcampp(model, TEST_IMAGE_PATH, GRADCAM_SAVE_PATH)

# === 13. FINAL MESSAGE ===
print(f"\n✅ Final model is saved at: {MODEL_SAVE_PATH}")
 