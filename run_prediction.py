import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os
from grad_cam_plus_plus import GradCAMPlusPlus, save_gradcam
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from datetime import datetime
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

def load_model_and_predict(image_path):
    device = torch.device('cpu')

    # ✅ Modify ResNet18 to accept 1 input channel (for grayscale images)
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)

    # ✅ Load model weights correctly
    loaded = torch.load("model.pth", map_location=device)
    state_dict = loaded['model'] if 'model' in loaded else loaded

    # Strip 'model.' prefix if exists
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("model.", "") if k.startswith("model.") else k
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict)
    model.eval()

    # ✅ Preprocess image as grayscale
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(),  # Force grayscale
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # Adjust normalization for 1-channel
    ])
    pil_image = Image.open(image_path).convert('L')  # 'L' = grayscale
    input_tensor = transform(pil_image).unsqueeze(0)

    # Predict
    output = model(input_tensor)
    _, predicted = torch.max(output, 1)
    class_names = ['Normal', 'Osteoporosis']
    predicted_class = class_names[predicted.item()]

    # Grad-CAM
    gradcam = GradCAMPlusPlus(model, model.layer4[1].conv2)
    activation_map = gradcam.generate(input_tensor)
    raw_image = cv2.imread(image_path)
    gradcam_path = os.path.join("static", "gradcam_output.jpg")
    save_gradcam(gradcam_path, activation_map, raw_image)

    # PDF Report
    return predicted_class, gradcam_path

def generate_pdf(patient_name, patient_age, patient_gender, predicted_class, gradcam_path):
    filename = "static/osteodetect_report.pdf"
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter

    # Title
    c.setFillColor(HexColor("#003366"))
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(width / 2, height - 70, "OsteoDetect Diagnostic Report")

    # Divider line
    c.setStrokeColor(HexColor("#003366"))
    c.setLineWidth(2)
    c.line(50, height - 80, width - 50, height - 80)

    # Section: Patient Details
    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(HexColor("#000000"))
    c.drawString(60, height - 120, "Patient Details:")

    c.setFont("Helvetica", 12)
    c.drawString(80, height - 145, f"Name: {patient_name}")
    c.drawString(80, height - 165, f"Age: {patient_age}")
    c.drawString(80, height - 185, f"Gender: {patient_gender}")

    # Section: Diagnosis Result
    c.setFont("Helvetica-Bold", 14)
    c.drawString(60, height - 220, "Diagnosis Result:")

    c.setFont("Helvetica", 12)
    result_text = f"The predicted class is: {predicted_class}"
    c.setFillColor(HexColor("#CC0000") if "fracture" in predicted_class.lower() else HexColor("#006600"))
    c.drawString(80, height - 245, result_text)

    # Section: Grad-CAM Image
    c.setFillColor(HexColor("#000000"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(60, height - 285, "Grad-CAM Visualization:")

    if gradcam_path:
        try:
            image = ImageReader(gradcam_path)
            c.drawImage(image, 100, height - 500, width=350, height=200)
        except Exception as e:
            c.setFont("Helvetica", 12)
            c.setFillColor(HexColor("#FF0000"))
            c.drawString(80, height - 310, "Error displaying Grad-CAM image.")

    # Footer
    c.setFont("Helvetica-Oblique", 10)
    c.setFillColor(HexColor("#666666"))
    c.drawCentredString(width / 2, 40, "This report was generated using OsteoDetect AI")

    c.save()
    return filename