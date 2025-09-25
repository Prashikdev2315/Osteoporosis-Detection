# === grad_cam_plus_plus.py ===
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

# === Grad-CAM++ Implementation for ResNet18 ===
class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook()

    def hook(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax().item()

        loss = output[0, class_idx]
        loss.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = torch.mean(gradients, dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * activations, dim=0)
        cam = F.relu(cam)

        cam -= cam.min()
        cam /= cam.max()
        return cam.cpu().numpy()


def apply_colormap_on_image(org_img, activation_map, colormap_name='JET'):
    # Convert grayscale image to 3-channel RGB
    if len(org_img.shape) == 2:
        org_img = cv2.cvtColor(org_img, cv2.COLOR_GRAY2BGR)

    heatmap = cv2.applyColorMap(np.uint8(255 * activation_map), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255.0
    org_img = np.float32(org_img) / 255.0

    cam = heatmap + org_img
    cam = cam / np.max(cam)
    return np.uint8(255 * cam)

def save_gradcam(filename, gcam, raw_image):
    gcam = cv2.resize(gcam, (raw_image.shape[1], raw_image.shape[0]))
    result = apply_colormap_on_image(raw_image, gcam)
    cv2.imwrite(filename, result)
