import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image

model = models.resnet18()
model.load_state_dict(torch.load("artifact_model.pth"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

img = Image.open("test.jpg")
img_tensor = transform(img).unsqueeze(0)

output = model(img_tensor)

heatmap = output.detach().numpy()[0]

plt.imshow(img)
plt.title("Model Prediction Heatmap")
plt.show()