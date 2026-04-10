import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

classes = ["coins","pottery","sculptures","tools"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 4)

model.load_state_dict(torch.load("artifact_model.pth"))
model.eval()

def predict_artifact(image_path):

    img = Image.open(image_path)
    img = transform(img).unsqueeze(0)

    outputs = model(img)
    _, predicted = torch.max(outputs,1)

    return classes[predicted.item()]