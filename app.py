from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np
import cv2

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# classes
classes = ["coin", "pottery", "sculpture", "tool"]

# load model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 4)
model.load_state_dict(torch.load("artifact_model.pth", map_location=torch.device("cpu")))
model.eval()

# image transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])


def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs,1)

    return classes[pred.item()], conf.item()*100


# -------- GradCAM --------

def generate_heatmap(image_path):

    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)

    img_tensor.requires_grad = True

    features = None

    def hook_fn(module, input, output):
        nonlocal features
        features = output

    hook = model.layer4.register_forward_hook(hook_fn)

    output = model(img_tensor)

    pred_class = output.argmax()

    model.zero_grad()
    output[0,pred_class].backward()

    gradients = img_tensor.grad[0].numpy()
    heatmap = np.mean(gradients, axis=0)

    heatmap = np.maximum(heatmap,0)
    heatmap /= np.max(heatmap)

    heatmap = cv2.resize(heatmap,(224,224))

    heatmap = np.uint8(255*heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img = cv2.imread(image_path)
    img = cv2.resize(img,(224,224))

    superimposed = heatmap*0.4 + img

    heatmap_path = os.path.join(UPLOAD_FOLDER,"heatmap.jpg")

    cv2.imwrite(heatmap_path, superimposed)

    hook.remove()

    return heatmap_path


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)

    file.save(filepath)

    label, confidence = predict_image(filepath)

    heatmap = generate_heatmap(filepath)

    return render_template(
        "index.html",
        prediction=label,
        confidence=round(confidence,2),
        image=filepath,
        heatmap=heatmap
    )


if __name__ == "__main__":
    app.run(debug=True)