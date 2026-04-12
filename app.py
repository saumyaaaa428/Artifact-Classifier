from flask import Flask, render_template, request
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import os
import cv2
import numpy as np

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Transform ────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Load Artifact Type Model ─────────────────────────────────────
type_ckpt      = torch.load("artifact_model.pth", map_location="cpu")
type_classes   = type_ckpt["classes"]
type_model     = models.resnet18(weights=None)
type_model.fc  = nn.Linear(type_model.fc.in_features, len(type_classes))
type_model.load_state_dict(type_ckpt["model_state"])
type_model.eval()

# ── Load Civilization Model ───────────────────────────────────────
civ_ckpt      = torch.load("civilization_model.pth", map_location="cpu")
civ_classes   = civ_ckpt["classes"]
civ_model     = models.resnet18(weights=None)
civ_model.fc  = nn.Linear(civ_model.fc.in_features, len(civ_classes))
civ_model.load_state_dict(civ_ckpt["model_state"])
civ_model.eval()

# ── GradCAM (runs on type model) ──────────────────────────────────
def generate_gradcam(image_path, model):
    tensor = transform(Image.open(image_path).convert("RGB")).unsqueeze(0)
    tensor.requires_grad_(True)

    features_map = {}
    gradients    = {}

    def fwd_hook(module, inp, out):
        features_map["feat"] = out

    def bwd_hook(module, grad_in, grad_out):
        gradients["grad"] = grad_out[0]

    fh = model.layer4[-1].register_forward_hook(fwd_hook)
    bh = model.layer4[-1].register_full_backward_hook(bwd_hook)

    output   = model(tensor)
    pred_cls = output.argmax(dim=1).item()
    model.zero_grad()
    output[0, pred_cls].backward()

    fh.remove()
    bh.remove()

    grads   = gradients["grad"].detach().cpu().numpy()[0]
    feats   = features_map["feat"].detach().cpu().numpy()[0]
    weights = grads.mean(axis=(1, 2))

    cam = np.zeros(feats.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * feats[i]

    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam /= cam.max()

    cam  = cv2.resize(cam, (224, 224))
    cam  = np.uint8(255 * cam)
    cam  = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    orig = cv2.resize(cv2.imread(image_path), (224, 224))
    superimposed = cv2.addWeighted(orig, 0.6, cam, 0.4, 0)

    heatmap_path = os.path.join(UPLOAD_FOLDER, "heatmap.jpg")
    cv2.imwrite(heatmap_path, superimposed)
    return heatmap_path

# ── Helper: run prediction on a model ────────────────────────────
def run_model(model, classes, image_path):
    tensor = transform(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(tensor)[0], dim=0)

    top3_vals, top3_idxs = torch.topk(probs, min(3, len(classes)))
    top_label = classes[top3_idxs[0].item()].capitalize()
    top_score = round(top3_vals[0].item() * 100, 2)
    low_conf  = top_score < 40

    top3 = [
        {
            "label": classes[i.item()].capitalize(),
            "score": round(v.item() * 100, 2)
        }
        for v, i in zip(top3_vals, top3_idxs)
    ]
    return top_label, top_score, top3, low_conf

# ── Routes ───────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    # Artifact type results
    type_prediction = None
    type_confidence = None
    type_top3       = None
    type_low_conf   = False

    # Civilization results
    civ_prediction  = None
    civ_confidence  = None
    civ_top3        = None
    civ_low_conf    = False

    filename        = None
    heatmap         = None

    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename:
            filename = file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            # Run both models
            type_prediction, type_confidence, type_top3, type_low_conf = run_model(
                type_model, type_classes, filepath
            )
            civ_prediction, civ_confidence, civ_top3, civ_low_conf = run_model(
                civ_model, civ_classes, filepath
            )

            # GradCAM from type model
            heatmap = generate_gradcam(filepath, type_model)

    return render_template(
        "index.html",
        # type
        type_prediction=type_prediction,
        type_confidence=type_confidence,
        type_top3=type_top3,
        type_low_conf=type_low_conf,
        # civilization
        civ_prediction=civ_prediction,
        civ_confidence=civ_confidence,
        civ_top3=civ_top3,
        civ_low_conf=civ_low_conf,
        # shared
        filename=filename,
        heatmap=heatmap,
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))