import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import sys

# ── Transform ────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Load both models ─────────────────────────────────────────────
def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    classes = ckpt["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes

type_model, type_classes = load_model("artifact_model.pth")
civ_model,  civ_classes  = load_model("civilization_model.pth")

# ── Predict ──────────────────────────────────────────────────────
def predict(image_path):
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        type_probs = F.softmax(type_model(tensor)[0], dim=0)
        civ_probs  = F.softmax(civ_model(tensor)[0],  dim=0)

    print(f"\nResults for: {image_path}")

    # Artifact type
    print("\n── Artifact Type ─────────────────────────")
    top3_vals, top3_idxs = torch.topk(type_probs, min(3, len(type_classes)))
    for rank, (v, i) in enumerate(zip(top3_vals, top3_idxs), 1):
        label = type_classes[i.item()].capitalize()
        score = v.item() * 100
        bar   = "█" * int(score // 5) + "░" * (20 - int(score // 5))
        print(f"#{rank}  {label:<15} {bar}  {score:.1f}%")
    if top3_vals[0].item() * 100 < 40:
        print("⚠  Low confidence")

    # Civilization
    print("\n── Civilization ──────────────────────────")
    top3_vals, top3_idxs = torch.topk(civ_probs, min(3, len(civ_classes)))
    for rank, (v, i) in enumerate(zip(top3_vals, top3_idxs), 1):
        label = civ_classes[i.item()].capitalize()
        score = v.item() * 100
        bar   = "█" * int(score // 5) + "░" * (20 - int(score // 5))
        print(f"#{rank}  {label:<15} {bar}  {score:.1f}%")
    if top3_vals[0].item() * 100 < 40:
        print("⚠  Low confidence")

    # Summary
    best_type = type_classes[type_probs.argmax().item()].capitalize()
    best_civ  = civ_classes[civ_probs.argmax().item()].capitalize()
    print(f"\n→ This appears to be a {best_type} of {best_civ} origin.\n")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    predict(path)