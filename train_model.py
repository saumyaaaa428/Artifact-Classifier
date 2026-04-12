import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import csv

# ── Transforms ──────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Load Dataset ─────────────────────────────────────────────────
full_dataset = datasets.ImageFolder("dataset", transform=train_transform)

train_size = int(0.8 * len(full_dataset))
val_size   = len(full_dataset) - train_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])
val_set.dataset = datasets.ImageFolder("dataset", transform=val_transform)

train_loader = DataLoader(train_set, batch_size=8, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_set,   batch_size=8, shuffle=False, num_workers=0)

classes     = full_dataset.classes
num_classes = len(classes)
print(f"Classes detected : {classes}")
print(f"Total images     : {len(full_dataset)}")
print(f"Train: {train_size}  |  Val: {val_size}")

# ── Model ────────────────────────────────────────────────────────
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True

model.fc = nn.Linear(model.fc.in_features, num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)
print(f"Training on: {device}\n")

# ── Loss & Optimizer ─────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001
)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ── CSV Log ──────────────────────────────────────────────────────
with open("type_training_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Epoch", "Train Loss", "Train Accuracy (%)", "Val Accuracy (%)"])

# ── Training Loop ────────────────────────────────────────────────
best_val_acc = 0.0
EPOCHS = 15

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        correct      += (outputs.argmax(1) == labels).sum().item()

    train_acc = 100 * correct / train_size

    model.eval()
    val_correct = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_correct += (outputs.argmax(1) == labels).sum().item()

    val_acc = 100 * val_correct / val_size
    scheduler.step()

    print(f"Epoch [{epoch+1}/{EPOCHS}]  "
          f"Loss: {running_loss:.3f}  "
          f"Train Acc: {train_acc:.1f}%  "
          f"Val Acc: {val_acc:.1f}%")

    with open("type_training_results.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch+1, round(running_loss, 3),
                         round(train_acc, 2), round(val_acc, 2)])

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "classes":     classes,
            "num_classes": num_classes
        }, "artifact_model.pth")
        print(f"  ✓ Best model saved (val acc: {val_acc:.1f}%)")

print(f"\nDone. Best val accuracy: {best_val_acc:.1f}%")
print("Results saved to type_training_results.csv")