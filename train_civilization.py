import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import random
import csv


def main():
    # ── Config ───────────────────────────────────────────────
    DATASET_PATH = "dataset_civilization"
    BATCH_SIZE = 8
    EPOCHS = 15
    TRAIN_SPLIT = 0.8

    # ── Transforms ───────────────────────────────────────────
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

    # ── Load Separate Datasets For Different Transforms ─────
    full_train_dataset = datasets.ImageFolder(DATASET_PATH, transform=train_transform)
    full_val_dataset   = datasets.ImageFolder(DATASET_PATH, transform=val_transform)

    num_samples = len(full_train_dataset)
    indices = list(range(num_samples))
    random.shuffle(indices)

    train_size = int(TRAIN_SPLIT * num_samples)
    train_indices = indices[:train_size]
    val_indices   = indices[train_size:]

    train_set = Subset(full_train_dataset, train_indices)
    val_set   = Subset(full_val_dataset, val_indices)

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    classes = full_train_dataset.classes
    num_classes = len(classes)

    print(f"Civilization classes : {classes}")
    print(f"Total images         : {num_samples}")
    print(f"Train: {len(train_set)} | Val: {len(val_set)}")

    # ── Device ───────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    # ── Model ────────────────────────────────────────────────
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    # ── Loss / Optimizer / Scheduler ────────────────────────
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.5
    )

    # ── CSV Log File ────────────────────────────────────────
    with open("civilization_training_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Train Accuracy (%)", "Val Accuracy (%)"])

    # ── Training Loop ───────────────────────────────────────
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        train_correct = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = 100 * train_correct / len(train_set)

        # ── Validation ───────────────────────────────────────
        model.eval()
        val_correct = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_acc = 100 * val_correct / len(val_set)

        scheduler.step()

        print(
            f"Epoch [{epoch+1}/{EPOCHS}]  "
            f"Loss: {running_loss:.3f}  "
            f"Train Acc: {train_acc:.1f}%  "
            f"Val Acc: {val_acc:.1f}%"
        )

        # Save CSV Log
        with open("civilization_training_results.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                round(running_loss, 3),
                round(train_acc, 2),
                round(val_acc, 2)
            ])

        # Save Best Model
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "num_classes": num_classes
            }, "civilization_model.pth")

            print(f"  ✓ Best civilization model saved (val acc: {val_acc:.1f}%)")

    print(f"\nDone. Best Validation Accuracy: {best_val_acc:.1f}%")
    print("Results saved to civilization_training_results.csv")


if __name__ == "__main__":
    main()