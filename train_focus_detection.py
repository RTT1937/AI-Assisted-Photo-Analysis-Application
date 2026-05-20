import os
import time
import copy

import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

import timm
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
from torch.amp import autocast, GradScaler

# CONFIG
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
'''
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
print("Using device:", DEVICE)
'''

DATASET_DIR = "focus_dataset"
OUTPUT_DIR = "models/focus_detection"
LOG_PATH = os.path.join(OUTPUT_DIR, "training_log_focus.txt")

BATCH_SIZE = 16
NUM_WORKERS = 8
NUM_EPOCHS = 40
PATIENCE = 8
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

MODEL_RESULTS = {}

# TRANSFORMS
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.15, 0.15, 0.15, 0.02),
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

# MODELS
def get_model(model_name, num_classes):
    if model_name == "mobilenetv3":
        model = models.mobilenet_v3_large(weights="IMAGENET1K_V1")
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    elif model_name == "resnet50":
        model = models.resnet50(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(model.fc.in_features, num_classes)


    elif model_name == "swin_tiny":
        model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=num_classes
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model.to(DEVICE)

# EVALUATION
def evaluate(model, loader, criterion):
    model.eval()
    all_targets = []
    all_preds = []
    val_loss_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)

            all_targets.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            val_loss_sum += loss.item()
            n_batches += 1

    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_targets, all_preds, average="micro", zero_division=0)
    val_loss = val_loss_sum / max(n_batches, 1)

    return micro_f1, macro_f1, val_loss

# PLOTTING
def save_training_plots(model_name, f1_history, train_loss_history, val_loss_history):
    epochs = range(1, len(f1_history) + 1)

    # Combined F1 + Validation Loss
    plt.figure(figsize=(9, 5))
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    l1 = ax1.plot(epochs, f1_history, marker='o', label='Macro F1')
    l2 = ax2.plot(epochs, val_loss_history, marker='x', linestyle='--', color='red', label='Val Loss')

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Macro F1")
    ax2.set_ylabel("Validation Loss")
    ax1.set_title(f"F1 & Validation Loss vs Epoch ({model_name})")
    ax1.grid(True)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_f1_val_loss_combined.png"))
    plt.close()

    # Train vs Val Loss
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_loss_history, marker='o', label='Train Loss')
    plt.plot(epochs, val_loss_history, marker='x', label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training & Validation Loss vs Epoch ({model_name})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_train_val_loss.png"))
    plt.close()

# TRAINING
def train_one_model(model_name, train_loader, val_loader, class_names):
    print("\n======================================")
    print(f" TRAINING MODEL: {model_name.upper()} ")
    print("======================================")

    num_classes = len(class_names)
    model = get_model(model_name, num_classes)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = GradScaler(enabled=(DEVICE == "cuda"))

    best_f1 = -1.0
    best_epoch = 0
    best_path = os.path.join(OUTPUT_DIR, f"{model_name}_best.pth")

    f1_history = []
    train_loss_history = []
    val_loss_history = []

    epochs_no_improve = 0
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

        model.train()
        epoch_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            if DEVICE == "cuda":
                with autocast(device_type="cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)
        print(f"Training Loss: {avg_train_loss:.4f}")

        micro_f1, macro_f1, val_loss = evaluate(model, val_loader, criterion)
        f1_history.append(macro_f1)
        val_loss_history.append(val_loss)

        print(f"Validation micro-F1: {micro_f1:.4f} | macro-F1: {macro_f1:.4f} | val_loss: {val_loss:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, best_path)
            print(f" → Saved new best model to {best_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"   No improvement for {epochs_no_improve} epoch(s).")

        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping triggered after {epochs_no_improve} epochs without improvement.")
            break

    total_time = time.time() - start_time

    save_training_plots(model_name, f1_history, train_loss_history, val_loss_history)

    MODEL_RESULTS[model_name] = {
        "best_f1": best_f1,
        "epoch": best_epoch,
        "time": total_time
    }

    with open(LOG_PATH, "a") as f:
        f.write(f"\nMODEL: {model_name.upper()}\n")
        f.write(f"Best Macro-F1: {best_f1:.4f} (epoch {best_epoch})\n")
        f.write(f"Training Time: {total_time:.2f} seconds\n")
        f.write(f"F1 History: {f1_history}\n")
        f.write(f"Train Loss History: {train_loss_history}\n")
        f.write(f"Val Loss History: {val_loss_history}\n")

    print(f"Finished training {model_name}. Best macro-F1 = {best_f1:.4f}")
    print(f"Total training time: {total_time:.2f} seconds")

# MAIN
def main():
    full_dataset = datasets.ImageFolder(DATASET_DIR, transform=train_transform)
    class_names = full_dataset.classes

    print(f"Detected focus classes: {class_names}")
    print(f"Total images: {len(full_dataset)}")

    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    with open(LOG_PATH, "w") as f:
        f.write("FOCUS DETECTION TRAINING LOG\n")

    for model_name in ["mobilenetv3", "resnet50", "swin_tiny"]:
        train_one_model(model_name, train_loader, val_loader, class_names)

    print("\n======================================")
    print(" TRAINING SUMMARY — BEST MODEL REPORT ")
    print("======================================")

    best_model = None
    best_score = -1.0

    for model_name, res in MODEL_RESULTS.items():
        print(f"{model_name}: Best F1 = {res['best_f1']:.4f} (epoch {res['epoch']}) | Time: {res['time']:.2f}s")
        if res["best_f1"] > best_score:
            best_score = res["best_f1"]
            best_model = model_name

    print("\n>>> OVERALL BEST MODEL:", best_model.upper())
    print(f">>> Macro-F1 Score: {best_score:.4f}")
    print(f">>> Saved at: {os.path.join(OUTPUT_DIR, f'{best_model}_best.pth')}")

    with open(LOG_PATH, "a") as f:
        f.write("\n\n=== OVERALL BEST MODEL ===\n")
        f.write(f"{best_model.upper()}: F1 = {best_score:.4f}\n")

if __name__ == "__main__":
    main()