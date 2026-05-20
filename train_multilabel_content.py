# IMPORTS
import os
import csv

import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models

import timm
from sklearn.metrics import f1_score

import matplotlib.pyplot as plt
import time

from torch.amp import autocast, GradScaler

# CONFIG
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
'''
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
print("Using device:", DEVICE)
'''

CSV_PATH = "labels_multilabel.csv"
DATASET_DIR = "dataset"
OUTPUT_DIR = "models/content_multilabel"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_RESULTS = {}  # model_name -> {"best_f1": float, "epoch": int, "time": float}
LOG_PATH = os.path.join(OUTPUT_DIR, "training_log.txt")

# DATASET
class MultiLabelImageDataset(Dataset):
    def __init__(self, csv_path, dataset_dir, transform=None):
        self.dataset_dir = dataset_dir
        self.transform = transform

        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)

        self.header = rows[0]
        self.categories = self.header[1:]
        self.num_classes = len(self.categories)

        self.samples = []
        for row in rows[1:]:
            fname = row[0]
            labels = np.array(list(map(int, row[1:])), dtype=np.float32)
            self.samples.append((fname, labels))

    def __len__(self):
        return len(self.samples)

    def _find_image_path(self, filename, labels):
        # find image by scanning folders of active labels
        for cat, lab in zip(self.categories, labels):
            if lab == 1:
                path = os.path.join(self.dataset_dir, cat, filename)
                if os.path.exists(path):
                    return path

        # fallback search
        for cat in self.categories:
            path = os.path.join(self.dataset_dir, cat, filename)
            if os.path.exists(path):
                return path

        raise FileNotFoundError(f"Could not locate file {filename}")

    def __getitem__(self, idx):
        fname, labels = self.samples[idx]
        img_path = self._find_image_path(fname, labels)
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(labels, dtype=torch.float32)

# MODELS
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def get_model(model_name, num_classes):
    if model_name == "simple":
        model = SimpleCNN(num_classes)

    elif model_name == "resnet50":
        model = models.resnet50(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "vit":
        model = timm.create_model("vit_base_patch16_224", pretrained=True)
        model.head = nn.Linear(model.head.in_features, num_classes)

    else:
        raise ValueError("Unknown model")

    return model.to(DEVICE)

# CLASS WEIGHTS FOR BALANCING
def compute_pos_weight(csv_path):
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    pos_counts = np.zeros(len(rows[0]) - 1)
    total = len(rows) - 1

    for row in rows[1:]:
        labels = np.array(list(map(int, row[1:])))
        pos_counts += labels

    neg_counts = total - pos_counts
    pos_counts = np.clip(pos_counts, 1, None)

    return torch.tensor(neg_counts / pos_counts, dtype=torch.float32).to(DEVICE)


# EVALUATION (F1 + VAL LOSS)
def evaluate(model, loader, criterion):
    model.eval()
    all_targets = []
    all_preds = []
    val_loss_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()

            all_targets.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

            val_loss_sum += loss.item()
            n_batches += 1

    all_targets = np.vstack(all_targets)
    all_preds = np.vstack(all_preds)

    micro = f1_score(all_targets, all_preds, average="micro", zero_division=0)
    macro = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    val_loss = val_loss_sum / max(n_batches, 1)

    return micro, macro, val_loss

# TRAINING
def train_one_model(model_name, dataset, categories, num_epochs=40, patience=8, min_delta=0.0):

    print("\n======================================")
    print(f" TRAINING MODEL: {model_name.upper()} ")
    print("======================================")

    num_classes = len(categories)

    # Dataset split
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=8)
    val_loader   = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=8)

    model = get_model(model_name, num_classes)
    pos_weight = compute_pos_weight(CSV_PATH)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    scaler = GradScaler()

    best_f1 = -1.0
    best_epoch = 0
    best_path = os.path.join(OUTPUT_DIR, f"{model_name}_best.pth")

    # Tracking lists
    f1_history = []
    train_loss_history = []
    val_loss_history = []

    # Early stopping counters
    epochs_no_improve = 0

    # Start timing
    start_time = time.time()

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        model.train()
        epoch_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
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

        # Training loss for this epoch
        avg_train_loss = epoch_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)
        print(f"Training Loss: {avg_train_loss:.4f}")

        # VALIDATION: F1 + val loss
        micro, macro, val_loss = evaluate(model, val_loader, criterion)
        f1_history.append(macro)
        val_loss_history.append(val_loss)
        print(f"Validation micro-F1: {micro:.4f} | macro-F1: {macro:.4f} | val_loss: {val_loss:.4f}")

        # Check for improvement
        if macro > best_f1 + min_delta:
            best_f1 = macro
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_path)
            print(f" → Saved new best model to {best_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"   No improvement for {epochs_no_improve} epoch(s).")

        # Early stopping condition
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping triggered after {epochs_no_improve} epochs without improvement.")
            break

    # End timing
    total_time = time.time() - start_time

    # Save graphs
    save_training_plots(model_name, f1_history, train_loss_history, val_loss_history)

    # Log results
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

# PLOT HELPER FUNCTION
def save_training_plots(model_name, f1_history, train_loss_history, val_loss_history):
    epochs = range(1, len(f1_history) + 1)

    # 1) Combined F1 + Val Loss on one graph (dual-axis)
    plt.figure(figsize=(9, 5))
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    l1 = ax1.plot(epochs, f1_history, marker='o', label='Macro F1', linestyle='-')
    l2 = ax2.plot(epochs, val_loss_history, marker='x', label='Val Loss', color='red', linestyle='--')

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Macro F1 Score")
    ax2.set_ylabel("Validation Loss")

    ax1.set_title(f"F1 & Validation Loss vs Epoch ({model_name})")
    ax1.grid(True)

    # Build a joint legend
    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc='best')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_f1_val_loss_combined.png"))
    plt.close()

    # 2) Train vs Val Loss (separate plot)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_loss_history, marker='o', label='Train Loss')
    plt.plot(epochs, val_loss_history, marker='x', label='Val Loss')
    plt.title(f"Training & Validation Loss vs Epoch ({model_name})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_train_val_loss.png"))
    plt.close()

    print(f"Saved F1/val-loss combined and loss curves for {model_name}")

# MAIN
def main():
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    dataset = MultiLabelImageDataset(CSV_PATH, DATASET_DIR, transform)
    categories = dataset.categories

    print(f"Detected categories: {categories}")
    print(f"Total images: {len(dataset)}")

    # Train all three models sequentially
    for model_name in ["simple", "resnet50", "vit"]:
        train_one_model(model_name, dataset, categories)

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
    print(f">>> Saved at: models/content_multilabel/{best_model}_best.pth")

    with open(LOG_PATH, "a") as f:
        f.write("\n\n=== OVERALL BEST MODEL ===\n")
        f.write(f"{best_model.upper()}: F1 = {best_score:.4f}\n")

if __name__ == "__main__":
    main()