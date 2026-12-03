import os
import random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from architecture import C3DVS_MFFCCD, reset_random

DATA_DIR = Path("Data/preprocessed")
MODEL_DIR = Path("model")
BATCH_SIZE = 5
EPOCHS = 3000
LEARNING_RATE = 0.01
MOMENTUM = 0.9
VALIDATION_SIZE = 0.10
SEED = 42
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ColonHistologyDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.long)

def load_dataset(data_dir=DATA_DIR):
    class_names = ["Colon-ACA", "Colon-N"]
    image_paths, labels = [], []
    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")
        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                image_paths.append(str(path))
                labels.append(label)
    if not image_paths:
        raise ValueError(f"No images found in {data_dir}")
    return np.array(image_paths), np.array(labels), class_names

def create_dataloaders():
    image_paths, labels, class_names = load_dataset()
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        image_paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_paths, train_labels, test_size=VALIDATION_SIZE, stratify=train_labels, random_state=SEED
    )
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_dataset = ColonHistologyDataset(train_paths, train_labels, transform)
    val_dataset = ColonHistologyDataset(val_paths, val_labels, transform)
    test_dataset = ColonHistologyDataset(test_paths, test_labels, transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Testing images: {len(test_dataset)}")
    return train_loader, val_loader, test_loader, class_names

def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, classification_loss, reconstruction_loss = 0.0, 0.0, 0.0
    correct, total = 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            losses = model.compute_loss(outputs, labels)
            loss = losses["total_loss"]
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            classification_loss += losses["classification_loss"].item() * batch_size
            reconstruction_loss += losses["reconstruction_loss"].item() * batch_size
            predictions = outputs["logits"].argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += batch_size
    return {
        "loss": total_loss / total,
        "classification_loss": classification_loss / total,
        "reconstruction_loss": reconstruction_loss / total,
        "accuracy": correct / total
    }

def train_model():
    reset_random(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader, class_names = create_dataloaders()
    model = C3DVS_MFFCCD(num_classes=len(class_names), pretrained=True).to(DEVICE)
    optimizer = torch.optim.SGD(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        momentum=MOMENTUM
    )
    history = {
        "train_loss": [], "val_loss": [],
        "train_accuracy": [], "val_accuracy": [],
        "train_classification_loss": [], "val_classification_loss": [],
        "train_reconstruction_loss": [], "val_reconstruction_loss": []
    }
    best_val_loss = float("inf")
    for epoch in range(EPOCHS):
        train_metrics = run_epoch(model, train_loader, optimizer)
        val_metrics = run_epoch(model, val_loader)
        for key in ["loss", "accuracy", "classification_loss", "reconstruction_loss"]:
            history[f"train_{key}"].append(train_metrics[key])
            history[f"val_{key}"].append(val_metrics[key])
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "class_names": class_names
            }, MODEL_DIR / "best_model.pth")
        np.save(MODEL_DIR / "training_history.npy", history)
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"Train Acc: {train_metrics['accuracy']:.4f} "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"Val Acc: {val_metrics['accuracy']:.4f}"
        )
    checkpoint = torch.load(MODEL_DIR / "best_model.pth", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Best model selected at epoch: {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")
    print("Training completed. The independent test loader is reserved for model_evaluation.py.")
    return model, history

if __name__ == "__main__":
    train_model()