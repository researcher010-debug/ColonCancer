import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve, precision_recall_curve, average_precision_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from architecture import C3DVS_MFFCCD

DATA_DIR = Path("Data/preprocessed")
MODEL_DIR = Path("model")
OUTPUT_DIR = Path("evaluation")
BATCH_SIZE = 5
SEED = 42
VALIDATION_SIZE = 0.10
NUM_WORKERS = 0
CLASS_NAMES = ["Colon-ACA", "Colon-N"]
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

def load_dataset():
    image_paths, labels = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = DATA_DIR / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")
        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                image_paths.append(str(path))
                labels.append(label)
    if not image_paths:
        raise ValueError(f"No images found in {DATA_DIR}")
    return np.array(image_paths), np.array(labels)

def create_dataloaders():
    image_paths, labels = load_dataset()
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        image_paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    train_paths, _, train_labels, _ = train_test_split(
        train_paths, train_labels, test_size=VALIDATION_SIZE, stratify=train_labels, random_state=SEED
    )
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_dataset = ColonHistologyDataset(train_paths, train_labels, transform)
    test_dataset = ColonHistologyDataset(test_paths, test_labels, transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")
    return train_loader, test_loader

def load_model():
    checkpoint_path = MODEL_DIR / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Trained model not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model = C3DVS_MFFCCD(num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    print(f"Loaded checkpoint from epoch: {checkpoint['epoch']}")
    return model

def predict(model, loader):
    all_labels, all_predictions, all_probabilities = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probabilities = outputs["probabilities"]
            predictions = probabilities.argmax(dim=1)
            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    return np.array(all_labels), np.array(all_predictions), np.array(all_probabilities)

def calculate_metrics(labels, predictions, probabilities):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_score": f1_score(labels, predictions, average="macro", zero_division=0),
        "auc": roc_auc_score(labels, probabilities[:, 1]),
        "average_precision": average_precision_score(labels, probabilities[:, 1])
    }

def save_metrics(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "evaluation_metrics.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Dataset", "Accuracy", "Precision", "Recall", "F1-Score", "AUC", "Average Precision"])
        for name, metrics in results.items():
            writer.writerow([name, *[metrics[key] for key in ["accuracy", "precision", "recall", "f1_score", "auc", "average_precision"]]])

def plot_confusion_matrix(labels, predictions, dataset_name):
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="Blues")
    plt.title(f"{dataset_name} Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], CLASS_NAMES, rotation=15)
    plt.yticks([0, 1], CLASS_NAMES)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset_name.lower()}_confusion_matrix.png", dpi=300)
    plt.close()

def plot_roc_curve(labels, probabilities, dataset_name):
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities[:, 1])
    auc_score = roc_auc_score(labels, probabilities[:, 1])
    plt.figure(figsize=(6, 5))
    plt.plot(false_positive_rate, true_positive_rate, label=f"AUC = {auc_score:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{dataset_name} ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset_name.lower()}_roc_curve.png", dpi=300)
    plt.close()

def plot_precision_recall_curve(labels, probabilities, dataset_name):
    precision, recall, _ = precision_recall_curve(labels, probabilities[:, 1])
    ap_score = average_precision_score(labels, probabilities[:, 1])
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AP = {ap_score:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{dataset_name} Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset_name.lower()}_pr_curve.png", dpi=300)
    plt.close()

def save_classification_report(labels, predictions, dataset_name):
    report = classification_report(labels, predictions, target_names=CLASS_NAMES, digits=4, zero_division=0)
    with open(OUTPUT_DIR / f"{dataset_name.lower()}_classification_report.txt", "w") as file:
        file.write(report)

def plot_training_history():
    history_path = MODEL_DIR / "training_history.npy"
    if not history_path.exists():
        print("Training history not found. Skipping training curves.")
        return
    history = np.load(history_path, allow_pickle=True).item()
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300)
    plt.close()
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_curve.png", dpi=300)
    plt.close()

def evaluate_model():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader = create_dataloaders()
    model = load_model()
    results = {}
    for dataset_name, loader in [("Training", train_loader), ("Testing", test_loader)]:
        labels, predictions, probabilities = predict(model, loader)
        metrics = calculate_metrics(labels, predictions, probabilities)
        results[dataset_name] = metrics
        plot_confusion_matrix(labels, predictions, dataset_name)
        plot_roc_curve(labels, probabilities, dataset_name)
        plot_precision_recall_curve(labels, probabilities, dataset_name)
        save_classification_report(labels, predictions, dataset_name)
        print(f"\n{dataset_name} Results")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
    save_metrics(results)
    plot_training_history()
    print(f"\nEvaluation results saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    evaluate_model()