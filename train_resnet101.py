from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import CustomEndoscopyDataset, collate_fn, TASK1_LABELS
from model import MTL_EndoscopyNet

# --- 1. CẤU HÌNH ---
IMG_SIZE = 224
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 30
BACKBONE_NAME = "resnet101"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_PRETRAINED = True

FULL_DATA_CSV = "train_metadata.csv"
MODEL_DIR = Path("trained_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL_PATH = MODEL_DIR / "resnet101_task1_best.pth"
DEFAULT_LOG_PATH = Path("logs") / "resnet101_task1.json"
DEFAULT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 1e-4

USE_SCHEDULER = True
SCHEDULER_TYPE = "cosine"
SCHEDULER_T_MIN = 10
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
SCHEDULER_MIN_LR = 1e-6

USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 7
EARLY_STOPPING_MIN_DELTA = 0.001

USE_GRADIENT_CLIPPING = True
GRADIENT_CLIP_VALUE = 1.0

NUM_CLASSES = len(TASK1_LABELS)

# --- 2. AUGMENTATION ---
train_transform = transforms.Compose(
    [
        transforms.Resize((int(IMG_SIZE * 1.1), int(IMG_SIZE * 1.1))),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
        ),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.33)),
    ]
)


# --- 3. LABEL SMOOTHING ---
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, num_classes=None):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, pred, target):
        if self.num_classes is None:
            self.num_classes = pred.size(1)

        log_probs = F.log_softmax(pred, dim=1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))


# --- 4. TRAIN LOOP ---
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    pbar = tqdm(dataloader, desc="Train", leave=False)
    for images, labels1, _, _ in pbar:
        images = images.to(device)
        labels1 = labels1.to(device)

        outputs1, _, _ = model(images)
        loss = criterion(outputs1, labels1)

        optimizer.zero_grad()
        loss.backward()

        if USE_GRADIENT_CLIPPING:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_VALUE)

        optimizer.step()

        total_loss += loss.item()
        _, preds = torch.max(outputs1, 1)
        correct += torch.sum(preds == labels1).item()
        total_samples += labels1.size(0)

        pbar.set_postfix({"Loss": loss.item(), "Acc": f"{correct / total_samples:.4f}"})

    avg_loss = total_loss / len(dataloader)
    avg_acc = correct / total_samples
    return avg_loss, avg_acc


def train_full_dataset(metadata_csv: str, model_save_path: Path, log_path: Path):
    print("\n--- Huấn luyện ResNet-101 (Task 1) ---")
    print(f"DEVICE: {DEVICE} | BACKBONE: {BACKBONE_NAME} | IMG_SIZE: {IMG_SIZE}")
    print(f"BATCH_SIZE: {BATCH_SIZE} | EPOCHS: {NUM_EPOCHS}")
    print(f"Metadata CSV: {metadata_csv}")

    dataset = CustomEndoscopyDataset(csv_file=metadata_csv, transform=train_transform)
    if len(dataset) == 0:
        raise ValueError("Metadata không chứa mẫu nào. Kiểm tra lại file CSV.")

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    print(f"  - Tổng số mẫu train: {len(dataset)}")

    model = MTL_EndoscopyNet(
        backbone_name=BACKBONE_NAME,
        pretrained=USE_PRETRAINED,
        num_task1=NUM_CLASSES,
    ).to(DEVICE)

    if LABEL_SMOOTHING > 0:
        criterion = LabelSmoothingCrossEntropy(
            smoothing=LABEL_SMOOTHING, num_classes=NUM_CLASSES
        )
        print(f"  - Sử dụng Label Smoothing ({LABEL_SMOOTHING})")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    scheduler = None
    if USE_SCHEDULER:
        if SCHEDULER_TYPE == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=SCHEDULER_T_MIN, eta_min=SCHEDULER_MIN_LR
            )
        elif SCHEDULER_TYPE == "plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=SCHEDULER_FACTOR,
                patience=SCHEDULER_PATIENCE,
                min_lr=SCHEDULER_MIN_LR,
                verbose=True,
            )
        elif SCHEDULER_TYPE == "step":
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=10, gamma=0.5
            )
        print(f"  - Sử dụng {SCHEDULER_TYPE} Learning Rate Scheduler")

    best_train_loss = float("inf")
    epochs_without_improve = 0
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    epoch_history = []

    print("\n--- Bắt đầu huấn luyện ResNet-101 Single-Task ---")
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        train_loss, train_acc = train_one_epoch(model, dataloader, criterion, optimizer, DEVICE)

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler:
            if SCHEDULER_TYPE == "plateau":
                scheduler.step(train_loss)
            else:
                scheduler.step()
        print(f"  Train: Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"  Current LR: {current_lr:.2e}")

        epoch_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "learning_rate": current_lr,
            }
        )

        if train_loss + EARLY_STOPPING_MIN_DELTA < best_train_loss:
            best_train_loss = train_loss
            epochs_without_improve = 0
            torch.save(model.state_dict(), model_save_path)
            print(
                f"  ==> Lưu best model (Train Loss: {best_train_loss:.4f}) "
                f"-> {model_save_path}"
            )
        else:
            epochs_without_improve += 1
            if USE_EARLY_STOPPING and epochs_without_improve >= EARLY_STOPPING_PATIENCE:
                print(
                    f"\n  ⏹️  Early Stopping: không cải thiện train loss sau "
                    f"{EARLY_STOPPING_PATIENCE} epochs"
                )
                break

    log_payload = {
        "config": {
            "backbone": BACKBONE_NAME,
            "image_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "metadata_csv": metadata_csv,
            "model_path": str(model_save_path),
        },
        "history": epoch_history,
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)
    print(f"Training log saved to: {log_path}")

    print("\n--- Huấn luyện hoàn tất ---")
    print(f"Best model saved at: {model_save_path}")
    print(f"Best Train Loss: {best_train_loss:.4f}")


def run():
    train_full_dataset(FULL_DATA_CSV, DEFAULT_MODEL_PATH, DEFAULT_LOG_PATH)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train ResNet-101 (Task 1 classification)"
    )
    parser.add_argument("--backbone", type=str, default=BACKBONE_NAME)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--metadata", type=str, default=FULL_DATA_CSV)
    parser.add_argument("--save-path", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--log-path", type=str, default=str(DEFAULT_LOG_PATH))
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Không dùng trọng số ImageNet cho backbone",
    )

    args = parser.parse_args()

    BACKBONE_NAME = args.backbone
    IMG_SIZE = args.img_size
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.epochs
    LEARNING_RATE = args.lr
    FULL_DATA_CSV = args.metadata
    DEFAULT_MODEL_PATH = Path(args.save_path)
    DEFAULT_LOG_PATH = Path(args.log_path)
    USE_PRETRAINED = not args.no_pretrained

    train_transform = transforms.Compose(
        [
            transforms.Resize((int(IMG_SIZE * 1.1), int(IMG_SIZE * 1.1))),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33)),
        ]
    )

    print("Training Configuration (ResNet-101 Task1):")
    print(f"  Backbone: {BACKBONE_NAME}")
    print(f"  Image Size: {IMG_SIZE}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Metadata: {FULL_DATA_CSV}")
    print(f"  Save path: {DEFAULT_MODEL_PATH}")
    print(f"  Log path : {DEFAULT_LOG_PATH}")

    run()

