from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import CustomEndoscopyDataset, collate_fn, TASK1_LABELS, TASK2_LABELS, TASK3_LABELS
from model import MTL_EndoscopyNet

IMG_SIZE = 224       # Kích thước ảnh input (224x224 - phổ biến và tiết kiệm bộ nhớ)
BATCH_SIZE = 16      # Giảm xuống 8 hoặc 4 nếu bạn gặp lỗi "Out of Memory"
LEARNING_RATE = 1e-4 # Learning rate
NUM_EPOCHS = 30      # Số epochs để huấn luyện (bắt đầu với 30)
BACKBONE_NAME = 'efficientnet_b2' # Phải khớp với model.py
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_PRETRAINED = True

# Đường dẫn file
FULL_DATA_CSV = 'train_metadata.csv'  # Metadata chứa toàn bộ ảnh CRCCD
MODEL_DIR = Path('trained_models')
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL_PATH = MODEL_DIR / 'best_full_model.pth'
DEFAULT_LOG_PATH = MODEL_DIR / 'training_log.json'

# Trọng số cho 3 hàm Loss (w1, w2, w3 trong README)
# Giữ Task 1 (chính) là 1.0, giảm các task phụ
LOSS_WEIGHT_TASK1 = 1.0
LOSS_WEIGHT_TASK2 = 0.1
LOSS_WEIGHT_TASK3 = 0.5

# Label Smoothing: Làm mềm targets để tránh overconfidence (quan trọng với dataset nhỏ)
LABEL_SMOOTHING = 0.1  # 0.0 = không smoothing, 0.1-0.2 = smoothing vừa phải

# Weight Decay cho regularization
WEIGHT_DECAY = 1e-4

# Learning Rate Scheduler
USE_SCHEDULER = True          # Bật Learning Rate Scheduler
SCHEDULER_TYPE = 'cosine'     # 'cosine', 'plateau', hoặc 'step'
SCHEDULER_T_MIN = 10          # Cho CosineAnnealingLR (epochs)
SCHEDULER_PATIENCE = 5        # Cho ReduceLROnPlateau (epochs)
SCHEDULER_FACTOR = 0.5        # Factor giảm LR cho ReduceLROnPlateau
SCHEDULER_MIN_LR = 1e-6       # Learning rate tối thiểu

# Early Stopping
USE_EARLY_STOPPING = True     # Bật Early Stopping
EARLY_STOPPING_PATIENCE = 7   # Số epochs chờ đợi trước khi dừng
EARLY_STOPPING_MIN_DELTA = 0.001  # Cải thiện tối thiểu để coi là cải thiện

# Gradient Clipping (để ổn định training)
USE_GRADIENT_CLIPPING = True
GRADIENT_CLIP_VALUE = 1.0     # Clip gradient tại giá trị này

# Lấy số lượng lớp từ file dataset.py (để đảm bảo nhất quán)
NUM_TASK1 = len(TASK1_LABELS)
NUM_TASK2 = len(TASK2_LABELS)
NUM_TASK3 = len(TASK3_LABELS)

# --- 3. ĐỊNH NGHĨA DATA TRANSFORMS ---

# Augmentation mạnh hơn cho training (quan trọng với dataset nhỏ)
train_transform = transforms.Compose([
    transforms.Resize((int(IMG_SIZE * 1.1), int(IMG_SIZE * 1.1))),  # Resize lớn hơn trước
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),  # Random crop
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),  # Thêm vertical flip
    transforms.RandomRotation(degrees=30),  # Tăng rotation
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Random translation
    transforms.RandomGrayscale(p=0.1),  # Thỉnh thoảng grayscale
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))  # Random erasing
])

# --- 4. LABEL SMOOTHING LOSS ---

class LabelSmoothingCrossEntropy(nn.Module):
    """Cross Entropy Loss với Label Smoothing"""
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

# --- 5. HÀM HUẤN LUYỆN (TRAIN) VÀ ĐÁNH GIÁ (VALIDATE) ---

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Huấn luyện mô hình trong 1 epoch."""
    model.train() # Chuyển mô hình sang chế độ training
    
    total_loss = 0.0
    correct_task1, correct_task2, correct_task3 = 0, 0, 0
    total_samples = 0
    
    # Sử dụng tqdm để tạo thanh tiến trình
    pbar = tqdm(dataloader, desc="Train", leave=False)
    for (images, labels1, labels2, labels3) in pbar:
        # Chuyển dữ liệu lên DEVICE (GPU/CPU)
        images = images.to(device)
        labels1 = labels1.to(device)
        labels2 = labels2.to(device)
        labels3 = labels3.to(device)
        
        # 1. Forward pass
        outputs1, outputs2, outputs3 = model(images)
        
        # 2. Tính 3 hàm loss riêng lẻ (criterion là function wrapper)
        loss1, loss2, loss3 = criterion(outputs1, labels1, outputs2, labels2, outputs3, labels3)
        
        # 3. Tính loss tổng (weighted sum)
        total_epoch_loss = (LOSS_WEIGHT_TASK1 * loss1) + \
                           (LOSS_WEIGHT_TASK2 * loss2) + \
                           (LOSS_WEIGHT_TASK3 * loss3)
                           
        # 4. Backpropagation
        optimizer.zero_grad()         # Xóa gradient cũ
        total_epoch_loss.backward()   # Tính gradient mới
        
        # Gradient Clipping để ổn định training
        if USE_GRADIENT_CLIPPING:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_VALUE)
        
        optimizer.step()              # Cập nhật trọng số
        
        # 5. Tính toán các chỉ số (metrics)
        total_loss += total_epoch_loss.item()
        
        # Lấy dự đoán (lấy index của giá trị lớn nhất)
        _, preds1 = torch.max(outputs1, 1)
        _, preds2 = torch.max(outputs2, 1)
        _, preds3 = torch.max(outputs3, 1)
        
        # Đếm số dự đoán đúng
        correct_task1 += torch.sum(preds1 == labels1).item()
        correct_task2 += torch.sum(preds2 == labels2).item()
        correct_task3 += torch.sum(preds3 == labels3).item()
        
        total_samples += labels1.size(0)
        
        # Cập nhật thanh tiến trình
        pbar.set_postfix({
            'Loss': total_epoch_loss.item(),
            'Acc1': f"{correct_task1/total_samples:.4f}"
        })

    # Trả về loss và accuracy trung bình
    avg_loss = total_loss / len(dataloader)
    avg_acc1 = correct_task1 / total_samples
    avg_acc2 = correct_task2 / total_samples
    avg_acc3 = correct_task3 / total_samples
    
    return avg_loss, avg_acc1, avg_acc2, avg_acc3


def train_full_dataset(metadata_csv: str, model_save_path: Path, log_path: Path):
    print(f"\n--- Huấn luyện trên toàn bộ CRCCD ---")
    print(f"DEVICE: {DEVICE} | BACKBONE: {BACKBONE_NAME} | IMG_SIZE: {IMG_SIZE}")
    print(f"BATCH_SIZE: {BATCH_SIZE} | EPOCHS: {NUM_EPOCHS}")
    print(f"Metadata CSV: {metadata_csv}")
    
    full_dataset = CustomEndoscopyDataset(csv_file=metadata_csv, transform=train_transform)
    
    if len(full_dataset) == 0:
        raise ValueError("Metadata không chứa mẫu nào. Kiểm tra lại file CSV.")
    
    train_loader = DataLoader(
        dataset=full_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    print(f"  - Tổng số mẫu train: {len(full_dataset)}")
    
    model = MTL_EndoscopyNet(
        backbone_name=BACKBONE_NAME,
        pretrained=USE_PRETRAINED,
        num_task1=NUM_TASK1,
        num_task2=NUM_TASK2,
        num_task3=NUM_TASK3
    ).to(DEVICE)
    
    if LABEL_SMOOTHING > 0:
        criterion_task1 = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING, num_classes=NUM_TASK1)
        criterion_task2 = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING, num_classes=NUM_TASK2)
        criterion_task3 = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING, num_classes=NUM_TASK3)
        print(f"  - Sử dụng Label Smoothing ({LABEL_SMOOTHING})")
    else:
        criterion_task1 = nn.CrossEntropyLoss()
        criterion_task2 = nn.CrossEntropyLoss()
        criterion_task3 = nn.CrossEntropyLoss()
    
    def combined_criterion(outputs1, labels1, outputs2, labels2, outputs3, labels3):
        loss1 = criterion_task1(outputs1, labels1)
        loss2 = criterion_task2(outputs2, labels2)
        loss3 = criterion_task3(outputs3, labels3)
        return loss1, loss2, loss3
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    scheduler = None
    if USE_SCHEDULER:
        if SCHEDULER_TYPE == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=SCHEDULER_T_MIN, eta_min=SCHEDULER_MIN_LR
            )
        elif SCHEDULER_TYPE == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=SCHEDULER_FACTOR,
                patience=SCHEDULER_PATIENCE, min_lr=SCHEDULER_MIN_LR, verbose=True
            )
        elif SCHEDULER_TYPE == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=10, gamma=0.5
            )
        print(f"  - Sử dụng {SCHEDULER_TYPE} Learning Rate Scheduler")
    
    best_train_loss = float('inf')
    epochs_without_improve = 0
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    
    epoch_history = []

    print("\n--- Bắt đầu Vòng lặp Huấn luyện (không validation/test) ---")
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        train_loss, train_acc1, train_acc2, train_acc3 = train_one_epoch(
            model, train_loader, combined_criterion, optimizer, DEVICE
        )
        
        print(f"  Train: Loss: {train_loss:.4f} | Acc_T1: {train_acc1:.4f} | Acc_T2: {train_acc2:.4f} | Acc_T3: {train_acc3:.4f}")
        
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler:
            if SCHEDULER_TYPE == 'plateau':
                scheduler.step(train_loss)
            else:
                scheduler.step()
            print(f"  Current LR: {current_lr:.2e}")
        else:
            print(f"  Current LR: {current_lr:.2e}")

        epoch_history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc_task1": train_acc1,
            "train_acc_task2": train_acc2,
            "train_acc_task3": train_acc3,
            "learning_rate": current_lr
        })
        
        if train_loss + EARLY_STOPPING_MIN_DELTA < best_train_loss:
            best_train_loss = train_loss
            epochs_without_improve = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"  ==> Lưu best model (Train Loss: {best_train_loss:.4f}) -> {model_save_path}")
        else:
            epochs_without_improve += 1
            if USE_EARLY_STOPPING and epochs_without_improve >= EARLY_STOPPING_PATIENCE:
                print(f"\n  ⏹️  Early Stopping: không cải thiện train loss sau {EARLY_STOPPING_PATIENCE} epochs")
                break
    
    log_payload = {
        "config": {
            "backbone": BACKBONE_NAME,
            "image_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "metadata_csv": metadata_csv,
            "model_path": str(model_save_path)
        },
        "history": epoch_history
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_payload, f, indent=2)
    print(f"Training log saved to: {log_path}")

    print("\n--- Huấn luyện hoàn tất ---")
    print(f"Best model saved at: {model_save_path}")
    print(f"Best Train Loss: {best_train_loss:.4f}")


def run():
    train_full_dataset(FULL_DATA_CSV, DEFAULT_MODEL_PATH, DEFAULT_LOG_PATH)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train MTL Endoscopy Model (full dataset, no validation)')
    parser.add_argument('--backbone', type=str, default=BACKBONE_NAME, help='Backbone name (e.g., efficientnet_b4)')
    parser.add_argument('--img-size', type=int, default=IMG_SIZE, help='Input image size')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='Batch size')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help='Learning rate')
    parser.add_argument('--metadata', type=str, default=FULL_DATA_CSV, help='Path to metadata CSV chứa toàn bộ CRCCD')
    parser.add_argument('--save-path', type=str, default=str(DEFAULT_MODEL_PATH), help='Đường dẫn lưu checkpoint tốt nhất')
    parser.add_argument('--log-path', type=str, default=str(DEFAULT_LOG_PATH), help='Đường dẫn lưu log JSON')
    parser.add_argument('--no-pretrained', action='store_true', help='Không sử dụng trọng số ImageNet cho backbone')
    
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
    
    train_transform = transforms.Compose([
        transforms.Resize((int(IMG_SIZE * 1.1), int(IMG_SIZE * 1.1))),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
    ])
    
    print(f"Training Configuration:")
    print(f"  Backbone: {BACKBONE_NAME}")
    print(f"  Image Size: {IMG_SIZE}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Metadata: {FULL_DATA_CSV}")
    print(f"  Save path: {DEFAULT_MODEL_PATH}")
    print(f"  Log path : {DEFAULT_LOG_PATH}")
    
    run()