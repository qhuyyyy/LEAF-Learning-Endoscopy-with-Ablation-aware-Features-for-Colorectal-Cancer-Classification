import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import CustomEndoscopyDataset, collate_fn, TASK1_LABELS, TASK2_LABELS, TASK3_LABELS
from model import MTL_EndoscopyNet


@dataclass(frozen=True)
class AblationVariant:
    description: str
    loss_weights: Tuple[float, float, float]
    active_tasks: Tuple[bool, bool, bool]


VARIANTS: Dict[str, AblationVariant] = {
    "task1": AblationVariant(
        description="Chỉ huấn luyện task chính 14 lớp.",
        loss_weights=(1.0, 0.0, 0.0),
        active_tasks=(True, False, False),
    ),
    "task1_task2": AblationVariant(
        description="Huấn luyện task chính + bổ sung nhánh bệnh lý (Task 2).",
        loss_weights=(1.0, 0.1, 0.0),
        active_tasks=(True, True, False),
    ),
    "task1_task3": AblationVariant(
        description="Huấn luyện task chính + bổ sung nhánh vị trí (Task 3).",
        loss_weights=(1.0, 0.0, 0.5),
        active_tasks=(True, False, True),
    ),
}


def build_parser():
    parser = argparse.ArgumentParser(description="Huấn luyện các biến thể ablation (Task1, Task1+2, Task1+3) trên toàn bộ CRCCD.")
    parser.add_argument(
        "--variant",
        type=str,
        choices=VARIANTS.keys(),
        required=True,
        help="Biến thể mô hình cần huấn luyện.",
    )
    parser.add_argument("--metadata", type=str, default="train_metadata.csv", help="CSV metadata sử dụng để train.")
    parser.add_argument("--img-size", type=int, default=224, help="Kích thước ảnh (phải khớp với backbone).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size huấn luyện.")
    parser.add_argument("--epochs", type=int, default=30, help="Số epoch huấn luyện.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate cho optimizer.")
    parser.add_argument("--backbone", type=str, default="efficientnet_b2", help="Tên backbone trong timm.")
    parser.add_argument("--num-workers", type=int, default=4, help="Số lượng worker cho DataLoader.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Thư mục lưu checkpoint và log cho từng biến thể (nếu không dùng --save-path và --log-path).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Đường dẫn lưu checkpoint tốt nhất (best_model.pth).",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="Đường dẫn lưu log JSON (training_log.json).",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Sử dụng trọng số ImageNet cho backbone.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn checkpoint để tiếp tục huấn luyện.",
    )
    return parser


def make_transforms(img_size: int):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform


def compute_metrics(preds, labels, active):
    if not active:
        return None
    correct = torch.sum(preds == labels).item()
    total = labels.size(0)
    return correct, total


def train_epoch(model, dataloader, criterion, optimizer, device, loss_weights, active_tasks):
    model.train()
    total_loss = 0.0
    metrics_accumulators = {
        "task1": {"correct": 0, "total": 0} if active_tasks[0] else None,
        "task2": {"correct": 0, "total": 0} if active_tasks[1] else None,
        "task3": {"correct": 0, "total": 0} if active_tasks[2] else None,
    }

    pbar = tqdm(dataloader, desc="Train", leave=False)
    for images, labels1, labels2, labels3 in pbar:
        images = images.to(device)
        labels1 = labels1.to(device)
        labels2 = labels2.to(device)
        labels3 = labels3.to(device)

        outputs1, outputs2, outputs3 = model(images)

        loss1 = criterion(outputs1, labels1) if active_tasks[0] else torch.zeros((), device=device)
        loss2 = criterion(outputs2, labels2) if active_tasks[1] else torch.zeros((), device=device)
        loss3 = criterion(outputs3, labels3) if active_tasks[2] else torch.zeros((), device=device)

        total_epoch_loss = (
            loss_weights[0] * loss1 +
            loss_weights[1] * loss2 +
            loss_weights[2] * loss3
        )

        optimizer.zero_grad()
        total_epoch_loss.backward()
        optimizer.step()

        total_loss += total_epoch_loss.item()

        with torch.no_grad():
            if active_tasks[0]:
                preds1 = outputs1.argmax(dim=1)
                correct, total = compute_metrics(preds1, labels1, True)
                metrics_accumulators["task1"]["correct"] += correct
                metrics_accumulators["task1"]["total"] += total
            if active_tasks[1]:
                preds2 = outputs2.argmax(dim=1)
                correct, total = compute_metrics(preds2, labels2, True)
                metrics_accumulators["task2"]["correct"] += correct
                metrics_accumulators["task2"]["total"] += total
            if active_tasks[2]:
                preds3 = outputs3.argmax(dim=1)
                correct, total = compute_metrics(preds3, labels3, True)
                metrics_accumulators["task3"]["correct"] += correct
                metrics_accumulators["task3"]["total"] += total

        display_metrics = {
            "Loss": total_epoch_loss.item(),
        }
        if active_tasks[0]:
            display_metrics["Acc_T1"] = f"{metrics_accumulators['task1']['correct'] / metrics_accumulators['task1']['total']:.4f}"
        if active_tasks[1]:
            display_metrics["Acc_T2"] = f"{metrics_accumulators['task2']['correct'] / metrics_accumulators['task2']['total']:.4f}"
        if active_tasks[2]:
            display_metrics["Acc_T3"] = f"{metrics_accumulators['task3']['correct'] / metrics_accumulators['task3']['total']:.4f}"
        pbar.set_postfix(display_metrics)

    avg_loss = total_loss / len(dataloader)
    avg_metrics = {}
    for task_name, stats in metrics_accumulators.items():
        if stats is not None and stats["total"] > 0:
            avg_metrics[task_name] = stats["correct"] / stats["total"]

    return avg_loss, avg_metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    return " | ".join(f"{task.upper()}: {value:.4f}" for task, value in metrics.items())


def main():
    parser = build_parser()
    args = parser.parse_args()
    variant = VARIANTS[args.variant]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Xử lý đường dẫn: ưu tiên --save-path và --log-path, nếu không có thì dùng --output-dir
    if args.save_path or args.log_path:
        # Nếu có chỉ định trực tiếp save-path hoặc log-path
        if args.save_path:
            checkpoint_path = Path(args.save_path)
        else:
            # Nếu không có save-path nhưng có log-path, tạo save-path từ log-path
            checkpoint_path = Path(args.log_path).parent / "best_model.pth"
        
        if args.log_path:
            log_path = Path(args.log_path)
        else:
            # Nếu không có log-path nhưng có save-path, tạo log-path từ save-path
            log_path = Path(args.save_path).parent / "training_log.json"
        
        # Tạo thư mục cha nếu cần
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        # Fallback về output-dir (tương thích ngược)
        output_dir = args.output_dir or "ablation_checkpoints"
        output_root = Path(output_dir) / args.variant
        output_root.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_root / "best_model.pth"
        log_path = output_root / "training_log.json"

    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Không tìm thấy metadata: {metadata_path}")

    print(f"=== Huấn luyện biến thể: {args.variant} ===")
    print(variant.description)
    print(f"DEVICE: {device}")
    print(f"Backbone: {args.backbone}")
    print(f"Ảnh size: {args.img_size}")
    print(f"Batch size: {args.batch_size}, Epochs: {args.epochs}")
    print(f"Save path: {checkpoint_path}")
    print(f"Log path: {log_path}")

    train_transform = make_transforms(args.img_size)
    train_dataset = CustomEndoscopyDataset(csv_file=metadata_path, transform=train_transform)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = MTL_EndoscopyNet(
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        num_task1=len(TASK1_LABELS),
        num_task2=len(TASK2_LABELS),
        num_task3=len(TASK3_LABELS),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    start_epoch = 0
    best_train_metric = 0.0
    epoch_history = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        best_train_metric = ckpt.get("best_train_metric", 0.0)
        print(f"Tiếp tục từ checkpoint: {args.resume} (epoch {start_epoch}, best={best_train_metric:.4f})")
        if args.warmup_task1_epochs > 0:
            print("[Cảnh báo] --warmup-task1-epochs bị bỏ qua vì đang resume từ checkpoint.")
            args.warmup_task1_epochs = 0

    use_warmup = (
        args.warmup_task1_epochs > 0
        and variant.active_tasks != (True, False, False)
        and args.resume is None
    )

    total_epochs = args.epochs + (args.warmup_task1_epochs if use_warmup else 0)
    current_epoch_idx = start_epoch

    print("Bắt đầu huấn luyện...")
    stage_plan = []
    if use_warmup:
        stage_plan.append({
            "name": "warmup",
            "epochs": args.warmup_task1_epochs,
            "loss_weights": (1.0, 0.0, 0.0),
            "active_tasks": (True, False, False),
        })
    stage_plan.append({
        "name": "main",
        "epochs": args.epochs,
        "loss_weights": variant.loss_weights,
        "active_tasks": variant.active_tasks,
    })

    for stage in stage_plan:
        stage_name = stage["name"]
        for stage_epoch in range(stage["epochs"]):
            if current_epoch_idx >= total_epochs:
                break

            print(f"\n[{stage_name.upper()}] Epoch {current_epoch_idx + 1}/{total_epochs}")
            train_loss, train_metrics = train_epoch(
                model, train_loader, criterion, optimizer, device,
                stage["loss_weights"], stage["active_tasks"]
            )
        
            current_lr = optimizer.param_groups[0]['lr']
        
            print(f"  Train Loss: {train_loss:.4f}")
            if train_metrics:
                print(f"  Train Metrics: {format_metrics(train_metrics)}")
            print(f"  Current LR: {current_lr:.2e}")

            # Lưu thông tin epoch vào history (giống format train.py)
            epoch_entry = {
                "epoch": current_epoch_idx + 1,
                "stage": stage_name,
                "train_loss": train_loss,
                "train_acc_task1": train_metrics.get("task1", None) if train_metrics else None,
                "train_acc_task2": train_metrics.get("task2", None) if train_metrics else None,
                "train_acc_task3": train_metrics.get("task3", None) if train_metrics else None,
                "learning_rate": current_lr
            }
            epoch_history.append(epoch_entry)

            current_train_primary = train_metrics.get("task1", 0.0) if train_metrics else 0.0
            if current_train_primary > best_train_metric:
                best_train_metric = current_train_primary
                torch.save(model.state_dict(), checkpoint_path)
                # Lưu last_checkpoint.pt vào cùng thư mục với checkpoint_path
                last_checkpoint_path = checkpoint_path.parent / "last_checkpoint.pt"
                torch.save(
                    {
                        "epoch": current_epoch_idx + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_train_metric": best_train_metric,
                    },
                    last_checkpoint_path,
                )
                print(f"  ==> Đã lưu mô hình tốt nhất (Train Acc Task1: {best_train_metric:.4f}) -> {checkpoint_path}")

            current_epoch_idx += 1

    # Lưu log vào JSON file (giống train.py)
    log_payload = {
        "config": {
            "variant": args.variant,
            "description": variant.description,
            "backbone": args.backbone,
            "image_size": args.img_size,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "loss_weights": list(variant.loss_weights),
            "active_tasks": list(variant.active_tasks),
            "pretrained": args.pretrained,
            "metadata_csv": str(metadata_path),
            "model_path": str(checkpoint_path)
        },
        "history": epoch_history
    }

    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_payload, f, indent=2)
    print(f"Training log saved to: {log_path}")

    print("\nHuấn luyện hoàn tất.")
    print(f"Mô hình tốt nhất (Train Task1 Acc = {best_train_metric:.4f}) đã lưu tại: {checkpoint_path}")


if __name__ == "__main__":
    main()

