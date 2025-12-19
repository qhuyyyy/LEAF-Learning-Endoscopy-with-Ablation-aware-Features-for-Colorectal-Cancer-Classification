"""
Training script for LEAF using a Swin Transformer backbone.
"""
from pathlib import Path
import argparse

from torchvision import transforms

import train as base_train


def build_transforms(img_size: int):
    return transforms.Compose([
        transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.33)),
    ])


def main():
    parser = argparse.ArgumentParser(
        description="Train LEAF (multi-task) with a Swin Transformer backbone."
    )
    parser.add_argument("--metadata", type=str, default="train_metadata.csv",
                        help="Path to CRCCD metadata CSV.")
    parser.add_argument("--save-path", type=str,
                        default="trained_models/swin_tiny_full.pth",
                        help="Checkpoint path.")
    parser.add_argument("--log-path", type=str,
                        default="logs/swin_tiny_full.json",
                        help="Training log path (JSON).")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Input image size.")
    parser.add_argument("--batch-size", type=int, default=12,
                        help="Batch size.")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of epochs.")
    parser.add_argument("--lr", type=float, default=4e-5,
                        help="Learning rate.")
    parser.add_argument("--backbone", type=str,
                        default="swin_tiny_patch4_window7_224",
                        help="Timm Swin backbone name.")
    parser.add_argument("--scratch", action="store_true",
                        help="Train from scratch (no ImageNet weights).")

    args = parser.parse_args()

    base_train.BACKBONE_NAME = args.backbone
    base_train.IMG_SIZE = args.img_size
    base_train.BATCH_SIZE = args.batch_size
    base_train.NUM_EPOCHS = args.epochs
    base_train.LEARNING_RATE = args.lr
    base_train.FULL_DATA_CSV = args.metadata
    base_train.DEFAULT_MODEL_PATH = Path(args.save_path)
    base_train.DEFAULT_LOG_PATH = Path(args.log_path)
    base_train.USE_PRETRAINED = not args.scratch

    base_train.train_transform = build_transforms(args.img_size)

    print("=== Swin Training Configuration ===")
    print(f"Backbone     : {base_train.BACKBONE_NAME}")
    print(f"Image Size   : {base_train.IMG_SIZE}")
    print(f"Batch Size   : {base_train.BATCH_SIZE}")
    print(f"Epochs       : {base_train.NUM_EPOCHS}")
    print(f"Learning Rate: {base_train.LEARNING_RATE}")
    print(f"Metadata CSV : {base_train.FULL_DATA_CSV}")
    print(f"Save path    : {base_train.DEFAULT_MODEL_PATH}")
    print(f"Log path     : {base_train.DEFAULT_LOG_PATH}")
    print(f"Pretrained   : {base_train.USE_PRETRAINED}")

    base_train.run()


if __name__ == "__main__":
    main()

