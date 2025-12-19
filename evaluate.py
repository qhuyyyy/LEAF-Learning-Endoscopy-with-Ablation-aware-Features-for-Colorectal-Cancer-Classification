import torch
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

from model import MTL_EndoscopyNet
from dataset_hyper import HyperKvasirDataset
from dataset import TASK1_LABELS

# Config
IMG_SIZE = 224
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model_path, hyper_root, output_dir, backbone_name='efficientnet_b4', img_size=224):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model from {model_path} with backbone {backbone_name} (IMG_SIZE={img_size})...")
    model = MTL_EndoscopyNet(backbone_name=backbone_name, pretrained=False).to(DEVICE)
    
    try:
        state_dict = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()
    
    # Transform
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    print(f"Loading HyperKvasir dataset from {hyper_root}...")
    dataset = HyperKvasirDataset(root_dir=hyper_root, transform=val_transform)
    
    if len(dataset) == 0:
        print("No samples found in HyperKvasir dataset matching the mapping!")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    all_preds = []
    all_labels = []
    
    print("Running inference...")
    with torch.no_grad():
        for images, labels, _, _ in tqdm(dataloader, desc="Eval", leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs, _, _ = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Get the list of classes that actually exist in this evaluation
    present_classes_indices = sorted(list(set(all_labels)))
    present_class_names = [TASK1_LABELS[i] for i in present_classes_indices]
    
    print("\n--- Cross-Dataset Evaluation Results ---")
    acc = accuracy_score(all_labels, all_preds)
    print(f"Overall Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    report = classification_report(
        all_labels, all_preds,
        target_names=present_class_names,
        labels=present_classes_indices,
        zero_division=0
    )
    print(report)
    
    # Save report
    with open(output_dir / 'cross_dataset_report.txt', 'w') as f:
        f.write(f"Overall Accuracy: {acc:.4f}\n\n")
        f.write(report)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=present_classes_indices)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=present_class_names, yticklabels=present_class_names
    )
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # Dynamic title based on backbone
    backbone_display = backbone_name.replace('_', '-').title()
    plt.title(f'Cross-Dataset Confusion Matrix ({backbone_display} on HyperKvasir)')
    plt.tight_layout()
    plt.savefig(output_dir / 'cross_dataset_cm.png')
    print(f"Confusion matrix saved to {output_dir / 'cross_dataset_cm.png'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained model on HyperKvasir dataset')
    parser.add_argument('--model-path', type=str, required=True, help='Path to the trained model (.pth)')
    parser.add_argument('--hyper-root', type=str, default='dataset_hyper_kvasir', help='Path to HyperKvasir root')
    parser.add_argument('--output-dir', type=str, default='evaluation_outputs', help='Output directory')
    parser.add_argument('--backbone', type=str, default='efficientnet_b4', help='Backbone name (e.g., efficientnet_b4, efficientnet_b0, resnet50)')
    parser.add_argument('--img-size', type=int, default=224, help='Image size for evaluation (default: 224)')
    
    args = parser.parse_args()
    
    evaluate(args.model_path, args.hyper_root, args.output_dir, args.backbone, args.img_size)
