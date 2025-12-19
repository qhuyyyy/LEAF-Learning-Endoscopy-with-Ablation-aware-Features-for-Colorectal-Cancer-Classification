
"""
Generate Model Comparison Figure with Grad-CAM and Confidence Scores
Creates a figure with: Model Name | Original Image | Grad-CAM Heatmap | Confidence Bar Chart
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision import transforms
from tqdm import tqdm
import argparse

from model import MTL_EndoscopyNet
from dataset_hyper import HyperKvasirDataset
from dataset import TASK1_LABELS, TASK2_LABELS, TASK3_LABELS
from visualize_gradcam import GradCAM, get_target_layer_name, load_model

# Set style
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_comparison_figure(
    model_configs,
    dataset_root,
    output_dir,
    num_samples=2,
    img_size=224,
    device='cuda'
):
    """Generate comparison figure with model name, image, heatmap, and confidence"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all models
    models = {}
    grad_cams = {}
    
    print("Loading models...")
    for name, config in model_configs.items():
        model_path = config['path']
        backbone = config['backbone']
        print(f"  Loading {name}...")
        models[name] = load_model(model_path, backbone, device)
        target_layer = get_target_layer_name(backbone)
        
        # Check if MTL model (LEAF)
        is_mtl = 'LEAF' in name or 'full' in str(model_path).lower()
        task_weights = [1.0, 0.1, 0.5] if is_mtl else None
        grad_cams[name] = GradCAM(models[name], target_layer, is_mtl=is_mtl, task_weights=task_weights)
    
    # Load dataset
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = HyperKvasirDataset(root_dir=dataset_root, transform=transform)
    if len(dataset) == 0:
        print("No samples found in dataset!")
        return
    
    # Sample images
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    print(f"\nGenerating comparison figures for {len(indices)} samples...")
    
    for sample_idx, idx in enumerate(tqdm(indices, desc="Processing samples")):
        image, label, _, _ = dataset[idx]
        if image is None:
            continue
        
        # Convert label to integer if it's a tensor
        if isinstance(label, torch.Tensor):
            label = label.item()
        elif not isinstance(label, int):
            # Try to convert to int
            try:
                label = int(label)
            except:
                label = 0  # Fallback
        
        image_tensor = image.unsqueeze(0).to(device)
        
        # Load original image (without normalization)
        original_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])
        original_image, _, _, _ = HyperKvasirDataset(
            root_dir=dataset_root, 
            transform=original_transform
        )[idx]
        original_image = original_image.permute(1, 2, 0).numpy()
        original_image = np.clip(original_image, 0, 1)  # Ensure valid range
        
        # Generate predictions and CAMs for all models
        predictions = {}
        confidences = {}
        cams = {}
        
        for name, grad_cam in grad_cams.items():
            try:
                # Generate CAM
                cam = grad_cam.generate_cam(image_tensor)
                if cam is not None and cam.max() > 0:
                    cams[name] = cam
                else:
                    # Fallback
                    cams[name] = np.ones((img_size, img_size)) * 0.5
            except Exception as e:
                print(f"Error generating CAM for {name}: {e}")
                cams[name] = np.ones((img_size, img_size)) * 0.5
            
            # Get predictions
            with torch.no_grad():
                output = models[name](image_tensor)
                if isinstance(output, tuple):
                    output_task1 = output[0]
                else:
                    output_task1 = output
                
                probs = F.softmax(output_task1, dim=1)[0]
                pred = output_task1.argmax(dim=1).item()
                confidence = probs[pred].item()
                
                predictions[name] = pred
                confidences[name] = probs.cpu().numpy()
        
        # Create figure: 3 models x 4 columns (Name, Image, Heatmap, Confidence)
        n_models = len(model_configs)
        fig, axes = plt.subplots(n_models, 4, figsize=(16, 4 * n_models))
        
        # If only one model, make axes 2D
        if n_models == 1:
            axes = axes.reshape(1, -1)
        
        model_list = list(model_configs.items())
        for row, (name, config) in enumerate(model_list):
            cam = cams[name]
            pred = predictions[name]
            conf = confidences[name]
            
            # Ensure CAM is 2D
            if len(cam.shape) != 2:
                if len(cam.shape) == 1:
                    size = int(np.sqrt(cam.shape[0]))
                    if size * size == cam.shape[0]:
                        cam = cam.reshape(size, size)
                    else:
                        cam = np.ones((img_size, img_size)) * 0.5
                else:
                    cam = cam.squeeze()
                    if len(cam.shape) != 2:
                        cam = np.ones((img_size, img_size)) * 0.5
            
            # Resize CAM to img_size if needed
            if cam.shape[0] != img_size or cam.shape[1] != img_size:
                cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((img_size, img_size), Image.BILINEAR)).astype(np.float32) / 255.0
            else:
                cam_resized = cam
            
            # Column 1: Model Name
            axes[row, 0].axis('off')
            axes[row, 0].text(0.5, 0.5, name, 
                             ha='center', va='center',
                             fontsize=14, fontweight='bold',
                             transform=axes[row, 0].transAxes)
            
            # Column 2: Original Image with prediction overlay
            axes[row, 1].imshow(original_image)
            pred_label = TASK1_LABELS[pred] if pred < len(TASK1_LABELS) else f"Class {pred}"
            conf_value = conf[pred] * 100
            axes[row, 1].set_title(f'{pred_label}\n{conf_value:.2f}%', 
                                  fontsize=11, fontweight='bold', pad=5)
            axes[row, 1].axis('off')
            
            # Column 3: Grad-CAM Heatmap
            # Create overlay
            heatmap = cm.jet(cam_resized)[:, :, :3]
            overlay = 0.6 * original_image + 0.4 * heatmap
            axes[row, 2].imshow(overlay)
            axes[row, 2].set_title('Grad-CAM Heatmap', 
                                  fontsize=11, fontweight='bold', pad=5)
            axes[row, 2].axis('off')
            
            # Column 4: Confidence Bar Chart
            # Get top 5 classes by confidence
            top_k = min(5, len(conf))
            top_indices = np.argsort(conf)[-top_k:][::-1]
            top_conf = conf[top_indices] * 100
            top_labels = [TASK1_LABELS[i] if i < len(TASK1_LABELS) else f"Class {i}" 
                         for i in top_indices]
            
            # Shorten long labels
            top_labels_short = []
            for label in top_labels:
                if len(label) > 15:
                    # Split and take first part
                    parts = label.split('_')
                    if len(parts) > 0:
                        top_labels_short.append(parts[0][:15])
                    else:
                        top_labels_short.append(label[:15])
                else:
                    top_labels_short.append(label)
            
            bars = axes[row, 3].barh(range(len(top_labels_short)), top_conf, 
                                    color=plt.cm.viridis(np.linspace(0, 1, len(top_labels_short))))
            axes[row, 3].set_yticks(range(len(top_labels_short)))
            axes[row, 3].set_yticklabels(top_labels_short, fontsize=9)
            axes[row, 3].set_xlabel('Confidence (%)', fontsize=10)
            axes[row, 3].set_xlim(0, 100)
            axes[row, 3].set_title('Top Predictions', 
                                  fontsize=11, fontweight='bold', pad=5)
            axes[row, 3].grid(axis='x', alpha=0.3)
            
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, top_conf)):
                axes[row, 3].text(val + 1, i, f'{val:.2f}%', 
                                 va='center', fontsize=8)
        
        # Get label name safely
        if isinstance(label, int) and 0 <= label < len(TASK1_LABELS):
            label_name = TASK1_LABELS[label]
        else:
            label_name = f"Class {label}"
        
        plt.suptitle(f'Sample {idx}: {label_name}', 
                     fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        
        # Save
        save_path = output_dir / f'model_comparison_sample_{idx}.png'
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
        print(f"Saved: {save_path}")
    
    print(f"\n✓ Comparison figures saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate Model Comparison Figure')
    parser.add_argument('--dataset-root', type=str, default='dataset_hyper_kvasir',
                       help='Path to HyperKvasir dataset')
    parser.add_argument('--output-dir', type=str, default='paper/figures',
                       help='Output directory for figures')
    parser.add_argument('--num-samples', type=int, default=2,
                       help='Number of samples to visualize')
    parser.add_argument('--img-size', type=int, default=224,
                       help='Image size')
    
    args = parser.parse_args()
    
    # Model configurations - only 3 models as requested
    model_configs = {
        'LEAF-EfficientNet-B1 (ours)': {
            'path': 'trained_models/efficientnetb1_full.pth',
            'backbone': 'efficientnet_b1'
        },
        'LEAF-EfficientNet-B2 (ours)': {
            'path': 'trained_models/efficientnetb2_full.pth',
            'backbone': 'efficientnet_b2'
        },
        'LEAF-Swin Transformer (ours)': {
            'path': 'trained_models/swin_tiny_full.pth',
            'backbone': 'swin_tiny_patch4_window7_224'
        }
    }
    
    print("="*60)
    print("Model Comparison Figure Generator")
    print("="*60)
    print(f"Models: {list(model_configs.keys())}")
    print(f"Dataset: {args.dataset_root}")
    print(f"Output: {args.output_dir}")
    print(f"Samples: {args.num_samples}")
    print("="*60)
    print()
    
    generate_comparison_figure(
        model_configs,
        args.dataset_root,
        args.output_dir,
        args.num_samples,
        args.img_size,
        device='cuda'
    )


if __name__ == '__main__':
    main()

