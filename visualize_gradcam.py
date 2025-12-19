"""
Grad-CAM Visualization for MTL vs Baseline Models
Generates attention heatmaps to compare model focus areas
"""
import torch
import torch.nn.functional as F
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision import transforms
from tqdm import tqdm

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from model import MTL_EndoscopyNet
from dataset_hyper import HyperKvasirDataset
from dataset import TASK1_LABELS


class GradCAM:
    """Grad-CAM implementation for visualizing model attention"""
    
    def __init__(self, model, target_layer_name=None, is_mtl=False, task_weights=None):
        self.model = model
        self.target_layer = None
        self.gradients = []
        self.activations = []
        self.is_mtl = is_mtl
        # Default task weights matching training: [1.0, 0.5, 0.5]
        self.task_weights = task_weights if task_weights else [1.0, 0.5, 0.5]
        
        # Find and register hooks
        self.hook_layers(target_layer_name)
    
    def hook_layers(self, target_layer_name=None):
        def backward_hook(module, grad_in, grad_out):
            if grad_out[0] is not None:
                self.gradients.insert(0, grad_out[0])
        
        def forward_hook(module, input, output):
            self.activations.insert(0, output)
        
        # For timm models, try to use forward_features to get feature maps
        # This is better than hooking individual layers
        if hasattr(self.model.backbone, 'forward_features'):
            # Try to find the last conv layer in the feature extraction
            # For EfficientNet, this is typically in the last block
            best_layer = None
            best_layer_name = None
            
            # Look for the last meaningful conv layer before global pooling
            best_layer = None
            best_layer_name = None
            swin_last_block = None
            swin_last_block_name = None
            
            # First pass: find Swin Transformer layers
            for name, module in self.model.backbone.named_modules():
                if 'swin' in str(type(self.model.backbone)).lower():
                    # Check for layers as ModuleList
                    if name == 'layers' and isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential)):
                        if len(module) > 0:
                            # Get last stage
                            last_stage = module[-1]
                            if isinstance(last_stage, (torch.nn.ModuleList, torch.nn.Sequential)) and len(last_stage) > 0:
                                # Get last block in last stage
                                swin_last_block = last_stage[-1]
                                swin_last_block_name = f'{name}[-1][-1]'
                            else:
                                swin_last_block = last_stage
                                swin_last_block_name = f'{name}[-1]'
                    # Also check for individual blocks in format layers.X.Y
                    elif 'layers' in name and '.' in name:
                        parts = name.split('.')
                        if len(parts) >= 3 and parts[0] == 'layers':
                            try:
                                stage_idx = int(parts[1])
                                # Keep track of the last block we see
                                if swin_last_block is None:
                                    swin_last_block = module
                                    swin_last_block_name = name
                                else:
                                    # Compare stage indices
                                    old_parts = swin_last_block_name.split('.')
                                    if len(old_parts) >= 2:
                                        old_stage_idx = int(old_parts[1])
                                        if stage_idx > old_stage_idx:
                                            swin_last_block = module
                                            swin_last_block_name = name
                            except (ValueError, IndexError):
                                pass
            
            # Second pass: find layers for other architectures (only if not Swin)
            if swin_last_block is None:
                for name, module in self.model.backbone.named_modules():
                    # For EfficientNet, look for blocks.6 (last block)
                    if 'efficientnet' in str(type(self.model.backbone)).lower():
                        if 'blocks.6' in name or 'blocks.7' in name:
                            if isinstance(module, (torch.nn.Conv2d, torch.nn.Sequential)):
                                best_layer = module
                                best_layer_name = name
                                break
                        # Also check for the last conv in blocks
                        if name.endswith('.conv_pw') or name.endswith('.conv_dw'):
                            best_layer = module
                            best_layer_name = name
                    # For ResNet, look for layer4 block (not individual conv)
                    elif 'resnet' in str(type(self.model.backbone)).lower():
                        # Prefer the entire layer4 block over individual conv layers
                        if name == 'layer4':
                            best_layer = module
                            best_layer_name = name
                            break
                        # Fallback: last conv in layer4
                        elif 'layer4' in name and isinstance(module, torch.nn.Conv2d):
                            best_layer = module
                            best_layer_name = name
                    # For DenseNet - hook into denseblock4 (last dense block before transition/norm)
                    elif 'densenet' in str(type(self.model.backbone)).lower():
                        # Prefer denseblock4 module (not individual conv)
                        if 'denseblock4' in name and not '.' in name.replace('denseblock4', ''):
                            # This is the denseblock4 module itself
                            if isinstance(module, torch.nn.Module):
                                best_layer = module
                                best_layer_name = name
                                break
                        # Fallback: last conv layer in denseblock4
                        elif 'denseblock4' in name and isinstance(module, torch.nn.Conv2d):
                            best_layer = module
                            best_layer_name = name
            
            # Use Swin block if found, otherwise use best_layer from other architectures
            if swin_last_block is not None:
                self.target_layer = swin_last_block
                self.target_layer.register_forward_hook(forward_hook)
                self.target_layer.register_full_backward_hook(backward_hook)
                print(f"Using Swin Transformer layer: {swin_last_block_name}")
                return
            elif best_layer:
                self.target_layer = best_layer
                self.target_layer.register_forward_hook(forward_hook)
                self.target_layer.register_full_backward_hook(backward_hook)
                print(f"Using optimized layer: {best_layer_name}")
                return
        
        # Fallback: original method
        if target_layer_name:
            for name, module in self.model.backbone.named_modules():
                if name == target_layer_name:
                    self.target_layer = module
                    module.register_forward_hook(forward_hook)
                    module.register_full_backward_hook(backward_hook)
                    print(f"Using target layer: {name}")
                    return
        
        # Auto-detect last conv layer or block before global pooling
        last_conv = None
        last_block = None
        swin_layers = None
        swin_norm = None
        
        for name, module in self.model.backbone.named_modules():
            # For Swin Transformer
            if 'swin' in str(type(self.model.backbone)).lower():
                if name == 'layers' and isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential)):
                    if len(module) > 0:
                        swin_layers = (name, module[-1])  # Last stage
                elif name == 'norm':
                    swin_norm = (name, module)
            # For CNN models
            elif isinstance(module, torch.nn.Conv2d):
                last_conv = (name, module)
            # For EfficientNet blocks
            if 'blocks' in name and isinstance(module, torch.nn.Module):
                if len(list(module.children())) > 0:
                    last_block = (name, module)
        
        # Prefer Swin Transformer norm (better for Grad-CAM)
        if swin_norm:
            name, module = swin_norm
            self.target_layer = module
            module.register_forward_hook(forward_hook)
            module.register_full_backward_hook(backward_hook)
            print(f"Auto-detected Swin Transformer norm: {name}")
        elif swin_layers:
            name, module = swin_layers
            self.target_layer = module
            module.register_forward_hook(forward_hook)
            module.register_full_backward_hook(backward_hook)
            print(f"Auto-detected Swin Transformer layer: {name}[-1]")
        # Prefer block over single conv
        elif last_block:
            name, module = last_block
            self.target_layer = module
            module.register_forward_hook(forward_hook)
            module.register_full_backward_hook(backward_hook)
            print(f"Auto-detected block layer: {name}")
        elif last_conv:
            name, module = last_conv
            self.target_layer = module
            module.register_forward_hook(forward_hook)
            module.register_full_backward_hook(backward_hook)
            print(f"Auto-detected conv layer: {name}")
        else:
            if self.target_layer is None:
                print("Warning: Could not find suitable layer for Grad-CAM")
    
    def generate_cam(self, input_image, class_idx=None, use_weighted_gradients=True):
        """Generate CAM for a given input image
        
        Args:
            input_image: Input tensor
            class_idx: Class index to visualize (None for predicted class)
            use_weighted_gradients: For MTL, use weighted gradients from all tasks
        """
        self.model.eval()
        self.gradients = []
        self.activations = []
        
        input_image.requires_grad = True
        
        # Forward pass
        outputs = self.model(input_image)
        
        if isinstance(outputs, tuple):
            output1, output2, output3 = outputs
            is_mtl = True
        else:
            output1 = outputs
            output2 = None
            output3 = None
            is_mtl = False
        
        if class_idx is None:
            class_idx = output1.argmax(dim=1).item()
        
        # Backward pass - for MTL, use weighted gradients from all tasks
        self.model.zero_grad()
        
        if is_mtl and use_weighted_gradients and self.is_mtl:
            # Get class indices for other tasks if available
            # For task2 and task3, we'll use the predicted class
            pred_task2 = output2.argmax(dim=1).item() if output2 is not None else None
            pred_task3 = output3.argmax(dim=1).item() if output3 is not None else None
            
            # Weighted backward from all tasks
            loss = (self.task_weights[0] * output1[0, class_idx])
            if output2 is not None and pred_task2 is not None:
                loss = loss + (self.task_weights[1] * output2[0, pred_task2])
            if output3 is not None and pred_task3 is not None:
                loss = loss + (self.task_weights[2] * output3[0, pred_task3])
            
            loss.backward()
        else:
            # Standard backward from task1 only
            output1[0, class_idx].backward()
        
        # Get gradients and activations
        if len(self.gradients) == 0 or len(self.activations) == 0:
            # For Swin Transformer, try alternative method using forward_intermediates
            if 'swin' in str(type(self.model.backbone)).lower() and hasattr(self.model.backbone, 'forward_intermediates'):
                try:
                    # Use forward_intermediates to get features
                    features, intermediates = self.model.backbone.forward_intermediates(input_image, output_fmt='NCHW')
                    if len(intermediates) > 0:
                        # Use last intermediate feature
                        activations = intermediates[-1]
                        # For Swin, we need to compute gradients differently
                        # Create a simple attention map from features
                        cam = torch.mean(activations, dim=1)  # Average over channels
                        cam = F.relu(cam)
                        if cam.shape[0] > 1:
                            cam = cam[0]
                        else:
                            cam = cam.squeeze(0)
                        # Interpolate to image size
                        if len(cam.shape) == 2:
                            cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False)
                            cam = cam.squeeze(0).squeeze(0)
                        cam_np = cam.detach().cpu().numpy()
                        cam_np = cam_np - cam_np.min()
                        cam_np = cam_np / (cam_np.max() + 1e-8)
                        return cam_np
                except Exception as e:
                    print(f"Warning: forward_intermediates failed: {e}")
            
            print(f"Warning: No gradients or activations captured for {type(self.model.backbone).__name__}")
            return np.zeros((img_size, img_size)) if hasattr(self, 'img_size') else np.zeros((224, 224))
        
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        # Check if this is Swin Transformer (has different output format)
        is_swin = 'swin' in str(type(self.model.backbone)).lower()
        
        # For Swin Transformer, activations might be in different formats
        # Could be: [B, H, W, C] (NHWC) or [B, N, C] (patches) or [B, C, H, W] (NCHW)
        if is_swin:
            if len(activations.shape) == 4:
                # Check if format is NHWC [B, H, W, C] - channel is last
                # In NHWC, typically C (channel) is much larger than H, W after downsampling
                # Or we can check: if last dim is larger than middle dims, it's likely channels
                if activations.shape[-1] > activations.shape[1] and activations.shape[-1] > activations.shape[2]:
                    # Likely NHWC format, convert to NCHW
                    activations = activations.permute(0, 3, 1, 2)
                # Also handle gradients
                if len(gradients.shape) == 4:
                    if gradients.shape[-1] > gradients.shape[1] and gradients.shape[-1] > gradients.shape[2]:
                        gradients = gradients.permute(0, 3, 1, 2)
        
        # Handle different tensor shapes
        # For DenseNet, activations might be 2D (after global pooling) - need to handle differently
        if len(activations.shape) == 2:
            # This happens when hooking after global pooling - need to hook earlier
            print(f"Warning: Activations are 2D (shape: {activations.shape}), likely hooked after global pooling")
            # Try to use gradients if they have spatial dimensions
            if len(gradients.shape) == 4:
                # Use gradients to create a simple attention map
                cam = torch.mean(F.relu(gradients), dim=1)
                if cam.shape[0] > 1:
                    cam = cam[0]
                else:
                    cam = cam.squeeze(0)
            else:
                print(f"Warning: Both gradients and activations have wrong shapes. Using fallback.")
                return np.ones((224, 224)) * 0.5  # Fallback uniform attention
        
        elif len(gradients.shape) == 4 and len(activations.shape) == 4:
            # Improved weight calculation: use positive gradients only (Grad-CAM++)
            # This helps focus on positive contributions
            positive_grads = F.relu(gradients)
            
            # Global average pooling of positive gradients
            # Shape: [B, C, H, W] -> [B, C, 1, 1]
            weights = torch.mean(positive_grads, dim=(2, 3), keepdim=True)
            
            # Ensure weights match activations channel dimension
            if weights.shape[1] != activations.shape[1]:
                # If channel mismatch, use simple mean pooling
                weights = torch.mean(positive_grads, dim=(2, 3), keepdim=False)
                weights = weights.unsqueeze(-1).unsqueeze(-1)
            
            # Weighted combination: [B, C, H, W] * [B, C, 1, 1] -> [B, C, H, W]
            weighted_activations = weights * activations
            # Sum over channels: [B, C, H, W] -> [B, H, W]
            cam = torch.sum(weighted_activations, dim=1, keepdim=False)
            cam = F.relu(cam)  # Only positive contributions
            
            # Get first (and only) batch item: [H, W]
            if cam.shape[0] > 1:
                cam = cam[0]
            else:
                cam = cam.squeeze(0)
        elif len(activations.shape) == 4:
            # Fallback: simple mean if gradients don't match
            cam = torch.mean(activations, dim=1)
            cam = F.relu(cam)
            if cam.shape[0] > 1:
                cam = cam[0]
            else:
                cam = cam.squeeze(0)
        elif len(activations.shape) == 3:
            # For Swin Transformer, might have [B, N, C] format (patches)
            # Need to reshape to spatial dimensions
            if is_swin:
                B, N, C = activations.shape
                # Try to infer spatial dimensions from input
                # Swin typically: input 224x224 -> patch_size 4 -> 56x56 patches
                # Then downsampled through stages: 56->28->14->7
                # After last stage, we typically have 7x7 = 49 patches for swin_tiny
                spatial_size = int(np.sqrt(N))
                if spatial_size * spatial_size == N:
                    # Reshape to [B, C, H, W]
                    activations_4d = activations.permute(0, 2, 1).reshape(B, C, spatial_size, spatial_size)
                    # Handle gradients similarly
                    if len(gradients.shape) == 3:
                        gradients_4d = gradients.permute(0, 2, 1).reshape(B, C, spatial_size, spatial_size)
                    else:
                        gradients_4d = gradients
                    
                    # Use standard Grad-CAM++ processing
                    positive_grads = F.relu(gradients_4d)
                    weights = torch.mean(positive_grads, dim=(2, 3), keepdim=True)
                    weighted_activations = weights * activations_4d
                    cam = torch.sum(weighted_activations, dim=1, keepdim=False)
                    cam = F.relu(cam)
                    
                    # Interpolate to original image size (224x224)
                    cam = F.interpolate(cam.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False)
                    cam = cam.squeeze(0).squeeze(0)
                else:
                    # Can't reshape perfectly, try to use mean and interpolate
                    # Average over channels first
                    cam = torch.mean(activations, dim=2)  # [B, N]
                    cam = F.relu(cam)
                    # Reshape to approximate spatial size
                    approx_size = int(np.sqrt(N))
                    if approx_size * approx_size <= N:
                        # Pad if needed
                        cam_2d = cam.reshape(B, approx_size, approx_size)
                        # Interpolate to 224x224
                        cam = F.interpolate(cam_2d.unsqueeze(1), size=(224, 224), mode='bilinear', align_corners=False)
                        cam = cam.squeeze(1).squeeze(0)
                    else:
                        # Fallback: use mean
                        cam = torch.mean(activations, dim=(1, 2))
                        cam = F.relu(cam)
                        if cam.shape[0] > 1:
                            cam = cam[0]
                        else:
                            cam = cam.squeeze(0)
            else:
                # For other 3D cases, use mean
                cam = torch.mean(activations, dim=1)
                cam = F.relu(cam)
                if cam.shape[0] > 1:
                    cam = cam[0]
                else:
                    cam = cam.squeeze(0)
        else:
            # Handle other cases
            if len(activations.shape) > 2:
                cam = activations.mean(dim=0)
            else:
                cam = activations
            cam = F.relu(cam)
        
        # Ensure 2D array
        cam_np = cam.detach().cpu().numpy()
        if len(cam_np.shape) == 0:
            # Scalar - shouldn't happen but handle it
            return np.zeros((224, 224))
        elif len(cam_np.shape) == 1:
            # 1D - reshape to square if possible
            size = int(np.sqrt(cam_np.shape[0]))
            if size * size == cam_np.shape[0]:
                cam_np = cam_np.reshape(size, size)
            else:
                return np.zeros((224, 224))
        elif len(cam_np.shape) > 2:
            # Take first 2D slice
            cam_np = cam_np[0] if cam_np.shape[0] == 1 else cam_np
        
        # Normalize
        cam_np = cam_np - cam_np.min()
        cam_np = cam_np / (cam_np.max() + 1e-8)
        
        # Apply smoothing for ResNet to avoid overly focused attention
        # This helps when the model has very localized features
        if 'resnet' in str(type(self.model.backbone)).lower():
            if HAS_SCIPY:
                # Apply Gaussian smoothing to make attention map smoother
                cam_np = ndimage.gaussian_filter(cam_np, sigma=1.5)
                # Renormalize after smoothing
                cam_np = cam_np - cam_np.min()
                cam_np = cam_np / (cam_np.max() + 1e-8)
            else:
                # Fallback: simple averaging using numpy if scipy not available
                # Create a simple averaging kernel
                kernel_size = 5
                kernel = np.ones((kernel_size, kernel_size)) / (kernel_size * kernel_size)
                # Simple convolution using numpy (slower but works without scipy)
                padded = np.pad(cam_np, kernel_size//2, mode='reflect')
                cam_smooth = np.zeros_like(cam_np)
                for i in range(cam_np.shape[0]):
                    for j in range(cam_np.shape[1]):
                        cam_smooth[i, j] = np.sum(padded[i:i+kernel_size, j:j+kernel_size] * kernel)
                cam_np = cam_smooth
                cam_np = cam_np - cam_np.min()
                cam_np = cam_np / (cam_np.max() + 1e-8)
        
        return cam_np


def get_target_layer_name(backbone_name):
    """Get the appropriate target layer name for different backbones"""
    backbone_lower = backbone_name.lower()
    if 'swin' in backbone_lower:
        # For Swin Transformer, we'll use auto-detection in hook_layers
        # Return None to trigger auto-detection
        return None
    elif 'efficientnet' in backbone_lower:
        # Try different possible layer names for EfficientNet
        return 'blocks.6.0'  # Last block before global pooling
    elif 'resnet' in backbone_lower:
        return 'layer4'  # Last ResNet block (entire block, not individual conv)
    elif 'densenet' in backbone_lower:
        return 'features.denseblock4'  # Last dense block before transition
    else:
        return None


def load_model(model_path, backbone_name, device):
    """Load model from checkpoint"""
    model = MTL_EndoscopyNet(backbone_name=backbone_name, pretrained=False).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def visualize_gradcam(model_path, backbone_name, dataset_root, output_dir, 
                      num_samples=10, img_size=224, device='cuda', is_mtl=False):
    """Generate Grad-CAM visualizations for multiple samples"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model: {model_path} ({backbone_name})...")
    model = load_model(model_path, backbone_name, device)
    
    # Check if it's MTL model
    if not is_mtl:
        is_mtl = 'full' in str(model_path).lower() or 'task1_task' in str(model_path).lower()
    
    # Get target layer
    target_layer = get_target_layer_name(backbone_name)
    
    # Initialize Grad-CAM with MTL support
    task_weights = [1.0, 0.5, 0.5] if is_mtl else None
    grad_cam = GradCAM(model, target_layer, is_mtl=is_mtl, task_weights=task_weights)
    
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
    
    # Sample random images
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    print(f"Generating Grad-CAM for {len(indices)} samples...")
    
    for idx in tqdm(indices):
        image, label, _, _ = dataset[idx]
        if image is None:
            continue
        
        image_tensor = image.unsqueeze(0).to(device)
        
        # Generate CAM
        cam = grad_cam.generate_cam(image_tensor)
        
        # Get prediction
        with torch.no_grad():
            output = model(image_tensor)
            if isinstance(output, tuple):
                output = output[0]
            pred = output.argmax(dim=1).item()
            confidence = F.softmax(output, dim=1)[0, pred].item()
        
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
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title(f'Original\n: {TASK1_LABELS[label]}')
        axes[0].axis('off')
        
        # CAM overlay
        cam_resized = np.array(Image.fromarray(cam).resize((img_size, img_size), Image.BILINEAR))
        heatmap = cm.jet(cam_resized)[:, :, :3]
        overlay = 0.6 * original_image + 0.4 * heatmap
        axes[1].imshow(overlay)
        axes[1].set_title(f'Grad-CAM Heatmap\nPred: {TASK1_LABELS[pred]} ({confidence:.2f})')
        axes[1].axis('off')
        
        # CAM only
        axes[2].imshow(cam_resized, cmap='jet')
        axes[2].set_title('Attention Heatmap', fontsize=12, fontweight='bold', color='#2c3e50', pad=10)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # Save
        model_name = Path(model_path).stem
        save_path = output_dir / f'{model_name}_sample_{idx}_gradcam.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Grad-CAM visualizations saved to {output_dir}")


def compare_models_side_by_side(model_configs, dataset_root, output_dir, 
                                num_samples=5, img_size=224, device='cuda', layout='horizontal'):
    """Compare multiple models side by side
    
    Args:
        layout: 'horizontal' for 1 row, 'grid' for 2 rows (4 models per row)
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all models
    models = {}
    grad_cams = {}
    
    for name, config in model_configs.items():
        model_path = config['path']
        backbone = config['backbone']
        print(f"Loading {name}...")
        models[name] = load_model(model_path, backbone, device)
        target_layer = get_target_layer_name(backbone)
        
        # Check if MTL model (LEAF)
        is_mtl = 'LEAF' in name or 'full' in str(model_path).lower() or 'task1_task' in str(model_path).lower()
        task_weights = [1.0, 0.5, 0.5] if is_mtl else None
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
    
    print(f"Generating comparison visualizations for {len(indices)} samples...")
    
    for idx in tqdm(indices):
        image, label, _, _ = dataset[idx]
        if image is None:
            continue
        
        image_tensor = image.unsqueeze(0).to(device)
        
        # Load original image
        original_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])
        original_image, _, _, _ = HyperKvasirDataset(
            root_dir=dataset_root, 
            transform=original_transform
        )[idx]
        original_image = original_image.permute(1, 2, 0).numpy()
        
        # Generate CAMs for all models
        cams = {}
        preds = {}
        confidences = {}
        
        for name, grad_cam in grad_cams.items():
            try:
                cam = grad_cam.generate_cam(image_tensor)
                # Check if CAM is valid (not all zeros)
                if cam is not None and cam.max() > 0:
                    cams[name] = cam
                else:
                    print(f"Warning: {name} generated invalid CAM (all zeros), using fallback")
                    # Create a fallback CAM (uniform attention)
                    cams[name] = np.ones((img_size, img_size)) * 0.5
            except Exception as e:
                print(f"Error generating CAM for {name}: {e}")
                # Create a fallback CAM
                cams[name] = np.ones((img_size, img_size)) * 0.5
            
            with torch.no_grad():
                output = models[name](image_tensor)
                if isinstance(output, tuple):
                    output = output[0]
                pred = output.argmax(dim=1).item()
                confidence = F.softmax(output, dim=1)[0, pred].item()
                preds[name] = pred
                confidences[name] = confidence
        
        # Create comparison figure
        n_models = len(model_configs)
        
        if layout == 'grid' and n_models == 8:
            # New layout: 4 rows x 5 columns
            # Row 0: Original + 4 models overlay (0-3)
            # Row 1: Empty + 4 models heatmap (0-3)
            # Row 2: Empty + 4 models overlay (4-7)
            # Row 3: Empty + 4 models heatmap (4-7)
            fig, axes = plt.subplots(4, 5, figsize=(20, 16))
            
            # Original image (top-left, row 0)
            axes[0, 0].imshow(original_image)
            axes[0, 0].set_title(f'Original Image\nTrue: {TASK1_LABELS[label]}', 
                                fontsize=13, fontweight='bold', pad=10)
            axes[0, 0].axis('off')
            # Empty cells in column 0 for rows 1-3
            axes[1, 0].axis('off')
            axes[2, 0].axis('off')
            axes[3, 0].axis('off')
            
            # Models: 4 per row
            model_list = list(model_configs.items())
            for i, (name, config) in enumerate(model_list):
                cam = cams[name]
                
                # Ensure CAM is 2D and valid
                if len(cam.shape) != 2:
                    print(f"Warning: {name} CAM has shape {cam.shape}, reshaping...")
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
                
                # Resize CAM to img_size
                if cam.shape[0] != img_size or cam.shape[1] != img_size:
                    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((img_size, img_size), Image.BILINEAR)).astype(np.float32) / 255.0
                else:
                    cam_resized = cam
                
                # Determine row and column
                if i < 4:
                    # First 4 models: Row 0 (overlay), Row 1 (heatmap)
                    col = i + 1
                    # Row 0: Overlay
                    heatmap = cm.jet(cam_resized)[:, :, :3]
                    overlay = 0.6 * original_image + 0.4 * heatmap
                    axes[0, col].imshow(overlay)
                    axes[0, col].set_title(f'{name}', fontsize=13, fontweight='bold', pad=10)
                    axes[0, col].axis('off')
                    # Row 1: Heatmap
                    axes[1, col].imshow(cam_resized, cmap='jet')
                    axes[1, col].set_title('Attention Heatmap', fontsize=12, fontweight='bold', color='#2c3e50', pad=10)
                    axes[1, col].axis('off')
                else:
                    # Last 4 models: Row 2 (overlay), Row 3 (heatmap)
                    col = i - 3
                    # Row 2: Overlay
                    heatmap = cm.jet(cam_resized)[:, :, :3]
                    overlay = 0.6 * original_image + 0.4 * heatmap
                    axes[2, col].imshow(overlay)
                    axes[2, col].set_title(f'{name}', fontsize=13, fontweight='bold', pad=10)
                    axes[2, col].axis('off')
                    # Row 3: Heatmap
                    axes[3, col].imshow(cam_resized, cmap='jet')
                    axes[3, col].set_title('Attention Heatmap', fontsize=12, fontweight='bold', color='#2c3e50', pad=10)
                    axes[3, col].axis('off')
            
        else:
            # Original horizontal layout (for backward compatibility)
            fig, axes = plt.subplots(2, n_models + 1, figsize=(4.5 * (n_models + 1), 9))
            
            # Original image
            axes[0, 0].imshow(original_image)
            axes[0, 0].set_title(f'Original Image\nTrue: {TASK1_LABELS[label]}', fontsize=11, fontweight='bold')
            axes[0, 0].axis('off')
            axes[1, 0].axis('off')
            
            # Each model
            for i, (name, config) in enumerate(model_configs.items(), 1):
                cam = cams[name]
                
                # Resize CAM
                cam_resized = np.array(Image.fromarray(cam).resize((img_size, img_size), Image.BILINEAR))
                
                # Overlay
                heatmap = cm.jet(cam_resized)[:, :, :3]
                overlay = 0.6 * original_image + 0.4 * heatmap
                
                axes[0, i].imshow(overlay)
                axes[0, i].set_title(f'{name}', fontsize=11, fontweight='bold')
                axes[0, i].axis('off')
                
                # CAM only
                axes[1, i].imshow(cam_resized, cmap='jet')
                axes[1, i].set_title('Attention Heatmap', fontsize=11, fontweight='bold', color='#2c3e50', pad=8)
                axes[1, i].axis('off')
        
        plt.tight_layout()
        
        # Save
        save_path = output_dir / f'comparison_sample_{idx}_gradcam.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Comparison visualizations saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Grad-CAM Visualization')
    parser.add_argument('--model-path', type=str, help='Path to model checkpoint')
    parser.add_argument('--backbone', type=str, help='Backbone name')
    parser.add_argument('--dataset-root', type=str, default='dataset_hyper_kvasir', 
                       help='Path to HyperKvasir dataset')
    parser.add_argument('--output-dir', type=str, default='gradcam_outputs', 
                       help='Output directory')
    parser.add_argument('--num-samples', type=int, default=10, 
                       help='Number of samples to visualize')
    parser.add_argument('--img-size', type=int, default=224, 
                       help='Image size')
    parser.add_argument('--compare', action='store_true', 
                       help='Compare MTL vs baseline models')
    
    args = parser.parse_args()
    
    if args.compare:
        model_configs = {
            'LEAF-Efficientnet B1 (ours)': {
                'path': 'trained_models/efficientnetb1_full.pth',
                'backbone': 'efficientnet_b1'
            },
            'LEAF-Efficientnet B2 (ours)': {
                'path': 'trained_models/efficientnetb2_full.pth',
                'backbone': 'efficientnet_b2'
            },
            'LEAF-Swin Transformer (ours)': {
                'path': 'trained_models/swin_tiny_full.pth',
                'backbone': 'swin_tiny_patch4_window7_224'
            },
            'EfficientNet-B0': {
                'path': 'trained_models/effb0.pth',
                'backbone': 'efficientnet_b0'
            },
            'EfficientNet-B1': {
                'path': 'trained_models/effb1.pth',
                'backbone': 'efficientnet_b1'
            },
            'EfficientNet-B2': {
                'path': 'trained_models/effb2.pth',
                'backbone': 'efficientnet_b2'
            },
               'Swin Transformer': {
                'path': 'trained_models/swin_tiny.pth',
                'backbone': 'swin_tiny_patch4_window7_224'
            },
            'ResNet-50': {
                'path': 'trained_models/resnet50.pth',
                'backbone': 'resnet50'
            }
        }
        # Use grid layout for 8 models
        layout = 'grid' if len(model_configs) == 8 else 'horizontal'
        compare_models_side_by_side(
            model_configs, 
            args.dataset_root, 
            args.output_dir,
            args.num_samples,
            args.img_size,
            device='cuda',
            layout=layout
        )
    else:
        if not args.model_path or not args.backbone:
            print("Error: --model-path and --backbone are required when not using --compare")
            exit(1)
        
        visualize_gradcam(
            args.model_path,
            args.backbone,
            args.dataset_root,
            args.output_dir,
            args.num_samples,
            args.img_size
        )

