"""
Benchmark Models: Inference Time, Parameters, FLOPs
Analyzes computational efficiency of MTL vs baseline models
"""
import torch
import torch.nn as nn
import argparse
from pathlib import Path
import time
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from thop import profile, clever_format

from model import MTL_EndoscopyNet


def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def measure_inference_time(model, input_tensor, device, num_runs=100, warmup=10):
    """Measure average inference time"""
    model.eval()
    model.to(device)
    input_tensor = input_tensor.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Measure inference time
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.time()
            _ = model(input_tensor)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.time()
            times.append((end - start) * 1000)  # Convert to milliseconds
    
    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    
    return avg_time, std_time, min(times), max(times)


def calculate_flops(model, input_tensor):
    """Calculate FLOPs using thop"""
    try:
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
        return flops, params
    except Exception as e:
        print(f"Error calculating FLOPs: {e}")
        return None, None


def benchmark_model(model_path, backbone_name, img_size=224, batch_size=1, 
                   device='cuda', num_runs=100):
    """Benchmark a single model"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print(f"Benchmarking: {Path(model_path).stem} ({backbone_name})")
    print(f"{'='*60}")
    
    # Load model
    try:
        model = MTL_EndoscopyNet(backbone_name=backbone_name, pretrained=False).to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    
    # Create dummy input
    input_tensor = torch.randn(batch_size, 3, img_size, img_size)
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Total Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable Parameters: {trainable_params:,}")
    
    # Measure inference time
    print(f"\nMeasuring inference time ({num_runs} runs)...")
    avg_time, std_time, min_time, max_time = measure_inference_time(
        model, input_tensor, device, num_runs
    )
    print(f"Average: {avg_time:.2f} ± {std_time:.2f} ms")
    print(f"Min: {min_time:.2f} ms, Max: {max_time:.2f} ms")
    print(f"Throughput: {1000/avg_time:.2f} FPS")
    
    # Calculate FLOPs
    print(f"\nCalculating FLOPs...")
    flops, params_flop = calculate_flops(model, input_tensor)
    if flops:
        flops_g = flops / 1e9
        print(f"FLOPs: {flops:,} ({flops_g:.2f} GFLOPs)")
    
    # Memory usage (GPU)
    if device.type == 'cuda':
        memory_allocated = torch.cuda.memory_allocated(device) / 1024**2  # MB
        memory_reserved = torch.cuda.memory_reserved(device) / 1024**2  # MB
        print(f"\nGPU Memory:")
        print(f"  Allocated: {memory_allocated:.2f} MB")
        print(f"  Reserved: {memory_reserved:.2f} MB")
    else:
        memory_allocated = None
        memory_reserved = None
    
    return {
        'model_name': Path(model_path).stem,
        'backbone': backbone_name,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'params_millions': total_params / 1e6,
        'avg_inference_ms': avg_time,
        'std_inference_ms': std_time,
        'min_inference_ms': min_time,
        'max_inference_ms': max_time,
        'fps': 1000 / avg_time,
        'flops': flops if flops else None,
        'gflops': flops / 1e9 if flops else None,
        'gpu_memory_mb': memory_allocated,
        'img_size': img_size,
        'batch_size': batch_size
    }


def benchmark_multiple_models(model_configs, output_dir, img_size=224, 
                              batch_size=1, device='cuda', num_runs=100):
    """Benchmark multiple models and create comparison report"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for name, config in model_configs.items():
        model_path = config['path']
        backbone = config['backbone']
        
        result = benchmark_model(
            model_path, backbone, img_size, batch_size, device, num_runs
        )
        
        if result:
            result['display_name'] = name
            results.append(result)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    csv_path = output_dir / 'benchmark_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # Save to JSON
    json_path = output_dir / 'benchmark_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {json_path}")
    
    # Create visualizations
    create_visualizations(df, output_dir)
    
    return df


def create_visualizations(df, output_dir):
    """Create comparison visualizations"""
    output_dir = Path(output_dir)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    
    # 1. Parameters comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Parameters
    ax = axes[0, 0]
    bars = ax.barh(df['display_name'], df['params_millions'], color='steelblue')
    ax.set_xlabel('Parameters (Millions)', fontsize=12)
    ax.set_title('Model Size Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(row['params_millions'] + 0.5, i, f"{row['params_millions']:.2f}M", 
                va='center', fontsize=10)
    
    # Inference Time
    ax = axes[0, 1]
    bars = ax.barh(df['display_name'], df['avg_inference_ms'], color='coral')
    ax.set_xlabel('Inference Time (ms)', fontsize=12)
    ax.set_title('Inference Speed Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(row['avg_inference_ms'] + 0.5, i, f"{row['avg_inference_ms']:.2f}ms", 
                va='center', fontsize=10)
    
    # FPS
    ax = axes[1, 0]
    bars = ax.barh(df['display_name'], df['fps'], color='green')
    ax.set_xlabel('Throughput (FPS)', fontsize=12)
    ax.set_title('Throughput Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(row['fps'] + 0.5, i, f"{row['fps']:.1f} FPS", 
                va='center', fontsize=10)
    
    # FLOPs (if available)
    ax = axes[1, 1]
    if df['gflops'].notna().any():
        valid_df = df[df['gflops'].notna()]
        bars = ax.barh(valid_df['display_name'], valid_df['gflops'], color='purple')
        ax.set_xlabel('FLOPs (GFLOPs)', fontsize=12)
        ax.set_title('Computational Complexity', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        for i, (idx, row) in enumerate(valid_df.iterrows()):
            ax.text(row['gflops'] + 0.1, i, f"{row['gflops']:.2f}G", 
                    va='center', fontsize=10)
    else:
        ax.text(0.5, 0.5, 'FLOPs data not available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'benchmark_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_dir / 'benchmark_comparison.png'}")
    plt.close()
    
    # 2. Efficiency plot (Params vs Speed)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(df['params_millions'], df['fps'], 
                        s=200, alpha=0.6, c=range(len(df)), cmap='viridis')
    
    for i, row in df.iterrows():
        ax.annotate(row['display_name'], 
                   (row['params_millions'], row['fps']),
                   xytext=(5, 5), textcoords='offset points', fontsize=10)
    
    ax.set_xlabel('Parameters (Millions)', fontsize=12)
    ax.set_ylabel('Throughput (FPS)', fontsize=12)
    ax.set_title('Model Efficiency: Size vs Speed', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'efficiency_plot.png', dpi=300, bbox_inches='tight')
    print(f"Efficiency plot saved to {output_dir / 'efficiency_plot.png'}")
    plt.close()
    
    # 3. Detailed comparison table
    fig, ax = plt.subplots(figsize=(14, len(df) * 0.5 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = df[['display_name', 'params_millions', 'avg_inference_ms', 
                     'fps', 'gflops']].copy()
    table_data.columns = ['Model', 'Params (M)', 'Inference (ms)', 'FPS', 'GFLOPs']
    table_data = table_data.round(2)
    
    table = ax.table(cellText=table_data.values,
                    colLabels=table_data.columns,
                    cellLoc='center',
                    loc='center',
                    bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(table_data.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    plt.title('Model Benchmark Summary', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(output_dir / 'benchmark_table.png', dpi=300, bbox_inches='tight')
    print(f"Comparison table saved to {output_dir / 'benchmark_table.png'}")
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Benchmark Models')
    parser.add_argument('--model-path', type=str, help='Path to single model checkpoint')
    parser.add_argument('--backbone', type=str, help='Backbone name for single model')
    parser.add_argument('--output-dir', type=str, default='benchmark_outputs', 
                       help='Output directory')
    parser.add_argument('--img-size', type=int, default=224, help='Image size')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size')
    parser.add_argument('--num-runs', type=int, default=100, 
                       help='Number of inference runs for timing')
    parser.add_argument('--compare-all', action='store_true', 
                       help='Compare MTL vs all baseline models')
    parser.add_argument('--device', type=str, default='cuda', 
                       help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    if args.compare_all:
        model_configs = {
            'LEAF-Efficientnet B1 (ours)': {
                'path': 'trained_models_scratch/efficientnetb1_full.pth',
                'backbone': 'efficientnet_b1'
            },
            'LEAF-Efficientnet B2 (ours)': {
                'path': 'trained_models_scratch/efficientnetb2_full.pth',
                'backbone': 'efficientnet_b2'
            },
            'LEAF-Swin Transformer (ours)': {
                'path': 'trained_models_scratch/swin_tiny_full.pth',
                'backbone': 'swin_tiny_patch4_window7_224'
            },
            'EfficientNet-B0': {
                'path': 'trained_models_scratch/effb0.pth',
                'backbone': 'efficientnet_b0'
            },
            'EfficientNet-B1': {
                'path': 'trained_models_scratch/effb1.pth',
                'backbone': 'efficientnet_b1'
            },
            'EfficientNet-B2': {
                'path': 'trained_models_scratch/effb2.pth',
                'backbone': 'efficientnet_b2'
            },
            'EfficientNet-B3': {
                'path': 'trained_models_scratch/effb3.pth',
                'backbone': 'efficientnet_b3'
            },
            'ResNet-50': {
                'path': 'trained_models_scratch/resnet50.pth',
                'backbone': 'resnet50'
            },
            'ResNet-101': {
                'path': 'trained_models_scratch/resnet101.pth',
                'backbone': 'resnet101'
            },
            'DenseNet-121': {
                'path': 'trained_models_scratch/densenet121.pth',
                'backbone': 'densenet121'
            },
              'Swin Transformer': {
                'path': 'trained_models_scratch/swin_tiny.pth',
                'backbone': 'swin_tiny_patch4_window7_224'
            }
        }
        
        df = benchmark_multiple_models(
            model_configs,
            args.output_dir,
            args.img_size,
            args.batch_size,
            args.device,
            args.num_runs
        )
        
        print("\n" + "="*60)
        print("BENCHMARK SUMMARY")
        print("="*60)
        print(df[['display_name', 'params_millions', 'avg_inference_ms', 'fps']].to_string(index=False))
        
    else:
        if not args.model_path or not args.backbone:
            print("Error: --model-path and --backbone are required when not using --compare-all")
            exit(1)
        
        result = benchmark_model(
            args.model_path,
            args.backbone,
            args.img_size,
            args.batch_size,
            args.device,
            args.num_runs
        )
        
        if result:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save result
            with open(output_dir / 'benchmark_result.json', 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\nResult saved to {output_dir / 'benchmark_result.json'}")

