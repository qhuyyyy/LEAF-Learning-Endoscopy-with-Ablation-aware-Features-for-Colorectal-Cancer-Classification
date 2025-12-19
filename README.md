Architecture.jpg

## LEAF: Learning Endoscopy with Ablation-aware Features for Colorectal Cancer Classification

### 1. Datasets

Two complementary datasets are leveraged:

- **CRCCD_V1 (Mendeley Data)** – 7,000 labeled training images and 1,750 testing images distributed over 14 clinically relevant categories (500 / 125 images per class, respectively). The classes include _ASCENDINGCOLON_ADENOCARCINOMA, CASIGMOID_COLON, CECUM, …, Z_LINE_. Custom metadata files (`train_metadata.csv`, `test_metadata.csv`) store, for every image, three labels: fine-grained disease class (Task 1), pathological severity group (Task 2), and anatomical region group (Task 3).
- **HyperKvasir** – a large-scale upper & lower GI dataset used exclusively for cross-dataset evaluation. We map seven overlapping categories (Polyp, Ulcerative Colitis, Hemorrhoids, Cecum, Z-line, Pylorus, Esophagitis) to assess robustness and domain generalization.

### 2. Methodology

#### 3.1 Multi-Task Learning (Hard Sharing)

- Backbone: Any models
- Heads: three task-specific classifiers (14 classes, 4 classes, 3 classes). Loss weights follow `L = 1.0·L_task1 + 0.1·L_task2 + 0.5·L_task3`.
- Augmentation: resize + random crops, flips, rotations ±30°, color jitter, affine transforms, grayscale perturbation, normalization, random erasing.
- Optimization: AdamW, cosine scheduler (T_max = 10) with floor at 1e-6, label smoothing (0.1), gradient clipping, early stopping.

#### 2.2 Baseline Single-Task Backbones

To fairly benchmark the MTL approach we train single-head classifiers that only predict the 14 fine-grained classes while reusing the same augmentation, optimizer, scheduler, and logging strategy:

- EfficientNet family (`train_effb.py`, supporting B0–B3 through CLI arguments).
- ResNet-50 (`train_resnet50.py`), ResNet-101 (`train_resnet101.py`).
- DenseNet-121 (`train_densenet121.py`).
- Swin Transformer (`train_swin.py`).

#### 2.3 Ablation Variants

`train_ablation.py` implements the following regimes over the entire CRCCD dataset:

1. Task1 only (single-head control).
2. Task1 + Task2 (disease severity auxiliary).
3. Task1 + Task3 (anatomical auxiliary).
   All scripts accept the same hyper-parameters as `train.py` (input size, batch size, epochs, LR, custom metadata/log paths, etc.) to ensure apples-to-apples comparisons.

### 3. Cross-Dataset Evaluation

`evaluate.py` loads checkpoints trained on CRCCD and tests them on HyperKvasir. The tool reports overall accuracy, per-class precision/recall/F1, and saves confusion matrices (PNG). This evaluation measures domain robustness and quantifies the benefit of auxiliary tasks for generalization.

### 4. Structure of the repository

```
colorectal/
├── dataset_CRCCD/                # Dataset gốc (CRCCD)
├── dataset_hyper_kvasir/         # Dataset HyperKvasir
├── analysis_outputs/             # Kết quả phân tích models (fine-tuned)
├── analysis_outputs_scratch/     # Kết quả phân tích models (scratch)
├── evaluation_outputs/           # Kết quả đánh giá chi tiết (fine-tuned)
├── evaluation_outputs_scratch/   # Kết quả đánh giá chi tiết (scratch)
├── logs/                         # Tensorboard logs (fine-tuned)
├── logs_scratch/                 # Tensorboard logs (scratch)
├── trained_models/               # Checkpoints models (fine-tuned)
├── trained_models_scratch/       # Checkpoints models (scratch)
├── figures/                      # Hình ảnh biểu đồ, visualizations
├── analyze_models.py             # Script phân tích kết quả training
├── benchmark_models.py           # Script benchmark models (fine-tuned)
├── benchmark_models_scratch.py   # Script benchmark models (scratch)
├── create_metadata_csv.py        # Tạo file metadata cho dataset
├── dataset.py                    # Class dataset cho CRCCD
├── dataset_hyper.py              # Class dataset cho HyperKvasir
├── evaluate.py                   # Script đánh giá model
├── generate_model_comparison_figure.py # Tạo biểu đồ so sánh
├── model.py                      # Định nghĩa kiến trúc model
├── train.py                      # Script training chính (MTL)
├── train_ablation.py             # Training ablation studies
├── train_densenet121.py          # Training DenseNet121
├── train_effb.py                 # Training EfficientNet
├── train_resnet101.py            # Training ResNet101
├── train_resnet50.py             # Training ResNet50
├── train_swin.py                 # Training Swin Transformer
├── train_metadata.csv            # File CSV chứa thông tin labels (generated)
├── visualize_gradcam.py          # Script visualize GradCAM
├── requirements.txt              # Thư viện cần thiết
└── README.md                     # File này
```

### 5. Usage Guide

1. **Environment Setup**

   ```bash
   pip install -r requirements.txt
   ```

2. **Metadata Creation**

   ```bash
   python create_metadata_csv.py  # generates train_metadata.csv with 3 labels per sample
   ```

3. **Training**

## Or you can use our pretrained model: https://drive.google.com/drive/folders/1JS5HoLqxO8ILpzl3rr-gaHb5a24TJ_Z5?usp=sharing

- Full MTL model:

  ```bash
  `
  python train.py --metadata train_metadata.csv --save-path trained_models/efficientnetb1_full.pth --log-path logs/effb2_full.json --backbone efficientnet_b1 --epochs 30 --lr 7e-5 #đã train
  `
  python train.py --metadata train_metadata.csv --save-path trained_models/efficientnetb2_full.pth --log-path logs/effb2_full.json --backbone efficientnet_b2 --epochs 30 --lr 7e-5 #đã train
  `
  python train_swin.py --metadata train_metadata.csv --save-path trained_models/swin_tiny_full.pth --log-path logs/swin_tiny_full.json --lr 1e-4 --epochs 30 --batch-size 16 #đã train
  `
  ```

- Ablation variants (EfficientNet-B2 backbone):

  ```bash
  `
  python train_ablation.py --variant task1 --metadata train_metadata.csv --save-path trained_models/task1.pth --log-path logs/task1.json --backbone efficientnet_b2 --epochs 30 --learning-rate 1e-4 --pretrained #đã train
  `
  python train_ablation.py --variant task1_task2 --metadata train_metadata.csv --save-path trained_models/task1_task2.pth --log-path logs/task1_task2.json --backbone efficientnet_b2 --epochs 30 --learning-rate 7e-5 --pretrained #đã train
  `
  python train_ablation.py --variant task1_task3 --metadata train_metadata.csv --save-path trained_models/task1_task3.pth --log-path logs/task1_task3.json --backbone efficientnet_b2 --epochs 30 --learning-rate 7e-5 --pretrained #đã đánh giá
  ```

- Baseline single-task models (pretrained):
  ```bash
  `
  python train_effb.py --backbone efficientnet_b0 --img-size 224 --save-path trained_models/effb0.pth --log-path logs/effb0.json #đã train
  `
  python train_effb.py --backbone efficientnet_b1 --img-size 224 --metadata train_metadata.csv --save-path trained_models/effb1.pth --log-path logs/effb1.json #đã train
  `
  python train_effb.py --backbone efficientnet_b3 --img-size 224 --metadata train_metadata.csv --save-path trained_models/effb3.pth --log-path logs/effb3.json #đã train
  `
  python train_resnet50.py --backbone resnet50 --img-size 224 --save-path trained_models/resnet50.pth --log-path logs/resnet50.json #đã train
  `
  python train_resnet101.py --backbone resnet101 --img-size 224 --batch-size 16 --epochs 30 --lr 1e-4 --metadata train_metadata.csv --save-path trained_models/resnet101.pth --log-path logs/resnet101.json #đã train
  `
  python train_densenet121.py --backbone densenet121 --img-size 224 --batch-size 16 --epochs 30 --lr 1e-4 --metadata train_metadata.csv --save-path trained_models/densenet121_task1_best.pth --log-path logs/densenet121_task1.json #đã train
  ```

```

```

4. **Cross-Dataset Evaluation**

   - Full MTL model:

```bash
`
  python evaluate.py --model-path trained_models/efficientnetb1_full.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb1_full --backbone efficientnet_b1 #đã đánh giá
`
    python evaluate.py --model-path trained_models/efficientnetb2_full.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb2_full --backbone efficientnet_b2 #đã đánh giá
`
    python evaluate.py --model-path trained_models/swin_tiny_full.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/swin_tiny_full --backbone swin_tiny_patch4_window7_224 --img-size 224 #đã đánh giá
    `
```

- Ablation variants:

```bash
  `
    python evaluate.py --model-path trained_models/task1.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb2_task1_cross --backbone efficientnet_b2 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/task1_task2.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb2_task1_2_cross --backbone efficientnet_b2 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/task1_task3.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb2_task1_3_cross --backbone efficientnet_b2 #đã đánh giá
```

- Baseline single-task models:
  ```bash
    `
    python evaluate.py --model-path trained_models/effb0.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb0_cross --backbone efficientnet_b0 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/effb1.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb1_cross --backbone efficientnet_b1 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/effb3.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/effb3_cross --backbone efficientnet_b3 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/resnet50.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/resnet50_cross --backbone resnet50 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/resnet101.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/resnet101_cross --backbone resnet101 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/densenet121.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/densenet121_cross --backbone densenet121 #đã đánh giá
    `
    python evaluate.py --model-path trained_models/swin_tiny_task1.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs/swin_tiny_task1 --backbone swin_tiny_patch4_window7_224 --img-size 224 #đã đánh giá
  ```

### 7. Training Without Pretrained Weights (Scratch)

Use these command variants to train everything from scratch (no ImageNet initialization):

- Full MTL model:
  ```bash
  `
  python train.py --metadata train_metadata.csv --save-path trained_models_scratch/efficientnetb2_full.pth --log-path logs_scratch/effb2_full.json --backbone efficientnet_b2 --epochs 80 --lr 3e-4 --no-pretrained  #đã train
  `
  python train_swin.py --metadata train_metadata.csv --save-path trained_models_scratch/swin_tiny_full.pth --log-path logs_scratch/swin_tiny_full.json --lr 1e-4 --epochs 80 --batch-size 16 --scratch #đã train
  `
  python train.py --metadata train_metadata.csv --save-path trained_models_scratch/efficientnetb1_full.pth --log-path logs_scratch/effb1_full.json --backbone efficientnet_b1 --epochs 80 --lr 3e-4 --no-pretrained #đã train
  `
  python train.py --metadata train_metadata.csv --save-path trained_models_scratch/resnet50_full.pth --log-path logs_scratch/resnet50_full.json --backbone resnet50 --epochs 80 --lr 3e-4 --no-pretrained #đang train
  ```
- Baseline single-task backbones (add `--no-pretrained` to disable ImageNet init):
  ```bash
  `
  python train_effb.py --backbone efficientnet_b0 --img-size 224 --save-path trained_models_scratch/effb0.pth --log-path logs_scratch/effb0.json --epochs 80 --no-pretrained #đã train
  `
  python train_effb.py --backbone efficientnet_b1 --img-size 224 --metadata train_metadata.csv --save-path trained_models_scratch/effb1.pth --log-path logs_scratch/effb1.json --epochs 80 --lr 7e-5 --no-pretrained #đã train
  `
  python train_ablation.py --variant task1 --metadata train_metadata.csv --save-path trained_models_scratch/effb2.pth --log-path logs_scratch/task1.json --backbone efficientnet_b2 --epochs 80 --learning-rate 1e-4 #đã train
  `
  python train_effb.py --backbone efficientnet_b3 --img-size 224 --metadata train_metadata.csv --save-path trained_models_scratch/effb3.pth --log-path logs_scratch/effb3.json --epochs 80 --lr 7e-5 --no-pretrained #đã train
  `
  python train_resnet50.py --backbone resnet50 --img-size 224 --save-path trained_models_scratch/resnet50.pth --log-path logs_scratch/resnet50.json --epochs 80 --lr 7e-5 --no-pretrained #đã train
  `
  python train_resnet101.py --backbone resnet101 --img-size 224 --batch-size 16 --epochs 80 --lr 7e-5 --metadata train_metadata.csv --save-path trained_models_scratch/resnet101.pth --log-path logs_scratch/resnet101.json --no-pretrained #đã train
  `
  python train_densenet121.py --backbone densenet121 --img-size 224 --batch-size 16 --epochs 80 --lr 7e-5 --metadata train_metadata.csv --save-path trained_models_scratch/densenet121.pth --log-path logs_scratch/densenet121.json --no-pretrained #đã đánh giá
  ```

### 8. Cross-Dataset Evaluation (Scratch)

- Full MTL model:

```bash
`
    python evaluate.py --model-path trained_models_scratch/efficientnetb2_full.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/effb2_full --backbone efficientnet_b2 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/swin_tiny_full.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/swin_tiny --backbone swin_tiny_patch4_window7_224 --img-size 224 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/efficientnetb1_full.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/effb1_full --backbone efficientnet_b1 --img-size 224 #đã dánh giá
```

- Baseline single-task models:
  ```bash
    `
    python evaluate.py --model-path trained_models_scratch/effb0.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/effb0 --backbone efficientnet_b0 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/effb1.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/effb1 --backbone efficientnet_b1 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/effb2.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/ effb2 --backbone efficientnet_b2 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/effb3.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/effb3 --backbone efficientnet_b3 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/resnet50.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/resnet50 --backbone resnet50 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/resnet101.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/resnet101 --backbone resnet101  #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/densenet121.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/densenet121 --backbone densenet121 #đã đánh giá
    `
    python evaluate.py --model-path trained_models_scratch/swin_tiny_task1.pth --hyper-root dataset_hyper_kvasir --output-dir evaluation_outputs_scratch/swin_tiny_task1 --backbone swin_tiny_patch4_window7_224 --img-size 224 #đã dánh giá
  ```

## 1. Grad-CAM Visualization

#### So sánh MTL vs Baselines

```bash
python visualize_gradcam.py --compare  --dataset-root dataset_hyper_kvasir   --output-dir analysis_outputs/gradcam --num-samples 20
```

## 2. Model Benchmark

#### So sánh tất cả models

```bash
python benchmark_models.py --compare-all  --output-dir analysis_outputs/benchmark  --img-size 224   --num-runs 100
`
python benchmark_models_scratch.py --compare-all --output-dir analysis_outputs_scratch/benchmark --img-size 224 --num-runs 100
```

## 3. Model confident

```bash
`
python comparison_figure.py --dataset-root dataset_hyper_kvasir --output-dir figures --num-samples 10
```
