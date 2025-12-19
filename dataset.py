import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os

# ---- 1. LABEL MAPPINGS ----
# Chúng ta cần chuyển đổi nhãn "chữ" sang "số" (integer)
# Mapping cho Task 1 (14 lớp)
TASK1_LABELS = [
    'ASCENDINGCOLON_ADENOCARCINOMA', 'CASIGMOID_COLON', 'CECUM', 
    'COLONADENOCARCINOMA', 'ESOPHAGITIS', 'HEMORRHOID_suspected_CA_colon', 
    'ILEOCECAL_GROWTH', 'POLYPS', 'PYLORUS', 'RECTADENOCARCINOMA', 
    'RECTGROWTH', 'SQUAMUS_CELL_ANAL_CARCINOMA', 'ULCERATIVE_COLITIS', 'Z_LINE'
]
TASK1_MAP = {label: i for i, label in enumerate(TASK1_LABELS)}

# Mapping cho Task 2 (4 lớp)
TASK2_LABELS = ['Normal_Anatomy', 'Benign_Disease', 'Suspicious_PreCancer', 'Malignant_Cancer']
TASK2_MAP = {label: i for i, label in enumerate(TASK2_LABELS)}

# Mapping cho Task 3 (3 lớp)
TASK3_LABELS = ['Upper_GI', 'Colon', 'Recto_Anal']
TASK3_MAP = {label: i for i, label in enumerate(TASK3_LABELS)}


# ---- 2. LỚP DATASET TÙY CHỈNH ----

class CustomEndoscopyDataset(Dataset):
    """
    Một lớp Dataset tùy chỉnh để đọc file metadata.csv 
    và trả về (image, label1, label2, label3).
    """
    def __init__(self, csv_file, transform=None):
        """
        Args:
            csv_file (string): Đường dẫn đến file .csv (train_metadata.csv hoặc test_metadata.csv).
            transform (callable, optional): Các phép biến đổi (augmentation) áp dụng cho ảnh.
        """
        # Đọc file CSV
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Không tìm thấy file metadata: {csv_file}. Bạn đã chạy create_metadata_csv.py chưa?")
            
        self.metadata = pd.read_csv(csv_file)
        self.transform = transform
        
        # Lưu trữ các mapping để tham khảo
        self.task1_map = TASK1_MAP
        self.task2_map = TASK2_MAP
        self.task3_map = TASK3_MAP

    def __len__(self):
        """Trả về tổng số lượng ảnh trong dataset."""
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Lấy một mẫu dữ liệu tại vị trí idx.
        """
        # Lấy thông tin từ hàng thứ idx trong file CSV
        img_path = self.metadata.iloc[idx]['filepath']
        
        # Lấy nhãn dạng chữ
        label1_str = self.metadata.iloc[idx]['label_task1']
        label2_str = self.metadata.iloc[idx]['label_task2']
        label3_str = self.metadata.iloc[idx]['label_task3']
        
        # Mở ảnh
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"LỖI: Không tìm thấy file ảnh: {img_path}. Kiểm tra lại đường dẫn trong file CSV.")
            return None, None, None, None # Sẽ được lọc ra bởi collate_fn
        except Exception as e:
            print(f"LỖI khi mở ảnh {img_path}: {e}")
            return None, None, None, None

        # Áp dụng các phép biến đổi (resize, augment, to tensor, normalize)
        if self.transform:
            image = self.transform(image)
            
        # Chuyển đổi nhãn chữ sang nhãn số
        label1_int = self.task1_map[label1_str]
        label2_int = self.task2_map[label2_str]
        label3_int = self.task3_map[label3_str]
        
        # Convert nhãn sang dạng Tensor
        label1 = torch.tensor(label1_int, dtype=torch.long)
        label2 = torch.tensor(label2_int, dtype=torch.long)
        label3 = torch.tensor(label3_int, dtype=torch.long)

        return image, label1, label2, label3

# ---- 3. CÁC HÀM TIỆN ÍCH (để sử dụng trong train.py) ----

# Hàm này rất quan trọng để bỏ qua các ảnh bị lỗi (nếu có)
def collate_fn(batch):
    """
    Lọc ra các mẫu (None) bị lỗi trong quá trình tải.
    """
    batch = list(filter(lambda x: x[0] is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch)

# Ví dụ cách sử dụng (để kiểm tra nhanh)
if __name__ == '__main__':
    from torchvision import transforms
    
    # Định nghĩa một phép biến đổi đơn giản để test
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    print("Đang kiểm tra 'train_metadata.csv'...")
    try:
        train_dataset = CustomEndoscopyDataset(
            csv_file='train_metadata.csv', 
            transform=test_transform
        )
        
        # Thử lấy 1 mẫu
        if len(train_dataset) > 0:
            img, l1, l2, l3 = train_dataset[0]
            print(f"\nKiểm tra thành công file train_metadata.csv:")
            print(f"  - Kích thước ảnh: {img.shape}")
            print(f"  - Nhãn Task 1 (số): {l1.item()}")
            print(f"  - Nhãn Task 2 (số): {l2.item()}")
            print(f"  - Nhãn Task 3 (số): {l3.item()}")
            print(f"  - Tổng số mẫu train: {len(train_dataset)}")
        else:
            print("Dataset train trống!")

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"Gặp lỗi khi kiểm tra dataset: {e}")

    print("\nĐang kiểm tra 'test_metadata.csv'...")
    try:
        test_dataset = CustomEndoscopyDataset(
            csv_file='test_metadata.csv', 
            transform=test_transform
        )
        # Thử lấy 1 mẫu
        if len(test_dataset) > 0:
            img, l1, l2, l3 = test_dataset[0]
            print(f"\nKiểm tra thành công file test_metadata.csv:")
            print(f"  - Kích thước ảnh: {img.shape}")
            print(f"  - Tổng số mẫu test: {len(test_dataset)}")
        else:
            print("Dataset test trống!")
            
    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"Gặp lỗi khi kiểm tra dataset: {e}")