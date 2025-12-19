import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
from dataset import TASK1_MAP  # Reuse the CRCCD label map

# Mapping from HyperKvasir folder names to CRCCD class names
# Key: HyperKvasir folder name (or partial match)
# Value: CRCCD class name

HYPER_TO_CRCCD_MAP = {
    'polyps': 'POLYPS',
    'ulcerative-colitis': 'ULCERATIVE_COLITIS', # Will match all grades
    'hemorrhoids': 'HEMORRHOID_suspected_CA_colon',
    'cecum': 'CECUM',
    'z-line': 'Z_LINE',
    'pylorus': 'PYLORUS',
    'esophagitis': 'ESOPHAGITIS', # Will match a and b-d
}

class HyperKvasirDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Path to 'dataset_hyper_kvasir' directory.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = [] # List of (image_path, label_int)
        
        self._prepare_dataset()

    def _prepare_dataset(self):
        # We need to walk through the directory and find matching folders
        # HyperKvasir structure is complex, so we'll use glob or walk
        
        print(f"Scanning HyperKvasir dataset at {self.root_dir}...")
        
        for root, dirs, files in os.walk(self.root_dir):
            folder_name = os.path.basename(root)
            
            # Check if this folder maps to a CRCCD class
            crccd_label = None
            
            # Exact match or prefix match logic
            if folder_name == 'polyps':
                crccd_label = 'POLYPS'
            elif folder_name == 'hemorrhoids':
                crccd_label = 'HEMORRHOID_suspected_CA_colon'
            elif folder_name == 'cecum':
                crccd_label = 'CECUM'
            elif folder_name == 'z-line':
                crccd_label = 'Z_LINE'
            elif folder_name == 'pylorus':
                crccd_label = 'PYLORUS'
            elif folder_name.startswith('ulcerative-colitis'):
                crccd_label = 'ULCERATIVE_COLITIS'
            elif folder_name.startswith('esophagitis'):
                crccd_label = 'ESOPHAGITIS'
            
            if crccd_label:
                label_int = TASK1_MAP.get(crccd_label)
                if label_int is not None:
                    count = 0
                    for file in files:
                        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                            path = os.path.join(root, file)
                            self.samples.append((path, label_int))
                            count += 1
                    # print(f"  Found {count} images for {crccd_label} in {folder_name}")

        print(f"Total mapped samples found: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_int = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return None, None

        if self.transform:
            image = self.transform(image)
            
        label = torch.tensor(label_int, dtype=torch.long)
        
        # For compatibility with the training loop which expects 3 labels,
        # we can return dummy labels for task 2 and 3, or just the main label.
        # Since we are only evaluating Task 1 (Cross-Dataset), we'll return dummies for others.
        return image, label, torch.tensor(-1), torch.tensor(-1)

if __name__ == '__main__':
    # Test the dataset
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    ds = HyperKvasirDataset(root_dir='e:/INTERNSHIP/IAST/colorectal/dataset_hyper_kvasir', transform=transform)
    if len(ds) > 0:
        print("First sample:", ds[0])
