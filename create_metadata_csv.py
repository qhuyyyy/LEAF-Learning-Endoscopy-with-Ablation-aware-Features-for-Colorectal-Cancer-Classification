import os
import pandas as pd
import glob

# Define paths
DATASET_DIR = 'dataset_CRCCD'
TRAIN_DIR = os.path.join(DATASET_DIR, 'Train')
TEST_DIR = os.path.join(DATASET_DIR, 'Test')
OUTPUT_CSV = 'train_metadata.csv'

# Define Mappings
# Task 1 is the folder name itself.

# Task 2: Pathology
# 0: Normal_Anatomy
# 1: Benign_Disease
# 2: Suspicious_PreCancer
# 3: Malignant_Cancer
TASK2_MAPPING = {
    'ASCENDINGCOLON_ADENOCARCINOMA': 'Malignant_Cancer',
    'CASIGMOID_COLON': 'Malignant_Cancer', # Assuming CA = Cancer
    'CECUM': 'Normal_Anatomy',
    'COLONADENOCARCINOMA': 'Malignant_Cancer',
    'ESOPHAGITIS': 'Benign_Disease',
    'HEMORRHOID_suspected_CA_colon': 'Benign_Disease', # Hemorrhoids are benign, even if suspected CA was the referral reason
    'ILEOCECAL_GROWTH': 'Suspicious_PreCancer', # Growth implies suspicion
    'POLYPS': 'Suspicious_PreCancer',
    'PYLORUS': 'Normal_Anatomy',
    'RECTADENOCARCINOMA': 'Malignant_Cancer',
    'RECTGROWTH': 'Suspicious_PreCancer',
    'SQUAMUS_CELL_ANAL_CARCINOMA': 'Malignant_Cancer',
    'ULCERATIVE_COLITIS': 'Benign_Disease',
    'Z_LINE': 'Normal_Anatomy'
}

# Task 3: Location
# 0: Upper_GI
# 1: Colon
# 2: Recto_Anal
TASK3_MAPPING = {
    'ASCENDINGCOLON_ADENOCARCINOMA': 'Colon',
    'CASIGMOID_COLON': 'Colon',
    'CECUM': 'Colon',
    'COLONADENOCARCINOMA': 'Colon',
    'ESOPHAGITIS': 'Upper_GI',
    'HEMORRHOID_suspected_CA_colon': 'Recto_Anal',
    'ILEOCECAL_GROWTH': 'Colon',
    'POLYPS': 'Colon', # Most polyps in this dataset are colonic
    'PYLORUS': 'Upper_GI',
    'RECTADENOCARCINOMA': 'Recto_Anal',
    'RECTGROWTH': 'Recto_Anal',
    'SQUAMUS_CELL_ANAL_CARCINOMA': 'Recto_Anal',
    'ULCERATIVE_COLITIS': 'Colon',
    'Z_LINE': 'Upper_GI'
}

def create_metadata():
    data = []
    
    # Scan Train and Test folders
    for split_dir in [TRAIN_DIR, TEST_DIR]:
        if not os.path.exists(split_dir):
            print(f"Warning: {split_dir} not found.")
            continue
            
        print(f"Scanning {split_dir}...")
        class_folders = os.listdir(split_dir)
        
        for class_name in class_folders:
            class_path = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_path):
                continue
                
            # Get mappings
            label_task2 = TASK2_MAPPING.get(class_name, 'Unknown')
            label_task3 = TASK3_MAPPING.get(class_name, 'Unknown')
            
            if label_task2 == 'Unknown' or label_task3 == 'Unknown':
                print(f"Warning: No mapping for {class_name}")
            
            # Find images
            images = glob.glob(os.path.join(class_path, '*.*'))
            for img_path in images:
                if img_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    # Use relative path for portability
                    # But dataset.py uses the path directly. 
                    # Let's use relative path from the script location
                    rel_path = os.path.relpath(img_path, start='.')
                    
                    data.append({
                        'filepath': rel_path,
                        'label_task1': class_name,
                        'label_task2': label_task2,
                        'label_task3': label_task3
                    })
    
    df = pd.DataFrame(data)
    print(f"Total images found: {len(df)}")
    print(df.head())
    
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved metadata to {OUTPUT_CSV}")

if __name__ == '__main__':
    create_metadata()
