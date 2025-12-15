import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

class DataPreprocessor:
    def __init__(self, target_size=(128, 128), augment=True):
        self.target_size = target_size
        self.augment = augment
        self.class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
        
    def load_dataset_kaggle(self, dataset_path):
        images = []
        labels = []
        
        print(f"Loading dataset from: {dataset_path}")
        print(f"Classes: {self.class_names}")
        
        splits = ['training', 'validation', 'test']
        
        for split in splits:
            split_path = os.path.join(dataset_path, split)
            if not os.path.exists(split_path):
                print(f"  Skipping {split} (not found)")
                continue
                
            print(f"  Loading from {split}...")
            
            for class_idx, class_name in enumerate(self.class_names):
                class_path = os.path.join(split_path, class_name)
                if not os.path.exists(class_path):
                    print(f"    Skipping {class_name}")
                    continue
                
                for img_name in os.listdir(class_path):
                    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        continue
                        
                    img_path = os.path.join(class_path, img_name)
                    
                    try:
                        img = cv2.imread(img_path)
                        if img is None:
                            continue
                            
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, self.target_size)
                        img = img / 255.0
                        
                        images.append(img)
                        labels.append(class_idx)
                        
                    except:
                        continue
        
        if not images:
            print("ERROR: No images loaded!")
            return None
        
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"\nDataset loaded:")
        print(f"  Total images: {len(images)}")
        print(f"  Image shape: {images[0].shape}")
        
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  Class distribution:")
        for class_idx, count in zip(unique, counts):
            print(f"    - {self.class_names[class_idx]}: {count} images")
        
        return {
            'images': images,
            'labels': labels,
            'class_names': self.class_names
        }
    
    def split_data_random(self, images, labels, test_size=0.2, val_size=0.1):
        print(f"\nSplitting data (Random split):")
        print(f"  Test size: {test_size}")
        print(f"  Validation size: {val_size}")
        
        y_encoded = to_categorical(labels, num_classes=len(self.class_names))
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            images, y_encoded, 
            test_size=(test_size + val_size), 
            random_state=42, 
            stratify=labels
        )
        
        test_ratio = test_size / (test_size + val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=test_ratio,
            random_state=42,
            stratify=np.argmax(y_temp, axis=1)
        )
        
        print(f"  Training: {X_train.shape[0]} images")
        print(f"  Validation: {X_val.shape[0]} images")
        print(f"  Test: {X_test.shape[0]} images")
        
        return X_train, X_val, X_test, y_train, y_val, y_test