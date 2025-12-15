#!/usr/bin/env python3
"""
CHECK DATASET STRUCTURE
"""

import os
import cv2

def check_dataset():
    print("=" * 60)
    print("CHECKING DATASET STRUCTURE")
    print("=" * 60)
    
    dataset_path = "dataset"
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset folder not found at '{dataset_path}'")
        return False
    
    splits = ['training', 'validation', 'test']
    classes = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
    
    all_ok = True
    
    for split in splits:
        split_path = os.path.join(dataset_path, split)
        if not os.path.exists(split_path):
            print(f"\n✗ {split}/ folder NOT FOUND")
            all_ok = False
            continue
        
        print(f"\n✓ {split}/ folder found")
        
        for cls in classes:
            class_path = os.path.join(split_path, cls)
            if not os.path.exists(class_path):
                print(f"  ✗ {cls}/ NOT FOUND")
                all_ok = False
                continue
            
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if images:
                first_img = os.path.join(class_path, images[0])
                img = cv2.imread(first_img)
                if img is not None:
                    print(f"  ✓ {cls}: {len(images)} images ({img.shape[1]}x{img.shape[0]})")
                else:
                    print(f"  ✗ {cls}: Corrupted images")
                    all_ok = False
            else:
                print(f"  ✗ {cls}: No images")
                all_ok = False
    
    if all_ok:
        print("\n" + "="*60)
        print("✓ DATASET IS READY!")
        print("="*60)
        print("\nTraining options:")
        print("  1. Simple training: python train.py --epochs 30 --batch 32")
        print("  2. Improved training: python train_improved.py --epochs 50 --batch 32")
        print("  3. Kaggle training: python train_kaggle.py --epochs 50 --batch 32")
    else:
        print("\n" + "="*60)
        print("✗ DATASET HAS ISSUES")
        print("="*60)
    
    return all_ok

if __name__ == "__main__":
    check_dataset()