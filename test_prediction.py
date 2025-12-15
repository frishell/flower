#!/usr/bin/env python3
"""
TEST PREDICTIONS on sample images
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from hsv_segmentation import HSVSegmenter
from utils import ensure_directories

def test_predictions():
    print("=" * 60)
    print("TESTING PREDICTIONS ON SAMPLE IMAGES")
    print("=" * 60)
    
    ensure_directories()
    
    # Load model
    model_path = 'models/flower_model_simple.h5'
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please train the model first: python train.py")
        return
    
    model = tf.keras.models.load_model(model_path)
    
    # Class names
    class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
    
    # Find test images
    test_images = []
    dataset_path = 'dataset/test'
    
    if os.path.exists(dataset_path):
        for class_name in class_names:
            class_path = os.path.join(dataset_path, class_name)
            if os.path.exists(class_path):
                images = [f for f in os.listdir(class_path) if f.endswith('.jpg')][:2]
                for img_name in images:
                    test_images.append((os.path.join(class_path, img_name), class_name))
    
    if not test_images:
        print("No test images found in dataset/test/")
        print("Checking test_images folder...")
        test_dir = 'test_images'
        if os.path.exists(test_dir):
            for img_name in os.listdir(test_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_images.append((os.path.join(test_dir, img_name), 'unknown'))
    
    if not test_images:
        print("No test images found!")
        return
    
    print(f"Testing on {len(test_images)} images...\n")
    
    segmenter = HSVSegmenter()
    results = []
    
    for i, (img_path, true_label) in enumerate(test_images[:10]):
        print(f"\nImage {i+1}: {os.path.basename(img_path)}")
        
        if true_label != 'unknown':
            print(f"True label: {true_label}")
        
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            print("  Failed to load image")
            continue
        
        # Segment
        segmented, mask, bbox = segmenter.segment(img)
        
        # Preprocess
        img_rgb = cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (128, 128))
        img_normalized = img_resized / 255.0
        img_input = np.expand_dims(img_normalized, axis=0)
        
        # Predict
        predictions = model.predict(img_input, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        predicted_label = class_names[predicted_idx]
        confidence = predictions[0][predicted_idx] * 100
        
        if true_label != 'unknown':
            is_correct = predicted_label == true_label
            print(f"Predicted: {predicted_label} ({confidence:.1f}%)")
            print(f"Correct: {'✓' if is_correct else '✗'}")
        else:
            print(f"Predicted: {predicted_label} ({confidence:.1f}%)")
        
        results.append({
            'image': os.path.basename(img_path),
            'true': true_label,
            'predicted': predicted_label,
            'confidence': confidence,
            'correct': predicted_label == true_label if true_label != 'unknown' else None
        })
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    if any(r['correct'] is not None for r in results):
        correct = sum(1 for r in results if r['correct'] == True)
        total = sum(1 for r in results if r['correct'] is not None)
        accuracy = correct / total * 100 if total > 0 else 0
        print(f"Accuracy: {accuracy:.1f}% ({correct}/{total} correct)")
    
    print("\nDetailed Results:")
    for r in results:
        if r['true'] != 'unknown':
            status = '✓' if r['correct'] else '✗'
            print(f"{status} {r['image']}: True={r['true']}, Pred={r['predicted']} ({r['confidence']:.1f}%)")
        else:
            print(f"? {r['image']}: Pred={r['predicted']} ({r['confidence']:.1f}%)")

if __name__ == "__main__":
    test_predictions()