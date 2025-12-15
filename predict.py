#!/usr/bin/env python3
"""
PREDICTION SCRIPT
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
import argparse
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from hsv_segmentation import HSVSegmenter
from utils import ensure_directories

def predict_flower(image_path, model_path='models/flower_model_simple.h5'):
    print("=" * 60)
    print("FLOWER PREDICTION")
    print("=" * 60)
    
    ensure_directories()
    
    # Check files
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first:")
        print("  python train.py --epochs 30 --batch 32")
        return
    
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image")
        return
    
    print(f"Image size: {img.shape[1]}x{img.shape[0]}")
    
    # Segment
    segmenter = HSVSegmenter()
    segmented, mask, bbox = segmenter.segment(img, show_process=True)
    
    # Preprocess
    img_rgb = cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (128, 128))
    img_normalized = img_resized / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)
    
    # Predict
    predictions = model.predict(img_input, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx] * 100
    
    # Class names
    class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
    
    # Display results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Segmented
    axes[1].imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Segmented Flower')
    axes[1].axis('off')
    
    # Predictions bar chart
    colors = ['red' if i == class_idx else 'gray' for i in range(len(class_names))]
    axes[2].barh(class_names, predictions[0] * 100, color=colors)
    axes[2].set_xlabel('Confidence (%)')
    axes[2].set_title(f'Prediction: {class_names[class_idx]}\n({confidence:.1f}%)')
    axes[2].set_xlim([0, 100])
    
    for i, (name, prob) in enumerate(zip(class_names, predictions[0])):
        axes[2].text(prob*100 + 1, i, f'{prob*100:.1f}%', va='center')
    
    plt.tight_layout()
    plt.savefig('results/prediction_result.png', dpi=150)
    plt.show()
    
    # Print results
    print(f"\n{'='*40}")
    print("PREDICTION RESULTS")
    print('='*40)
    print(f"Predicted Flower: {class_names[class_idx]}")
    print(f"Confidence: {confidence:.1f}%")
    print(f"Bounding Box: {bbox}")
    
    print(f"\nAll Predictions:")
    sorted_indices = np.argsort(predictions[0])[::-1]
    for i, idx in enumerate(sorted_indices):
        print(f"{i+1}. {class_names[idx]}: {predictions[0][idx]*100:.1f}%")
    
    return class_names[class_idx], confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict flower type')
    parser.add_argument('--image', required=True, help='Path to image')
    parser.add_argument('--model', default='models/flower_model_simple.h5', help='Model path')
    
    args = parser.parse_args()
    
    result = predict_flower(args.image, args.model)
    if result:
        flower, confidence = result
        print(f"\n✓ Prediction: {flower} ({confidence:.1f}% confidence)")