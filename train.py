#!/usr/bin/env python3
"""
SIMPLE TRAINING - Version 1
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import DataPreprocessor
from model_training import FlowerClassifier
from model_evaluation import ModelEvaluator
from utils import plot_training_history, ensure_directories

def main():
    parser = argparse.ArgumentParser(description='Simple Flower Training')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--dataset', type=str, default='dataset', help='Dataset path')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SIMPLE FLOWER TRAINING")
    print("=" * 60)
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print(f"Dataset: {args.dataset}")
    print("-" * 50)
    
    ensure_directories()
    
    # Load data
    preprocessor = DataPreprocessor(target_size=(128, 128))
    data = preprocessor.load_dataset_kaggle(args.dataset)
    
    if data is None:
        return
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data_random(
        data['images'], data['labels']
    )
    
    # Build model
    classifier = FlowerClassifier()
    model = classifier.build_simple_model()
    
    # Train
    history = classifier.train_simple(
        model, X_train, y_train, X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch
    )
    
    # Evaluate
    evaluator = ModelEvaluator()
    accuracy, loss = evaluator.evaluate(model, X_test, y_test, data['class_names'])
    
    # Plot
    plot_training_history(history, 'results/training_history_simple.png')
    
    # Save
    model.save('models/flower_model_simple.h5')
    print(f"\n✓ Model saved as 'models/flower_model_simple.h5'")
    print(f"✓ Final Accuracy: {accuracy*100:.2f}%")

if __name__ == "__main__":
    main()