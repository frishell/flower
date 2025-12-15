#!/usr/bin/env python3
"""
MAIN PROGRAM
"""

import os
import sys
import yaml
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import DataPreprocessor
from model_training import FlowerClassifier
from model_evaluation import ModelEvaluator
from utils import plot_training_history, ensure_directories

def train_mode(config):
    print("=" * 60)
    print("MAIN PROGRAM - TRAINING MODE")
    print("=" * 60)
    
    ensure_directories()
    
    # Load data
    preprocessor = DataPreprocessor(target_size=(128, 128))
    data = preprocessor.load_dataset_kaggle(config['paths']['dataset'])
    
    if data is None:
        return
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data_random(
        data['images'], data['labels']
    )
    
    # Build model
    classifier = FlowerClassifier()
    model = classifier.build_improved_model()
    
    # Train
    history = classifier.train_with_augmentation(
        model, X_train, y_train, X_val, y_val,
        epochs=config['training']['epochs'],
        batch_size=config['training']['batch_size']
    )
    
    # Evaluate
    evaluator = ModelEvaluator()
    evaluator.evaluate(model, X_test, y_test, data['class_names'])
    
    # Plot
    plot_training_history(history, 'results/training_history_main.png')
    
    # Save
    model.save(config['paths']['model'])
    print(f"\n✓ Model saved as '{config['paths']['model']}'")

def main():
    parser = argparse.ArgumentParser(description='Main Flower Detection Program')
    parser.add_argument('--mode', choices=['train'], default='train', help='Operation mode')
    parser.add_argument('--config', default='config.yaml', help='Config file')
    
    args = parser.parse_args()
    
    # Load config
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'paths': {'dataset': 'dataset', 'model': 'models/flower_detection_model.h5'},
            'training': {'epochs': 50, 'batch_size': 32}
        }
    
    if args.mode == 'train':
        train_mode(config)
    else:
        print(f"Mode '{args.mode}' not implemented")

if __name__ == "__main__":
    main()