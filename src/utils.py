import matplotlib.pyplot as plt
import numpy as np
import os

def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['accuracy'], label='Training')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history.history['loss'], label='Training')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history saved to {save_path}")
    
    plt.show()

def visualize_predictions(model, X_test, y_test, class_names, num_samples=10):
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False)
    
    plt.figure(figsize=(15, 8))
    
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i+1)
        plt.imshow(X_test[idx])
        
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred_classes[idx]]
        confidence = y_pred[idx][y_pred_classes[idx]] * 100
        
        color = 'green' if true_label == pred_label else 'red'
        plt.title(f'True: {true_label}\nPred: {pred_label}\n({confidence:.1f}%)', color=color)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/prediction_samples.png', dpi=150)
    plt.show()

def ensure_directories():
    dirs = ['models', 'results', 'test_images']
    for dir_name in dirs:
        os.makedirs(dir_name, exist_ok=True)
    print("Directories created/verified")