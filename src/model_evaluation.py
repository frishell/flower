import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

class ModelEvaluator:
    def __init__(self):
        pass
    
    def evaluate(self, model, X_test, y_test, class_names):
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(y_true, y_pred_classes, target_names=class_names, digits=4))
        
        self.plot_confusion_matrix(y_true, y_pred_classes, class_names)
        
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")
        print(f"Test Loss: {test_loss:.4f}")
        
        return test_accuracy, test_loss
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150)
        plt.show()
    
    def plot_class_distribution(self, y_true, class_names):
        unique, counts = np.unique(y_true, return_counts=True)
        
        plt.figure(figsize=(10, 5))
        bars = plt.bar([class_names[i] for i in unique], counts, color='skyblue')
        plt.title('Class Distribution')
        plt.xlabel('Class')
        plt.ylabel('Number of Images')
        
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/class_distribution.png', dpi=150)
        plt.show()