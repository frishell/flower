import cv2
import numpy as np
import matplotlib.pyplot as plt

class HSVSegmenter:
    def __init__(self):
        pass
    
    def segment(self, image, show_process=False):
        if len(image.shape) == 3 and image.shape[2] == 3:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image.copy()
        
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        lower_yellow = np.array([20, 50, 50])
        upper_yellow = np.array([35, 255, 255])
        
        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        mask = cv2.bitwise_or(mask_red1, mask_red2)
        mask = cv2.bitwise_or(mask, mask_yellow)
        
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        result = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        else:
            x, y, w, h = 0, 0, image.shape[1], image.shape[0]
        
        if show_process:
            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            axes[0,0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axes[0,0].set_title('Original')
            axes[0,1].imshow(hsv)
            axes[0,1].set_title('HSV')
            axes[0,2].imshow(mask, cmap='gray')
            axes[0,2].set_title('Mask')
            axes[1,0].imshow(mask_red1, cmap='gray')
            axes[1,0].set_title('Red Mask 1')
            axes[1,1].imshow(mask_yellow, cmap='gray')
            axes[1,1].set_title('Yellow Mask')
            axes[1,2].imshow(result)
            axes[1,2].set_title('Segmented')
            plt.tight_layout()
            plt.show()
        
        return result, mask, (x, y, w, h)