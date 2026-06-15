import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import urllib.request
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw

# Hardcoded COCO label map for SSD models (1-indexed)
COCO_LABELS = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane', 6: 'bus',
    7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light', 11: 'fire hydrant',
    13: 'stop sign', 14: 'parking meter', 15: 'bench', 16: 'bird', 17: 'cat',
    18: 'dog', 19: 'horse', 20: 'sheep', 21: 'cow', 22: 'elephant', 23: 'bear',
    24: 'zebra', 25: 'giraffe', 27: 'backpack', 28: 'umbrella', 31: 'handbag',
    32: 'tie', 33: 'suitcase', 34: 'frisbee', 35: 'skis', 36: 'snowboard',
    37: 'sports ball', 38: 'kite', 39: 'baseball bat', 40: 'baseball glove',
    41: 'skateboard', 42: 'surfboard', 43: 'tennis racket', 44: 'bottle',
    46: 'wine glass', 47: 'cup', 48: 'fork', 49: 'knife', 50: 'spoon', 51: 'bowl',
    52: 'banana', 53: 'apple', 54: 'sandwich', 55: 'orange', 56: 'broccoli',
    57: 'carrot', 58: 'hot dog', 59: 'pizza', 60: 'donut', 61: 'cake', 62: 'chair',
    63: 'couch', 64: 'potted plant', 65: 'bed', 67: 'dining table', 70: 'toilet',
    72: 'tv', 73: 'laptop', 74: 'mouse', 75: 'remote', 76: 'keyboard', 77: 'cell phone',
    78: 'microwave', 79: 'oven', 80: 'toaster', 81: 'sink', 82: 'refrigerator',
    84: 'book', 85: 'clock', 86: 'vase', 87: 'scissors', 88: 'teddy bear',
    89: 'hair drier', 90: 'toothbrush'
}

def load_image(image_path):
    """Loads an image into a uint8 numpy array."""
    img = Image.open(image_path)
    # Ensure RGB
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return np.array(img)

def generate_fallback_image(image_path):
    """Generates a synthetic fallback image with shapes to mock detection if download fails."""
    print("Generating synthetic fallback image...")
    # Create image with a lawn and balls
    img = Image.new("RGB", (640, 480), color=(135, 206, 235)) # Sky blue background
    draw = ImageDraw.Draw(img)
    
    # Draw green grass at the bottom
    draw.rectangle([0, 320, 640, 480], fill=(34, 139, 34))
    
    # Draw a red ball (sports ball index 37 / orange 55)
    draw.ellipse([100, 260, 200, 360], fill=(220, 20, 60), outline=(0,0,0), width=3) # Red sports ball
    
    # Draw a blue dog shape or another ball
    draw.ellipse([400, 240, 520, 360], fill=(30, 144, 255), outline=(0,0,0), width=3) # Blue ball
    
    img.save(image_path)

def main():
    print("====================================================")
    print("Project 22: Object Detection with TF Hub SSD")
    print("Goal: Use SSD MobileNet V2 from TF Hub to detect objects")
    print("====================================================\n")

    # 1. Download sample test image
    image_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/object_detection/test_images/image1.jpg"
    image_path = "test_image.jpg"
    
    print(f"Downloading test image from: {image_url}...")
    try:
        # Fetch image
        urllib.request.urlretrieve(image_url, image_path)
        print(f"Downloaded test image saved to: {image_path}")
    except Exception as e:
        print(f"Failed to download image: {e}")
        image_path = "fallback_image.jpg"
        generate_fallback_image(image_path)
        
    # Load image as numpy array
    img_np = load_image(image_path)
    print(f"Loaded image shape: {img_np.shape} | dtype: {img_np.dtype}")

    # 2. Load SSD MobileNet V2 from TF Hub
    model_url = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
    print(f"\nLoading SSD MobileNet V2 detector from TF Hub: {model_url}...")
    
    try:
        detector = hub.load(model_url)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model from TF Hub: {e}")
        # Try Kaggle redirect fallback
        fallback_url = "https://www.kaggle.com/models/tensorflow/ssd-mobilenet-v2/TensorFlow2/fpnlite-320x320/1"
        print(f"Attempting to load fallback model from: {fallback_url}...")
        detector = hub.load(fallback_url)
        print("Fallback model loaded successfully.")

    # 3. Preprocess image for the model
    # Convert numpy array to tf.uint8 tensor and add batch dimension [1, H, W, 3]
    image_tensor = tf.convert_to_tensor(img_np, dtype=tf.uint8)
    image_tensor = tf.expand_dims(image_tensor, axis=0)

    # 4. Run Object Detection Inference
    print("\nRunning object detection inference...")
    detections = detector(image_tensor)
    
    # Extract keys and convert to numpy arrays
    # Model returns: num_detections, detection_boxes, detection_scores, detection_classes
    num_detections = int(detections["num_detections"][0].numpy())
    detection_boxes = detections["detection_boxes"][0].numpy()
    detection_classes = detections["detection_classes"][0].numpy().astype(int)
    detection_scores = detections["detection_scores"][0].numpy()
    
    print(f"Inference finished. Total raw detections: {num_detections}")

    # 5. Filter Detections (Threshold: 50%)
    score_threshold = 0.50
    valid_indices = np.where(detection_scores > score_threshold)[0]
    
    print(f"Detections with confidence > {score_threshold*100:.1f}%: {len(valid_indices)}")

    # 6. Visualize Detections
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(img_np)
    
    height, width = img_np.shape[:2]
    colors = ['#1a73e8', '#1e8e3e', '#d93025', '#e37400', '#9c27b0', '#00bcd4']
    
    for count, idx in enumerate(valid_indices):
        box = detection_boxes[idx]
        class_id = detection_classes[idx]
        score = detection_scores[idx]
        
        # Get label from COCO dictionary
        class_name = COCO_LABELS.get(class_id, f"Class {class_id}")
        
        # normalized coordinates: [ymin, xmin, ymax, xmax]
        ymin, xmin, ymax, xmax = box
        
        # Convert to absolute coordinates in pixels
        x_min_px = xmin * width
        y_min_px = ymin * height
        box_width = (xmax - xmin) * width
        box_height = (ymax - ymin) * height
        
        # Pick color
        color = colors[count % len(colors)]
        
        # Create a bounding box Rectangle patch
        rect = patches.Rectangle(
            (x_min_px, y_min_px), box_width, box_height,
            linewidth=3, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add a text label box
        label_text = f"{class_name} ({score * 100:.1f}%)"
        ax.text(
            x_min_px + 5, y_min_px + 5, label_text, color='white', fontsize=12, fontweight='bold',
            bbox=dict(facecolor=color, alpha=0.85, pad=4, edgecolor='none'),
            verticalalignment='top'
        )
        
        print(f"Detected: {class_name:<15} | Score: {score * 100:.2f}% | Box: {box}")

    plt.axis('off')
    plt.title(f"SSD MobileNet V2 Object Detections (Threshold: {score_threshold*100:.0f}%)",
             fontsize=15, fontweight='bold', pad=15)
    
    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'object_detection_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
