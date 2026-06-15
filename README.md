# Project 22: Object Detection with TF Hub SSD

This project demonstrates how to perform object detection using a pre-trained Single Shot Detector (SSD) MobileNet V2 model from TensorFlow Hub. The model runs inference on a test image, detects multiple object categories, and draws localized bounding boxes and labels with confidence scores.

## How it Works
1. **Model**: Loads the pre-trained SSD MobileNet V2 model from TensorFlow Hub (`https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2`), trained on the COCO 2017 dataset.
2. **Preprocessing**: Downloads a COCO test image, decodes it, converts it to `uint8` format, and shapes it into a `[1, H, W, 3]` batch tensor.
3. **Inference**: Runs inference using the loaded signature, producing output dictionaries with:
   - `detection_boxes`: normalized `[ymin, xmin, ymax, xmax]` coordinates.
   - `detection_classes`: category indices (e.g. 18 for dog, 1 for person).
   - `detection_scores`: model confidence values.
4. **Post-processing & Visualization**: Filters results with a 50% score threshold, maps category IDs to names using a hardcoded COCO label dictionary, and overlays boxes/labels using matplotlib.

## How to Run
Run the detection script:
```powershell
python main.py
```

## Results
The script saves the annotated image as `object_detection_results.png` showing the detected objects surrounded by color-coded bounding boxes and category text.

![Object Detection Results](object_detection_results.png)

## Repository Details
- **Name**: `tensorflow-100-days-22-object-detection-ssd`
- **Description**: Object detection implementation using SSD MobileNet V2 from TensorFlow Hub to detect and annotate objects in a test image with bounding boxes.
- **Topics**: `tensorflow`, `deep-learning`, `object-detection`, `ssd-mobilenet`, `tf-hub`, `computer-vision`
