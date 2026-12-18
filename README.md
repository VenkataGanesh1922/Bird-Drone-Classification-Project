
# Aerial Object Classification & Detection: Bird vs Drone

A deep-learning project that classifies aerial images into two categories: **Bird** and **Drone**. This project compares a Custom CNN with three transfer-learning models and provides a Streamlit application for image classification.

## 1. Project Objective

To develop an AI-based system that identifies whether an uploaded aerial image contains a bird or a drone.

## 2. Models Implemented

The following deep-learning models were trained and evaluated:

- Custom CNN
- ResNet50
- MobileNetV3-Large
- EfficientNetB0

### Model Performance

| Model | Version | Test Accuracy |
|---|---|---:|
| Custom CNN | Original | 84.65% |
| ResNet50 | Original | 99.53% |
| ResNet50 | Fine-tuned | 99.53% |
| MobileNetV3-Large | Original | 98.60% |
| MobileNetV3-Large | Fine-tuned | 97.67% |
| EfficientNetB0 | Original | 94.88% |
| EfficientNetB0 | Fine-tuned | 96.28% |

The fine-tuned ResNet50 model was selected for the Streamlit application.

## 3. Dataset Information

The classification dataset contains 3,319 images.

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

Class mapping:
- Bird = 0
- Drone = 1

## 4. Methodology

- Image resizing to 224 × 224 pixels.
- Image normalization.
- Data augmentation using flipping, rotation, cropping and brightness adjustment.
- CNN model training using PyTorch.
- Transfer learning using pretrained ImageNet models.
- Fine-tuning selected layers.
- Early stopping and model checkpoint saving.
- Evaluation using accuracy, precision, recall, F1-score and confusion matrices.

## 5. Streamlit Application

The Streamlit application provides:

1. Uploading an aerial image.
2. Predicting whether the image contains a Bird or Drone.
3. Displaying prediction confidence.
4. Displaying class probabilities.

**Note:** The current application performs image classification, not bounding-box object detection. YOLOv8 detection is optional in the project requirements.

## 6. Technologies Used

- Python
- PyTorch
- Torchvision
- CNN and Transfer Learning
- ResNet50
- MobileNetV3
- EfficientNetB0
- Streamlit
- NumPy
- Matplotlib
- Google Colab

## 7. Results

ResNet50 achieved the highest recorded test accuracy of **99.53%**, correctly classifying 214 out of 215 test images.

The fine-tuned ResNet50 was selected for deployment in the Streamlit application.

## 8. Limitations

The test dataset contains 215 images. Some visually inspected frames came from the same videos across different dataset splits. Although these were different frames, they may be correlated. Therefore, the test accuracy may be optimistic for completely new aerial scenes.

Further testing on independently collected aerial images and videos is needed.

## 9. Conclusion

This project demonstrates the application of deep learning and transfer learning for aerial image classification. Among the evaluated models, ResNet50 achieved the highest recorded accuracy. The trained model was integrated into a Streamlit application to provide Bird and Drone predictions through an image-upload interface.

## 10. Technical Tags

Computer Vision | Deep Learning | Image Classification | CNN | Transfer Learning | Data Augmentation | Model Evaluation | Streamlit | Aerial Surveillance AI
