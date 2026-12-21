# Accident Recognition and Classification through CNN

A deep-learning model that classifies CCTV-footage images as accident vs. non-accident.

**SRM University AP, BTech capstone, May 2024 · 4-member team**

## Approach
- ImageNet-pretrained VGG16 with the base frozen, plus added convolutional and dense layers (transfer learning)
- Kaggle CCTV-footage dataset with train/validation/test splits
- 250×250 inputs, Adam optimizer, 50 epochs
- Preprocessing and evaluation with OpenCV, NumPy, Pandas, and Matplotlib

## Results
- **Accuracy: 90.82%**
- **Precision: 91.18%**
- **F1-score: 91.01%**

## Tech stack
Python · TensorFlow · Keras · OpenCV · NumPy · Pandas · Matplotlib
