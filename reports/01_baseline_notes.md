# Baseline Model Experiment Notes

## 1. Experiment Overview
**Objective**: Establish a performance baseline for age prediction using a custom Convolutional Neural Network (CNN) trained from scratch.
**Date**: 2026-01-04
**Model**: Custom 5-layer CNN (32->256 filters) with Regression Head.
**Dataset**: ~150 images (Kaggle Age Detection + UTKFace subset / placeholder).
**Preprocessing**: Face detection (MTCNN), Crop, Resize to 224x224.
**Labels**: Midpoints of age ranges (e.g., '18-20' -> 19.0).

## 2. Training Configuration
- **Loss Function**: L1 Loss (Mean Absolute Error).
- **Optimizer**: Adam (Learning Rate = 0.001).
- **Batch Size**: 32.
- **Epochs**: 20 (with Early Stopping, Patience=5).

## 3. Results (Quantitative)
- **Best Validation MAE**: ~21.63 years (Epoch 1).
- **Final Validation MAE**: ~35.51 years (At Early Stopping).
- **Training Behavior**: The model achieved its best performance in the very first epoch. Subsequent epochs saw a drastic increase in both Training Loss and Validation MAE.

## 4. Observations & Analysis (Qualitative)
### A. Instability and Divergence
The training curve shows immediate divergence. Instead of decreasing, the loss increased significantly after Epoch 1. This is a strong indicator of:
1.  **Instability**: The learning rate (0.001) might be too high for this specific architecture/data combination, causing the weights to oscillate or explode.
2.  **Overfitting/Underfitting**: The model failed to learn meaningful patterns. With only ~150 images, the model likely memorized some noise in the first epoch or simply outputted the mean age, and then drifted away.

### B. Data Scarcity
Training a 5-layer CNN from scratch requires thousands of images to learn robust features (edges, textures, facial structures). Our dataset (~120 train images) is **orders of magnitude too small** for this approach. This confirms the hypothesis that "age estimation from facial images is a challenging regression task," especially in low-data regimes.

### C. Label Ambiguity
We are treating a classification problem (ranges like 18-20) as a regression problem by using midpoints (19.0). This introduces inherent label noise. For example, an 18-year-old and a 20-year-old are both labeled as 19.0.

## 5. Conclusion & Next Steps
The custom baseline model **failed to generalize**, validating the need for more advanced techniques.
**Recommendation**: Proceed immediately to **Transfer Learning**.
- Use a backbone pretrained on ImageNet (e.g., ResNet-50 or EfficientNet) to leverage existing feature extractors.
- This will allow the model to focus on learning the specific task (age features) rather than basic visual features, which is feasible even with our small dataset.
