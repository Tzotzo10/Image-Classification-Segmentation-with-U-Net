README.md
# Image Classification & Segmentation with U-Net

This repository contains code for:

2. **Image Segmentation**: Segmenting objects (cats in the example) using a U-Net architecture.

---

## **Project Structure**

### 2. U-Net Segmentation

**Files:**
- `DataLoadUnet.py` — Loads images and corresponding masks. Resizes them to the U-Net input shape and converts masks to one-hot categorical arrays.
- `UnetTraining.py` — Builds and trains a U-Net segmentation model. Saves trained model as `tmpSegCNN.h5`.
- `UnetTest.py` — Uses a trained U-Net model to predict segmentation masks on new images.
- `UnetMetrics.py` — Evaluates segmentation performance on train/val/test sets and saves metrics in `ResultsUnet.xlsx`.

**Workflow:**
1. Prepare your dataset with input images and corresponding masks:


unet/
├── input/
│ ├── train/
│ ├── validation/
│ └── test/
├── output/ # masks
│ ├── train/
│ ├── validation/
│ └── test/

2. Run `DataLoadUnet.py` to load images and masks.
3. Run `UnetTraining.py` to train the model.
4. Run `UnetTest.py` to predict masks on new images.
5. Run `UnetMetrics.py` to evaluate the model and save metrics.

---

## **Dependencies**

- Python 3.8+
- TensorFlow / Keras
- OpenCV (`cv2`)
- NumPy
- scikit-learn (`sklearn`)
- openpyxl
- splitfolders (for splitting datasets)

Install dependencies via:

```bash
pip install tensorflow keras opencv-python numpy scikit-learn openpyxl splitfolders

Usage Notes

Image Size: U-Net model expect images of specific dimensions (e.g., 240×240 for U-Net). Make sure images are resized properly.

Masks: For segmentation, masks must match the corresponding image names.

Metrics: Metrics are saved automatically to Excel files: ResultsUnet.xlsx.

GPU: Training U-Net may require a GPU due to large memory usage