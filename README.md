# AI Photo Culling and Image Quality Review System

A machine learning desktop application for helping photographers review large photoshoots more efficiently. The project trains multiple computer vision models to evaluate images for subject/content labels, focus quality, and exposure quality, then combines those models inside a PySide6 graphical interface that can batch-process an image folder and display predictions in a review table.

The goal of this project is not to fully replace a photographer's judgment. Instead, it provides an automated first pass that can help identify images that are likely usable, unusable, underexposed, overexposed, out of focus, or associated with particular subject categories. This is especially useful for large sessions where many images are visually similar and manual review can become repetitive.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Main Features](#main-features)
- [How the System Works](#how-the-system-works)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Dataset Organization](#dataset-organization)
- [Generating the Multi-Label CSV](#generating-the-multi-label-csv)
- [Training the Models](#training-the-models)
  - [Content Multi-Label Classification](#content-multi-label-classification)
  - [Focus Detection](#focus-detection)
  - [Exposure Detection](#exposure-detection)
- [Running the GUI Application](#running-the-gui-application)
- [Model Outputs](#model-outputs)
- [RAW Image Support](#raw-image-support)
- [Evaluation Metrics](#evaluation-metrics)
- [Important Implementation Details](#important-implementation-details)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

---

## Project Overview

Modern photographers often capture hundreds or thousands of images during a shoot. Many of these images can be very similar, and some may contain technical problems such as missed focus, poor exposure, motion blur, or unusable lighting. Reviewing every photo manually can be time consuming.

This project explores how deep learning can assist with the photo selection process. It trains separate models for three major review tasks:

1. **Content / subject detection**: identifies one or more subject categories in an image.
2. **Focus detection**: predicts whether an image is in focus, acceptable, or out of focus.
3. **Exposure detection**: predicts whether an image is normally exposed, overexposed, or underexposed.

After training, the models are loaded into a desktop GUI application. The user selects a folder of images, chooses the trained model files, and runs a batch review. The application then displays each image with its predicted content labels, focus prediction, exposure prediction, and confidence scores.

---

## Main Features

- Batch review of entire image folders.
- Support for common image formats such as JPG, JPEG, PNG, BMP, TIFF, WEBP, and several RAW formats.
- RAW file support through `rawpy`.
- Separate deep learning models for content, focus, and exposure.
- Multi-label content classification, allowing one image to belong to more than one subject category.
- Single-label focus classification.
- Single-label exposure classification.
- PySide6 desktop interface with folder selection, model selection, logs, results table, image preview, and prediction details.
- GPU support through PyTorch when CUDA is available.
- Training plots saved automatically for model evaluation.
- Training logs saved for later comparison.
- Best model checkpoint saved automatically based on macro-F1 score.

---

## How the System Works

The system is divided into two main stages: training and inference.

During training, separate scripts are used for content classification, focus detection, and exposure detection. Each training script loads a dataset, applies image transformations, trains several model architectures, evaluates validation performance using F1 score, saves the best performing checkpoint, and writes training logs and plots.

During inference, the GUI loads the trained model checkpoints and applies all three models to every supported image in the selected folder. Each image receives:

- one or more predicted subject labels,
- a focus label and confidence score,
- an exposure label and confidence score,
- detailed class scores for subject predictions.

The result is a single application that can act as a first-pass assistant for photo review.

---

## Repository Structure

A suggested repository layout is shown below:

```text
project-root/
│
├── project_gui.py
├── make_multilabel_csv.py
├── train_multilabel_content.py
├── train_focus_detection.py
├── train_exposure_detection.py
├── labels_multilabel.csv
│
├── dataset/
│   ├── category_1/
│   ├── category_2/
│   └── category_3/
│
├── focus_dataset/
│   ├── in_focus/
│   ├── okay_focus/
│   └── out_of_focus/
│
├── exposure_dataset/
│   ├── normal_exposure/
│   ├── overexposed/
│   └── underexposed/
│
├── models/
│   ├── content_multilabel/
│   │   ├── simple_best.pth
│   │   ├── resnet50_best.pth
│   │   ├── vit_best.pth
│   │   ├── training_log.txt
│   │   └── *_f1_val_loss_combined.png
│   │
│   ├── focus_detection/
│   │   ├── mobilenetv3_best.pth
│   │   ├── resnet50_best.pth
│   │   ├── swin_tiny_best.pth
│   │   ├── training_log_focus.txt
│   │   └── *_train_val_loss.png
│   │
│   └── exposure_detection/
│       ├── mobilenetv3_best.pth
│       ├── efficientnetb0_best.pth
│       ├── resnet18_best.pth
│       ├── mobilenetv3_metadata.json
│       ├── training_log_exposure.txt
│       └── *_train_val_loss.png
│
└── README.md
```

The dataset and model checkpoint folders may be excluded from GitHub if they are too large. In that case, include instructions for where to place datasets and trained models locally.

---

## Environment Setup

This project is written in Python and uses PyTorch for deep learning, TorchVision and TIMM for model architectures, scikit-learn for F1-score evaluation, Matplotlib for plots, OpenCV and PIL for image handling, rawpy for RAW conversion, and PySide6 for the graphical interface.

### Recommended Python Version

```text
Python 3.10+
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install torch torchvision torchaudio
pip install timm scikit-learn matplotlib numpy pillow opencv-python PySide6 rawpy
```

If using an NVIDIA GPU, install the CUDA-supported version of PyTorch from the official PyTorch installation instructions.

---

## Dataset Organization

This project uses three separate dataset structures because the three model tasks are different.

### 1. Content Multi-Label Dataset

The content dataset is stored in a folder named `dataset`. Each subfolder represents a possible subject/content category.

```text
dataset/
├── cars/
│   ├── image001.jpg
│   └── image002.jpg
├── people/
│   ├── image001.jpg
│   └── image003.jpg
└── landscape/
    ├── image004.jpg
    └── image005.jpg
```

For multi-label classification, the same image filename can appear in more than one category folder. For example, if `image001.jpg` appears in both `cars/` and `people/`, the generated CSV will mark that image as belonging to both categories.

### 2. Focus Dataset

The focus dataset is stored in `focus_dataset`. It uses an ImageFolder-style structure where each folder is one focus class.

```text
focus_dataset/
├── in_focus/
├── okay_focus/
└── out_of_focus/
```

Each image should be placed into exactly one focus category.

### 3. Exposure Dataset

The exposure dataset is stored in `exposure_dataset`. It also uses an ImageFolder-style structure.

```text
exposure_dataset/
├── normal_exposure/
├── overexposed/
└── underexposed/
```

Each image should be placed into exactly one exposure category.

---

## Generating the Multi-Label CSV

The content model does not use the normal `ImageFolder` format by itself because the task is multi-label. Instead, the script `make_multilabel_csv.py` scans the `dataset` folder and creates a CSV file called `labels_multilabel.csv`.

Run:

```bash
python make_multilabel_csv.py
```

The script detects all category folders inside `dataset`, builds a filename-to-category mapping, and writes one row per unique image filename. The first column is the filename, and every remaining column is a category with a value of `1` or `0`.

Example output format:

```csv
filename,cars,people,landscape
image001.jpg,1,1,0
image002.jpg,1,0,0
image004.jpg,0,0,1
```

This CSV is then used by `train_multilabel_content.py`.

---

## Training the Models

Each training script follows a similar training pattern:

1. Load the dataset.
2. Split the data into training and validation sets.
3. Apply image transformations.
4. Train multiple model architectures.
5. Track training loss, validation loss, micro-F1, and macro-F1.
6. Save the best checkpoint based on macro-F1.
7. Save plots and logs for later analysis.

All training scripts automatically use CUDA if it is available:

```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

---

## Content Multi-Label Classification

Script:

```bash
python train_multilabel_content.py
```

The content classifier predicts multiple subject labels for a single image. This is different from normal classification because an image can contain more than one valid category.

### Models Trained

The script trains three model types:

1. **SimpleCNN**
   - A custom convolutional neural network built from several convolution, ReLU, max-pooling, and adaptive average pooling layers.
   - Useful as a baseline model.

2. **ResNet50**
   - A pretrained TorchVision ResNet50 model.
   - The final fully connected layer is replaced to match the number of content categories.

3. **Vision Transformer (ViT)**
   - A pretrained ViT model from TIMM.
   - The classification head is replaced to match the number of content categories.

### Loss Function

The content model uses:

```python
nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

This is appropriate for multi-label classification because each class is treated as an independent binary prediction. The `pos_weight` value helps balance categories that appear less frequently.

### Prediction Logic

During validation, the model output is passed through a sigmoid function. Any class with probability greater than `0.5` is predicted as active.

```python
probs = torch.sigmoid(outputs)
preds = (probs > 0.5).float()
```

### Output Files

The content training script saves results to:

```text
models/content_multilabel/
```

Common outputs include:

```text
simple_best.pth
resnet50_best.pth
vit_best.pth
training_log.txt
simple_f1_val_loss_combined.png
simple_train_val_loss.png
resnet50_f1_val_loss_combined.png
resnet50_train_val_loss.png
vit_f1_val_loss_combined.png
vit_train_val_loss.png
```

---

## Focus Detection

Script:

```bash
python train_focus_detection.py
```

The focus detection model predicts one focus category per image. The expected classes are:

```text
in_focus
okay_focus
out_of_focus
```

### Models Trained

The focus script trains:

1. **MobileNetV3 Large**
   - A lightweight convolutional model.
   - Good for fast inference and lower hardware requirements.

2. **ResNet50**
   - A deeper convolutional neural network.
   - Can learn stronger visual features but requires more computation.

3. **Swin-Tiny Transformer**
   - A transformer-based vision model from TIMM.
   - Uses shifted windows to capture image structure.

### Loss Function

Focus detection is single-label classification, so it uses:

```python
nn.CrossEntropyLoss()
```

### Training Settings

The script uses:

```text
Batch size: 16
Epochs: 40
Patience: 8
Learning rate: 1e-4
Validation split: 20%
Random seed: 42
```

### Output Files

The focus training script saves results to:

```text
models/focus_detection/
```

Common outputs include:

```text
mobilenetv3_best.pth
resnet50_best.pth
swin_tiny_best.pth
training_log_focus.txt
mobilenetv3_f1_val_loss_combined.png
mobilenetv3_train_val_loss.png
resnet50_f1_val_loss_combined.png
resnet50_train_val_loss.png
swin_tiny_f1_val_loss_combined.png
swin_tiny_train_val_loss.png
```

---

## Exposure Detection

Script:

```bash
python train_exposure_detection.py
```

The exposure detection model predicts one exposure category per image. The expected classes are:

```text
normal_exposure
overexposed
underexposed
```

### Models Trained

The exposure script trains:

1. **MobileNetV3 Large**
   - Fast and lightweight.

2. **EfficientNet-B0**
   - Efficient convolutional model with strong performance for its size.

3. **ResNet18**
   - Smaller ResNet model useful for comparison and faster training.

### Important Exposure Transform Detail

The exposure script intentionally avoids brightness-changing augmentation such as strong brightness `ColorJitter`, because exposure classification depends heavily on image brightness. Random brightness changes could teach the model incorrect exposure patterns.

The training transform still uses resizing, random resized cropping, horizontal flipping, slight rotation, tensor conversion, and ImageNet normalization.

### Class Weights

The exposure script calculates class weights from the dataset and passes them into `CrossEntropyLoss`. This helps reduce bias if one exposure class has more images than another.

### Additional Evaluation

The exposure script prints:

- micro-F1,
- macro-F1,
- classification report,
- confusion matrix.

It also saves metadata JSON files such as:

```text
mobilenetv3_metadata.json
```

The GUI can use this metadata to load the correct exposure image size and class information.

### Output Files

The exposure training script saves results to:

```text
models/exposure_detection/
```

Common outputs include:

```text
mobilenetv3_best.pth
efficientnetb0_best.pth
resnet18_best.pth
mobilenetv3_metadata.json
efficientnetb0_metadata.json
resnet18_metadata.json
training_log_exposure.txt
mobilenetv3_f1_val_loss_combined.png
mobilenetv3_train_val_loss.png
efficientnetb0_f1_val_loss_combined.png
efficientnetb0_train_val_loss.png
resnet18_f1_val_loss_combined.png
resnet18_train_val_loss.png
```

---

## Running the GUI Application

After training the models, run:

```bash
python project_gui.py
```

The GUI opens a desktop application titled:

```text
Image Folder Review App
```

### GUI Workflow

1. Select an image folder using **Browse Folder**.
2. Select the trained focus model checkpoint.
3. Choose the correct focus architecture.
4. Confirm the focus class order.
5. Select the trained exposure model checkpoint.
6. Choose the correct exposure architecture.
7. Select the exposure metadata JSON file if available.
8. Select the trained content model checkpoint.
9. Choose the correct content architecture.
10. Load the `labels_multilabel.csv` file for content labels.
11. Adjust the content threshold if needed.
12. Click **Run Review**.

The GUI will process each supported image and fill the results table.

### Default Model Paths

The GUI expects default model paths similar to:

```text
models/focus_detection/mobilenetv3_best.pth
models/exposure_detection/mobilenetv3_best.pth
models/exposure_detection/mobilenetv3_metadata.json
models/content_multilabel/resnet50_best.pth
labels_multilabel.csv
```

These can be changed manually in the GUI.

---

## Model Outputs

For each reviewed image, the GUI displays:

| Column | Description |
|---|---|
| File | Image filename |
| Subjects | Predicted content labels |
| Focus | Predicted focus class |
| Focus Conf | Focus confidence score |
| Exposure | Predicted exposure class |
| Exposure Conf | Exposure confidence score |

When a row is selected, the application displays the image preview and detailed prediction information, including the top content scores.

---

## RAW Image Support

The GUI supports RAW files when `rawpy` is installed. Supported RAW extensions include:

```text
.cr2, .cr3, .nef, .arw, .dng, .rw2, .orf
```

RAW images are processed with `rawpy.imread()` and converted into an RGB image using `raw.postprocess()`. The project uses camera white balance, automatic brightness, gamma correction, and highlight handling before converting the image into OpenCV's BGR format for display and model inference.

This step is important because RAW files are not normal finished images. A RAW file stores sensor data that usually appears very dark or flat unless it is processed with white balance, gamma correction, demosaicing, and exposure/brightness conversion. Without this post-processing step, RAW images may display incorrectly and may also be unsuitable for model prediction.

---

## Evaluation Metrics

The project mainly uses F1 score because accuracy alone can be misleading when classes are imbalanced.

### Micro-F1

Micro-F1 calculates performance globally across all predictions. It is useful for measuring overall classification performance.

### Macro-F1

Macro-F1 calculates F1 independently for each class and then averages the result. This gives more weight to smaller or underrepresented classes. The scripts save the best model based on macro-F1, which encourages the model to perform well across all categories instead of only the most common classes.

### Validation Loss

Validation loss is also tracked to observe whether the model is improving, overfitting, or becoming unstable.

### Training Plots

Each training script saves two kinds of plots:

1. **Macro-F1 and validation loss vs. epoch**
2. **Training loss and validation loss vs. epoch**

These plots help show whether the model is learning consistently and whether early stopping occurred at a reasonable point.

---

## Important Implementation Details

### Transfer Learning

Most models use pretrained ImageNet weights. The final classification layer is replaced so the model can learn the project's custom classes. This allows the model to start from useful general image features instead of training from scratch.

### Early Stopping

The training loops use patience-based early stopping. If validation macro-F1 does not improve for several epochs, training stops early. This saves time and reduces overfitting.

### Best Checkpoint Saving

Whenever macro-F1 improves, the model checkpoint is saved as:

```text
<model_name>_best.pth
```

This ensures the final saved model is the best validation model, not necessarily the model from the final epoch.

### Mixed Precision Training

The scripts use PyTorch automatic mixed precision when CUDA is available. This can speed up training and reduce GPU memory usage.

### Threaded GUI Processing

The GUI uses `QThreadPool` and `QRunnable` so the batch review process runs in a worker thread. This keeps the interface responsive while the models are loading and processing images.

### Safe Model Loading

The GUI attempts to load model state dictionaries with:

```python
torch.load(path, map_location=device, weights_only=True)
```

This is safer for model weights because it avoids loading arbitrary pickled Python objects when the installed PyTorch version supports the `weights_only` argument.

---

## Troubleshooting

### `rawpy not installed. RAW files will be skipped.`

Install rawpy:

```bash
pip install rawpy
```

If installation fails, use JPEG/TIFF exports or install the required system dependencies for your operating system.

### `timm is required for ViT models` or `timm is required for Swin models`

Install TIMM:

```bash
pip install timm
```

### CUDA is not being used

Check whether PyTorch detects your GPU:

```python
import torch
print(torch.cuda.is_available())
```

If this prints `False`, install the correct CUDA version of PyTorch.

### GUI says it cannot find a model file

Make sure the `.pth` files exist in the expected model folders, or browse to the correct location manually in the GUI.

### Predictions have the wrong labels

Check that the class order entered in the GUI matches the order used during training. This is especially important for focus and exposure models.

### Content labels are missing

Make sure `labels_multilabel.csv` exists. If not, run:

```bash
python make_multilabel_csv.py
```

Then click **Load CSV Labels** in the GUI.

### Training runs out of memory

Try reducing the batch size in the training script:

```python
BATCH_SIZE = 8
```

You can also use a smaller model architecture.

---

## Example End-to-End Workflow

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install torch torchvision torchaudio
pip install timm scikit-learn matplotlib numpy pillow opencv-python PySide6 rawpy

# 3. Generate multi-label CSV for content classification
python make_multilabel_csv.py

# 4. Train content models
python train_multilabel_content.py

# 5. Train focus models
python train_focus_detection.py

# 6. Train exposure models
python train_exposure_detection.py

# 7. Launch the review app
python project_gui.py
```

---

## Credits

This project was created as a graduate final project exploring the use of machine learning for automated image review and photo culling. It uses PyTorch, TorchVision, TIMM, PySide6, OpenCV, PIL, rawpy, scikit-learn, and Matplotlib.
