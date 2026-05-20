import csv
import json
import os
import sys
import traceback
from dataclasses import dataclass
from typing import List, Sequence

from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = None

import torch
import torch.nn as nn
from torchvision import models, transforms

try:
    import timm
except ImportError:
    timm = None

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QImage, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QDoubleSpinBox,
)

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import rawpy
    HAS_RAWPY = True
except ImportError:
    HAS_RAWPY = False

RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".rw2", ".orf"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"} | RAW_EXTENSIONS
VALID_EXTENSIONS = IMAGE_EXTENSIONS | {".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# MODEL BUILDERS
def build_backbone(model_name: str, num_classes: int) -> nn.Module:
    name = model_name.lower().strip()

    if name == "mobilenetv3":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    if name == "efficientnetb0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "vit":
        if timm is None:
            raise RuntimeError("timm is required for ViT models. Install with: pip install timm")
        model = timm.create_model("vit_base_patch16_224", pretrained=False)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model

    if name == "swin_tiny":
        if timm is None:
            raise RuntimeError("timm is required for Swin models. Install with: pip install timm")
        return timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=num_classes)

    raise ValueError(f"Unsupported model architecture: {model_name}")

def infer_single_label_num_classes(model_name: str, state: dict) -> int:
    name = model_name.lower().strip()

    if name in {"mobilenetv3", "efficientnetb0"}:
        weight = state.get("classifier.3.weight")
        if weight is None:
            weight = state.get("classifier.1.weight")
        if weight is not None:
            return int(weight.shape[0])

    if name in {"resnet18", "resnet50"}:
        weight = state.get("fc.weight")
        if weight is not None:
            return int(weight.shape[0])

    if name == "swin_tiny":
        weight = state.get("head.weight")
        if weight is not None:
            return int(weight.shape[0])

    raise RuntimeError(f"Could not infer output class count from checkpoint for architecture: {model_name}")

class SingleLabelClassifier:
    def __init__(self, model_name: str, model_path: str, class_names: Sequence[str], image_size: int = 224):
        requested_names = [str(x).strip() for x in class_names if str(x).strip()]
        self.image_size = int(image_size)
        self.device = torch.device(DEVICE)

        state = safe_load_state_dict(model_path, self.device)
        checkpoint_num_classes = infer_single_label_num_classes(model_name, state)

        if len(requested_names) == checkpoint_num_classes:
            self.class_names = requested_names
        elif len(requested_names) == 0:
            self.class_names = [f"class_{i}" for i in range(checkpoint_num_classes)]
        else:
            self.class_names = requested_names[:checkpoint_num_classes]
            if len(self.class_names) < checkpoint_num_classes:
                for i in range(len(self.class_names), checkpoint_num_classes):
                    self.class_names.append(f"class_{i}")

        self.model = build_backbone(model_name, checkpoint_num_classes)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def predict(self, image: Image.Image):
        image = image.convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        idx = int(np.argmax(probs))
        return {
            "label": self.class_names[idx],
            "confidence": float(probs[idx]),
            "scores": {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
        }

class MultiLabelClassifier:
    def __init__(self, model_name: str, model_path: str, class_names: Sequence[str], image_size: int = 224):
        self.class_names = list(class_names)
        self.image_size = int(image_size)
        self.device = torch.device(DEVICE)
        self.model = build_backbone(model_name, len(self.class_names))
        state = safe_load_state_dict(model_path, self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def predict(self, image: Image.Image, threshold: float = 0.5):
        image = image.convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

        labels = [self.class_names[i] for i, p in enumerate(probs) if p >= threshold]
        if not labels and len(probs) > 0:
            best_idx = int(np.argmax(probs))
            labels = [self.class_names[best_idx]]

        return {
            "labels": labels,
            "scores": {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
        }

# HELPERS
def find_images(folder: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(folder):
        for name in files:
            if Path(name).suffix.lower() in VALID_EXTENSIONS:
                paths.append(os.path.join(root, name))
    return sorted(paths)

def parse_labels_text(text: str) -> List[str]:
    parts = []
    for raw in text.replace("\n", ",").split(","):
        item = raw.strip()
        if item:
            parts.append(item)
    return parts

def load_multilabel_categories_from_csv(csv_path: str) -> List[str]:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
    return [h.strip() for h in header[1:] if h.strip()]

def bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())

def load_pixmap(path: str, max_w: int = 520, max_h: int = 520) -> QPixmap:
    try:
        bgr = load_image_any(path)
        pix = bgr_to_qpixmap(bgr)
    except Exception:
        pix = QPixmap(path)

    if pix.isNull():
        return QPixmap()
    return pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)

'''
def load_raw_as_bgr(path: str) -> np.ndarray:
    if not HAS_RAWPY:
        raise RuntimeError(
            "RAW file detected, but rawpy is not installed. Run: pip install rawpy"
        )

    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=8,
            gamma=(1, 1),
            highlight_mode=2,
        )

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
'''

def load_raw_as_bgr(path: str) -> np.ndarray:
    if not HAS_RAWPY:
        raise RuntimeError("RAW file given, but rawpy is not installed.")

    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=False,
            output_bps=8,
            gamma=(2.222, 4.5),
            highlight_mode=2
        )

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def load_image_any(path: str) -> np.ndarray:
    ext = Path(path).suffix.lower()

    if ext in RAW_EXTENSIONS:
        return load_raw_as_bgr(path)

    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return bgr

def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def safe_load_state_dict(path: str, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)

@dataclass
class ReviewResult:
    file_path: str
    subjects: List[str]
    subject_scores: dict
    focus_label: str
    focus_confidence: float
    exposure_label: str
    exposure_confidence: float

# WORKER INFRASTRUCTURE
class WorkerSignals(QObject):
    started = Signal(int)
    progress = Signal(int, str)
    item_done = Signal(object)
    log = Signal(str)
    finished = Signal()
    failed = Signal(str)

class BatchReviewWorker(QRunnable):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.signals = WorkerSignals()

    @Slot()
    def run(self):
        try:
            folder = self.config["folder"]
            threshold = self.config["content_threshold"]
            image_paths = find_images(folder)
            self.signals.started.emit(len(image_paths))

            if not image_paths:
                raise RuntimeError("No supported image files were found in the selected folder.")

            self.signals.log.emit(f"Using device: {DEVICE}")
            self.signals.log.emit("Loading models...")

            focus_model = SingleLabelClassifier(
                model_name=self.config["focus_arch"],
                model_path=self.config["focus_model_path"],
                class_names=self.config["focus_classes"],
                image_size=224,
            )
            exposure_model = SingleLabelClassifier(
                model_name=self.config["exposure_arch"],
                model_path=self.config["exposure_model_path"],
                class_names=self.config["exposure_classes"],
                image_size=self.config["exposure_image_size"],
            )
            content_model = MultiLabelClassifier(
                model_name=self.config["content_arch"],
                model_path=self.config["content_model_path"],
                class_names=self.config["content_classes"],
                image_size=224,
            )

            self.signals.log.emit(f"Found {len(image_paths)} images.")

            for idx, path in enumerate(image_paths, start=1):
                name = os.path.basename(path)
                self.signals.progress.emit(idx, name)
                try:
                    bgr = load_image_any(path)
                    img = bgr_to_pil(bgr)
                    img = ImageOps.exif_transpose(img)

                    focus = focus_model.predict(img)
                    exposure = exposure_model.predict(img)
                    content = content_model.predict(img, threshold=threshold)

                    result = ReviewResult(
                        file_path=path,
                        subjects=content["labels"],
                        subject_scores=content["scores"],
                        focus_label=focus["label"],
                        focus_confidence=focus["confidence"],
                        exposure_label=exposure["label"],
                        exposure_confidence=exposure["confidence"],
                    )
                    self.signals.item_done.emit(result)
                except Exception as item_exc:
                    self.signals.log.emit(f"Skipped {name}: {item_exc}")

            self.signals.log.emit("Finished batch review.")
            self.signals.finished.emit()
        except Exception:
            self.signals.failed.emit(traceback.format_exc())

# MAIN GUI
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Folder Review App")
        self.resize(1500, 860)
        self.threadpool = QThreadPool.globalInstance()
        self.results: List[ReviewResult] = []
        self._build_ui()
        self._load_defaults()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        controls = self._build_controls()
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_results_panel())
        splitter.addWidget(self._build_preview_panel())
        splitter.setSizes([950, 500])

        root.addWidget(controls)
        root.addWidget(splitter, 1)

    def _build_controls(self):
        container = QWidget()
        layout = QVBoxLayout(container)

        folder_group = QGroupBox("Folder")
        folder_layout = QHBoxLayout(folder_group)
        self.folder_edit = QLineEdit()
        self.folder_browse_btn = QPushButton("Browse Folder")
        self.folder_browse_btn.clicked.connect(self.browse_folder)
        self.run_btn = QPushButton("Run Review")
        self.run_btn.clicked.connect(self.run_review)
        folder_layout.addWidget(QLabel("Image folder:"))
        folder_layout.addWidget(self.folder_edit, 1)
        folder_layout.addWidget(self.folder_browse_btn)
        folder_layout.addWidget(self.run_btn)

        models_group = QGroupBox("Model Settings")
        grid = QGridLayout(models_group)

        # FOCUS
        self.focus_model_edit = QLineEdit()
        self.focus_arch_combo = QComboBox()
        self.focus_arch_combo.addItems(["mobilenetv3", "resnet50", "swin_tiny"])
        self.focus_classes_edit = QLineEdit("in_focus, okay_focus, out_of_focus")
        focus_btn = QPushButton("Browse")
        focus_btn.clicked.connect(lambda: self._browse_file(self.focus_model_edit, "Model Files (*.pth)"))

        # EXPOSURE
        self.exposure_model_edit = QLineEdit()
        self.exposure_arch_combo = QComboBox()
        self.exposure_arch_combo.addItems(["mobilenetv3", "efficientnetb0", "resnet18"])
        self.exposure_classes_edit = QLineEdit("normal_exposure, overexposed, underexposed")
        self.exposure_meta_edit = QLineEdit()
        exp_model_btn = QPushButton("Browse")
        exp_model_btn.clicked.connect(lambda: self._browse_file(self.exposure_model_edit, "Model Files (*.pth)"))
        exp_meta_btn = QPushButton("Browse")
        exp_meta_btn.clicked.connect(lambda: self._browse_file(self.exposure_meta_edit, "JSON Files (*.json)"))

        # CONTENT
        self.content_model_edit = QLineEdit()
        self.content_arch_combo = QComboBox()
        self.content_arch_combo.addItems(["resnet50", "vit"])
        self.content_labels_file_edit = QLineEdit()
        self.content_labels_text = QPlainTextEdit()
        self.content_labels_text.setPlaceholderText("Enter subject labels in training order, comma-separated, or pick labels_multilabel.csv")
        self.content_threshold_spin = QDoubleSpinBox()
        self.content_threshold_spin.setRange(0.05, 0.95)
        self.content_threshold_spin.setSingleStep(0.05)
        self.content_threshold_spin.setValue(0.50)
        content_model_btn = QPushButton("Browse")
        content_model_btn.clicked.connect(lambda: self._browse_file(self.content_model_edit, "Model Files (*.pth)"))
        content_labels_btn = QPushButton("Browse")
        content_labels_btn.clicked.connect(lambda: self._browse_file(self.content_labels_file_edit, "CSV Files (*.csv)"))
        load_labels_btn = QPushButton("Load CSV Labels")
        load_labels_btn.clicked.connect(self.load_content_labels_from_csv)

        row = 0
        grid.addWidget(QLabel("Focus model (.pth)"), row, 0)
        grid.addWidget(self.focus_model_edit, row, 1)
        grid.addWidget(focus_btn, row, 2)
        grid.addWidget(QLabel("Focus architecture"), row, 3)
        grid.addWidget(self.focus_arch_combo, row, 4)
        grid.addWidget(QLabel("Focus class order"), row, 5)
        grid.addWidget(self.focus_classes_edit, row, 6)
        row += 1
        grid.addWidget(QLabel("Exposure model (.pth)"), row, 0)
        grid.addWidget(self.exposure_model_edit, row, 1)
        grid.addWidget(exp_model_btn, row, 2)
        grid.addWidget(QLabel("Exposure architecture"), row, 3)
        grid.addWidget(self.exposure_arch_combo, row, 4)
        grid.addWidget(QLabel("Exposure classes"), row, 5)
        grid.addWidget(self.exposure_classes_edit, row, 6)
        row += 1
        grid.addWidget(QLabel("Exposure metadata (.json)"), row, 0)
        grid.addWidget(self.exposure_meta_edit, row, 1)
        grid.addWidget(exp_meta_btn, row, 2)
        row += 1
        grid.addWidget(QLabel("Content model (.pth)"), row, 0)
        grid.addWidget(self.content_model_edit, row, 1)
        grid.addWidget(content_model_btn, row, 2)
        grid.addWidget(QLabel("Content architecture"), row, 3)
        grid.addWidget(self.content_arch_combo, row, 4)
        grid.addWidget(QLabel("Threshold"), row, 5)
        grid.addWidget(self.content_threshold_spin, row, 6)
        row += 1
        grid.addWidget(QLabel("Content labels CSV"), row, 0)
        grid.addWidget(self.content_labels_file_edit, row, 1)
        grid.addWidget(content_labels_btn, row, 2)
        grid.addWidget(load_labels_btn, row, 3)
        row += 1
        grid.addWidget(QLabel("Content labels"), row, 0)
        grid.addWidget(self.content_labels_text, row, 1, 2, 6)

        info = QLabel(
            "Pick a folder, then the app runs all three trained models on every image and fills the table. "
            "Focus class order must match the order used during training. RAW files are supported when rawpy is installed."
        )
        info.setWordWrap(True)

        layout.addWidget(folder_group)
        layout.addWidget(models_group)
        layout.addWidget(info)
        return container

    def _build_results_panel(self):
        container = QWidget()
        layout = QVBoxLayout(container)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "File", "Subjects", "Focus", "Focus Conf", "Exposure", "Exposure Conf"
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for i in range(2, 6):
            self.table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.show_selected_result)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(2000)
        self.log_box.setPlaceholderText("Logs appear here...")

        layout.addWidget(QLabel("Batch Results"))
        layout.addWidget(self.table, 1)
        layout.addWidget(QLabel("Run Log"))
        layout.addWidget(self.log_box)
        return container

    def _build_preview_panel(self):
        container = QWidget()
        layout = QVBoxLayout(container)

        self.image_label = QLabel("No image selected")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(420)
        self.image_label.setStyleSheet("border: 1px solid #999; background: #111; color: #ddd;")

        self.details_box = QTextEdit()
        self.details_box.setReadOnly(True)

        layout.addWidget(QLabel("Selected Image"))
        layout.addWidget(self.image_label)
        layout.addWidget(QLabel("Prediction Details"))
        layout.addWidget(self.details_box, 1)
        return container

    def _load_defaults(self):
        self.focus_model_edit.setText(r"models/focus_detection/mobilenetv3_best.pth")
        self.exposure_model_edit.setText(r"models/exposure_detection/mobilenetv3_best.pth")
        self.exposure_meta_edit.setText(r"models/exposure_detection/mobilenetv3_metadata.json")
        self.content_model_edit.setText(r"models/content_multilabel/resnet50_best.pth")
        self.content_labels_file_edit.setText(r"labels_multilabel.csv")

        # Try to preload exposure classes/image size from metadata if present.
        meta_path = self.exposure_meta_edit.text().strip()
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.exposure_arch_combo.setCurrentText(meta.get("model_name", "mobilenetv3"))
                self.exposure_classes_edit.setText(", ".join(meta.get("classes", ["normal_exposure", "overexposed", "underexposed"])))
            except Exception:
                pass

        csv_path = self.content_labels_file_edit.text().strip()
        if os.path.isfile(csv_path):
            try:
                labels = load_multilabel_categories_from_csv(csv_path)
                self.content_labels_text.setPlainText(", ".join(labels))
            except Exception:
                pass

    def _browse_file(self, line_edit: QLineEdit, file_filter: str):
        path, _ = QFileDialog.getOpenFileName(self, "Select File", "", file_filter)
        if path:
            line_edit.setText(path)

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if path:
            self.folder_edit.setText(path)

    def append_log(self, text: str):
        self.log_box.appendPlainText(text)
        cursor = self.log_box.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.log_box.setTextCursor(cursor)

    def load_content_labels_from_csv(self):
        path = self.content_labels_file_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "Missing CSV", "Choose labels_multilabel.csv first.")
            return
        try:
            labels = load_multilabel_categories_from_csv(path)
            self.content_labels_text.setPlainText(", ".join(labels))
            self.append_log(f"Loaded {len(labels)} content labels from CSV.")
        except Exception as exc:
            QMessageBox.critical(self, "CSV Error", str(exc))

    def _validate_and_build_config(self) -> dict:
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            raise ValueError("Please choose a valid image folder.")

        focus_model_path = self.focus_model_edit.text().strip()
        exposure_model_path = self.exposure_model_edit.text().strip()
        content_model_path = self.content_model_edit.text().strip()
        for path, label in [
            (focus_model_path, "focus model"),
            (exposure_model_path, "exposure model"),
            (content_model_path, "content model"),
        ]:
            if not path or not os.path.isfile(path):
                raise ValueError(f"Could not find the {label} file: {path}")

        focus_classes = parse_labels_text(self.focus_classes_edit.text())
        if len(focus_classes) < 1:
            raise ValueError("Enter the focus class names in training order.")

        exposure_classes = parse_labels_text(self.exposure_classes_edit.text())
        if len(exposure_classes) < 2:
            raise ValueError("Enter the exposure class names.")

        content_classes = parse_labels_text(self.content_labels_text.toPlainText())
        if len(content_classes) < 1:
            raise ValueError("Enter content/subject labels or load them from labels_multilabel.csv")

        exposure_image_size = 224
        meta_path = self.exposure_meta_edit.text().strip()
        if meta_path:
            if not os.path.isfile(meta_path):
                raise ValueError(f"Could not find exposure metadata JSON: {meta_path}")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            exposure_image_size = int(meta.get("image_size", 224))

        return {
            "folder": folder,
            "focus_model_path": focus_model_path,
            "focus_arch": self.focus_arch_combo.currentText(),
            "focus_classes": focus_classes,
            "exposure_model_path": exposure_model_path,
            "exposure_arch": self.exposure_arch_combo.currentText(),
            "exposure_classes": exposure_classes,
            "exposure_image_size": exposure_image_size,
            "content_model_path": content_model_path,
            "content_arch": self.content_arch_combo.currentText(),
            "content_classes": content_classes,
            "content_threshold": float(self.content_threshold_spin.value()),
        }

    def run_review(self):
        try:
            config = self._validate_and_build_config()
        except Exception as exc:
            QMessageBox.critical(self, "Configuration Error", str(exc))
            return

        self.results.clear()
        self.table.setRowCount(0)
        self.details_box.clear()
        self.image_label.setText("No image selected")
        self.log_box.clear()
        self.run_btn.setEnabled(False)
        self.append_log("Starting batch review...")
        if not HAS_RAWPY:
            self.append_log("rawpy not installed. RAW files will be skipped if selected.")

        worker = BatchReviewWorker(config)
        worker.signals.started.connect(self.on_started)
        worker.signals.progress.connect(self.on_progress)
        worker.signals.item_done.connect(self.on_item_done)
        worker.signals.log.connect(self.append_log)
        worker.signals.finished.connect(self.on_finished)
        worker.signals.failed.connect(self.on_failed)
        self.threadpool.start(worker)

    def on_started(self, total: int):
        self.append_log(f"Queued {total} image(s).")

    def on_progress(self, idx: int, name: str):
        self.append_log(f"[{idx}] Processing {name}")

    def on_item_done(self, result: ReviewResult):
        self.results.append(result)
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(os.path.basename(result.file_path)))
        self.table.setItem(row, 1, QTableWidgetItem(", ".join(result.subjects)))
        self.table.setItem(row, 2, QTableWidgetItem(result.focus_label))
        self.table.setItem(row, 3, QTableWidgetItem(f"{result.focus_confidence:.3f}"))
        self.table.setItem(row, 4, QTableWidgetItem(result.exposure_label))
        self.table.setItem(row, 5, QTableWidgetItem(f"{result.exposure_confidence:.3f}"))

    def on_finished(self):
        self.run_btn.setEnabled(True)
        self.append_log("All done.")
        if self.table.rowCount() > 0:
            self.table.selectRow(0)

    def on_failed(self, tb: str):
        self.run_btn.setEnabled(True)
        self.append_log(tb)
        QMessageBox.critical(self, "Run Failed", tb)

    def show_selected_result(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.results):
            return
        result = self.results[row]
        pix = load_pixmap(result.file_path)
        if pix.isNull():
            self.image_label.setText("Could not load preview")
        else:
            self.image_label.setPixmap(pix)

        subject_lines = []
        for label, score in sorted(result.subject_scores.items(), key=lambda x: x[1], reverse=True)[:15]:
            subject_lines.append(f"  - {label}: {score:.3f}")

        text = (
            f"File: {result.file_path}\n\n"
            f"Subjects: {', '.join(result.subjects)}\n\n"
            f"Focus: {result.focus_label} ({result.focus_confidence:.3f})\n"
            f"Exposure: {result.exposure_label} ({result.exposure_confidence:.3f})\n\n"
            f"Top subject scores:\n" + "\n".join(subject_lines)
        )
        self.details_box.setPlainText(text)

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()