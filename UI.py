import sys
import os
import time
import cv2
import numpy as np

from PySide6.QtCore import Qt, QRect, QPoint
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QDialog, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QComboBox, QSlider,
    QFileDialog, QMessageBox, QScrollArea, QSplitter, QSizePolicy, QLineEdit,
    QColorDialog, QListWidget, QListWidgetItem, QProgressBar, QSpinBox, QCheckBox
)

from image_processor import (
    load_image_file, load_project_archive, normalize_crop_rect,
    flatten_bgra_over_white, process_image, adjust_image, crop_image,
    calculate_metrics, custom_convolution_filter, color_channel_adjustment,
    rotate_custom, resize_custom, has_alpha_foreground, remove_background,
    replace_background_with_color, four_point_perspective_transform,
    enhance_document_scan, auto_enhance_image, inpaint_with_mask,
    apply_watermark, PRESET_PIPELINES, run_pipeline,
    save_processing_profile, load_processing_profile, batch_process_images
)

ALL_OPERATIONS = [
    "Auto Image Enhancement", "Document Scan Enhancement",
    "Grayscale", "Gaussian Filtering", "Median Filtering", "Bilateral Filtering",
    "Non-Local Means Denoising", "Sharpening", "Unsharp Masking",
    "Mean Filter", "Sobel", "Prewitt", "Laplacian", "Canny",
    "Harris Corner Detection", "Shi-Tomasi Corners", "ORB Feature Detection",
    "Face Detection (Haar)", "Binomial Filter",
    "Difference of Gaussians (DoG)", "Laplacian of Gaussian (LoG)",
    "Low Pass Filter", "High Pass Filter", "FFT Low-Pass Filter", "FFT High-Pass Filter",
    "Maximum Filter", "Minimum Filter",
    "Gradient Magnitude", "Roberts", "Kirsch", "Wiener Deblurring",
    "Perona-Malik Diffusion", "Inpainting", "Super Resolution",
    "Histogram Equalization", "CLAHE", "Gamma Correction",
    "Auto White Balance", "Shadow / Highlight Tuning",
    "Colour Space: HSV", "Colour Space: LAB", "Colour Space: YCrCb",
    "Thresholding: Binary", "Thresholding: Inverse Binary", "Thresholding: Adaptive", "Thresholding: Otsu",
    "Contour Detection", "Connected Component Analysis", "Watershed Segmentation",
    "Erosion", "Dilation", "Opening", "Closing",
    "Image Restoration", "Resize 50%", "Resize 150%",
    "Rotate 90° CW", "Rotate 180°", "Rotate 90° CCW",
    "Flip Horizontal", "Flip Vertical", "Add Canvas Borders",
    "Brightness +40", "Brightness -40", "Increase Contrast", "Decrease Contrast",
    "K-Means Segmentation"
]


def as_bgr(image):
    if image is None:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def cv_to_qimage(image):
    if image is None:
        return QImage()
    if image.ndim == 2:
        h, w = image.shape
        return QImage(image.data, w, h, image.strides[0], QImage.Format.Format_Grayscale8).copy()
    if image.shape[2] == 4:
        rgba = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
        h, w, _ = rgba.shape
        return QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()

    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()


def cv_to_pixmap(image):
    return QPixmap.fromImage(cv_to_qimage(image))


class ImageStatsDialog(QDialog):
    def __init__(self, image, filepath="", perf_metrics=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Image Statistics & Properties")
        self.resize(420, 360)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Detailed Image Statistics & Performance Metrics</b>", styleSheet="color: #a78bfa;"))

        h, w = image.shape[:2]
        channels = image.shape[2] if image.ndim == 3 else 1
        file_size_kb = os.path.getsize(filepath) / 1024 if filepath and os.path.exists(filepath) else 0.0

        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if image.ndim == 3 and image.shape[2] == 4 else (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        )
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        min_val = np.min(gray)
        max_val = np.max(gray)

        load_ms = perf_metrics.get("elapsed_ms", 0.0) if perf_metrics else 0.0
        mem_mb = perf_metrics.get("memory_mb", 0.0) if perf_metrics else 0.0
        peak_delta_mb = perf_metrics.get("peak_delta_mb", 0.0) if perf_metrics else 0.0

        stats_text = (
            f"<b>Dimensions:</b> {w} x {h} pixels<br>"
            f"<b>Colour Channels:</b> {channels}<br>"
            f"<b>File Size:</b> {file_size_kb:.2f} KB<br>"
            f"<b>Load Time:</b> {load_ms:.2f} ms<br>"
            f"<b>Process Memory:</b> {mem_mb:.2f} MB (Peak Delta: {peak_delta_mb:.2f} MB)<br>"
            f"<b>Mean Intensity:</b> {mean_val:.2f}<br>"
            f"<b>Standard Deviation:</b> {std_val:.2f}<br>"
            f"<b>Min Pixel Value:</b> {min_val}<br>"
            f"<b>Max Pixel Value:</b> {max_val}"
        )

        lbl = QLabel(stats_text)
        lbl.setStyleSheet("color: #e2e8f0; font-size: 13px; padding: 10px; background: #141820; border: 1px solid #30363d; border-radius: 6px;")
        layout.addWidget(lbl)

        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)


class CustomKernelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Filter Kernel Editor (3x3)")
        self.resize(320, 240)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Enter 3x3 convolution kernel values:"))

        self.grid = QGridLayout()
        self.inputs = []
        default_kernel = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]

        for r in range(3):
            row_inputs = []
            for c in range(3):
                txt = QLineEdit(str(default_kernel[r][c]))
                txt.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.grid.addWidget(txt, r, c)
                row_inputs.append(txt)
            self.inputs.append(row_inputs)

        layout.addLayout(self.grid)

        btns = QHBoxLayout()
        apply_btn = QPushButton("Apply Kernel")
        apply_btn.setObjectName("PrimaryButton")
        apply_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)

        btns.addWidget(apply_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_kernel(self):
        try:
            return [[float(self.inputs[r][c].text()) for c in range(3)] for r in range(3)]
        except ValueError:
            return None


class RotateAngleDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Angle Rotation")
        self.resize(280, 150)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Enter rotation angle (degrees):"))
        self.angle_input = QLineEdit("45.0")
        self.angle_input.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.angle_input)

        btns = QHBoxLayout()
        apply_btn = QPushButton("Rotate")
        apply_btn.setObjectName("PrimaryButton")
        apply_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(apply_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_angle(self):
        try:
            return float(self.angle_input.text())
        except ValueError:
            return None


class CustomResizeDialog(QDialog):
    def __init__(self, cur_w, cur_h, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Image Resize")
        self.resize(300, 190)
        self.setModal(True)

        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.addWidget(QLabel("Width (px):"), 0, 0)
        self.w_spin = QSpinBox()
        self.w_spin.setRange(2, 16000)
        self.w_spin.setValue(max(2, int(cur_w)))
        grid.addWidget(self.w_spin, 0, 1)

        grid.addWidget(QLabel("Height (px):"), 1, 0)
        self.h_spin = QSpinBox()
        self.h_spin.setRange(2, 16000)
        self.h_spin.setValue(max(2, int(cur_h)))
        grid.addWidget(self.h_spin, 1, 1)

        self.aspect_chk = QCheckBox("Preserve Aspect Ratio")
        self.aspect_chk.setChecked(True)
        grid.addWidget(self.aspect_chk, 2, 0, 1, 2)
        layout.addLayout(grid)

        btns = QHBoxLayout()
        ok_btn = QPushButton("Resize", objectName="PrimaryButton")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_params(self):
        return self.w_spin.value(), self.h_spin.value(), self.aspect_chk.isChecked()


class WatermarkDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Visible Watermark")
        self.resize(340, 210)
        self.setModal(True)

        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.addWidget(QLabel("Watermark Text:"), 0, 0)
        self.text_input = QLineEdit("PIXEL CRAFT STUDIO")
        grid.addWidget(self.text_input, 0, 1)

        grid.addWidget(QLabel("Position:"), 1, 0)
        self.pos_combo = QComboBox()
        self.pos_combo.addItems(["Bottom-Right", "Bottom-Left", "Top-Right", "Top-Left", "Center"])
        grid.addWidget(self.pos_combo, 1, 1)

        grid.addWidget(QLabel("Opacity (%):"), 2, 0)
        self.opacity_spin = QSpinBox()
        self.opacity_spin.setRange(10, 100)
        self.opacity_spin.setValue(50)
        grid.addWidget(self.opacity_spin, 2, 1)
        layout.addLayout(grid)

        btns = QHBoxLayout()
        apply_btn = QPushButton("Apply Watermark", objectName="PrimaryButton")
        apply_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(apply_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_params(self):
        return (
            self.text_input.text().strip(),
            self.opacity_spin.value() / 100.0,
            self.pos_combo.currentText().lower(),
        )


class ExportDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced Export Options")
        self.resize(360, 200)
        self.setModal(True)

        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.addWidget(QLabel("Format:"), 0, 0)
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["PNG (*.png)", "JPEG (*.jpg)", "BMP (*.bmp)", "TIFF (*.tiff)"])
        grid.addWidget(self.fmt_combo, 0, 1)

        grid.addWidget(QLabel("JPEG Quality (10-100):"), 1, 0)
        self.qual_spin = QSpinBox()
        self.qual_spin.setRange(10, 100)
        self.qual_spin.setValue(92)
        grid.addWidget(self.qual_spin, 1, 1)
        layout.addLayout(grid)

        btns = QHBoxLayout()
        export_btn = QPushButton("Choose Destination & Export", objectName="PrimaryButton")
        export_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(export_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_export_spec(self):
        label = self.fmt_combo.currentText()
        ext_map = {
            "PNG (*.png)": ".png",
            "JPEG (*.jpg)": ".jpg",
            "BMP (*.bmp)": ".bmp",
            "TIFF (*.tiff)": ".tiff",
        }
        return label, ext_map[label], self.qual_spin.value()


class PipelineBuilderDialog(QDialog):
    def __init__(self, initial_steps=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Image Processing Pipeline Builder & Profiles")
        self.resize(560, 460)
        self.setModal(True)
        self.steps = [dict(s) for s in (initial_steps or [])]

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Build an Ordered Sequence of Image Processing Operations</b>", styleSheet="color: #a78bfa;"))

        add_row = QHBoxLayout()
        self.op_select = QComboBox()
        self.op_select.addItems(ALL_OPERATIONS)
        add_row.addWidget(self.op_select, 1)

        add_btn = QPushButton("Add Step", objectName="PrimaryButton")
        add_btn.clicked.connect(self.add_step)
        add_row.addWidget(add_btn)
        layout.addLayout(add_row)

        self.step_list = QListWidget()
        self.step_list.setStyleSheet("background: #141820; border: 1px solid #30363d; border-radius: 6px; padding: 4px;")
        layout.addWidget(self.step_list, 1)

        order_row = QHBoxLayout()
        up_btn = QPushButton("Move Up")
        up_btn.clicked.connect(self.move_up)
        down_btn = QPushButton("Move Down")
        down_btn.clicked.connect(self.move_down)
        rem_btn = QPushButton("Remove Step")
        rem_btn.clicked.connect(self.remove_step)
        clear_btn = QPushButton("Clear All")
        clear_btn.clicked.connect(self.clear_steps)
        order_row.addWidget(up_btn)
        order_row.addWidget(down_btn)
        order_row.addWidget(rem_btn)
        order_row.addWidget(clear_btn)
        layout.addLayout(order_row)

        profile_row = QHBoxLayout()
        save_prof_btn = QPushButton("Save Profile (.json)")
        save_prof_btn.clicked.connect(self.save_profile)
        load_prof_btn = QPushButton("Load Profile (.json)")
        load_prof_btn.clicked.connect(self.load_profile)
        profile_row.addWidget(save_prof_btn)
        profile_row.addWidget(load_prof_btn)
        profile_row.addStretch(1)

        run_btn = QPushButton("Execute Pipeline", objectName="PrimaryButton")
        run_btn.clicked.connect(self.accept)
        close_btn = QPushButton("Cancel")
        close_btn.clicked.connect(self.reject)
        profile_row.addWidget(run_btn)
        profile_row.addWidget(close_btn)
        layout.addLayout(profile_row)

        self._refresh_list()

    def _describe_step(self, idx, step):
        stype = step.get("type", "op")
        if stype == "op":
            return f"{idx + 1}. [Operation] {step.get('name')}"
        if stype == "tone":
            return f"{idx + 1}. [Tone] B={step.get('brightness')}, C={step.get('contrast')}, S={step.get('saturation')}, H={step.get('hue')}°"
        if stype == "rgb":
            return f"{idx + 1}. [RGB Gains] R={step.get('r_gain')}, G={step.get('g_gain')}, B={step.get('b_gain')}"
        return f"{idx + 1}. {step}"

    def _refresh_list(self):
        self.step_list.clear()
        for idx, step in enumerate(self.steps):
            self.step_list.addItem(QListWidgetItem(self._describe_step(idx, step)))

    def add_step(self):
        self.steps.append({"type": "op", "name": self.op_select.currentText()})
        self._refresh_list()
        self.step_list.setCurrentRow(len(self.steps) - 1)

    def move_up(self):
        row = self.step_list.currentRow()
        if row > 0:
            self.steps[row - 1], self.steps[row] = self.steps[row], self.steps[row - 1]
            self._refresh_list()
            self.step_list.setCurrentRow(row - 1)

    def move_down(self):
        row = self.step_list.currentRow()
        if 0 <= row < len(self.steps) - 1:
            self.steps[row + 1], self.steps[row] = self.steps[row], self.steps[row + 1]
            self._refresh_list()
            self.step_list.setCurrentRow(row + 1)

    def remove_step(self):
        row = self.step_list.currentRow()
        if 0 <= row < len(self.steps):
            self.steps.pop(row)
            self._refresh_list()

    def clear_steps(self):
        self.steps.clear()
        self._refresh_list()

    def save_profile(self):
        if not self.steps:
            QMessageBox.warning(self, "Empty Pipeline", "Add at least one step before saving a profile.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Processing Profile", "pipeline_profile.json", "JSON Profile (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            save_processing_profile(path, self.steps, os.path.splitext(os.path.basename(path))[0])
            QMessageBox.information(self, "Profile Saved", f"Processing profile saved to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))

    def load_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Processing Profile", "", "JSON Profile (*.json)")
        if not path:
            return
        ok, loaded_steps, err = load_processing_profile(path)
        if not ok or loaded_steps is None:
            QMessageBox.critical(self, "Load Failed", err)
            return
        self.steps = loaded_steps
        self._refresh_list()


class BatchProcessingDialog(QDialog):
    def __init__(self, current_pipeline=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Batch Image Processing Studio")
        self.resize(620, 500)
        self.setModal(True)
        self.input_files = []
        self.output_dir = ""
        self.custom_steps = [dict(s) for s in (current_pipeline or [])]

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Apply an Operation, Preset, or Saved Pipeline to Multiple Images</b>", styleSheet="color: #a78bfa;"))

        src_row = QHBoxLayout()
        add_files_btn = QPushButton("Select Images...")
        add_files_btn.clicked.connect(self.select_files)
        add_folder_btn = QPushButton("Select Input Folder...")
        add_folder_btn.clicked.connect(self.select_input_folder)
        out_folder_btn = QPushButton("Select Output Folder...")
        out_folder_btn.clicked.connect(self.select_output_folder)
        src_row.addWidget(add_files_btn)
        src_row.addWidget(add_folder_btn)
        src_row.addWidget(out_folder_btn)
        layout.addLayout(src_row)

        self.out_label = QLabel("Output Folder: (Not selected)", styleSheet="color: #8b949e;")
        layout.addWidget(self.out_label)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(140)
        self.file_list.setStyleSheet("background: #141820; border: 1px solid #30363d; border-radius: 6px;")
        layout.addWidget(self.file_list)

        cfg_grid = QGridLayout()
        cfg_grid.addWidget(QLabel("Processing Mode:"), 0, 0)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Single Operation", "Built-in Preset", "Active / Loaded Pipeline"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        cfg_grid.addWidget(self.mode_combo, 0, 1)

        cfg_grid.addWidget(QLabel("Operation / Preset:"), 1, 0)
        self.target_combo = QComboBox()
        self.target_combo.addItems(ALL_OPERATIONS)
        cfg_grid.addWidget(self.target_combo, 1, 1)

        load_prof_btn = QPushButton("Load Profile JSON...")
        load_prof_btn.clicked.connect(self.load_profile_for_batch)
        cfg_grid.addWidget(load_prof_btn, 1, 2)

        cfg_grid.addWidget(QLabel("Output Format:"), 2, 0)
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems([".png", ".jpg", ".bmp", ".tiff"])
        cfg_grid.addWidget(self.fmt_combo, 2, 1)
        layout.addLayout(cfg_grid)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.log_list = QListWidget()
        self.log_list.setStyleSheet("background: #141820; border: 1px solid #30363d; border-radius: 6px;")
        layout.addWidget(self.log_list, 1)

        btns = QHBoxLayout()
        self.run_btn = QPushButton("Run Batch Processing", objectName="PrimaryButton")
        self.run_btn.clicked.connect(self.run_batch)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btns.addWidget(self.run_btn)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

    def _on_mode_changed(self, idx):
        self.target_combo.clear()
        if idx == 0:
            self.target_combo.setEnabled(True)
            self.target_combo.addItems(ALL_OPERATIONS)
        elif idx == 1:
            self.target_combo.setEnabled(True)
            self.target_combo.addItems(list(PRESET_PIPELINES.keys()))
        else:
            self.target_combo.addItem(f"Pipeline ({len(self.custom_steps)} steps)")
            self.target_combo.setEnabled(False)

    def load_profile_for_batch(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Processing Profile", "", "JSON Profile (*.json)")
        if not path:
            return
        ok, loaded_steps, err = load_processing_profile(path)
        if not ok or loaded_steps is None:
            QMessageBox.critical(self, "Load Failed", err)
            return
        self.custom_steps = loaded_steps
        self.mode_combo.setCurrentIndex(2)
        self._on_mode_changed(2)

    def select_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Input Images", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)"
        )
        if paths:
            self.input_files = list(paths)
            self.file_list.clear()
            for p in self.input_files:
                self.file_list.addItem(os.path.basename(p))

    def select_input_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder Containing Images")
        if not folder:
            return
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")
        found = [
            os.path.join(folder, f)
            for f in sorted(os.listdir(folder))
            if f.lower().endswith(exts) and os.path.isfile(os.path.join(folder, f))
        ]
        self.input_files = found
        self.file_list.clear()
        for p in self.input_files:
            self.file_list.addItem(os.path.basename(p))

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_dir = folder
            self.out_label.setText(f"Output Folder: {folder}")

    def run_batch(self):
        if not self.input_files:
            QMessageBox.warning(self, "No Images", "Please select at least one input image or folder.")
            return
        if not self.output_dir:
            QMessageBox.warning(self, "No Output Folder", "Please select an output destination folder.")
            return

        mode = self.mode_combo.currentIndex()
        if mode == 0:
            steps = [{"type": "op", "name": self.target_combo.currentText()}]
        elif mode == 1:
            steps = PRESET_PIPELINES[self.target_combo.currentText()]
        else:
            if not self.custom_steps:
                QMessageBox.warning(self, "Empty Pipeline", "No pipeline steps configured. Load a profile or build a pipeline first.")
                return
            steps = self.custom_steps

        self.run_btn.setEnabled(False)
        self.log_list.clear()
        self.progress.setMaximum(len(self.input_files))
        self.progress.setValue(0)

        def on_progress(done, total, fname):
            self.progress.setValue(done)
            QApplication.processEvents()

        summary = batch_process_images(
            self.input_files,
            self.output_dir,
            steps,
            output_ext=self.fmt_combo.currentText(),
            progress_cb=on_progress
        )

        for rec in summary["records"]:
            status = "PASS" if rec["ok"] else f"FAIL ({rec.get('error', '')})"
            self.log_list.addItem(f"[{status}] {rec['file']} — {rec['elapsed_ms']:.1f} ms")

        self.run_btn.setEnabled(True)
        QMessageBox.information(
            self,
            "Batch Complete",
            f"Processed {summary['total']} images: {summary['succeeded']} succeeded, {summary['failed']} failed."
        )


class ImageCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.source_image = None
        self.original_pixmap = QPixmap()
        self.selection_mode = None  # None | "crop" | "grabcut" | "inpaint" | "perspective"
        self.sel_start = None
        self.sel_end = None
        self.inpaint_mask = None
        self.brush_radius = 14
        self.perspective_points = []  # list of (x, y) in image coordinates
        self.zoom_factor = 1.0
        self.display_rect = QRect()
        self.setMinimumSize(450, 350)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, image):
        if image is None:
            return
        self.source_image = image.copy()
        self.original_pixmap = cv_to_pixmap(self.source_image)
        self.sel_start = None
        self.sel_end = None
        h, w = self.source_image.shape[:2]
        self.inpaint_mask = np.zeros((h, w), dtype=np.uint8)
        self.perspective_points = []
        self.update()

    def set_zoom(self, factor):
        self.zoom_factor = max(0.25, min(float(factor), 3.0))
        self.update()

    def set_selection_mode(self, mode):
        self.selection_mode = mode if mode in ("crop", "grabcut", "inpaint", "perspective") else None
        self.sel_start = None
        self.sel_end = None
        if self.source_image is not None:
            h, w = self.source_image.shape[:2]
            self.inpaint_mask = np.zeros((h, w), dtype=np.uint8)
        self.perspective_points = []
        self.setCursor(Qt.CursorShape.CrossCursor if self.selection_mode else Qt.CursorShape.ArrowCursor)
        self.update()

    def clear_selection(self):
        self.sel_start = None
        self.sel_end = None
        if self.source_image is not None:
            h, w = self.source_image.shape[:2]
            self.inpaint_mask = np.zeros((h, w), dtype=np.uint8)
        self.perspective_points = []
        self.update()

    def _image_display_rect(self):
        if self.original_pixmap.isNull():
            return QRect()
        size = self.original_pixmap.size()
        size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        width = max(1, round(size.width() * self.zoom_factor))
        height = max(1, round(size.height() * self.zoom_factor))
        x = (self.width() - width) // 2
        y = (self.height() - height) // 2
        return QRect(x, y, width, height)

    def _widget_to_image_point(self, pt):
        if self.source_image is None:
            return None
        rect = self._image_display_rect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return None
        h_img, w_img = self.source_image.shape[:2]
        ix = int(round((pt.x() - rect.left()) * (w_img / float(rect.width()))))
        iy = int(round((pt.y() - rect.top()) * (h_img / float(rect.height()))))
        ix = max(0, min(ix, w_img - 1))
        iy = max(0, min(iy, h_img - 1))
        return ix, iy

    def _image_to_widget_point(self, ix, iy):
        rect = self._image_display_rect()
        if self.source_image is None or rect.isNull():
            return QPoint()
        h_img, w_img = self.source_image.shape[:2]
        wx = rect.left() + round(ix * (rect.width() / float(max(1, w_img))))
        wy = rect.top() + round(iy * (rect.height() / float(max(1, h_img))))
        return QPoint(wx, wy)

    def _paint_inpaint_stroke(self, pt):
        if self.inpaint_mask is None:
            return
        img_pt = self._widget_to_image_point(pt)
        if img_pt is not None:
            cv2.circle(self.inpaint_mask, img_pt, self.brush_radius, 255, -1)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#141820"))
        if self.original_pixmap.isNull():
            painter.setPen(QColor("#64748b"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a valid image to begin")
            return

        self.display_rect = self._image_display_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(self.display_rect, self.original_pixmap)

        if self.selection_mode in ("crop", "grabcut") and self.sel_start is not None and self.sel_end is not None:
            selection = QRect(self.sel_start, self.sel_end).normalized()
            if self.selection_mode == "grabcut":
                painter.setPen(QPen(QColor("#22d3ee"), 2, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(34, 211, 238, 35))
            else:
                painter.setPen(QPen(QColor("#6366f1"), 2, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(99, 102, 241, 40))
            painter.drawRect(selection)

        elif self.selection_mode == "inpaint" and self.inpaint_mask is not None and np.any(self.inpaint_mask > 0):
            h_m, w_m = self.inpaint_mask.shape
            rgba_overlay = np.zeros((h_m, w_m, 4), dtype=np.uint8)
            rgba_overlay[self.inpaint_mask > 0] = [244, 63, 94, 130]  # semi-transparent rose mask
            qimg = QImage(rgba_overlay.data, w_m, h_m, rgba_overlay.strides[0], QImage.Format.Format_RGBA8888)
            painter.drawPixmap(self.display_rect, QPixmap.fromImage(qimg))

        elif self.selection_mode == "perspective" and self.perspective_points:
            w_pts = [self._image_to_widget_point(ix, iy) for ix, iy in self.perspective_points]
            painter.setPen(QPen(QColor("#f59e0b"), 2))
            for i in range(len(w_pts) - 1):
                painter.drawLine(w_pts[i], w_pts[i + 1])
            if len(w_pts) == 4:
                painter.drawLine(w_pts[3], w_pts[0])
            painter.setBrush(QBrush(QColor("#fbbf24")))
            for idx, wp in enumerate(w_pts):
                painter.drawEllipse(wp, 5, 5)
                painter.drawText(wp + QPoint(8, -6), f"P{idx + 1}")

    def mousePressEvent(self, event):
        if self.selection_mode is None or event.button() != Qt.MouseButton.LeftButton or self.original_pixmap.isNull():
            return
        point = event.position().toPoint()
        if not self._image_display_rect().contains(point):
            return
        if self.selection_mode in ("crop", "grabcut"):
            self.sel_start = point
            self.sel_end = point
            self.update()
        elif self.selection_mode == "inpaint":
            self._paint_inpaint_stroke(point)
            self.update()
        elif self.selection_mode == "perspective":
            img_pt = self._widget_to_image_point(point)
            if img_pt is not None:
                if len(self.perspective_points) >= 4:
                    self.perspective_points = []
                self.perspective_points.append(img_pt)
                self.update()

    def mouseMoveEvent(self, event):
        if self.selection_mode is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        point = event.position().toPoint()
        if self.selection_mode in ("crop", "grabcut") and self.sel_start is not None:
            self.sel_end = point
            self.update()
        elif self.selection_mode == "inpaint" and self._image_display_rect().contains(point):
            self._paint_inpaint_stroke(point)
            self.update()

    def mouseReleaseEvent(self, event):
        if self.selection_mode in ("crop", "grabcut") and event.button() == Qt.MouseButton.LeftButton and self.sel_start is not None:
            self.sel_end = event.position().toPoint()
            self.update()

    def _raw_rect_to_image_coords(self):
        if self.source_image is None or self.sel_start is None or self.sel_end is None:
            return None
        rect = self._image_display_rect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return None
        norm = QRect(self.sel_start, self.sel_end).normalized()
        if norm.width() < 1 and norm.height() < 1:
            return None
        h_img, w_img = self.source_image.shape[:2]
        sx = w_img / float(rect.width())
        sy = h_img / float(rect.height())
        x = (norm.left() - rect.left()) * sx
        y = (norm.top() - rect.top()) * sy
        w = norm.width() * sx
        h = norm.height() * sy
        return x, y, w, h

    def get_crop_coordinates(self):
        if self.selection_mode != "crop":
            return "none", "Crop mode not active."
        raw = self._raw_rect_to_image_coords()
        if raw is None:
            return "none", "No crop rectangle drawn."
        x, y, w, h = raw
        if round(w) < 2 or round(h) < 2:
            return "too_small", "Crop rectangle is too small (minimum 2px width required)."
        ok, clamped, reason = normalize_crop_rect(self.source_image, x, y, w, h, min_size=2)
        if not ok or clamped is None:
            return "too_small", reason or "Crop rectangle is too small."
        return "ok", clamped

    def get_grabcut_rect(self):
        if self.selection_mode != "grabcut":
            return None
        raw = self._raw_rect_to_image_coords()
        if raw is None:
            return None
        x, y, w, h = raw
        ok, clamped, _ = normalize_crop_rect(self.source_image, x, y, w, h, min_size=2)
        return clamped if ok else None

    def get_inpaint_mask(self):
        if self.selection_mode != "inpaint" or self.inpaint_mask is None:
            return None
        return self.inpaint_mask.copy() if np.any(self.inpaint_mask > 0) else None

    def get_perspective_points(self):
        if self.selection_mode != "perspective" or len(self.perspective_points) != 4:
            return None
        return list(self.perspective_points)


class HistogramWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.setMinimumHeight(140)

    def set_image(self, image):
        self.image = image.copy() if image is not None else None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#181e29"))
        if self.image is None:
            painter.setPen(QColor("#64748b"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No histogram data available")
            return
        img = self.image[:, :, :3] if self.image.ndim == 3 and self.image.shape[2] == 4 else self.image
        channels = [(img, QColor("#e2e8f0"))] if img.ndim == 2 else [
            (img[:, :, 2], QColor("#ef4444")), (img[:, :, 1], QColor("#22c55e")), (img[:, :, 0], QColor("#3b82f6"))
        ]
        plot = self.rect().adjusted(10, 10, -10, -10)
        painter.setPen(QPen(QColor("#2d3748"), 1))
        painter.drawRect(plot)
        for channel, color in channels:
            hist = cv2.calcHist([channel], [0], None, [64], [0, 256]).flatten()
            max_v = max(float(hist.max()), 1.0)
            points = [QPoint(plot.left() + round(i * plot.width() / 63), plot.bottom() - round(v / max_v * plot.height())) for i, v in enumerate(hist)]
            painter.setPen(QPen(color, 1))
            for i in range(len(points) - 1):
                painter.drawLine(points[i], points[i + 1])


class ComparisonDialog(QDialog):
    def __init__(self, before, after, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quantitative Evaluation — Before & After Comparison")
        self.resize(1150, 720)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)
        cols = QHBoxLayout()
        root.addLayout(cols, 1)

        self.b_lbl, self.a_lbl = QLabel(), QLabel()
        for lbl, title in zip((self.b_lbl, self.a_lbl), ("ORIGINAL IMAGE", "ENHANCED IMAGE")):
            p = QWidget()
            l = QVBoxLayout(p)
            l.addWidget(QLabel(title, styleSheet="color: #a78bfa; font-weight: bold;"))
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("background-color: #141820; border: 1px solid #2a344a; border-radius: 8px;")
            l.addWidget(lbl, 1)
            cols.addWidget(p, 1)

        metrics_box = QGroupBox("Quantitative Image Quality Metrics")
        m_layout = QHBoxLayout(metrics_box)
        mse, psnr, ssim = calculate_metrics(before, after)
        for text in (f"<b>MSE:</b> {mse:.2f}", f"<b>PSNR:</b> {psnr:.2f} dB", f"<b>SSIM:</b> {ssim:.4f}"):
            lbl = QLabel(text)
            lbl.setStyleSheet("color: #e2e8f0; font-size: 13px; padding: 6px;")
            m_layout.addWidget(lbl)
        root.addWidget(metrics_box)

        close_btn = QPushButton("Close Comparison")
        close_btn.clicked.connect(self.accept)
        root.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self.before_pix = cv_to_pixmap(before)
        self.after_pix = cv_to_pixmap(after)
        self.refresh_images()

    def refresh_images(self):
        if not self.before_pix.isNull():
            self.b_lbl.setPixmap(self.before_pix.scaled(self.b_lbl.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        if not self.after_pix.isNull():
            self.a_lbl.setPixmap(self.after_pix.scaled(self.a_lbl.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_images()


class PhotoEditor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pixel Craft Studio — Interactive Digital Image Processing & Enhancement Suite")
        self.resize(1340, 960)
        self.original_image = None
        self.current_image = None
        self.current_filepath = ""
        self.last_perf_metrics = None
        self.bg_replacement_color = (255, 255, 255)  # BGR tuple
        self.active_pipeline_steps = []
        self.undo_stack, self.redo_stack = [], []
        self.max_history = 20
        self.zoom_value = 100
        self.build_ui()
        self.update_controls()

    def build_ui(self):
        central = QWidget(objectName="CentralWidget")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        brand.addWidget(QLabel("PIXEL CRAFT STUDIO", objectName="AppTitle"))
        brand.addWidget(QLabel("INTERACTIVE DIGITAL IMAGE PROCESSING & ENHANCEMENT SUITE", objectName="AppSubtitle"))
        header.addLayout(brand)
        header.addStretch(1)

        self.open_btn = QPushButton("Open Image", objectName="PrimaryButton")
        self.open_btn.clicked.connect(self.open_image)
        header.addWidget(self.open_btn)

        self.batch_btn = QPushButton("Batch Process...")
        self.batch_btn.clicked.connect(self.open_batch_dialog)
        header.addWidget(self.batch_btn)

        self.stats_btn = QPushButton("Stats")
        self.stats_btn.clicked.connect(self.show_image_stats)
        header.addWidget(self.stats_btn)

        self.save_btn = QPushButton("Save / Export...")
        self.save_btn.clicked.connect(self.save_image)
        header.addWidget(self.save_btn)

        self.save_proj_btn = QPushButton("Save Project")
        self.save_proj_btn.clicked.connect(self.save_project)
        header.addWidget(self.save_proj_btn)

        self.load_proj_btn = QPushButton("Load Project")
        self.load_proj_btn.clicked.connect(self.load_project)
        header.addWidget(self.load_proj_btn)

        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo)
        header.addWidget(self.undo_btn)

        self.redo_btn = QPushButton("Redo")
        self.redo_btn.clicked.connect(self.redo)
        header.addWidget(self.redo_btn)

        self.reset_btn = QPushButton("Reset", objectName="SecondaryButton")
        self.reset_btn.clicked.connect(self.reset_image)
        header.addWidget(self.reset_btn)

        self.compare_btn = QPushButton("Before / After")
        self.compare_btn.clicked.connect(self.show_comparison)
        header.addWidget(self.compare_btn)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal, objectName="WorkspaceSplitter")
        root.addWidget(splitter, 1)

        # Left Canvas & Toolbars
        p_panel = QWidget(objectName="PreviewPanel")
        p_layout = QVBoxLayout(p_panel)
        p_layout.setContentsMargins(12, 12, 12, 12)
        p_layout.setSpacing(10)

        preview_header = QHBoxLayout()
        self.image_title = QLabel("Workspace Canvas", objectName="PanelTitle")
        preview_header.addWidget(self.image_title)
        preview_header.addStretch(1)
        self.zoom_header_label = QLabel("100%", objectName="ZoomBadge")
        preview_header.addWidget(self.zoom_header_label)
        p_layout.addLayout(preview_header)

        self.canvas = ImageCanvas()
        p_layout.addWidget(self.canvas, 1)

        # Crop, Resize & Transform Bar
        crop_bar = QWidget(objectName="ToolStrip")
        c_layout = QHBoxLayout(crop_bar)
        c_layout.setContentsMargins(10, 6, 10, 6)
        c_layout.addWidget(QLabel("GEOMETRY & PERSPECTIVE", objectName="SmallCaps"))
        c_layout.addStretch(1)

        self.crop_btn = QPushButton("Crop Box")
        self.crop_btn.setCheckable(True)
        self.crop_btn.toggled.connect(self.toggle_crop)
        c_layout.addWidget(self.crop_btn)

        self.apply_crop_btn = QPushButton("Apply Crop", objectName="PrimaryButton")
        self.apply_crop_btn.clicked.connect(self.apply_crop)
        c_layout.addWidget(self.apply_crop_btn)

        self.persp_btn = QPushButton("4-Pt Perspective")
        self.persp_btn.setCheckable(True)
        self.persp_btn.toggled.connect(self.toggle_perspective)
        c_layout.addWidget(self.persp_btn)

        self.apply_persp_btn = QPushButton("Warp Perspective")
        self.apply_persp_btn.clicked.connect(self.apply_perspective_warp)
        c_layout.addWidget(self.apply_persp_btn)

        self.custom_resize_btn = QPushButton("Resize...")
        self.custom_resize_btn.clicked.connect(self.open_custom_resize_dialog)
        c_layout.addWidget(self.custom_resize_btn)

        self.custom_rot_btn = QPushButton("Rotate...")
        self.custom_rot_btn.clicked.connect(self.open_custom_rotation_dialog)
        c_layout.addWidget(self.custom_rot_btn)
        p_layout.addWidget(crop_bar)

        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("ZOOM", objectName="SmallCaps"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(25, 300)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.change_zoom)
        zoom_row.addWidget(self.zoom_slider, 1)
        self.zoom_label = QLabel("100%", objectName="ValueLabel")
        zoom_row.addWidget(self.zoom_label)
        p_layout.addLayout(zoom_row)

        splitter.addWidget(p_panel)

        # Right Controls Panel
        scroll = QScrollArea(objectName="ControlsScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls = QWidget(objectName="ControlsPanel")
        c_layout_right = QVBoxLayout(controls)
        c_layout_right.setContentsMargins(12, 12, 12, 12)
        c_layout_right.setSpacing(14)

        c_layout_right.addWidget(QLabel("TOOLBOX & OPERATIONS SUITE", objectName="PanelTitle"))

        # 1. Filters & Operations Suite
        f_group = QGroupBox("01 Filters, Frequency & Operations Suite")
        f_layout = QVBoxLayout(f_group)
        self.op_combo = QComboBox()
        self.op_combo.addItems(ALL_OPERATIONS)
        f_layout.addWidget(self.op_combo)

        filter_buttons_row = QHBoxLayout()
        self.exec_btn = QPushButton("Execute Operation", objectName="PrimaryButton")
        self.exec_btn.clicked.connect(self.apply_filter)
        filter_buttons_row.addWidget(self.exec_btn)

        self.custom_kernel_btn = QPushButton("Custom Kernel...")
        self.custom_kernel_btn.clicked.connect(self.open_custom_kernel_dialog)
        filter_buttons_row.addWidget(self.custom_kernel_btn)

        f_layout.addLayout(filter_buttons_row)
        c_layout_right.addWidget(f_group)

        # 2. Presets, Pipeline & Interactive Restoration
        pipe_group = QGroupBox("02 Presets, Pipeline & Interactive Inpainting")
        pipe_layout = QVBoxLayout(pipe_group)

        preset_row = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESET_PIPELINES.keys()))
        preset_row.addWidget(self.preset_combo, 1)
        self.apply_preset_btn = QPushButton("Apply Preset", objectName="PrimaryButton")
        self.apply_preset_btn.clicked.connect(self.apply_selected_preset)
        preset_row.addWidget(self.apply_preset_btn)
        pipe_layout.addLayout(preset_row)

        pipe_row = QHBoxLayout()
        self.pipeline_btn = QPushButton("Pipeline Builder & Profiles...")
        self.pipeline_btn.clicked.connect(self.open_pipeline_builder)
        pipe_row.addWidget(self.pipeline_btn)

        self.watermark_btn = QPushButton("Watermark...")
        self.watermark_btn.clicked.connect(self.open_watermark_dialog)
        pipe_row.addWidget(self.watermark_btn)
        pipe_layout.addLayout(pipe_row)

        inpaint_row = QHBoxLayout()
        self.inpaint_brush_btn = QPushButton("Inpaint Brush")
        self.inpaint_brush_btn.setCheckable(True)
        self.inpaint_brush_btn.toggled.connect(self.toggle_inpaint_brush)
        inpaint_row.addWidget(self.inpaint_brush_btn)

        self.apply_inpaint_btn = QPushButton("Inpaint Masked Region")
        self.apply_inpaint_btn.clicked.connect(self.apply_interactive_inpaint)
        inpaint_row.addWidget(self.apply_inpaint_btn)
        pipe_layout.addLayout(inpaint_row)

        c_layout_right.addWidget(pipe_group)

        # 3. Tone, Color & Saturation Tuning
        adj_group = QGroupBox("03 Tone, Color & Saturation Tuning")
        adj_layout = QGridLayout(adj_group)

        self.b_slider = QSlider(Qt.Orientation.Horizontal)
        self.b_slider.setRange(-100, 100)
        self.b_slider.valueChanged.connect(self.on_slider_changed)
        adj_layout.addWidget(QLabel("Brightness"), 0, 0)
        adj_layout.addWidget(self.b_slider, 0, 1)
        self.b_val = QLabel("0", objectName="ValueLabel")
        adj_layout.addWidget(self.b_val, 0, 2)

        self.c_slider = QSlider(Qt.Orientation.Horizontal)
        self.c_slider.setRange(50, 200)
        self.c_slider.setValue(100)
        self.c_slider.valueChanged.connect(self.on_slider_changed)
        adj_layout.addWidget(QLabel("Contrast"), 1, 0)
        adj_layout.addWidget(self.c_slider, 1, 1)
        self.c_val = QLabel("1.00", objectName="ValueLabel")
        adj_layout.addWidget(self.c_val, 1, 2)

        self.s_slider = QSlider(Qt.Orientation.Horizontal)
        self.s_slider.setRange(0, 200)
        self.s_slider.setValue(100)
        self.s_slider.valueChanged.connect(self.on_slider_changed)
        adj_layout.addWidget(QLabel("Saturation"), 2, 0)
        adj_layout.addWidget(self.s_slider, 2, 1)
        self.s_val = QLabel("1.00", objectName="ValueLabel")
        adj_layout.addWidget(self.s_val, 2, 2)

        self.h_slider = QSlider(Qt.Orientation.Horizontal)
        self.h_slider.setRange(-90, 90)
        self.h_slider.setValue(0)
        self.h_slider.valueChanged.connect(self.on_slider_changed)
        adj_layout.addWidget(QLabel("Hue Shift"), 3, 0)
        adj_layout.addWidget(self.h_slider, 3, 1)
        self.h_val = QLabel("0°", objectName="ValueLabel")
        adj_layout.addWidget(self.h_val, 3, 2)

        apply_adj = QPushButton("Apply Tone Adjustments", objectName="PrimaryButton")
        apply_adj.clicked.connect(self.apply_adjustments)
        adj_layout.addWidget(apply_adj, 4, 0, 1, 3)
        c_layout_right.addWidget(adj_group)

        # 4. Dedicated Background Removal & Studio Section
        bg_group = QGroupBox("04 Background Removal & Studio")
        bg_layout = QVBoxLayout(bg_group)

        grabcut_row = QHBoxLayout()
        self.grabcut_box_btn = QPushButton("Draw Subject Box (GrabCut)")
        self.grabcut_box_btn.setCheckable(True)
        self.grabcut_box_btn.toggled.connect(self.toggle_grabcut_box)
        grabcut_row.addWidget(self.grabcut_box_btn)

        self.clear_grabcut_btn = QPushButton("Clear Selection")
        self.clear_grabcut_btn.clicked.connect(self.clear_grabcut_box)
        grabcut_row.addWidget(self.clear_grabcut_btn)
        bg_layout.addLayout(grabcut_row)

        self.select_subject_btn = QPushButton("Select Subject / Remove Background", objectName="PrimaryButton")
        self.select_subject_btn.clicked.connect(self.apply_background_removal)
        bg_layout.addWidget(self.select_subject_btn)

        self.choose_bg_color_btn = QPushButton("Choose Replacement Color")
        self.choose_bg_color_btn.clicked.connect(self.choose_replacement_color)
        bg_layout.addWidget(self.choose_bg_color_btn)

        self.replace_bg_color_btn = QPushButton("Replace with Solid Color")
        self.replace_bg_color_btn.clicked.connect(self.replace_with_solid_color)
        bg_layout.addWidget(self.replace_bg_color_btn)

        self.export_transparent_btn = QPushButton("Export Transparent PNG")
        self.export_transparent_btn.clicked.connect(self.export_transparent_png)
        bg_layout.addWidget(self.export_transparent_btn)

        c_layout_right.addWidget(bg_group)

        # 5. Independent RGB Channel Control
        rgb_group = QGroupBox("05 RGB Channel Control")
        rgb_layout = QGridLayout(rgb_group)

        self.r_slider = QSlider(Qt.Orientation.Horizontal)
        self.r_slider.setRange(0, 200)
        self.r_slider.setValue(100)
        self.r_slider.valueChanged.connect(self.on_rgb_changed)
        rgb_layout.addWidget(QLabel("Red Gain"), 0, 0)
        rgb_layout.addWidget(self.r_slider, 0, 1)
        self.r_val = QLabel("1.00", objectName="ValueLabel")
        rgb_layout.addWidget(self.r_val, 0, 2)

        self.g_slider = QSlider(Qt.Orientation.Horizontal)
        self.g_slider.setRange(0, 200)
        self.g_slider.setValue(100)
        self.g_slider.valueChanged.connect(self.on_rgb_changed)
        rgb_layout.addWidget(QLabel("Green Gain"), 1, 0)
        rgb_layout.addWidget(self.g_slider, 1, 1)
        self.g_val = QLabel("1.00", objectName="ValueLabel")
        rgb_layout.addWidget(self.g_val, 1, 2)

        self.bl_slider = QSlider(Qt.Orientation.Horizontal)
        self.bl_slider.setRange(0, 200)
        self.bl_slider.setValue(100)
        self.bl_slider.valueChanged.connect(self.on_rgb_changed)
        rgb_layout.addWidget(QLabel("Blue Gain"), 2, 0)
        rgb_layout.addWidget(self.bl_slider, 2, 1)
        self.bl_val = QLabel("1.00", objectName="ValueLabel")
        rgb_layout.addWidget(self.bl_val, 2, 2)

        apply_rgb = QPushButton("Apply RGB Gains", objectName="PrimaryButton")
        apply_rgb.clicked.connect(self.apply_rgb_adjustments)
        rgb_layout.addWidget(apply_rgb, 3, 0, 1, 3)
        c_layout_right.addWidget(rgb_group)

        # 6. Live Channel Histogram
        hist_group = QGroupBox("06 Live Channel Histogram")
        hist_layout = QVBoxLayout(hist_group)
        self.hist_widget = HistogramWidget()
        hist_layout.addWidget(self.hist_widget)
        c_layout_right.addWidget(hist_group)

        c_layout_right.addStretch(1)
        scroll.setWidget(controls)
        splitter.addWidget(scroll)
        splitter.setSizes([820, 520])

        self.statusBar().showMessage("Ready — Pixel Craft Studio Initialized")
        self.setStyleSheet("""
            QMainWindow, QWidget#CentralWidget { background: #0d1117; color: #e2e8f0; font-family: 'Segoe UI'; font-size: 12px; }
            QWidget#PreviewPanel, QWidget#ControlsPanel, QScrollArea#ControlsScroll { background: #161b22; border: 1px solid #30363d; border-radius: 10px; }
            QLabel { color: #e2e8f0; }
            QLabel#AppTitle { color: #f8fafc; font-size: 16px; font-weight: 800; }
            QLabel#AppSubtitle { color: #8b949e; font-size: 10px; font-weight: 600; }
            QLabel#PanelTitle { color: #f1f5f9; font-size: 14px; font-weight: 700; }
            QLabel#SmallCaps { color: #8b949e; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; }
            QLabel#ValueLabel, QLabel#ZoomBadge { color: #a78bfa; font-weight: 700; }
            QLabel#ZoomBadge { background: #1e1b4b; border: 1px solid #4c1d95; border-radius: 6px; padding: 4px 8px; }
            QWidget#ToolStrip { background: #21262d; border: 1px solid #30363d; border-radius: 8px; }
            QGroupBox { background: #1f242d; color: #f1f5f9; font-weight: 700; border: 1px solid #30363d; border-radius: 8px; margin-top: 10px; padding-top: 12px; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; color: #a78bfa; }
            QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #363b42; border-radius: 6px; padding: 7px 12px; font-weight: 600; }
            QPushButton:hover { background: #30363d; }
            QPushButton:disabled { color: #484f58; background: #161b22; border-color: #21262d; }
            QPushButton:checked { background: #164e63; border: 1px solid #22d3ee; color: #ffffff; }
            QPushButton#PrimaryButton { background: #6366f1; border: 1px solid #818cf8; color: white; }
            QPushButton#PrimaryButton:hover { background: #4f46e5; }
            QPushButton#PrimaryButton:disabled { background: #2d3154; border-color: #363b64; color: #6e7681; }
            QComboBox, QSpinBox, QLineEdit { background: #0d1117; color: #e2e8f0; border: 1px solid #30363d; border-radius: 6px; padding: 6px; }
            QStatusBar { background: #0d1117; color: #8b949e; border-top: 1px solid #30363d; }
        """)

    def _has_pending_tone_changes(self):
        return (
            self.b_slider.value() != 0
            or self.c_slider.value() != 100
            or self.s_slider.value() != 100
            or self.h_slider.value() != 0
        )

    def _has_pending_rgb_changes(self):
        return (
            self.r_slider.value() != 100
            or self.g_slider.value() != 100
            or self.bl_slider.value() != 100
        )

    def _reset_sliders(self):
        sliders = [
            (self.b_slider, 0, self.b_val, "0"),
            (self.c_slider, 100, self.c_val, "1.00"),
            (self.s_slider, 100, self.s_val, "1.00"),
            (self.h_slider, 0, self.h_val, "0°"),
            (self.r_slider, 100, self.r_val, "1.00"),
            (self.g_slider, 100, self.g_val, "1.00"),
            (self.bl_slider, 100, self.bl_val, "1.00"),
        ]
        for slider, default_val, label, text in sliders:
            slider.blockSignals(True)
            slider.setValue(default_val)
            slider.blockSignals(False)
            label.setText(text)

    def _commit_pending_slider_previews(self):
        if self.current_image is None:
            return
        if self._has_pending_tone_changes():
            self.apply_adjustments()
        elif self._has_pending_rgb_changes():
            self.apply_rgb_adjustments()

    def _set_exclusive_tool_mode(self, active_btn, mode_name):
        for btn in (self.grabcut_box_btn, self.crop_btn, self.inpaint_brush_btn, self.persp_btn):
            if btn is not active_btn:
                btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(False)
        self.canvas.set_selection_mode(mode_name)

    def _reset_selection_toggles(self):
        for btn in (self.grabcut_box_btn, self.crop_btn, self.inpaint_brush_btn, self.persp_btn):
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)
        self.canvas.set_selection_mode(None)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)")
        if not path:
            return
        res = load_image_file(path)
        if not res["ok"] or res["image"] is None:
            QMessageBox.critical(self, "Open Failed", res["error"] or "Failed to open image.")
            self.statusBar().showMessage("Open Failed — state unchanged")
            return

        image = res["image"]
        self.original_image = image.copy()
        self.current_image = image.copy()
        self.current_filepath = path
        self.last_perf_metrics = res
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._reset_selection_toggles()
        self._reset_sliders()
        self.update_display()
        h, w = image.shape[:2]
        self.statusBar().showMessage(
            f"Loaded {w}x{h} ({res['elapsed_ms']:.1f} ms, {res['memory_mb']:.1f} MB) — {os.path.basename(path)}"
        )

    def open_batch_dialog(self):
        BatchProcessingDialog(self.active_pipeline_steps, self).exec()

    def show_image_stats(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        ImageStatsDialog(self.current_image, self.current_filepath, self.last_perf_metrics, self).exec()

    def toggle_grabcut_box(self, enabled):
        if self.current_image is None:
            self.grabcut_box_btn.setChecked(False)
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        if enabled:
            self._set_exclusive_tool_mode(self.grabcut_box_btn, "grabcut")
            self.statusBar().showMessage("GrabCut Box active: drag a rectangle around the subject, then click Select Subject / Remove Background")
        else:
            self.canvas.set_selection_mode(None)
            self.statusBar().showMessage("GrabCut Box mode disabled")

    def toggle_inpaint_brush(self, enabled):
        if self.current_image is None:
            self.inpaint_brush_btn.setChecked(False)
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        if enabled:
            self._set_exclusive_tool_mode(self.inpaint_brush_btn, "inpaint")
            self.statusBar().showMessage("Inpaint Brush active: paint over unwanted objects/marks, then click Inpaint Masked Region")
        else:
            self.canvas.set_selection_mode(None)
            self.statusBar().showMessage("Inpaint Brush mode disabled")

    def toggle_perspective(self, enabled):
        if self.current_image is None:
            self.persp_btn.setChecked(False)
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        if enabled:
            self._set_exclusive_tool_mode(self.persp_btn, "perspective")
            self.statusBar().showMessage("4-Pt Perspective active: click 4 corners of the document/plane on the canvas, then click Warp Perspective")
        else:
            self.canvas.set_selection_mode(None)
            self.statusBar().showMessage("Perspective selection disabled")

    def clear_grabcut_box(self):
        self.canvas.clear_selection()
        self.statusBar().showMessage("Cleared active canvas selection / mask")

    def apply_interactive_inpaint(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        mask = self.canvas.get_inpaint_mask()
        if mask is None:
            QMessageBox.warning(
                self,
                "No Mask Drawn",
                "Enable 'Inpaint Brush' and paint over the region you want to remove first."
            )
            return
        self._commit_pending_slider_previews()
        try:
            t0 = time.perf_counter()
            res = inpaint_with_mask(self.current_image, mask, method="telea", radius=4)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                self._reset_selection_toggles()
                self.commit_image(res, f"Interactive Inpainting completed in {elapsed_ms:.1f} ms")
        except Exception as exc:
            QMessageBox.critical(self, "Inpainting Error", str(exc))

    def apply_perspective_warp(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        pts = self.canvas.get_perspective_points()
        if pts is None:
            QMessageBox.warning(
                self,
                "Select 4 Corners",
                "Enable '4-Pt Perspective' and click 4 corners on the image before warping."
            )
            return
        self._commit_pending_slider_previews()
        try:
            t0 = time.perf_counter()
            res = four_point_perspective_transform(self.current_image, pts)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                self._reset_selection_toggles()
                self.commit_image(res, f"Perspective warp applied in {elapsed_ms:.1f} ms")
        except Exception as exc:
            QMessageBox.critical(self, "Perspective Warp Error", str(exc))

    def apply_background_removal(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        grabcut_rect = self.canvas.get_grabcut_rect()
        if grabcut_rect is None:
            QMessageBox.warning(
                self,
                "Area Not Selected",
                "Please select the area first by drawing a GrabCut subject box around the subject."
            )
            self.statusBar().showMessage("Please select the area first (draw a GrabCut subject box)")
            return
        self._commit_pending_slider_previews()
        try:
            self.statusBar().showMessage("Running GrabCut background removal...")
            QApplication.processEvents()
            t0 = time.perf_counter()
            res = remove_background(self.current_image, rect=grabcut_rect, require_rect=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                self._reset_selection_toggles()
                self.commit_image(res, f"Background removed using GrabCut in {elapsed_ms:.1f} ms")
        except Exception as e:
            QMessageBox.critical(self, "Background Removal Error", str(e))

    def choose_replacement_color(self):
        initial = QColor(
            int(self.bg_replacement_color[2]),
            int(self.bg_replacement_color[1]),
            int(self.bg_replacement_color[0])
        )
        color = QColorDialog.getColor(initial, self, "Choose Replacement Color")
        if color.isValid():
            self.bg_replacement_color = (color.blue(), color.green(), color.red())
            self.statusBar().showMessage(f"Replacement color selected: {color.name().upper()}")

    def replace_with_solid_color(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        if not has_alpha_foreground(self.current_image):
            QMessageBox.warning(
                self,
                "No Alpha Foreground",
                "Please remove the background first so an alpha foreground exists before replacing the background."
            )
            self.statusBar().showMessage("Remove the background first before replacing with a solid color")
            return
        self._commit_pending_slider_previews()
        try:
            t0 = time.perf_counter()
            res = replace_background_with_color(self.current_image, self.bg_replacement_color, require_alpha=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                self._reset_selection_toggles()
                b, g, r = self.bg_replacement_color
                self.commit_image(res, f"Replaced background with #{r:02X}{g:02X}{b:02X} ({elapsed_ms:.1f} ms)")
        except Exception as e:
            QMessageBox.critical(self, "Background Replacement Error", str(e))

    def export_transparent_png(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Transparent PNG", "transparent_subject.png", "PNG (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            self.statusBar().showMessage("Exporting transparent PNG...")
            QApplication.processEvents()
            if self.current_image.ndim == 3 and self.current_image.shape[2] == 4:
                bgra = self.current_image.copy()
            else:
                grabcut_rect = self.canvas.get_grabcut_rect()
                if grabcut_rect is None:
                    QMessageBox.warning(
                        self,
                        "Area Not Selected",
                        "Please select the area first by drawing a GrabCut subject box around the subject."
                    )
                    self.statusBar().showMessage("Please select the area first (draw a GrabCut subject box)")
                    return
                bgra = remove_background(self.current_image, rect=grabcut_rect, require_rect=True)
            if bgra is None:
                QMessageBox.warning(self, "Save Failed", "Could not generate transparent image.")
                return
            ok = cv2.imwrite(path, bgra)
            if not ok:
                QMessageBox.warning(self, "Save Failed", f"Unable to write to path: {path}")
                self.statusBar().showMessage("Save Failed — check path permissions")
                return
            QMessageBox.information(self, "Exported", f"Transparent PNG saved to {path}")
            self.statusBar().showMessage(f"Exported transparent PNG: {path}")
        except Exception as e:
            QMessageBox.warning(self, "Save Failed", f"Could not export PNG:\n{e}")
            self.statusBar().showMessage("Save Failed")

    def save_project(self):
        if self.current_image is None:
            return
        self._commit_pending_slider_previews()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Project",
            "project.pixelproj",
            "Pixel Craft Project (*.pixelproj);;Legacy Project Archive (*.drdoproject)"
        )
        if path:
            if not path.lower().endswith((".pixelproj", ".drdoproject")):
                path += ".pixelproj"
            try:
                with open(path, "wb") as f:
                    np.savez_compressed(f, current_image=self.current_image, original_image=self.original_image)
                QMessageBox.information(self, "Success", "Project saved successfully.")
            except Exception as e:
                QMessageBox.warning(self, "Save Failed", f"Could not save project:\n{e}")
                self.statusBar().showMessage("Save Failed")

    def load_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Project",
            "",
            "Project Archives (*.pixelproj *.drdoproject)"
        )
        if not path:
            return
        ok, data, err = load_project_archive(path)
        if not ok or data is None:
            QMessageBox.critical(self, "Could not load the project", err or "Could not load the project.")
            self.statusBar().showMessage("Could not load the project — state unchanged")
            return
        self.current_image = data["current_image"].copy()
        self.original_image = data["original_image"].copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._reset_selection_toggles()
        self._reset_sliders()
        self.update_display()
        QMessageBox.information(self, "Success", "Project loaded successfully.")

    def show_comparison(self):
        if self.original_image is not None and self.current_image is not None:
            self._commit_pending_slider_previews()
            ComparisonDialog(self.original_image, self.current_image, self).exec()

    def save_image(self):
        if self.current_image is None:
            return
        self._commit_pending_slider_previews()
        exp_dlg = ExportDialog(self)
        if exp_dlg.exec() != QDialog.DialogCode.Accepted:
            return
        filter_label, default_ext, jpeg_quality = exp_dlg.get_export_spec()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Image",
            f"edited_image{default_ext}",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;TIFF (*.tiff *.tif)"
        )
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += default_ext
        try:
            img = self.current_image
            ext = os.path.splitext(path)[1].lower()
            params = []
            if ext in (".jpg", ".jpeg"):
                if img.ndim == 3 and img.shape[2] == 4:
                    img = flatten_bgra_over_white(img)
                params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
            elif ext in (".bmp", ".tiff", ".tif") and img.ndim == 3 and img.shape[2] == 4:
                img = flatten_bgra_over_white(img)
            ok = cv2.imwrite(path, img, params)
            if not ok:
                QMessageBox.warning(self, "Save Failed", f"Cannot write image to '{path}'. Check if the location is read-only or invalid.")
                self.statusBar().showMessage("Save Failed")
                return
            QMessageBox.information(self, "Exported", f"Saved successfully to {path}")
            self.statusBar().showMessage(f"Exported ({ext.upper()}): {path}")
        except Exception as e:
            QMessageBox.warning(self, "Save Failed", f"Failed to save image:\n{e}")
            self.statusBar().showMessage("Save Failed")

    def update_display(self):
        self.canvas.set_image(self.current_image)
        self.canvas.set_zoom(self.zoom_value / 100.0)
        self.hist_widget.set_image(self.current_image)
        self.update_controls()

    def commit_image(self, img, desc="Edit"):
        if img is None:
            return
        if self.current_image is not None:
            self.undo_stack.append(self.current_image.copy())
            if len(self.undo_stack) > self.max_history:
                self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.current_image = img.copy()
        self._reset_sliders()
        self.update_display()
        self.statusBar().showMessage(desc)

    def reset_image(self):
        if self.original_image is not None:
            self._reset_selection_toggles()
            self.commit_image(self.original_image.copy(), "Reset to original")

    def undo(self):
        if not self.undo_stack:
            self.statusBar().showMessage("Nothing to undo")
            return
        self.redo_stack.append(self.current_image.copy())
        self.current_image = self.undo_stack.pop()
        self._reset_selection_toggles()
        self._reset_sliders()
        self.update_display()
        self.statusBar().showMessage("Undo performed")

    def redo(self):
        if not self.redo_stack:
            self.statusBar().showMessage("Nothing to redo")
            return
        self.undo_stack.append(self.current_image.copy())
        self.current_image = self.redo_stack.pop()
        self._reset_selection_toggles()
        self._reset_sliders()
        self.update_display()
        self.statusBar().showMessage("Redo performed")

    def change_zoom(self, val):
        self.zoom_value = val
        self.zoom_label.setText(f"{val}%")
        self.zoom_header_label.setText(f"{val}%")
        self.canvas.set_zoom(val / 100.0)

    def toggle_crop(self, enabled):
        if self.current_image is None:
            self.crop_btn.setChecked(False)
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        if enabled:
            self._set_exclusive_tool_mode(self.crop_btn, "crop")
            self.statusBar().showMessage("Crop Box active: drag a rectangle on the canvas, then click Apply Crop")
        else:
            self.canvas.set_selection_mode(None)

    def cancel_crop(self):
        self.canvas.set_selection_mode(None)
        self.crop_btn.blockSignals(True)
        self.crop_btn.setChecked(False)
        self.crop_btn.blockSignals(False)

    def apply_crop(self):
        if self.current_image is None:
            return
        status, payload = self.canvas.get_crop_coordinates()
        if status == "too_small":
            QMessageBox.warning(self, "Crop Too Small", payload or "Crop rectangle is too small.")
            self.statusBar().showMessage("Crop rejected: rectangle too small")
            return
        if status != "ok" or payload is None:
            QMessageBox.warning(self, "Warning", "Invalid or empty crop region.")
            return
        self._commit_pending_slider_previews()
        try:
            t0 = time.perf_counter()
            res = crop_image(self.current_image, *payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is None:
                QMessageBox.warning(self, "Crop Too Small", "Crop rectangle is too small.")
                return
            self.commit_image(res, f"Crop applied in {elapsed_ms:.1f} ms")
            self.cancel_crop()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def open_custom_resize_dialog(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        h, w = self.current_image.shape[:2]
        dlg = CustomResizeDialog(w, h, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            nw, nh, keep_aspect = dlg.get_params()
            self._commit_pending_slider_previews()
            t0 = time.perf_counter()
            res = resize_custom(self.current_image, nw, nh, keep_aspect=keep_aspect)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rh, rw = res.shape[:2]
            self.commit_image(res, f"Resized to {rw}x{rh} in {elapsed_ms:.1f} ms")

    def open_custom_rotation_dialog(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        dlg = RotateAngleDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            angle = dlg.get_angle()
            if angle is None:
                QMessageBox.warning(self, "Error", "Invalid angle value.")
                return
            self._commit_pending_slider_previews()
            try:
                t0 = time.perf_counter()
                res = rotate_custom(self.current_image, angle)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.commit_image(res, f"Rotated by {angle}° in {elapsed_ms:.1f} ms")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def apply_filter(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        self._commit_pending_slider_previews()
        op = self.op_combo.currentText()
        try:
            t0 = time.perf_counter()
            res = process_image(self.current_image.copy(), op)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                self.commit_image(res, f"Executed: {op} ({elapsed_ms:.1f} ms)")
        except Exception as e:
            QMessageBox.critical(self, "Execution Error", str(e))

    def apply_selected_preset(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        self._commit_pending_slider_previews()
        preset_name = self.preset_combo.currentText()
        steps = PRESET_PIPELINES.get(preset_name, [])
        try:
            t0 = time.perf_counter()
            res = run_pipeline(self.current_image, steps)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                self.commit_image(res, f"Applied Preset: {preset_name} ({elapsed_ms:.1f} ms)")
        except Exception as exc:
            QMessageBox.critical(self, "Preset Error", str(exc))

    def open_pipeline_builder(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        dlg = PipelineBuilderDialog(self.active_pipeline_steps, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.active_pipeline_steps = dlg.steps
            if not self.active_pipeline_steps:
                QMessageBox.warning(self, "Empty Pipeline", "No steps were added to the pipeline.")
                return
            self._commit_pending_slider_previews()
            try:
                t0 = time.perf_counter()
                res = run_pipeline(self.current_image, self.active_pipeline_steps)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if res is not None:
                    self.commit_image(res, f"Executed {len(self.active_pipeline_steps)}-step pipeline in {elapsed_ms:.1f} ms")
            except Exception as exc:
                QMessageBox.critical(self, "Pipeline Error", str(exc))

    def open_watermark_dialog(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        dlg = WatermarkDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            text, opacity, pos = dlg.get_params()
            if not text:
                QMessageBox.warning(self, "Empty Text", "Please enter watermark text.")
                return
            self._commit_pending_slider_previews()
            t0 = time.perf_counter()
            res = apply_watermark(self.current_image, text=text, opacity=opacity, position=pos)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.commit_image(res, f"Applied watermark in {elapsed_ms:.1f} ms")

    def open_custom_kernel_dialog(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "Please open an image first.")
            return
        dlg = CustomKernelDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            kernel = dlg.get_kernel()
            if kernel is None:
                QMessageBox.warning(self, "Error", "Invalid numeric values in kernel matrix.")
                return
            self._commit_pending_slider_previews()
            try:
                t0 = time.perf_counter()
                res = custom_convolution_filter(self.current_image, kernel)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.commit_image(res, f"Applied Custom Filter Kernel ({elapsed_ms:.1f} ms)")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def on_slider_changed(self):
        self.b_val.setText(str(self.b_slider.value()))
        self.c_val.setText(f"{self.c_slider.value() / 100.0:.2f}")
        self.s_val.setText(f"{self.s_slider.value() / 100.0:.2f}")
        self.h_val.setText(f"{self.h_slider.value()}°")
        if self.current_image is not None:
            if self._has_pending_rgb_changes():
                self.apply_rgb_adjustments()
            preview = adjust_image(
                self.current_image,
                brightness=self.b_slider.value(),
                contrast=self.c_slider.value() / 100.0,
                saturation=self.s_slider.value() / 100.0,
                hue=self.h_slider.value()
            )
            self.canvas.set_image(preview)
            self.hist_widget.set_image(preview)

    def apply_adjustments(self):
        if self.current_image is None:
            return
        t0 = time.perf_counter()
        res = adjust_image(
            self.current_image,
            brightness=self.b_slider.value(),
            contrast=self.c_slider.value() / 100.0,
            saturation=self.s_slider.value() / 100.0,
            hue=self.h_slider.value()
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.commit_image(res, f"Tone & color adjustments applied ({elapsed_ms:.1f} ms)")

    def on_rgb_changed(self):
        self.r_val.setText(f"{self.r_slider.value() / 100.0:.2f}")
        self.g_val.setText(f"{self.g_slider.value() / 100.0:.2f}")
        self.bl_val.setText(f"{self.bl_slider.value() / 100.0:.2f}")
        if self.current_image is not None:
            if self._has_pending_tone_changes():
                self.apply_adjustments()
            preview = color_channel_adjustment(
                self.current_image,
                r_gain=self.r_slider.value() / 100.0,
                g_gain=self.g_slider.value() / 100.0,
                b_gain=self.bl_slider.value() / 100.0
            )
            self.canvas.set_image(preview)
            self.hist_widget.set_image(preview)

    def apply_rgb_adjustments(self):
        if self.current_image is None:
            return
        t0 = time.perf_counter()
        res = color_channel_adjustment(
            self.current_image,
            r_gain=self.r_slider.value() / 100.0,
            g_gain=self.g_slider.value() / 100.0,
            b_gain=self.bl_slider.value() / 100.0
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.commit_image(res, f"RGB channel gains applied ({elapsed_ms:.1f} ms)")

    def update_controls(self):
        has_img = self.current_image is not None
        for b in (
            self.save_btn, self.stats_btn, self.save_proj_btn, self.reset_btn,
            self.compare_btn, self.crop_btn, self.apply_crop_btn, self.persp_btn,
            self.apply_persp_btn, self.custom_resize_btn, self.exec_btn,
            self.custom_kernel_btn, self.custom_rot_btn, self.apply_preset_btn,
            self.pipeline_btn, self.watermark_btn, self.inpaint_brush_btn,
            self.apply_inpaint_btn, self.grabcut_box_btn,
            self.clear_grabcut_btn, self.select_subject_btn,
            self.choose_bg_color_btn, self.replace_bg_color_btn, self.export_transparent_btn
        ):
            b.setEnabled(has_img)
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.redo_btn.setEnabled(bool(self.redo_stack))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PhotoEditor()
    window.show()
    sys.exit(app.exec())