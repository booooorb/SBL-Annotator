from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..inference_import import HardNegativeCandidate
from ..models import ExportSettings


class ExportDialog(QDialog):
    def __init__(self, settings: ExportSettings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export SBL-compatible dataset")
        self.setMinimumWidth(510)
        layout = QVBoxLayout(self)
        note = QLabel(
            "Successful V3 profile: label exact Slip durations once; unlabeled frames are No slip. Export keeps exact mixed frame labels, uses 60 FPS × 8 frames, and samples two No-slip clips per centered Slip clip."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        form = QFormLayout()
        self.destination = QLineEdit()
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        destination_row = QHBoxLayout()
        destination_row.addWidget(self.destination, 1)
        destination_row.addWidget(browse)
        form.addRow("Destination", destination_row)
        self.target_fps = QDoubleSpinBox()
        self.target_fps.setRange(1, 240)
        self.target_fps.setDecimals(3)
        self.target_fps.setValue(settings.target_fps)
        form.addRow("Target FPS", self.target_fps)
        self.frames = QSpinBox()
        self.frames.setRange(2, 128)
        self.frames.setValue(settings.frames_per_clip)
        form.addRow("Frames per clip", self.frames)
        self.centered = QSpinBox()
        self.centered.setRange(1, 15)
        self.centered.setValue(settings.centered_positive_windows)
        form.addRow("Centered positives / bout", self.centered)
        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(0, 20)
        self.ratio.setValue(settings.normal_to_positive_ratio)
        form.addRow("No slip : centered Slip ratio", self.ratio)
        self.normal_margin = QDoubleSpinBox()
        self.normal_margin.setRange(0, 30)
        self.normal_margin.setDecimals(3)
        self.normal_margin.setSuffix(" s")
        self.normal_margin.setValue(settings.normal_margin_seconds)
        form.addRow("Normal safety margin", self.normal_margin)
        self.hard_margin = QDoubleSpinBox()
        self.hard_margin.setRange(0, 30)
        self.hard_margin.setDecimals(3)
        self.hard_margin.setSuffix(" s")
        self.hard_margin.setValue(settings.hard_negative_margin_seconds)
        form.addRow("Hard-negative margin", self.hard_margin)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setValue(settings.random_seed)
        form.addRow("Random seed", self.seed)
        self.copy_raw = QCheckBox("Include source videos in data/raw_videos (SBL layout)")
        self.copy_raw.setChecked(True)
        self.copy_raw.setEnabled(False)
        self.copy_raw.setToolTip(
            "SBL Annotator exports always include lossless copies of the source videos."
        )
        form.addRow("", self.copy_raw)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        self.buttons.accepted.connect(self._accept_if_valid)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _browse(self) -> None:
        value = QFileDialog.getExistingDirectory(self, "Choose the parent export folder")
        if value:
            self.destination.setText(str(Path(value) / "SBL_Export"))

    def _accept_if_valid(self) -> None:
        if not self.destination.text().strip():
            self.destination.setFocus()
            return
        self.accept()

    def apply(self, settings: ExportSettings) -> None:
        settings.target_fps = self.target_fps.value()
        settings.frames_per_clip = self.frames.value()
        settings.boundary_positions = list(range(1, settings.frames_per_clip))
        settings.centered_positive_windows = self.centered.value()
        settings.normal_to_positive_ratio = self.ratio.value()
        settings.normal_margin_seconds = self.normal_margin.value()
        settings.hard_negative_margin_seconds = self.hard_margin.value()
        settings.random_seed = self.seed.value()
        settings.copy_raw_videos = True


class SBLProjectMergeDialog(QDialog):
    """Select two complete, already-exported SBL projects and a new destination."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Merge complete SBL projects")
        self.setMinimumWidth(650)
        layout = QVBoxLayout(self)
        note = QLabel(
            "This combines data/clips, annotations, and raw videos. Classes, target "
            "FPS, frames per clip, and settings present in both projects must agree. "
            "Settings found in only one config are carried into the merged project. "
            "Trained models are not merged; retrain the new dataset."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)

        form = QFormLayout()
        self.project_a = QLineEdit()
        form.addRow("SBL project A", self._directory_row(self.project_a, "Choose SBL project A"))
        self.project_b = QLineEdit()
        form.addRow("SBL project B", self._directory_row(self.project_b, "Choose SBL project B"))
        self.destination = QLineEdit()
        form.addRow(
            "Merged destination",
            self._directory_row(
                self.destination,
                "Choose the parent for the merged project",
                destination=True,
            ),
        )
        layout.addLayout(form)

        warning = QLabel(
            "The two source folders are read-only during this operation. A true "
            "conflict or validation error stops the merge without leaving a partial project."
        )
        warning.setWordWrap(True)
        warning.setObjectName("muted")
        layout.addWidget(warning)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Merge projects")
        self.buttons.accepted.connect(self._accept_if_valid)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _directory_row(
        self, field: QLineEdit, title: str, *, destination: bool = False
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(field, 1)
        browse = QPushButton("Choose…")
        browse.clicked.connect(
            lambda checked=False: self._browse(field, title, destination=destination)
        )
        row.addWidget(browse)
        return row

    def _browse(self, field: QLineEdit, title: str, *, destination: bool) -> None:
        value = QFileDialog.getExistingDirectory(self, title)
        if not value:
            return
        path = Path(value)
        field.setText(str(path / "Merged_SBL_Project") if destination else str(path))

    def _accept_if_valid(self) -> None:
        fields = (self.project_a, self.project_b, self.destination)
        for field in fields:
            if not field.text().strip():
                field.setFocus()
                return
        first = Path(self.project_a.text()).expanduser().resolve()
        second = Path(self.project_b.text()).expanduser().resolve()
        destination = Path(self.destination.text()).expanduser().resolve()
        if first == second or destination in {first, second}:
            self.destination.setFocus()
            return
        self.accept()

    def paths(self) -> tuple[Path, Path, Path]:
        return tuple(
            Path(field.text()).expanduser().resolve()
            for field in (self.project_a, self.project_b, self.destination)
        )


class CandidateReviewDialog(QDialog):
    def __init__(self, candidates: list[HardNegativeCandidate], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Review false-positive hard negatives")
        self.resize(720, 440)
        layout = QVBoxLayout(self)
        label = QLabel(
            "Checked regions will be saved as exact No-slip examples. Uncheck anything that contains a real slip."
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        self.list = QListWidget()
        for index, item in enumerate(candidates):
            row = QListWidgetItem(
                f"{Path(item.result_video).name} · source frames {item.start_frame}–{item.end_frame_exclusive - 1} · mean {item.mean_probability:.1%}"
            )
            row.setData(Qt.ItemDataRole.UserRole, index)
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setCheckState(Qt.CheckState.Checked)
            self.list.addItem(row)
        layout.addWidget(self.list)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Accept checked")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.candidates = candidates

    def accepted_candidates(self) -> list[HardNegativeCandidate]:
        accepted: list[HardNegativeCandidate] = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.checkState() == Qt.CheckState.Checked:
                accepted.append(self.candidates[int(item.data(Qt.ItemDataRole.UserRole))])
        return accepted
