"""Panel summarizing a run and its quality control."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from openfcd.gui.widgets.prop_widgets import PropGroup, PropInput, action_button


class RunSummaryPanel(QWidget):
    """Show a completed or failed run and its quality control."""

    qc_summary_clicked = pyqtSignal()
    view_eta_clicked = pyqtSignal()
    view_eta_samples_clicked = pyqtSignal()
    view_rms_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        g = PropGroup("Run Summary")
        self._status = PropInput("", mono=True)
        self._status.setReadOnly(True)
        g.add_row("Status", self._status)
        self._frames = PropInput("", mono=True)
        self._frames.setReadOnly(True)
        g.add_row("Frames", self._frames)
        self._duration = PropInput("", mono=True)
        self._duration.setReadOnly(True)
        g.add_row("Duration", self._duration)
        self._fingerprint = PropInput("", mono=True)
        self._fingerprint.setReadOnly(True)
        g.add_row("Config hash", self._fingerprint)
        self._view_eta_button = action_button("View η Map")
        self._view_eta_button.clicked.connect(self.view_eta_clicked.emit)
        g.content_layout.addWidget(self._view_eta_button)
        self._view_eta_samples_button = action_button("View η Samples")
        self._view_eta_samples_button.clicked.connect(self.view_eta_samples_clicked.emit)
        g.content_layout.addWidget(self._view_eta_samples_button)
        self._view_rms_button = action_button("View RMS")
        self._view_rms_button.clicked.connect(self.view_rms_clicked.emit)
        g.content_layout.addWidget(self._view_rms_button)
        layout.addWidget(g)

        qc = PropGroup("QC Summary")
        self._qc_status = PropInput("Not computed", mono=True)
        self._qc_status.setReadOnly(True)
        qc.add_row("Status", self._qc_status)
        self._qc_noise = PropInput("—", mono=True)
        self._qc_noise.setReadOnly(True)
        qc.add_row("η RMS / P95", self._qc_noise)
        self._qc_invalid = PropInput("—", mono=True)
        self._qc_invalid.setReadOnly(True)
        qc.add_row("Invalid mean / P95", self._qc_invalid)
        self._qc_verdicts = PropInput("—", mono=True)
        self._qc_verdicts.setReadOnly(True)
        qc.add_row("PASS/WARN/FAIL", self._qc_verdicts)
        self._qc_sample = PropInput("—", mono=True)
        self._qc_sample.setReadOnly(True)
        qc.add_row("Sampling", self._qc_sample)
        self._qc_button = action_button("Compute QC Summary")
        self._qc_button.clicked.connect(self.qc_summary_clicked.emit)
        qc.content_layout.addWidget(self._qc_button)
        layout.addWidget(qc)

        layout.addStretch()
        scroll.setWidget(content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def set_run_info(self, status: str, frames: str, duration: str, fp: str = "") -> None:
        self._status.setText(status)
        self._frames.setText(frames)
        self._duration.setText(duration)
        self._duration.parentWidget().setVisible(duration != "—")
        self._fingerprint.setText(fp)
        self._fingerprint.setCursorPosition(0)  # show the start of a long hash
        self.clear_qc_summary()

    def clear_qc_summary(self) -> None:
        self._qc_status.setText("Not computed")
        self._qc_noise.setText("—")
        self._qc_invalid.setText("—")
        self._qc_verdicts.setText("—")
        self._qc_sample.setText("—")
        self._qc_button.setEnabled(True)
        self._qc_button.setText("Compute QC Summary")

    def set_qc_running(self) -> None:
        self._qc_status.setText("Running…")
        self._qc_button.setEnabled(False)
        self._qc_button.setText("Computing…")

    def set_qc_error(self, message: str) -> None:
        self._qc_status.setText(f"Error: {message}")
        self._qc_noise.setText("—")
        self._qc_invalid.setText("—")
        self._qc_verdicts.setText("—")
        self._qc_sample.setText("—")
        self._qc_button.setEnabled(True)
        self._qc_button.setText("Compute QC Summary")

    def set_qc_summary(self, summary: dict, *, cached: bool = False) -> None:
        """Display a quality control summary; *cached* marks a previously stored one."""
        self._qc_status.setText("Cached" if cached else "Done")
        self._qc_noise.setText(
            f"{_fmt_float(summary.get('eta_noise_rms'))} / "
            f"{_fmt_float(summary.get('eta_noise_p95'))}"
        )
        self._qc_invalid.setText(
            f"{_fmt_float(summary.get('invalid_ratio_mean'))} / "
            f"{_fmt_float(summary.get('invalid_ratio_p95'))}"
        )
        counts = summary.get("qc_verdict_counts", {}) or {}
        self._qc_verdicts.setText(
            f"{int(counts.get('PASS', 0))}/"
            f"{int(counts.get('WARN', 0))}/"
            f"{int(counts.get('FAIL', 0))}"
        )
        if summary.get("sampled"):
            label = (
                f"sampled {int(summary.get('legacy_frame_reads', 0))}/"
                f"{int(summary.get('frame_count', 0))} frames"
            )
        else:
            label = f"all {int(summary.get('frame_count', 0))} frames"
        self._qc_sample.setText(f"{label} (cached)" if cached else label)
        self._qc_button.setEnabled(True)
        self._qc_button.setText("Refresh QC Summary" if cached else "Recompute QC Summary")


def _fmt_float(value) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return "—"
    if val != val:
        return "nan"
    return f"{val:.4g}"
