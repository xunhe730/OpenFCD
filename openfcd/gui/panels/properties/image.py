"""Panel with the information, annotation and compute tools of one frame."""

from __future__ import annotations

import sys

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from openfcd.gui import tokens
from openfcd.gui.icons import (
    ICON_BRUSH,
    ICON_CHECK_CIRCLE,
    ICON_CLOSE,
    ICON_CROP,
    ICON_RUN,
    ICON_STAR,
    get_icon,
)
from openfcd.gui.widgets.prop_widgets import (
    PropGroup,
    PropInput,
)
from openfcd.gui.widgets.prop_widgets import (
    action_button as _action_button,
)


class ImagePropertiesPanel(QWidget):
    """Show frame information and emit ROI, body mask and compute requests."""

    set_ref_clicked = pyqtSignal()
    compute_frame_clicked = pyqtSignal()
    draw_roi_clicked = pyqtSignal()
    draw_mask_clicked = pyqtSignal()
    trace_body_edge_clicked = pyqtSignal()
    cancel_drawing_clicked = pyqtSignal()
    auto_mask_clicked = pyqtSignal()
    mask_mode_changed = pyqtSignal(str)
    auto_mask_next_clicked = pyqtSignal()
    auto_mask_mark_present_clicked = pyqtSignal()
    auto_mask_mark_partial_clicked = pyqtSignal()
    auto_mask_mark_absent_clicked = pyqtSignal()
    auto_mask_mark_skipped_clicked = pyqtSignal()
    auto_mask_redraw_clicked = pyqtSignal()
    auto_mask_infer_clicked = pyqtSignal()
    auto_mask_accept_clicked = pyqtSignal()
    auto_mask_cancel_clicked = pyqtSignal()
    clear_clicked = pyqtSignal()
    dilate_changed = pyqtSignal(float)
    highpass_sigma_changed = pyqtSignal(float)
    taper_alpha_changed = pyqtSignal(float)
    edge_nan_changed = pyqtSignal(float)
    small_hole_fill_changed = pyqtSignal(float)

    @staticmethod
    def _style_label(label: QLabel, style: str) -> None:
        """Apply ``style`` with the secondary text color, following the theme."""

        def apply() -> None:
            label.setStyleSheet(f"{style} color: {tokens.TEXT_SECONDARY};")

        tokens.on_theme_changed(apply)
        apply()

    @staticmethod
    def _style_spin_box(spin_box: QAbstractSpinBox) -> None:
        if sys.platform != "darwin":  # styled boxes lose their arrows elsewhere
            spin_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        def apply() -> None:
            spin_box.setStyleSheet(f"""
                QAbstractSpinBox {{
                    background: {tokens.BG_TERTIARY};
                    border: 1px solid {tokens.BORDER_SUBTLE};
                    border-radius: 4px;
                    padding: 2px 4px;
                    color: {tokens.TEXT_PRIMARY};
                    font-size: 11.5px;
                }}
            """)

        tokens.on_theme_changed(apply)
        apply()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        g_info = PropGroup("Frame Info")
        self._name_input = PropInput("", mono=True)
        self._name_input.setReadOnly(True)
        g_info.add_row("Filename", self._name_input)
        self._size_input = PropInput("", mono=True)
        self._size_input.setReadOnly(True)
        g_info.add_row("Size", self._size_input)
        self._index_input = PropInput("", mono=True)
        self._index_input.setReadOnly(True)
        g_info.add_row("Index", self._index_input)
        layout.addWidget(g_info)

        g_act = PropGroup("Annotation Tools", accent=True)

        mode_row = QWidget()
        mode_layout = QHBoxLayout(mode_row)
        mode_layout.setContentsMargins(0, 0, 0, 4)
        mode_layout.setSpacing(6)
        self._btn_manual_mode = _action_button("Manual Mask")
        self._btn_manual_mode.setCheckable(True)
        self._btn_manual_mode.setChecked(True)
        self._btn_auto_mode = _action_button("Auto Mask")
        self._btn_auto_mode.setCheckable(True)
        self._btn_manual_mode.clicked.connect(lambda: self.set_mask_mode("manual", emit=True))
        self._btn_auto_mode.clicked.connect(lambda: self.set_mask_mode("auto", emit=True))
        mode_layout.addWidget(self._btn_manual_mode)
        mode_layout.addWidget(self._btn_auto_mode)
        g_act.content_layout.addWidget(mode_row)

        self._manual_tools = QWidget()
        manual_layout = QVBoxLayout(self._manual_tools)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_layout.setSpacing(4)
        self._manual_hint = QLabel(
            "Choose one drawing method. Right click finishes or undoes; Esc cancels."
        )
        self._manual_hint.setWordWrap(True)
        self._style_label(self._manual_hint, "font-size: 11px; padding: 2px 0 4px 0;")
        manual_layout.addWidget(self._manual_hint)

        draw_row = QWidget()
        draw_layout = QHBoxLayout(draw_row)
        draw_layout.setContentsMargins(0, 0, 0, 0)
        draw_layout.setSpacing(6)
        self._btn_mask = _action_button("4-point Box", primary=True, icon=get_icon(ICON_BRUSH))
        self._btn_mask.clicked.connect(self.draw_mask_clicked)
        self._btn_trace_edge = _action_button("Trace Polygon", icon=get_icon(ICON_BRUSH))
        self._btn_trace_edge.clicked.connect(self.trace_body_edge_clicked)
        draw_layout.addWidget(self._btn_mask)
        draw_layout.addWidget(self._btn_trace_edge)
        manual_layout.addWidget(draw_row)
        self._btn_cancel_drawing = _action_button("Cancel Drawing", icon=get_icon(ICON_CLOSE))
        self._btn_cancel_drawing.clicked.connect(self.cancel_drawing_clicked)
        manual_layout.addWidget(self._btn_cancel_drawing)
        g_act.content_layout.addWidget(self._manual_tools)

        self._auto_tools = QWidget()
        auto_layout = QVBoxLayout(self._auto_tools)
        auto_layout.setContentsMargins(0, 0, 0, 0)
        auto_layout.setSpacing(4)

        self._workflow_card = QFrame()
        self._workflow_card.setObjectName("autoMaskWorkflowCard")
        workflow_layout = QVBoxLayout(self._workflow_card)
        workflow_layout.setContentsMargins(10, 9, 10, 9)
        workflow_layout.setSpacing(5)

        workflow_header = QHBoxLayout()
        workflow_header.setContentsMargins(0, 0, 0, 0)
        workflow_header.setSpacing(8)
        self._workflow_step = QLabel("STEP 1 / 5")
        self._workflow_step.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._workflow_step.setFixedHeight(20)
        self._workflow_title = QLabel("Ready")
        workflow_header.addWidget(self._workflow_step)
        workflow_header.addWidget(self._workflow_title)
        workflow_header.addStretch()
        workflow_layout.addLayout(workflow_header)

        self._workflow_detail = QLabel(
            "Start Auto Mask to choose a small set of frames to annotate."
        )
        self._workflow_detail.setWordWrap(True)
        workflow_layout.addWidget(self._workflow_detail)

        self._workflow_progress = QProgressBar()
        self._workflow_progress.setRange(0, 100)
        self._workflow_progress.setValue(0)
        self._workflow_progress.setTextVisible(False)
        self._workflow_progress.setFixedHeight(7)
        self._workflow_progress.setVisible(False)
        workflow_layout.addWidget(self._workflow_progress)

        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(0, 0, 0, 0)
        progress_row.setSpacing(6)
        self._workflow_progress_label = QLabel("")
        self._workflow_progress_label.setWordWrap(True)
        self._workflow_progress_percent = QLabel("")
        self._workflow_progress_percent.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        progress_row.addWidget(self._workflow_progress_label, 1)
        progress_row.addWidget(self._workflow_progress_percent)
        self._workflow_progress_row = QWidget()
        self._workflow_progress_row.setLayout(progress_row)
        self._workflow_progress_row.setVisible(False)
        workflow_layout.addWidget(self._workflow_progress_row)

        tokens.on_theme_changed(self._apply_workflow_card_theme)
        self._apply_workflow_card_theme()
        auto_layout.addWidget(self._workflow_card)

        annotation_tool_row = QWidget()
        self._annotation_tool_row = annotation_tool_row
        annotation_tool_layout = QHBoxLayout(annotation_tool_row)
        annotation_tool_layout.setContentsMargins(0, 0, 0, 0)
        annotation_tool_layout.setSpacing(6)
        annotation_tool_label = QLabel("Annotation Tool")
        self._style_label(annotation_tool_label, "font-size: 11px;")
        self._btn_prompt_box = _action_button("Box · 4 points")
        self._btn_prompt_box.setCheckable(True)
        self._btn_prompt_edge = _action_button("Edge · multi-point")
        self._btn_prompt_edge.setCheckable(True)
        self._btn_prompt_box.clicked.connect(lambda: self.set_auto_mask_annotation_mode("box"))
        self._btn_prompt_edge.clicked.connect(lambda: self.set_auto_mask_annotation_mode("edge"))
        annotation_tool_layout.addWidget(annotation_tool_label)
        annotation_tool_layout.addWidget(self._btn_prompt_box)
        annotation_tool_layout.addWidget(self._btn_prompt_edge)
        auto_layout.addWidget(annotation_tool_row)

        self._annotation_tool_hint = QLabel(
            "Box finishes after 4 clicks. Edge follows the contour; right click or Enter finishes."
        )
        self._annotation_tool_hint.setWordWrap(True)
        self._style_label(self._annotation_tool_hint, "font-size: 10.5px; padding: 0 2px 2px 2px;")
        auto_layout.addWidget(self._annotation_tool_hint)

        self._btn_auto_mask = _action_button(
            "Start Auto Mask", primary=True, icon=get_icon(ICON_STAR)
        )
        self._btn_auto_mask.clicked.connect(self.auto_mask_clicked)
        auto_layout.addWidget(self._btn_auto_mask)
        self._btn_auto_confirm = _action_button(
            "Confirm Current Mask, Then Next", primary=True, icon=get_icon(ICON_CHECK_CIRCLE)
        )
        self._btn_auto_confirm.clicked.connect(self.auto_mask_mark_present_clicked)
        auto_layout.addWidget(self._btn_auto_confirm)
        self._btn_auto_infer = _action_button("Run SAM2", primary=True, icon=get_icon(ICON_RUN))
        self._btn_auto_infer.clicked.connect(self.auto_mask_infer_clicked)
        auto_layout.addWidget(self._btn_auto_infer)
        self._btn_auto_accept = _action_button(
            "Accept Masks for FCD", primary=True, icon=get_icon(ICON_CHECK_CIRCLE)
        )
        self._btn_auto_accept.clicked.connect(self.auto_mask_accept_clicked)
        auto_layout.addWidget(self._btn_auto_accept)

        review_row = QWidget()
        self._review_row = review_row
        review_layout = QHBoxLayout(review_row)
        review_layout.setContentsMargins(0, 0, 0, 0)
        review_layout.setSpacing(6)
        self._btn_auto_review = _action_button("Next Required", icon=get_icon(ICON_RUN))
        self._btn_auto_review.clicked.connect(self.auto_mask_next_clicked)
        self._btn_redraw_mask = _action_button("Redraw Mask", icon=get_icon(ICON_BRUSH))
        self._btn_redraw_mask.clicked.connect(self.auto_mask_redraw_clicked)
        review_layout.addWidget(self._btn_auto_review)
        review_layout.addWidget(self._btn_redraw_mask)
        auto_layout.insertWidget(3, review_row)

        visibility_row = QWidget()
        self._visibility_row = visibility_row
        visibility_layout = QHBoxLayout(visibility_row)
        visibility_layout.setContentsMargins(0, 0, 0, 0)
        visibility_layout.setSpacing(6)
        self._btn_mark_partial = _action_button("Confirm Visible Part")
        self._btn_mark_partial.setToolTip(
            "Use after drawing the visible part of a body that extends beyond the image edge."
        )
        self._btn_mark_partial.clicked.connect(self.auto_mask_mark_partial_clicked)
        self._btn_mark_absent = _action_button("Body Not in Image")
        self._btn_mark_absent.setToolTip(
            "Use when the body is completely outside the image. No mask should be drawn."
        )
        self._btn_mark_absent.clicked.connect(self.auto_mask_mark_absent_clicked)
        visibility_layout.addWidget(self._btn_mark_partial)
        visibility_layout.addWidget(self._btn_mark_absent)
        auto_layout.addWidget(visibility_row)

        self._visibility_hint = QLabel(
            "At an image edge: draw the visible part, then confirm it. "
            "If no part of the body is visible, mark it as not in the image."
        )
        self._visibility_hint.setWordWrap(True)
        self._style_label(self._visibility_hint, "font-size: 10.5px; padding: 1px 2px 3px 2px;")
        auto_layout.addWidget(self._visibility_hint)

        self._btn_auto_cancel = _action_button("Cancel Inference", icon=get_icon(ICON_CLOSE))
        self._btn_auto_cancel.clicked.connect(self.auto_mask_cancel_clicked)
        auto_layout.addWidget(self._btn_auto_cancel)

        self._btn_more = _action_button("More Options ▾")
        self._btn_more.setCheckable(True)
        self._btn_more.toggled.connect(self._set_more_options_visible)
        auto_layout.addWidget(self._btn_more)

        self._more_options = QWidget()
        more_layout = QVBoxLayout(self._more_options)
        more_layout.setContentsMargins(0, 0, 0, 0)
        more_layout.setSpacing(4)
        self._btn_mark_skipped = _action_button("Skip This Frame")
        self._btn_mark_skipped.clicked.connect(self.auto_mask_mark_skipped_clicked)
        more_layout.addWidget(self._btn_mark_skipped)
        self._btn_clear = _action_button("Clear Annotations", icon=get_icon(ICON_CLOSE))
        self._btn_clear.clicked.connect(self.clear_clicked)
        more_layout.addWidget(self._btn_clear)
        self._more_options.setVisible(False)
        auto_layout.addWidget(self._more_options)
        g_act.content_layout.addWidget(self._auto_tools)
        layout.addWidget(g_act)

        g_roi = PropGroup("ROI")
        self._btn_roi = _action_button("Set ROI", icon=get_icon(ICON_CROP))
        self._btn_roi.clicked.connect(self.draw_roi_clicked)
        g_roi.content_layout.addWidget(self._btn_roi)
        self._roi_x = PropInput("—", mono=True)
        self._roi_x.setReadOnly(True)
        g_roi.add_row("X (col0)", self._roi_x)
        self._roi_y = PropInput("—", mono=True)
        self._roi_y.setReadOnly(True)
        g_roi.add_row("Y (row0)", self._roi_y)
        self._roi_w = PropInput("—", mono=True)
        self._roi_w.setReadOnly(True)
        g_roi.add_row("Width", self._roi_w)
        self._roi_h = PropInput("—", mono=True)
        self._roi_h.setReadOnly(True)
        g_roi.add_row("Height", self._roi_h)
        layout.addWidget(g_roi)

        g_mask = PropGroup("Body Mask")
        self._mask_status = PropInput("Not set", mono=True)
        self._mask_status.setReadOnly(True)
        g_mask.add_row("Status", self._mask_status)
        self._auto_mask_status = PropInput("Unset", mono=True)
        self._auto_mask_status.setReadOnly(True)
        g_mask.add_row("Auto", self._auto_mask_status)

        dilate_row = QWidget()
        dr_layout = QHBoxLayout(dilate_row)
        dr_layout.setContentsMargins(0, 3, 0, 3)
        dr_layout.setSpacing(8)
        lbl = QLabel("Margin (cells)")
        lbl.setFixedWidth(80)
        self._style_label(lbl, "font-size: 11.5px;")
        dr_layout.addWidget(lbl)

        self._dilate_spin = QDoubleSpinBox()
        self._dilate_spin.setRange(0, 20)
        self._dilate_spin.setValue(3.0)
        self._dilate_spin.setSingleStep(0.5)
        self._dilate_spin.setFixedHeight(24)
        self._style_spin_box(self._dilate_spin)
        self._dilate_spin.valueChanged.connect(self.dilate_changed)
        dr_layout.addWidget(self._dilate_spin)
        self._dilate_effective = QLabel("—")
        self._style_label(self._dilate_effective, "font-size: 10.5px;")
        dr_layout.addWidget(self._dilate_effective)
        g_mask.content_layout.addWidget(dilate_row)
        layout.addWidget(g_mask)

        self._btn_tuning = _action_button("Advanced Compute Settings ▾")
        self._btn_tuning.setCheckable(True)
        layout.addWidget(self._btn_tuning)
        g_tune = PropGroup("Compute Settings")
        self._g_tune = g_tune
        self._btn_tuning.toggled.connect(self._set_tuning_visible)
        hint = QLabel(
            "The highpass subtracts a Gaussian average of width σ to remove slow drift. "
            "Choose σ larger than the longest wavelength of interest; 0 disables it."
        )
        hint.setWordWrap(True)
        self._style_label(hint, "font-size: 11px; padding: 0 0 4px 0;")
        g_tune.content_layout.addWidget(hint)

        hp_row = QWidget()
        hp_layout = QHBoxLayout(hp_row)
        hp_layout.setContentsMargins(0, 3, 0, 3)
        hp_layout.setSpacing(8)
        hp_lbl = QLabel("Highpass σ (px)")
        hp_lbl.setFixedWidth(110)
        self._style_label(hp_lbl, "font-size: 11.5px;")
        hp_layout.addWidget(hp_lbl)

        self._hp_slider = QSlider(Qt.Orientation.Horizontal)
        self._hp_slider.setRange(0, 1000)
        self._hp_slider.setSingleStep(10)
        self._hp_slider.setPageStep(50)
        self._hp_slider.setValue(0)
        hp_layout.addWidget(self._hp_slider, 1)

        self._hp_spin = QSpinBox()
        self._hp_spin.setRange(0, 2000)
        self._hp_spin.setSingleStep(10)
        self._hp_spin.setFixedWidth(64)
        self._hp_spin.setFixedHeight(24)
        self._style_spin_box(self._hp_spin)
        hp_layout.addWidget(self._hp_spin)

        self._hp_syncing = False
        self._hp_slider.valueChanged.connect(self._on_hp_slider)
        self._hp_spin.valueChanged.connect(self._on_hp_spin)
        g_tune.content_layout.addWidget(hp_row)

        # Taper alpha: 0 selects the Moisan periodic decomposition, >0 a cosine taper.
        self._taper_alpha_spin = QDoubleSpinBox()
        self._taper_alpha_spin.setRange(0.0, 0.5)
        self._taper_alpha_spin.setSingleStep(0.01)
        self._taper_alpha_spin.setDecimals(3)
        self._taper_alpha_spin.setFixedHeight(24)
        self._taper_alpha_spin.setToolTip(
            "0 = Moisan periodic boundary (preserves edges)\n"
            ">0 = cosine taper (zeros edges; 0.08 typical)"
        )
        self._style_spin_box(self._taper_alpha_spin)
        self._taper_alpha_spin.valueChanged.connect(
            lambda v: self.taper_alpha_changed.emit(float(v))
        )
        g_tune.add_row("Taper α", self._taper_alpha_spin)

        self._edge_nan_spin = QDoubleSpinBox()
        self._edge_nan_spin.setRange(0.0, 50.0)
        self._edge_nan_spin.setSingleStep(0.5)
        self._edge_nan_spin.setDecimals(1)
        self._edge_nan_spin.setValue(3.0)
        self._edge_nan_spin.setFixedHeight(24)
        self._edge_nan_spin.setToolTip(
            "Width of the margin along the ROI edge that is left out of the result"
        )
        self._style_spin_box(self._edge_nan_spin)
        self._edge_nan_spin.valueChanged.connect(lambda v: self.edge_nan_changed.emit(float(v)))
        g_tune.add_row("Edge NaN (mm)", self._edge_nan_spin)

        self._small_hole_spin = QDoubleSpinBox()
        self._small_hole_spin.setRange(0.0, 2.0)
        self._small_hole_spin.setSingleStep(0.1)
        self._small_hole_spin.setDecimals(1)
        self._small_hole_spin.setValue(1.0)
        self._small_hole_spin.setFixedHeight(24)
        self._small_hole_spin.setToolTip(
            "Fill enclosed gaps in the height map up to this radius; 0 disables.\n"
            "The limit of 2 mm keeps body masks open."
        )
        self._style_spin_box(self._small_hole_spin)
        self._small_hole_spin.valueChanged.connect(
            lambda v: self.small_hole_fill_changed.emit(float(v))
        )
        g_tune.add_row("Hole fill (mm)", self._small_hole_spin)

        layout.addWidget(g_tune)
        g_tune.setVisible(False)

        g2 = PropGroup("Actions")
        self._btn_ref = _action_button("Set as Reference", icon=get_icon(ICON_STAR))
        self._btn_ref.clicked.connect(self.set_ref_clicked)
        g2.content_layout.addWidget(self._btn_ref)
        self._btn_compute = _action_button("Compute This Frame", icon=get_icon(ICON_RUN))
        self._btn_compute.clicked.connect(self.compute_frame_clicked)
        g2.content_layout.addWidget(self._btn_compute)
        layout.addWidget(g2)

        layout.addStretch()
        scroll.setWidget(content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._mask_mode = "manual"
        self._auto_annotation_mode = "box"
        self._auto_workflow: dict = {"status": "idle"}
        tokens.on_theme_changed(self._apply_mask_mode_style)
        tokens.on_theme_changed(self._apply_annotation_mode_style)
        self._apply_mask_mode_style()
        self._apply_annotation_mode_style()
        self._refresh_annotation_controls()

    def _on_hp_slider(self, v: int) -> None:
        if self._hp_syncing:
            return
        self._hp_syncing = True
        self._hp_spin.setValue(v)
        self._hp_syncing = False
        self.highpass_sigma_changed.emit(float(v))

    def _on_hp_spin(self, v: int) -> None:
        if self._hp_syncing:
            return
        self._hp_syncing = True
        clamped = min(max(v, 0), self._hp_slider.maximum())
        self._hp_slider.setValue(clamped)
        self._hp_syncing = False
        self.highpass_sigma_changed.emit(float(v))

    def set_highpass_sigma(self, v: float) -> None:
        self._hp_syncing = True
        self._hp_spin.setValue(int(round(v)))
        self._hp_slider.setValue(min(max(int(round(v)), 0), self._hp_slider.maximum()))
        self._hp_syncing = False

    def set_taper_alpha(self, v: float) -> None:
        self._taper_alpha_spin.blockSignals(True)
        self._taper_alpha_spin.setValue(float(v))
        self._taper_alpha_spin.blockSignals(False)

    def set_edge_nan_mm(self, v: float) -> None:
        self._edge_nan_spin.blockSignals(True)
        self._edge_nan_spin.setValue(float(v))
        self._edge_nan_spin.blockSignals(False)

    def set_small_hole_fill_radius(self, v: float) -> None:
        self._small_hole_spin.blockSignals(True)
        self._small_hole_spin.setValue(float(v))
        self._small_hole_spin.blockSignals(False)

    def set_frame_info(self, name: str, size: str, index: int, total: int) -> None:
        self._name_input.setText(name)
        self._size_input.setText(size)
        self._index_input.setText(f"{index + 1} / {total}")

    def set_reference_info(self, name: str, size: str, kind: str) -> None:
        self._name_input.setText(name)
        self._size_input.setText(size)
        self._index_input.setText(f"Imported / {kind}")

    def set_reference_preview(self, enabled: bool) -> None:
        """Disable frame-modifying actions while a read-only reference is shown."""
        for widget in (
            self._btn_roi,
            self._btn_mask,
            self._btn_trace_edge,
            self._btn_cancel_drawing,
            self._btn_auto_mask,
            self._btn_auto_review,
            self._btn_auto_confirm,
            self._btn_mark_partial,
            self._btn_mark_absent,
            self._btn_mark_skipped,
            self._btn_redraw_mask,
            self._btn_auto_infer,
            self._btn_auto_accept,
            self._btn_auto_cancel,
            self._btn_clear,
            self._btn_compute,
        ):
            widget.setEnabled(not enabled)
        self._btn_ref.setEnabled(True)

    def set_roi(self, x: int, y: int, w: int, h: int) -> None:
        self._roi_x.setText(str(x))
        self._roi_y.setText(str(y))
        self._roi_w.setText(str(w))
        self._roi_h.setText(str(h))

    def set_mask_status(self, status: str) -> None:
        self._mask_status.setText(status)

    def set_dilate_effective_px(self, pixels: int) -> None:
        self._dilate_effective.setText(f"≈ {max(0, int(pixels))} px")

    def set_auto_mask_status(self, status: str) -> None:
        self._auto_mask_status.setText(status)

    def set_mask_mode(self, mode: str, *, emit: bool = False) -> None:
        if mode not in {"manual", "auto"}:
            raise ValueError(f"unsupported mask mode: {mode}")
        auto = mode == "auto"
        self._mask_mode = mode
        self._btn_manual_mode.setChecked(not auto)
        self._btn_auto_mode.setChecked(auto)
        self._apply_mask_mode_style()
        self._refresh_annotation_controls()
        if emit:
            self.mask_mode_changed.emit(mode)

    def set_auto_mask_workflow(self, workflow: dict) -> None:
        """Update the step card and buttons from an Auto Mask workflow state dict."""
        self._auto_workflow = dict(workflow)
        status = str(workflow.get("status", "idle"))
        states = workflow.get("frames", {}) or {}
        unresolved = sum(
            1
            for state in states.values()
            if isinstance(state, dict)
            and state.get("suggested", state.get("display_state") == "suggested")
            and not bool(state.get("disabled"))
            and not bool(state.get("resolved"))
        )
        review = sum(
            1
            for state in states.values()
            if isinstance(state, dict)
            and not bool(state.get("disabled"))
            and state.get("display_state") in {"failed", "needs_review"}
        )
        review_intervals = int(workflow.get("review_interval_count", review))
        copy = {
            "idle": ("Step 1 of 5 · Ready", "Start Auto Mask to choose frames for annotation."),
            "preparing": ("Step 1 of 5 · Preparing", "Scanning the image sequence…"),
            "annotating": (
                "Step 2 of 5 · Add anchors",
                f"{unresolved} suggested frame{'s' if unresolved != 1 else ''} remaining. "
                "Draw the body, then confirm.",
            ),
            "ready_to_infer": (
                "Step 3 of 5 · Ready for SAM2",
                "The required anchors are complete.",
            ),
            "inferring": (
                "Step 3 of 5 · SAM2 running",
                "Propagating masks across visible intervals…",
            ),
            "review_required": (
                "Step 4 of 5 · Optional inspection",
                f"{review_intervals} flagged range{'s' if review_intervals != 1 else ''} remaining. "
                "Warnings do not require confirmation. Redraw only masks that look wrong, "
                "or accept the candidate now.",
            ),
            "reinferring": ("Step 4 of 5 · Updating", "Re-running the corrected local interval…"),
            "ready_to_accept": (
                "Step 5 of 5 · Ready to accept",
                "QA passed. Accept to make these masks available to FCD.",
            ),
            "accepted": (
                "Complete · Auto Mask active",
                "Masks are active. Cyan is raw SAM2; orange is the selected "
                "Edge/Box geometry plus margin actually used by FCD.",
            ),
            "cancelling": ("Stopping SAM2", "The completed candidate data will be kept."),
            "failed": (
                "Auto Mask needs attention",
                str(workflow.get("last_error") or "Fix the reported problem and try again."),
            ),
        }
        title, detail = copy.get(status, ("Auto Mask", status.replace("_", " ")))
        step_text, title_text = title.split(" · ", 1) if " · " in title else ("AUTO MASK", title)
        self._workflow_step.setText(step_text.upper())
        self._workflow_title.setText(title_text)
        self._workflow_detail.setText(detail)
        running = status in {"preparing", "inferring", "reinferring", "cancelling"}
        self._workflow_progress.setVisible(running)
        self._workflow_progress_row.setVisible(running)
        if status in {"preparing", "cancelling"}:
            self._workflow_progress.setRange(0, 0)
            self._workflow_progress_label.setText(
                "Stopping safely…" if status == "cancelling" else "Preparing input frames…"
            )
            self._workflow_progress_percent.setText("")
        elif running:
            self._workflow_progress.setRange(0, 100)
            if self._workflow_progress.value() >= 100:
                self._workflow_progress.setValue(0)
            if not self._workflow_progress_label.text():
                self._workflow_progress_label.setText("Starting SAM2 inference…")
            self._workflow_progress_percent.setText(f"{self._workflow_progress.value()}%")
        else:
            self._workflow_progress.setRange(0, 100)
            self._workflow_progress.setValue(0)
            self._workflow_progress_label.clear()
            self._workflow_progress_percent.clear()
        self._refresh_annotation_controls()

    def set_auto_mask_progress(self, percent: int, label: str) -> None:
        """Show inference progress, *percent* from 0 to 100, with *label*."""
        value = max(0, min(100, int(percent)))
        self._workflow_progress.setRange(0, 100)
        self._workflow_progress.setValue(value)
        self._workflow_progress.setVisible(True)
        self._workflow_progress_row.setVisible(True)
        self._workflow_progress_label.setText(str(label) or "SAM2 inference")
        self._workflow_progress_percent.setText(f"{value}%")

    def _apply_workflow_card_theme(self) -> None:
        self._workflow_card.setStyleSheet(f"""
            QFrame#autoMaskWorkflowCard {{
                background: {tokens.BG_TERTIARY};
                border: 1px solid {tokens.BORDER_SUBTLE};
                border-radius: 7px;
            }}
        """)
        self._workflow_step.setStyleSheet(
            f"background: {tokens.ACCENT_CLAY_BG}; color: {tokens.ACCENT_CLAY}; "
            "border-radius: 4px; padding: 1px 7px; font-size: 9.5px; "
            "font-weight: 700; letter-spacing: 0.04em;"
        )
        self._workflow_title.setStyleSheet(
            f"color: {tokens.TEXT_PRIMARY}; font-size: 12.5px; font-weight: 600;"
        )
        self._workflow_detail.setStyleSheet(f"color: {tokens.TEXT_SECONDARY}; font-size: 11px;")
        self._workflow_progress.setStyleSheet(f"""
            QProgressBar {{
                background: {tokens.BORDER_SUBTLE};
                border: none;
                border-radius: 3px;
            }}
            QProgressBar::chunk {{
                background: {tokens.ACCENT_CLAY};
                border-radius: 3px;
            }}
        """)
        self._workflow_progress_label.setStyleSheet(
            f"color: {tokens.TEXT_SECONDARY}; font-size: 10.5px;"
        )
        self._workflow_progress_percent.setStyleSheet(
            f"color: {tokens.TEXT_PRIMARY}; font-size: 10.5px; "
            f"font-family: {tokens.FONT_MONO}; font-weight: 600;"
        )

    def _set_more_options_visible(self, visible: bool) -> None:
        self._more_options.setVisible(bool(visible))
        self._btn_more.setText("More Options ▴" if visible else "More Options ▾")

    def _set_tuning_visible(self, visible: bool) -> None:
        self._g_tune.setVisible(bool(visible))
        self._btn_tuning.setText(
            "Advanced Compute Settings ▴" if visible else "Advanced Compute Settings ▾"
        )

    def _refresh_annotation_controls(self) -> None:
        auto = self._mask_mode == "auto"
        self._manual_tools.setVisible(not auto)
        self._auto_tools.setVisible(auto)
        if not auto:
            return

        status = str(self._auto_workflow.get("status", "idle"))
        running = status in {"preparing", "inferring", "reinferring", "cancelling"}
        annotating = status == "annotating"
        reviewing = status == "review_required"

        self._btn_auto_mask.setVisible(status in {"idle", "accepted", "failed"})
        self._btn_auto_mask.setText(
            "Start New Auto Mask Pass" if status == "accepted" else "Start Auto Mask"
        )
        self._btn_auto_confirm.setVisible(annotating)
        self._btn_auto_infer.setVisible(status == "ready_to_infer")
        self._btn_auto_accept.setVisible(status in {"review_required", "ready_to_accept"})
        self._annotation_tool_row.setVisible(annotating or reviewing)
        self._annotation_tool_hint.setVisible(annotating or reviewing)
        self._review_row.setVisible(annotating or reviewing)
        self._btn_auto_review.setVisible(reviewing)
        self._btn_redraw_mask.setText(
            "Redraw Mask" if status == "review_required" else "Draw / Redraw Mask"
        )
        self._visibility_row.setVisible(annotating or reviewing)
        self._visibility_hint.setVisible(annotating or reviewing)
        self._btn_auto_cancel.setVisible(running)
        self._btn_auto_cancel.setEnabled(status != "cancelling")
        self._btn_more.setVisible(not running)
        if running:
            self._more_options.setVisible(False)

    def set_auto_mask_annotation_mode(self, mode: str) -> None:
        if mode not in {"box", "edge"}:
            raise ValueError(f"unsupported Auto Mask annotation mode: {mode}")
        self._auto_annotation_mode = mode
        self._apply_annotation_mode_style()

    def auto_mask_annotation_mode(self) -> str:
        return self._auto_annotation_mode

    def _apply_annotation_mode_style(self) -> None:
        for button, active in (
            (self._btn_prompt_box, self._auto_annotation_mode == "box"),
            (self._btn_prompt_edge, self._auto_annotation_mode == "edge"),
        ):
            button.setChecked(active)
            if active:
                button.setStyleSheet(f"""
                    QPushButton {{
                        background: {tokens.ACCENT_CLAY};
                        color: #fff;
                        border: none;
                        border-radius: 5px;
                        padding: 4px 8px;
                        font-size: 11px;
                        font-weight: 600;
                        font-family: {tokens.FONT_UI};
                    }}
                """)
            else:
                button.setStyleSheet(f"""
                    QPushButton {{
                        background: {tokens.BG_TERTIARY};
                        color: {tokens.TEXT_PRIMARY};
                        border: 1px solid {tokens.BORDER_SUBTLE};
                        border-radius: 5px;
                        padding: 4px 8px;
                        font-size: 11px;
                        font-family: {tokens.FONT_UI};
                    }}
                """)

    def _apply_mask_mode_style(self) -> None:
        for button, active in (
            (self._btn_manual_mode, self._mask_mode == "manual"),
            (self._btn_auto_mode, self._mask_mode == "auto"),
        ):
            if active:
                button.setStyleSheet(f"""
                    QPushButton {{
                        background: {tokens.ACCENT_CLAY};
                        color: #fff;
                        border: none;
                        border-radius: 5px;
                        padding: 4px 14px;
                        font-size: 12px;
                        font-weight: 600;
                        font-family: {tokens.FONT_UI};
                    }}
                    QPushButton:hover {{
                        background: {tokens.ACCENT_CLAY_HOVER};
                    }}
                """)
            else:
                button.setStyleSheet(f"""
                    QPushButton {{
                        background: {tokens.BG_TERTIARY};
                        color: {tokens.TEXT_PRIMARY};
                        border: 1px solid {tokens.BORDER_SUBTLE};
                        border-radius: 5px;
                        padding: 4px 14px;
                        font-size: 12px;
                        font-family: {tokens.FONT_UI};
                    }}
                    QPushButton:hover {{
                        background: {tokens.BORDER_SUBTLE};
                    }}
                """)
