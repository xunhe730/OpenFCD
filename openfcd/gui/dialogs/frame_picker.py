"""Checkbox dialog for choosing the frames of a new scene."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from openfcd.gui import tokens


class FramePickerDialog(QDialog):
    """Choose frames one by one or by inversion, stride or index range."""

    def __init__(
        self,
        parent=None,
        frames: list[Path] | list[str] | None = None,
        preselected: list[int] | None = None,
        disabled: list[int] | set[int] | None = None,
    ) -> None:
        super().__init__(parent)
        self._frames = [str(f) if isinstance(f, Path) else f for f in (frames or [])]
        self._disabled = set(int(i) for i in (disabled or []))
        # Disabled frames are never selectable, even if preselected.
        self._preselected = {i for i in (preselected or []) if i not in self._disabled}
        self.setWindowTitle("Select Frames")
        self.setMinimumSize(480, 400)
        self._setup_ui()
        self._update_count()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        bar = QHBoxLayout()
        for label, slot in [
            ("All", self._select_all),
            ("None", self._clear_all),
            ("Invert", self._invert),
            ("Stride…", self._stride),
            ("Range…", self._range_select),
        ]:
            btn = QPushButton(label)
            btn.setFixedHeight(26)
            btn.clicked.connect(slot)
            bar.addWidget(btn)
        bar.addStretch()
        layout.addLayout(bar)

        self._list = QListWidget()
        for i, name in enumerate(self._frames):
            is_disabled = i in self._disabled
            label = f"{i:4d}  {Path(name).name}"
            if is_disabled:
                label += "  [disabled]"
            item = QListWidgetItem(label)
            item.setCheckState(
                Qt.CheckState.Checked if i in self._preselected else Qt.CheckState.Unchecked
            )
            item.setData(Qt.ItemDataRole.UserRole, i)
            if is_disabled:
                # Clear the user-checkable flag so the row cannot be toggled on.
                item.setFlags(
                    item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsSelectable
                )
                item.setForeground(QColor(tokens.TEXT_MUTED))
            self._list.addItem(item)
        self._list.itemChanged.connect(lambda _: self._update_count())
        layout.addWidget(self._list)

        self._count_lbl = QLabel()
        layout.addWidget(self._count_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("OK")
        ok.setStyleSheet(
            f"background:{tokens.ACCENT_CLAY};color:#fff;border-radius:4px;"
            f"padding:5px 16px;font-weight:600;"
        )
        ok.clicked.connect(self.accept)
        btn_row.addWidget(cancel)
        btn_row.addWidget(ok)
        layout.addLayout(btn_row)

    def _update_count(self) -> None:
        n = len(self.selected_indices())
        self._count_lbl.setText(f"{n} / {self._list.count()} selected")

    def _set_state(self, i: int, state: Qt.CheckState) -> None:
        """Set the check state of row *i*; disabled rows stay unchecked."""
        if i in self._disabled:
            self._list.item(i).setCheckState(Qt.CheckState.Unchecked)
            return
        self._list.item(i).setCheckState(state)

    def _bulk_set_states(self, state_for_index) -> None:
        """Set every row to ``state_for_index(row)`` with one recount and repaint."""
        self._list.blockSignals(True)
        self._list.setUpdatesEnabled(False)
        try:
            for i in range(self._list.count()):
                self._set_state(i, state_for_index(i))
        finally:
            self._list.setUpdatesEnabled(True)
            self._list.blockSignals(False)
        self._update_count()

    def _select_all(self) -> None:
        self._bulk_set_states(lambda _i: Qt.CheckState.Checked)

    def _clear_all(self) -> None:
        self._bulk_set_states(lambda _i: Qt.CheckState.Unchecked)

    def _invert(self) -> None:
        current_states = [self._list.item(i).checkState() for i in range(self._list.count())]

        def inverted(i: int) -> Qt.CheckState:
            return (
                Qt.CheckState.Unchecked
                if current_states[i] == Qt.CheckState.Checked
                else Qt.CheckState.Checked
            )

        self._bulk_set_states(inverted)

    def _stride(self) -> None:
        from PyQt6.QtWidgets import QInputDialog

        n, ok = QInputDialog.getInt(self, "Stride", "Select every N-th frame:", 5, 1, 9999)
        if not ok:
            return
        self._bulk_set_states(
            lambda i: Qt.CheckState.Checked if i % n == 0 else Qt.CheckState.Unchecked
        )

    def _range_select(self) -> None:
        from PyQt6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(self, "Range", "Enter range (e.g. 0-99 or 10-50):")
        if not ok or not text.strip():
            return
        try:
            parts = text.strip().split("-")
            lo, hi = int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return
        self._bulk_set_states(
            lambda i: Qt.CheckState.Checked if lo <= i <= hi else Qt.CheckState.Unchecked
        )

    def selected_indices(self) -> list[int]:
        """Return the indices of checked, enabled frames."""
        return [
            self._list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self._list.count())
            if self._list.item(i).checkState() == Qt.CheckState.Checked and i not in self._disabled
        ]
