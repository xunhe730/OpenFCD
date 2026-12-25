"""GUI application entry point."""

from __future__ import annotations

import sys
import threading
import traceback


def _report_exception(exc_type, exc, tb) -> None:
    """Report an unexpected error and keep the application running.

    PyQt aborts the process on an uncaught exception unless ``sys.excepthook``
    is replaced, which would lose unsaved work.
    """
    traceback.print_exception(exc_type, exc, tb)
    if issubclass(exc_type, KeyboardInterrupt):
        return
    from PyQt6.QtWidgets import QApplication, QMessageBox

    # Dialogs may only be opened on the GUI thread.
    if QApplication.instance() is None or threading.current_thread() is not threading.main_thread():
        return
    QMessageBox.critical(
        QApplication.activeWindow(),
        "Unexpected Error",
        f"{exc_type.__name__}: {exc}\n\nThe last action was not completed.",
    )


def main() -> None:
    """Show the main window and run the Qt event loop until exit."""
    try:
        from PyQt6.QtWidgets import QApplication
    except ModuleNotFoundError:
        sys.exit("PyQt6 is not installed. Run: pip install 'openfcd[gui]'")

    from openfcd.gui.icons import get_app_icon
    from openfcd.gui.mainwindow import MainWindow

    sys.excepthook = _report_exception
    app = QApplication(sys.argv)
    if sys.platform == "win32":
        app.setStyle("Fusion")  # the native style draws styled check boxes and arrows incompletely
    app.setApplicationName("OpenFCD")
    app.setWindowIcon(get_app_icon())
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
