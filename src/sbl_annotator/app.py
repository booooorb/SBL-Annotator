from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .ui.main_window import MainWindow
from .ui.theme import APP_STYLESHEET


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("SBL Annotator")
    application.setOrganizationName("Independent SBL-compatible tools")
    application.setStyle("Fusion")
    application.setStyleSheet(APP_STYLESHEET)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())

