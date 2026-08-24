APP_STYLESHEET = """
QWidget {
    background: #17191d;
    color: #e7e9ee;
    font-family: Inter, "Segoe UI", sans-serif;
    font-size: 13px;
}
QMainWindow, QDialog { background: #121418; }
QToolBar {
    background: #1d2025;
    border: 0;
    border-bottom: 1px solid #30343b;
    spacing: 6px;
    padding: 6px 10px;
}
QPushButton, QToolButton {
    background: #292d34;
    border: 1px solid #3b4049;
    border-radius: 5px;
    padding: 7px 11px;
}
QPushButton:hover, QToolButton:hover { background: #343942; }
QPushButton:pressed, QToolButton:pressed { background: #202329; }
QPushButton#primaryButton {
    background: #d98b16;
    border-color: #ed9f2e;
    color: #111318;
    font-weight: 600;
}
QToolButton#exportButton {
    background: #20c6d6;
    border-color: #45d8e5;
    color: #0d171a;
    font-weight: 700;
}
QToolButton#exportButton:hover { background: #43d5e1; }
QPushButton#dangerButton { color: #ff8b8b; }
QListWidget, QTreeWidget, QTableWidget, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #1d2025;
    border: 1px solid #343943;
    border-radius: 4px;
    selection-background-color: #354052;
    padding: 4px;
}
QListWidget::item { padding: 7px 5px; }
QListWidget::item:selected { background: #354052; }
QHeaderView::section {
    background: #24272d;
    border: 0;
    border-bottom: 1px solid #3a3e46;
    padding: 6px;
}
QGroupBox {
    border: 1px solid #30343b;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
QStatusBar { background: #1d2025; border-top: 1px solid #30343b; }
QScrollBar { background: #191b20; }
QScrollBar::handle { background: #414650; border-radius: 4px; min-width: 24px; }
QSlider::groove:horizontal { height: 4px; background: #363b44; }
QSlider::handle:horizontal { width: 13px; margin: -5px 0; border-radius: 6px; background: #42c8d4; }
QLabel#videoSurface { background: #090a0c; border: 1px solid #2e3239; }
QLabel#muted { color: #8f96a3; }
"""
