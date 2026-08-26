APP_STYLESHEET = """
QWidget {
    background: #181b20;
    color: #f0f2f6;
    font-family: Inter, "Segoe UI", sans-serif;
    font-size: 13px;
}
QMainWindow, QDialog { background: #121418; }
QToolBar {
    background: #20242a;
    border: 0;
    border-bottom: 1px solid #30343b;
    spacing: 6px;
    padding: 6px 10px;
}
QPushButton, QToolButton {
    background: #30353d;
    border: 1px solid #4b525e;
    border-radius: 5px;
    padding: 7px 11px;
}
QPushButton:hover, QToolButton:hover { background: #3b414b; border-color: #616a78; }
QPushButton:pressed, QToolButton:pressed { background: #24282f; }
QPushButton:disabled, QToolButton:disabled {
    background: #22262c;
    border-color: #343a43;
    color: #707987;
}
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
QPushButton#dangerButton {
    background: #38272b;
    border-color: #684047;
    color: #ff9a9a;
}
QPushButton#dangerButton:hover { background: #493036; border-color: #89515a; }
QPushButton#dangerButton:disabled {
    background: #262427;
    border-color: #3c3438;
    color: #816c72;
}
QListWidget, QTreeWidget, QTableWidget, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #20242a;
    border: 1px solid #444b56;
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
QScrollBar::handle { background: #555d69; border-radius: 4px; min-width: 28px; }
QSlider::groove:horizontal { height: 6px; background: #3d444f; border-radius: 3px; }
QSlider::handle:horizontal { width: 15px; margin: -6px 0; border-radius: 7px; background: #43d0dc; }
QLabel#videoSurface { background: #090a0c; border: 1px solid #3c424c; }
QLabel#muted { color: #aab1bd; }
"""
