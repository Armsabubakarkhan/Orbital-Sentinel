"""Shared colours and style sheet: flat, calm, one font family from the system."""
BG = "#121a29"
PANEL = "#1b2536"
PANEL_HI = "#243149"
EDGE = "#2f3e5a"
TEXT = "#e4e9f2"
MUTED = "#8c9ab5"
BLUE = "#4a90d9"
GREEN = "#4caf78"
AMBER = "#e0a23a"
RED = "#d9534f"
FLOOR = "#1f2b42"

QSS = f"""
* {{ font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 3px; }}
QLabel#h {{ color: {MUTED}; font-size: 11px; font-weight: 600; }}
QLabel#brand {{ font-size: 15px; font-weight: 700; }}
QPushButton {{ background: {PANEL}; border: 1px solid {EDGE}; padding: 7px 12px; border-radius: 3px; }}
QPushButton:disabled {{ color: #566379; }}
QPushButton:checked {{ background: {PANEL_HI}; border-color: {AMBER}; }}
QPushButton#primary {{ background: {BLUE}; border-color: {BLUE}; color: #0b1220; font-weight: 600; }}
QPushButton#stop {{ background: {RED}; border-color: {RED}; color: #ffffff; font-weight: 600; }}
QPlainTextEdit {{ background: #0f1624; border: 1px solid {EDGE}; font-family: Consolas,'DejaVu Sans Mono',monospace; font-size: 12px; }}
QProgressBar {{ background: #0f1624; border: 1px solid {EDGE}; border-radius: 2px; height: 8px; text-align: center; }}
QProgressBar::chunk {{ background: {BLUE}; }}
QSpinBox, QDoubleSpinBox {{ background: #0f1624; border: 1px solid {EDGE}; padding: 3px 6px; border-radius: 3px; }}
QCheckBox {{ spacing: 6px; }}
"""
