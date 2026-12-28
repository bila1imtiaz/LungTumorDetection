"""Colours and the Qt style sheet."""
from pathlib import Path

CHECK = (Path(__file__).parent / "assets" / "check.png").as_posix()
BG, PANEL, RAISED, LINE = "#17191C", "#1F2226", "#2A2E33", "#363B41"
VIEW = "#0B0C0D"
TEXT, MUTED = "#ECEAE5", "#A3A6AA"
LUNG, EXPERT, IDLE, RULER = "#5EC4D6", "#F4F1EA", "#D0D2D4", "#F2E27A"
SEVERITY = {"None": "#A3A6AA", "Initial": "#6CC08B", "Moderate": "#F2AA3C", "Severe": "#EE6A55"}

QSS = f"""
* {{ font-family: 'Segoe UI'; font-size: 13px; color: {TEXT}; }}
QMainWindow, #root {{ background: {BG}; }}
#header {{ background: {BG}; border-bottom: 1px solid {LINE}; }}
#brand {{ font-size: 18px; font-weight: 600; }}
#file, #muted {{ color: {MUTED}; }}
#side {{ background: {PANEL}; border-left: 1px solid {LINE}; }}
#sideBody {{ background: {PANEL}; }}
#h2 {{ font-size: 14px; font-weight: 600; }}
#severity {{ font-size: 34px; font-weight: 600; }}
#big {{ font-size: 20px; font-weight: 600; }}
#warn {{ background: #3A3020; border-radius: 6px; padding: 8px 10px; }}
#emptyTitle {{ font-size: 26px; font-weight: 600; }}
#bar {{ background: {BG}; border-top: 1px solid {LINE}; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ background: #343940; }}
QPushButton:pressed {{ background: #24282C; }}
QPushButton:focus {{ border-color: {LUNG}; }}
QPushButton:disabled {{ color: #6B6F74; background: {PANEL}; }}
QPushButton:checked {{ background: #24444C; border-color: {LUNG}; }}
QPushButton#primary {{ background: {TEXT}; color: #17191C; border-color: {TEXT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: #FFFFFF; }}
QPushButton#primary:disabled {{ background: {RAISED}; color: #6B6F74; border-color: {LINE}; }}
QPushButton#tab {{ background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0; padding: 8px 4px; color: {MUTED}; }}
QPushButton#tab:hover {{ color: {TEXT}; }}
QPushButton#tab:checked {{ color: {TEXT}; border-bottom-color: {TEXT}; font-weight: 600; }}
QPushButton#sample {{ background: {PANEL}; padding: 0; text-align: left; }}
QPushButton#sample:hover, QPushButton#sample:focus {{ border-color: {LUNG}; }}
QPushButton#remove {{ background: transparent; border: none; color: {MUTED}; padding: 4px 6px; }}
QPushButton#remove:hover {{ color: {TEXT}; }}
#list {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
#listBody {{ background: {PANEL}; }}
QPushButton#study {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 0; text-align: left; }}
QPushButton#study:hover {{ background: {RAISED}; }}
QPushButton#study:focus {{ border-color: {LINE}; }}
QPushButton#study:checked {{ background: {RAISED}; border-color: {LUNG}; }}
QPushButton#tool {{ background: transparent; border: 1px solid transparent; padding: 5px 8px; color: {MUTED}; }}
QPushButton#tool:hover {{ color: {TEXT}; background: {RAISED}; }}
QPushButton#tool:checked {{ color: {TEXT}; background: #24444C; border-color: {LUNG}; }}
QPushButton#tool:disabled {{ color: #6B6F74; }}
QLineEdit, QPlainTextEdit {{ background: {BG}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 8px; selection-background-color: #24444C; }}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {LUNG}; }}
QDialog {{ background: {PANEL}; }}
#cellHead {{ color: {MUTED}; border-bottom: 1px solid {LINE}; padding: 6px 0; }}
#cell {{ border-bottom: 1px solid {LINE}; padding: 6px 0; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #6B6F74; border-radius: 4px; background: {BG}; }}
QCheckBox::indicator:hover, QCheckBox::indicator:focus {{ border-color: {LUNG}; }}
QCheckBox::indicator:checked {{ background: {LUNG}; border-color: {LUNG}; image: url("{CHECK}"); }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: #454A50; border-radius: 4px; min-height: 30px; margin: 1px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
QMessageBox {{ background: {PANEL}; }}
"""
