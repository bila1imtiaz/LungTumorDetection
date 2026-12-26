"""Custom widgets: the X-ray viewer and the severity gauge."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView, QWidget

from . import engine, theme


def to_pixmap(img: np.ndarray) -> QPixmap:
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        q = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        q = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(q.copy())


def outline_path(points: np.ndarray) -> QPainterPath:
    path = QPainterPath(QPointF(*map(float, points[0])))
    for p in points[1:]:
        path.lineTo(QPointF(*map(float, p)))
    path.closeSubpath()
    return path


class Viewer(QGraphicsView):
    marked = Signal(float, float, float)          # x, y, radius (0 = plain click)
    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor(theme.VIEW))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        self.setAcceptDrops(True)
        self._pix = self.scene().addPixmap(QPixmap())
        self._pix.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._overlays: list = []
        self._marking, self._start, self._circle, self._fitted = False, None, None, True

    # -- content
    def set_image(self, img: np.ndarray, refit: bool = True):
        self._pix.setPixmap(to_pixmap(img))
        self.scene().setSceneRect(self._pix.boundingRect())
        if refit:
            self.fit()

    def clear_overlays(self):
        for o in self._overlays:
            self.scene().removeItem(o)
        self._overlays.clear()

    def add_outline(self, path: QPainterPath, colour: str, width: float = 2, dashed: bool = False, fill: bool = False):
        item = QGraphicsPathItem(path)
        pen = QPen(QColor(colour), width)
        pen.setCosmetic(True)
        if dashed:
            pen.setDashPattern([4, 3])
        item.setPen(pen)
        if fill:
            c = QColor(colour)
            c.setAlpha(46)
            item.setBrush(c)
        self.scene().addItem(item)
        self._overlays.append(item)

    # -- view
    def fit(self):
        self._fitted = True
        self.fitInView(self._pix, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fitted:
            self.fit()

    def zoom(self, factor: float):
        scale = self.transform().m11() * factor
        if 0.05 < scale < 20:
            self._fitted = False
            self.scale(factor, factor)

    def wheelEvent(self, e):
        self.zoom(1.0015 ** e.angleDelta().y())

    # -- marking a tumour by hand
    def set_marking(self, on: bool):
        self._marking = on
        self.setDragMode(QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, e):
        if self._marking and e.button() == Qt.MouseButton.LeftButton:
            p = self.mapToScene(e.position().toPoint())
            if self.sceneRect().contains(p):
                self._start = p
                self._circle = QGraphicsEllipseItem()
                pen = QPen(QColor(theme.TEXT), 1.5, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                self._circle.setPen(pen)
                self.scene().addItem(self._circle)
            return
        super().mousePressEvent(e)

    def _radius(self, e) -> float:
        d = self.mapToScene(e.position().toPoint()) - self._start
        return math.hypot(d.x(), d.y())

    def mouseMoveEvent(self, e):
        if self._start is not None:
            r = self._radius(e)
            self._circle.setRect(QRectF(self._start.x() - r, self._start.y() - r, 2 * r, 2 * r))
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._start is not None:
            r, p = self._radius(e), self._start
            self.scene().removeItem(self._circle)
            self._start = self._circle = None
            self.marked.emit(p.x(), p.y(), r)
            return
        super().mouseReleaseEvent(e)

    # -- drag and drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        self.dropped.emit(e.mimeData().urls()[0].toLocalFile())


class Gauge(QWidget):
    """Initial | Moderate | Severe scale with a marker at the measured ratio."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(58)
        self.ratio = 0.0

    def set_ratio(self, ratio: float):
        self.ratio = ratio
        self.setAccessibleName(f"Severity scale, {ratio:.2f} percent")
        self.update()

    def _position(self) -> float:
        """0..1 along the bar; each category gets one third."""
        a, b, r = engine.MODERATE_FROM, engine.SEVERE_FROM, self.ratio
        if r < a:
            t = r / a
        elif r < b:
            t = 1 + (r - a) / (b - a)
        else:
            t = 2 + min((r - b) / (20 - b), 1)
        return t / 3

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, gap, y, h = self.width() - 12, 3, 14, 10
        seg = (w - 2 * gap) / 3
        current = engine.severity_of(self.ratio)
        font = QFont("Segoe UI")
        font.setPixelSize(12)
        p.setFont(font)
        for i, name in enumerate(("Initial", "Moderate", "Severe")):
            c = QColor(theme.SEVERITY[name])
            if name != current:
                c.setAlpha(80)
            r = QRectF(6 + i * (seg + gap), y, seg, h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(theme.TEXT if name == current else theme.MUTED))
            p.drawText(QRectF(r.x(), y + h + 6, seg, 18), Qt.AlignmentFlag.AlignHCenter, name)
        p.setPen(QColor(theme.MUTED))
        for i, v in enumerate((engine.MODERATE_FROM, engine.SEVERE_FROM), 1):
            p.drawText(QRectF(6 + i * (seg + gap) - 30, y + h + 6, 57, 18), Qt.AlignmentFlag.AlignHCenter, f"{v:g}%")
        if self.ratio > 0:
            x = 6 + self._position() * w
            tri = QPainterPath(QPointF(x, y + 1))
            tri.lineTo(x - 6, y - 9)
            tri.lineTo(x + 6, y - 9)
            tri.closeSubpath()
            p.fillPath(tri, QColor(theme.TEXT))
