"""Custom widgets: the X-ray viewer and the severity gauge."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsPathItem, QGraphicsPixmapItem,
                               QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView, QLabel, QPushButton, QWidget)

from . import engine, theme


def to_pixmap(img: np.ndarray) -> QPixmap:
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 3 and img.shape[2] == 4:
        q = QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    elif img.ndim == 2:
        q = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        q = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(q.copy())


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def button(text: str, slot=None, name: str = "", checkable: bool = False, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCheckable(checkable)
    b.setToolTip(tip)
    if slot:
        (b.toggled if checkable else b.clicked).connect(slot)
    return b


def clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()


def outline_path(points: np.ndarray) -> QPainterPath:
    path = QPainterPath(QPointF(*map(float, points[0])))
    for p in points[1:]:
        path.lineTo(QPointF(*map(float, p)))
    path.closeSubpath()
    return path


class Viewer(QGraphicsView):
    """The X-ray with its overlays. The left mouse button does what the current tool says."""
    marked = Signal(float, float, float)          # x, y, radius (0 = plain click)
    dropped = Signal(list)
    adjusted = Signal(float, float)               # mouse movement while the brightness tool is on
    CURSORS = {"move": Qt.CursorShape.ArrowCursor, "mark": Qt.CursorShape.CrossCursor,
               "ruler": Qt.CursorShape.CrossCursor, "light": Qt.CursorShape.SizeAllCursor}

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor(theme.VIEW))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)      # the corner text stays put
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAcceptDrops(True)
        self._pix = self.scene().addPixmap(QPixmap())
        self._pix.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._overlays: list = []
        self._rulers: list = []
        self._start = self._item = self._last = None
        self._fitted = True
        self.mm_per_px: tuple[float, float] | None = None
        self.notes = ("", "")                     # top left, bottom left
        self.set_tool("move")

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

    def _pen(self, colour: str, width: float) -> QPen:
        pen = QPen(QColor(colour), width)
        pen.setCosmetic(True)
        return pen

    def add_outline(self, path: QPainterPath, colour: str, width: float = 2, dashed: bool = False, fill: bool = False):
        item = QGraphicsPathItem(path)
        pen = self._pen(colour, width)
        if dashed:
            pen.setDashPattern([4, 3])
        item.setPen(pen)
        if fill:
            c = QColor(colour)
            c.setAlpha(46)
            item.setBrush(c)
        self.scene().addItem(item)
        self._overlays.append(item)

    def add_heat(self, rgba: np.ndarray):
        item = QGraphicsPixmapItem(to_pixmap(rgba))
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        item.setScale(self._pix.boundingRect().width() / rgba.shape[1])
        self.scene().addItem(item)
        self._overlays.append(item)

    def _text(self, text: str, x: float, y: float, colour: str) -> QGraphicsSimpleTextItem:
        t = QGraphicsSimpleTextItem(text)
        font = QFont("Segoe UI")
        font.setPixelSize(14)
        font.setWeight(QFont.Weight.DemiBold)
        t.setFont(font)
        t.setBrush(QColor(colour))
        t.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        t.setPos(x, y)
        t.setZValue(5)
        self.scene().addItem(t)
        return t

    def add_tag(self, text: str, x: float, y: float, colour: str):
        t = self._text(text, x, y, colour)
        t.setTransform(QTransform.fromTranslate(6, -10))      # screen pixels, whatever the zoom
        self._overlays.append(t)

    def clear_rulers(self):
        for o in self._rulers:
            self.scene().removeItem(o)
        self._rulers.clear()

    def drawForeground(self, p, rect):
        p.save()
        p.resetTransform()
        font = QFont("Segoe UI")
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(QColor(theme.IDLE))
        area = QRectF(self.viewport().rect()).adjusted(12, 10, -12, -10)
        zoom = f"Zoom {self.transform().m11() * self.devicePixelRatioF() * 100:.0f} %"
        for place, text in ((Qt.AlignmentFlag.AlignTop, self.notes[0]),
                            (Qt.AlignmentFlag.AlignBottom, zoom + ("\n" + self.notes[1] if self.notes[1] else ""))):
            if text:
                flags = place | Qt.AlignmentFlag.AlignLeft
                p.fillRect(p.boundingRect(area, flags, text).adjusted(-6, -3, 6, 3), QColor(11, 12, 13, 190))
                p.drawText(area, flags, text)
        p.restore()

    # -- view
    def fit(self):
        self._fitted = True
        self.fitInView(self._pix, Qt.AspectRatioMode.KeepAspectRatio)

    def look_at(self, points: np.ndarray):
        """Zoom to a region, with room around it."""
        (x0, y0), (x1, y1) = points.min(0), points.max(0)
        m = max(x1 - x0, y1 - y0, 0.08 * self.sceneRect().width())
        self._fitted = False
        self.fitInView(QRectF(float(x0 - m), float(y0 - m), float(x1 - x0 + 2 * m), float(y1 - y0 + 2 * m)),
                       Qt.AspectRatioMode.KeepAspectRatio)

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

    # -- tools
    def set_tool(self, tool: str):
        self.tool = tool
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if tool == "move" else QGraphicsView.DragMode.NoDrag)
        self.viewport().setCursor(self.CURSORS[tool])

    def mousePressEvent(self, e):
        if self.tool == "move" or e.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(e)
            return
        if self.tool == "light":
            self._last = e.position()
            return
        p = self.mapToScene(e.position().toPoint())
        if not self.sceneRect().contains(p):
            return
        self._start = p
        if self.tool == "mark":
            self._item = QGraphicsEllipseItem()
            pen = self._pen(theme.TEXT, 1.5)
            pen.setStyle(Qt.PenStyle.DashLine)
        else:
            self._item = QGraphicsLineItem()
            pen = self._pen(theme.RULER, 2)
        self._item.setPen(pen)
        self.scene().addItem(self._item)

    def _offset(self, e) -> QPointF:
        return self.mapToScene(e.position().toPoint()) - self._start

    def mouseMoveEvent(self, e):
        if self._last is not None:
            d = e.position() - self._last
            self._last = e.position()
            self.adjusted.emit(d.x(), d.y())
        elif self._start is not None:
            d, s = self._offset(e), self._start
            if isinstance(self._item, QGraphicsEllipseItem):
                r = math.hypot(d.x(), d.y())
                self._item.setRect(QRectF(s.x() - r, s.y() - r, 2 * r, 2 * r))
            else:
                self._item.setLine(s.x(), s.y(), s.x() + d.x(), s.y() + d.y())
        else:
            super().mouseMoveEvent(e)

    def length_text(self, dx: float, dy: float) -> str:
        if self.mm_per_px:
            return f"{math.hypot(dx * self.mm_per_px[1], dy * self.mm_per_px[0]):.1f} mm"
        return f"{math.hypot(dx, dy):.0f} px"

    def mouseReleaseEvent(self, e):
        if self._last is not None:
            self._last = None
        elif self._start is not None:
            d, s, item = self._offset(e), self._start, self._item
            self._start = self._item = None
            if isinstance(item, QGraphicsEllipseItem):
                self.scene().removeItem(item)
                self.marked.emit(s.x(), s.y(), math.hypot(d.x(), d.y()))
            elif math.hypot(d.x(), d.y()) * self.transform().m11() < 4:      # a click, not a line
                self.scene().removeItem(item)
            else:
                item.setLine(s.x(), s.y(), s.x() + d.x(), s.y() + d.y())
                gap = 6 / self.transform().m11()
                self._rulers += [item, self._text(self.length_text(d.x(), d.y()), s.x() + d.x() + gap, s.y() + d.y() + gap, theme.RULER)]
        else:
            super().mouseReleaseEvent(e)
            self.viewport().setCursor(self.CURSORS[self.tool])

    # -- drag and drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        self.dropped.emit([u.toLocalFile() for u in e.mimeData().urls()])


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
