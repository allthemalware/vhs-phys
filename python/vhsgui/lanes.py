"""The lane strip: automation lanes under the preview's timeline.

A lane holds offsets that are added to one knob while the clip plays (`model.LanePoint`). The strip
draws one row per lane: a header with the knob's name, the knob plus the lane under the playhead and a
remove button, then the curve. The curve is edited with the mouse:

    click on empty curve      add a point (frame rounded to a whole frame, value snapped to the knob's step)
    drag a point              move it (the frame stays between its neighbours, the value inside the axis)
    double-click a point      remove it (the last point of a lane stays)
    right-click a point       choose the curve to the next point (hold, linear, smooth, cosine)

The strip only holds and draws the points; the window decides which knobs have lanes and turns every
edit into a stale preview.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QActionGroup, QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vhsgui.model import DEFAULT_LANE_INTERPOLATION, LANE_INTERPOLATIONS, FieldSpec, GuiError, LanePoint

# Sizes, in pixels.
CURVE_HEIGHT = 56
CURVE_MIN_WIDTH = 160
HEADER_HEIGHT = 22
ROW_INNER_SPACING = 2  # between a row's header and its curve
ROW_HEIGHT = HEADER_HEIGHT + ROW_INNER_SPACING + CURVE_HEIGHT
ROW_SPACING = 6  # between rows
REMOVE_BUTTON_SIZE = 20
PLOT_MARGIN_LEFT = 46  # room for the offset labels
PLOT_MARGIN_TOP = 6
PLOT_MARGIN_RIGHT = 8
PLOT_MARGIN_BOTTOM = 6
POINT_RADIUS = 4.0
HIT_RADIUS = 9.0  # how close a press must be to grab a point
CURVE_LINE_WIDTH = 1.6
GUIDE_LINE_WIDTH = 1.0
PLAYHEAD_WIDTH = 1.5
AXIS_FONT_PIXELS = 9
READOUT_GAP = 5  # between a point and its label while it is dragged
GRID_DIVISIONS = 4  # vertical guides across the frame axis

# How many rows show before the strip scrolls; the schematic's dock has less room than the panels.
ROWS_VISIBLE_PANELS = 3
ROWS_VISIBLE_SCHEMATIC = 2

# Colours: the phosphor palette of the schematic, so the curve area reads the same in both modes.
CURVE_BG = "#010804"
CURVE_GRID = "#0e4a22"
CURVE_ZERO = "#1c9a45"
CURVE_LINE = "#39ff6e"
CURVE_POINT = "#d8ffe3"
CURVE_PLAYHEAD = "#ffb347"
CURVE_TEXT = "#3a8f58"
CURVE_SPAN = "#39ff6e"
SPAN_ALPHA = 30  # of the stretch of the clip the preview covers

# Frames.
NO_CLIP_FRAMES = 300  # the frame axis while no video is open
MIN_POINT_GAP = 1.0  # frames between neighbouring points
CURVE_SAMPLES = 40  # line segments for each eased stretch of the curve
FALLBACK_HALF_RANGE = 1.0  # for a knob whose range is empty
MAX_DECIMALS = 3
DECIMAL_TOLERANCE = 1e-9

CURVE_HELP = (
    "Click to add a point, drag a point to move it, double-click it to remove it, "
    "right-click it to choose the curve to the next point."
)
INTERP_MENU_TITLE = "Curve to the next point"
REMOVE_TOOLTIP = "Remove this lane"
REMOVE_TEXT = "×"


def decimals_of(step: float) -> int:
    """How many decimals a knob with this step shows."""
    for places in range(MAX_DECIMALS + 1):
        scaled = step * 10**places
        if abs(scaled - round(scaled)) < DECIMAL_TOLERANCE:
            return places
    return MAX_DECIMALS


def ease(interp: str, alpha: float) -> float:
    """How far along from one point's value to the next a curve is at `alpha` (0 to 1), as the engine reads it."""
    if interp == "hold":
        return 0.0
    if interp == "smooth":
        return alpha * alpha * (3.0 - 2.0 * alpha)
    if interp == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * alpha))
    return alpha


def lane_value_at(points: Sequence[LanePoint], frame: float) -> float:
    """The offset a lane gives at `frame`: the same reading as the engine's, including the flat parts
    before the first point and after the last. Needs the points in frame order."""
    if not points:
        return 0.0
    if len(points) == 1 or frame <= points[0].frame:
        return points[0].value
    if frame >= points[-1].frame:
        return points[-1].value
    upper = next(i for i, point in enumerate(points) if point.frame > frame)
    before, after = points[upper - 1], points[upper]
    span = after.frame - before.frame
    if abs(span) < DECIMAL_TOLERANCE:
        return after.value
    alpha = min(1.0, max(0.0, (frame - before.frame) / span))
    return before.value + (after.value - before.value) * ease(before.interp, alpha)


def checked_points(key: str, points: Sequence[LanePoint]) -> tuple[LanePoint, ...]:
    """The points in frame order, or a GuiError when the engine could not read them."""
    if not points:
        raise GuiError(f"The lane on '{key}' has no points")
    for point in points:
        if not math.isfinite(point.frame) or not math.isfinite(point.value):
            raise GuiError(f"The lane on '{key}' has a point that is not a finite number")
        if point.interp not in LANE_INTERPOLATIONS:
            raise GuiError(f"The lane on '{key}' has an unknown curve '{point.interp}'")
    return tuple(sorted(points, key=lambda point: point.frame))  # stable: equal frames keep their order


def _text(value: float, decimals: int, signed: bool = False) -> str:
    return f"{value + 0.0:{'+' if signed else ''}.{decimals}f}"  # + 0.0 turns -0.0 into 0.0


class LaneCurve(QWidget):
    """The curve area of one lane."""

    edited = Signal()  # a point was added, moved, removed or given another curve

    def __init__(self, spec: FieldSpec, points: Sequence[LanePoint], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec = spec
        self._points: list[LanePoint] = list(points)
        half = spec.hi - spec.lo
        self._half_range = half if half > 0 else FALLBACK_HALF_RANGE
        self._decimals = decimals_of(spec.step)
        self._clip_frames = NO_CLIP_FRAMES
        self._axis_end = float(NO_CLIP_FRAMES)
        self._playhead = 0.0
        self._span: tuple[float, float] | None = None
        self._drag: int | None = None
        self.setObjectName(f"laneCurve_{spec.key}")
        self.setFixedHeight(CURVE_HEIGHT)
        self.setMinimumWidth(CURVE_MIN_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setToolTip(CURVE_HELP)
        self._fit_axis()

    # ------------------------------------------------------------ what it holds

    @property
    def spec(self) -> FieldSpec:
        return self._spec

    def points(self) -> tuple[LanePoint, ...]:
        return tuple(self._points)

    def set_points(self, points: Sequence[LanePoint]) -> None:
        self._points = list(points)
        self._drag = None
        self._fit_axis()
        self.update()

    def set_frame_count(self, frames: int) -> None:
        """The length of the clip in frames; 0 when it is not known."""
        frames = frames if frames > 0 else NO_CLIP_FRAMES
        if frames != self._clip_frames:
            self._clip_frames = frames
            self._fit_axis()
            self.update()

    def playhead(self) -> float:
        return self._playhead

    def set_playhead(self, frame: float) -> None:
        if frame != self._playhead:
            self._playhead = frame
            self.update()

    def set_preview_span(self, span: tuple[float, float] | None) -> None:
        if span != self._span:
            self._span = span
            self.update()

    def axis_end(self) -> float:
        """The last frame of the horizontal axis: the clip's end, or a later point."""
        return self._axis_end

    def half_range(self) -> float:
        """The vertical axis runs from minus this to plus this."""
        return self._half_range

    def _fit_axis(self) -> None:
        last = self._points[-1].frame if self._points else 0.0
        self._axis_end = max(1.0, float(self._clip_frames), last)

    # ------------------------------------------------------------ geometry

    def plot_rect(self) -> QRectF:
        return QRectF(
            PLOT_MARGIN_LEFT,
            PLOT_MARGIN_TOP,
            max(1.0, self.width() - PLOT_MARGIN_LEFT - PLOT_MARGIN_RIGHT),
            max(1.0, self.height() - PLOT_MARGIN_TOP - PLOT_MARGIN_BOTTOM),
        )

    def _x(self, frame: float) -> float:
        plot = self.plot_rect()
        return plot.left() + frame / self._axis_end * plot.width()

    def _y(self, value: float) -> float:
        plot = self.plot_rect()
        return plot.center().y() - value / self._half_range * plot.height() / 2

    def point_position(self, index: int) -> QPointF:
        """Where point `index` is drawn, in the widget's coordinates; a value past the axis sits on its edge."""
        plot = self.plot_rect()
        point = self._points[index]
        y = min(plot.bottom(), max(plot.top(), self._y(point.value)))
        return QPointF(self._x(point.frame), y)

    def frame_at_x(self, x: float) -> float:
        plot = self.plot_rect()
        return min(self._axis_end, max(0.0, (x - plot.left()) / plot.width() * self._axis_end))

    def value_at_y(self, y: float) -> float:
        plot = self.plot_rect()
        value = (plot.center().y() - y) / (plot.height() / 2) * self._half_range
        return min(self._half_range, max(-self._half_range, value))

    def _snap_frame(self, frame: float) -> float:
        return float(round(frame))

    def _snap_value(self, value: float) -> float:
        step = self._spec.step
        if step > 0:
            value = round(value / step) * step
        value = min(self._half_range, max(-self._half_range, value))
        return round(value, self._decimals) + 0.0

    def _hit(self, position: QPointF) -> int | None:
        best: tuple[float, int] | None = None
        for index in range(len(self._points)):
            centre = self.point_position(index)
            distance = math.hypot(centre.x() - position.x(), centre.y() - position.y())
            if distance <= HIT_RADIUS and (best is None or distance < best[0]):
                best = (distance, index)
        return None if best is None else best[1]

    # ------------------------------------------------------------ editing

    def _changed(self) -> None:
        if self._drag is None:  # the axis holds still while a point is dragged, or the point would slip from the pointer
            self._fit_axis()
        self.update()
        self.edited.emit()

    def add_point(self, frame: float, value: float) -> int:
        """Puts a point at a whole frame and a snapped value; the point already on that frame moves instead.
        Returns the index of the point."""
        frame = self._snap_frame(min(self._axis_end, max(0.0, frame)))
        value = self._snap_value(value)
        for index, point in enumerate(self._points):
            if abs(point.frame - frame) < 0.5:
                self._points[index] = replace(point, value=value)
                self._changed()
                return index
        index = next((i for i, point in enumerate(self._points) if point.frame > frame), len(self._points))
        self._points.insert(index, LanePoint(frame, value, DEFAULT_LANE_INTERPOLATION))
        self._changed()
        return index

    def move_point(self, index: int, frame: float, value: float) -> None:
        """Moves a point to a whole frame between its neighbours and a snapped value."""
        point = self._points[index]
        low = self._points[index - 1].frame + MIN_POINT_GAP if index > 0 else 0.0
        high = self._points[index + 1].frame - MIN_POINT_GAP if index + 1 < len(self._points) else self._axis_end
        frame = self._snap_frame(frame)
        frame = point.frame if low > high else min(high, max(low, frame))
        value = self._snap_value(value)
        if frame != point.frame or value != point.value:
            self._points[index] = replace(point, frame=frame, value=value)
            self._changed()

    def remove_point(self, index: int) -> None:
        """Removes a point; the last point of a lane stays."""
        if len(self._points) > 1:
            del self._points[index]
            self._changed()

    def set_interp(self, index: int, interp: str) -> None:
        if interp not in LANE_INTERPOLATIONS:
            raise ValueError(f"unknown curve: {interp}")
        if self._points[index].interp != interp:
            self._points[index] = replace(self._points[index], interp=interp)
            self._changed()

    def interp_menu(self, index: int) -> QMenu:
        """The menu that chooses the curve from point `index` to the next."""
        menu = QMenu(self)
        menu.addSection(INTERP_MENU_TITLE)
        group = QActionGroup(menu)
        group.setExclusive(True)
        for interp in LANE_INTERPOLATIONS:
            action = menu.addAction(interp.capitalize())
            action.setObjectName(f"interp_{interp}")
            action.setCheckable(True)
            action.setChecked(interp == self._points[index].interp)
            group.addAction(action)
            action.triggered.connect(lambda _checked=False, chosen=interp: self.set_interp(index, chosen))
        return menu

    def mousePressEvent(self, event: QMouseEvent) -> None:
        position = event.position()
        hit = self._hit(position)
        if event.button() == Qt.MouseButton.RightButton:
            if hit is not None:
                menu = self.interp_menu(hit)
                menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                menu.popup(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        if hit is None:
            reach = self.plot_rect().adjusted(-POINT_RADIUS, -POINT_RADIUS, POINT_RADIUS, POINT_RADIUS)
            if not reach.contains(position):
                event.accept()
                return
            hit = self.add_point(self.frame_at_x(position.x()), self.value_at_y(position.y()))
        self._drag = hit
        self.update()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        position = event.position()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self._hit(position) is not None else Qt.CursorShape.CrossCursor)
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.move_point(self._drag, self.frame_at_x(position.x()), self.value_at_y(position.y()))
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None:
            self._drag = None
            self._fit_axis()
            self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit(event.position())
            if hit is not None:
                self._drag = None
                self.remove_point(hit)
        event.accept()

    # ------------------------------------------------------------ drawing

    def _curve_path(self) -> QPainterPath:
        """The curve across the whole axis: flat before the first point and after the last, eased between."""
        points = self._points
        plot = self.plot_rect()
        path = QPainterPath()
        if not points:
            return path
        path.moveTo(plot.left(), self._y(points[0].value))
        path.lineTo(self._x(points[0].frame), self._y(points[0].value))
        for before, after in zip(points, points[1:]):
            x0, x1 = self._x(before.frame), self._x(after.frame)
            y0, y1 = self._y(before.value), self._y(after.value)
            if before.interp == "hold":
                path.lineTo(x1, y0)
                path.lineTo(x1, y1)
            elif before.interp == "linear":
                path.lineTo(x1, y1)
            else:
                for step in range(1, CURVE_SAMPLES + 1):
                    alpha = step / CURVE_SAMPLES
                    path.lineTo(x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * ease(before.interp, alpha))
        path.lineTo(plot.right(), self._y(points[-1].value))
        return path

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(CURVE_BG))
        plot = self.plot_rect()
        font = painter.font()
        font.setPixelSize(AXIS_FONT_PIXELS)
        painter.setFont(font)

        if self._span is not None:
            span_colour = QColor(CURVE_SPAN)
            span_colour.setAlpha(SPAN_ALPHA)
            left, right = self._x(self._span[0]), self._x(self._span[1])
            painter.fillRect(QRectF(left, plot.top(), max(1.0, right - left), plot.height()), span_colour)

        painter.setPen(QPen(QColor(CURVE_GRID), GUIDE_LINE_WIDTH, Qt.PenStyle.DotLine))
        for division in range(1, GRID_DIVISIONS):
            x = plot.left() + plot.width() * division / GRID_DIVISIONS
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        painter.setPen(QPen(QColor(CURVE_GRID), GUIDE_LINE_WIDTH))
        painter.drawRect(plot)
        painter.setPen(QPen(QColor(CURVE_ZERO), GUIDE_LINE_WIDTH))
        zero = self._y(0.0)
        painter.drawLine(QPointF(plot.left(), zero), QPointF(plot.right(), zero))

        painter.setPen(QColor(CURVE_TEXT))
        label_box = QRectF(0, 0, PLOT_MARGIN_LEFT - READOUT_GAP, AXIS_FONT_PIXELS + 2)
        for value, y in ((self._half_range, plot.top()), (0.0, zero), (-self._half_range, plot.bottom())):
            box = QRectF(label_box)
            box.moveCenter(QPointF(label_box.center().x(), y))
            text = "0" if value == 0 else f"{value:+g}"
            painter.drawText(box, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), text)
        painter.drawText(
            QRectF(plot.left(), plot.bottom() - AXIS_FONT_PIXELS - 3, plot.width() - 3, AXIS_FONT_PIXELS + 2),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            f"{self._axis_end:g}",
        )

        painter.save()
        painter.setClipRect(plot)
        painter.setPen(QPen(QColor(CURVE_LINE), CURVE_LINE_WIDTH))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self._curve_path())
        painter.restore()

        playhead_x = self._x(min(self._axis_end, max(0.0, self._playhead)))
        painter.setPen(QPen(QColor(CURVE_PLAYHEAD), PLAYHEAD_WIDTH))
        painter.drawLine(QPointF(playhead_x, plot.top()), QPointF(playhead_x, plot.bottom()))

        for index, point in enumerate(self._points):
            centre = self.point_position(index)
            held = index == self._drag
            painter.setPen(QPen(QColor(CURVE_LINE), CURVE_LINE_WIDTH))
            painter.setBrush(QColor(CURVE_POINT) if held else QColor(CURVE_BG))
            painter.drawEllipse(centre, POINT_RADIUS, POINT_RADIUS)
        if self._drag is not None:
            self._paint_readout(painter, self._drag)
        painter.end()

    def _paint_readout(self, painter: QPainter, index: int) -> None:
        """The frame and offset of the point being dragged, beside it."""
        point = self._points[index]
        text = f"{point.frame:g}: {_text(point.value, self._decimals, signed=True)}"
        width = painter.fontMetrics().horizontalAdvance(text) + READOUT_GAP
        centre = self.point_position(index)
        x = centre.x() + POINT_RADIUS + READOUT_GAP
        if x + width > self.width():
            x = centre.x() - POINT_RADIUS - READOUT_GAP - width
        box = QRectF(x, centre.y() - AXIS_FONT_PIXELS - POINT_RADIUS, width, AXIS_FONT_PIXELS + 2)
        painter.setPen(QColor(CURVE_POINT))
        painter.drawText(box, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)


class _LaneRow(QWidget):
    """One lane: its header and its curve."""

    def __init__(self, spec: FieldSpec, points: Sequence[LanePoint], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._decimals = decimals_of(spec.step)
        self._knob = 0.0
        self.setObjectName(f"laneRow_{spec.key}")
        self.setFixedHeight(ROW_HEIGHT)
        self.title = QLabel(f"{spec.label} ({spec.unit})" if spec.unit else spec.label)
        self.title.setObjectName(f"laneTitle_{spec.key}")
        self.title.setToolTip(spec.help)
        self.readout = QLabel("")
        self.readout.setObjectName(f"laneReadout_{spec.key}")
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.remove_button = QPushButton(REMOVE_TEXT)
        self.remove_button.setObjectName(f"laneRemove_{spec.key}")
        self.remove_button.setToolTip(REMOVE_TOOLTIP)
        self.remove_button.setFixedSize(REMOVE_BUTTON_SIZE, REMOVE_BUTTON_SIZE)
        self.curve = LaneCurve(spec, points)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.title)
        header.addWidget(self.readout, 1)
        header.addWidget(self.remove_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(ROW_INNER_SPACING)
        layout.addLayout(header)
        layout.addWidget(self.curve)
        self.refresh()

    def set_knob(self, value: float) -> None:
        if value != self._knob:
            self._knob = value
            self.refresh()

    def refresh(self) -> None:
        """The knob, the lane under the playhead and what they add up to."""
        lane = lane_value_at(self.curve.points(), self.curve.playhead())
        d = self._decimals
        self.readout.setText(f"{_text(self._knob, d)} {_text(lane, d, signed=True)} = {_text(self._knob + lane, d)}")


class LaneStrip(QWidget):
    """One row per lane, in the order the lanes were added. Hidden while there are none."""

    edited = Signal(str)  # key: a lane was changed with the mouse
    removeRequested = Signal(str)  # key: the lane's remove button was pressed

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("laneStrip")
        self._rows: dict[str, _LaneRow] = {}
        self._rows_visible = ROWS_VISIBLE_PANELS
        self._frame_count = 0
        self._playhead = 0.0
        self._span: tuple[float, float] | None = None

        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(ROW_SPACING)
        self._scroll = QScrollArea()
        self._scroll.setObjectName("laneScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._body)
        # the scroll area fills its widget with the palette's colour, which would show as a pale box in a dark dock
        self._body.setAutoFillBackground(False)
        self._scroll.viewport().setAutoFillBackground(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._scroll)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._fit()

    # ------------------------------------------------------------ the lanes

    def keys(self) -> tuple[str, ...]:
        return tuple(self._rows)

    def curve(self, key: str) -> LaneCurve:
        return self._rows[key].curve

    def points(self, key: str) -> tuple[LanePoint, ...]:
        return self._rows[key].curve.points()

    def add_lane(self, spec: FieldSpec, points: Sequence[LanePoint]) -> None:
        if spec.key in self._rows:
            raise ValueError(f"there is a lane on {spec.key} already")
        row = _LaneRow(spec, points)
        row.curve.set_frame_count(self._frame_count)
        row.curve.set_playhead(self._playhead)
        row.curve.set_preview_span(self._span)
        row.refresh()
        key = spec.key
        row.curve.edited.connect(lambda: self._curve_edited(key))
        row.remove_button.clicked.connect(lambda _checked=False: self.removeRequested.emit(key))
        self._rows[key] = row
        self._body_layout.addWidget(row)
        self._fit()

    def remove_lane(self, key: str) -> None:
        row = self._rows.pop(key, None)
        if row is None:
            return
        self._body_layout.removeWidget(row)
        row.setParent(None)
        row.deleteLater()
        self._fit()

    def clear(self) -> None:
        for key in self.keys():
            self.remove_lane(key)

    def set_points(self, key: str, points: Sequence[LanePoint]) -> None:
        row = self._rows[key]
        row.curve.set_points(points)
        row.refresh()

    def _curve_edited(self, key: str) -> None:
        self._rows[key].refresh()
        self.edited.emit(key)

    # ------------------------------------------------------------ the timeline and the knobs

    def set_frame_count(self, frames: int) -> None:
        """The length of the clip in frames, the same range the preview's timeline covers; 0 when unknown."""
        self._frame_count = frames
        for row in self._rows.values():
            row.curve.set_frame_count(frames)  # a repeat of the same length changes nothing

    def set_playhead(self, frame: float) -> None:
        if frame == self._playhead:
            return
        self._playhead = frame
        for row in self._rows.values():
            row.curve.set_playhead(frame)
            row.refresh()

    def playhead(self) -> float:
        return self._playhead

    def set_preview_span(self, span: tuple[float, float] | None) -> None:
        """The frames the shown preview covers, or None while there is none."""
        self._span = span
        for row in self._rows.values():
            row.curve.set_preview_span(span)

    def set_knob_value(self, key: str, value: float) -> None:
        row = self._rows.get(key)
        if row is not None:
            row.set_knob(value)

    # ------------------------------------------------------------ size

    def set_visible_rows(self, rows: int) -> None:
        """How many lanes show before the strip scrolls."""
        self._rows_visible = max(1, rows)
        self._fit()

    def strip_height(self) -> int:
        """The height the strip takes now; 0 while there are no lanes."""
        shown = min(len(self._rows), self._rows_visible)
        return shown * ROW_HEIGHT + max(0, shown - 1) * ROW_SPACING

    def _fit(self) -> None:
        height = self.strip_height()
        self._scroll.setFixedHeight(height)
        self.setVisible(height > 0)
