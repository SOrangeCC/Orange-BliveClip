"""Caption buttons sized to the title band.

``qframelesswindow`` fixes these three buttons to 46x32 and paints them for exactly that
box: the minimize dash is a line at y = 16, the maximize square spans y = 11..21, and the
close cross renders into whatever rect the widget happens to have. The app's title band is
taller, so growing the buttons as they came leaves the dash and the square above the band's
middle line and pulls the cross out of proportion; centring them instead leaves a strip of
the band that neither highlights nor closes.

These subclasses let the widget fill the band -- so the hover highlight reaches the
window's top and bottom edges the way a native title bar's does -- and keep the vendor's
glyph at its own size, moved onto the band's middle line. The drawing coordinates are the
vendor's, copied from ``qframelesswindow/titlebar/title_bar_buttons.py``, because that
painting is baked into ``paintEvent`` with no offset to hook.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QSizePolicy

from qframelesswindow.titlebar.title_bar_buttons import (
    CloseButton,
    MaximizeButton,
    MinimizeButton,
)
from qframelesswindow.utils import toggleMaxState

#: The box the vendor paints its glyphs for.
GLYPH_BOX_HEIGHT = 32

#: The middle line of that box, which the vendor's hard-coded coordinates assume.
GLYPH_CENTRE_Y = GLYPH_BOX_HEIGHT // 2

#: Width the vendor gives all three buttons.
BUTTON_WIDTH = 46


class _BandGlyphs:
    """Paint the state wash over the whole widget and the glyph on the middle line."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # ``TitleBarButton`` calls setFixedSize(46, 32); undo the height half of that so the
        # layout can give the button the whole band.
        self.setMinimumHeight(0)
        self.setMaximumHeight(16777215)
        self.setFixedWidth(BUTTON_WIDTH)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def _wash(self, painter: QPainter) -> int:
        """Fill the button with the current state's background, return the glyph offset."""
        _, background = self._getColors()          # noqa: SLF001 - the vendor's own lookup
        offset = max(0, (self.height() - GLYPH_BOX_HEIGHT) // 2)
        painter.setPen(Qt.NoPen)
        painter.setBrush(background)
        painter.drawRect(self.rect())
        return offset

    def _glyph_pen(self, painter: QPainter) -> None:
        color, _ = self._getColors()               # noqa: SLF001
        pen = QPen(color, 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)


class BandMinimizeButton(_BandGlyphs, MinimizeButton):
    """The vendor's 10 px dash, on the band's middle line."""

    def paintEvent(self, event) -> None:           # noqa: N802 - Qt naming
        painter = QPainter(self)
        offset = self._wash(painter)
        self._glyph_pen(painter)
        y = GLYPH_CENTRE_Y + offset
        painter.drawLine(18, y, 28, y)


class BandMaximizeButton(_BandGlyphs, MaximizeButton):
    """The vendor's square (or restored pair of squares), on the band's middle line."""

    def paintEvent(self, event) -> None:           # noqa: N802 - Qt naming
        painter = QPainter(self)
        offset = self._wash(painter)
        self._glyph_pen(painter)
        # Same device-pixel snapping as the vendor. The translate is in logical pixels and
        # comes before the scale, so the offset is not divided by the ratio.
        r = self.devicePixelRatioF()
        painter.translate(0, offset)
        painter.scale(1 / r, 1 / r)
        if not self._isMax:
            painter.drawRect(int(18 * r), int(11 * r), int(10 * r), int(10 * r))
            return

        painter.drawRect(int(18 * r), int(13 * r), int(8 * r), int(8 * r))
        x0 = int(18 * r) + int(2 * r)
        y0 = 13 * r
        dw = int(2 * r)
        path = QPainterPath(QPointF(x0, y0))
        path.lineTo(x0, y0 - dw)
        path.lineTo(x0 + 8 * r, y0 - dw)
        path.lineTo(x0 + 8 * r, y0 - dw + 8 * r)
        path.lineTo(x0 + 8 * r - dw, y0 - dw + 8 * r)
        painter.drawPath(path)


class BandCloseButton(_BandGlyphs, CloseButton):
    """The vendor's cross, rendered into the 46x32 box it was drawn for, centred."""

    def paintEvent(self, event) -> None:           # noqa: N802 - Qt naming
        painter = QPainter(self)
        offset = self._wash(painter)
        color, _ = self._getColors()               # noqa: SLF001
        nodes = self._svgDom.elementsByTagName("path")
        for i in range(nodes.length()):
            nodes.at(i).toElement().setAttribute("stroke", color.name())

        renderer = QSvgRenderer(self._svgDom.toByteArray())
        renderer.render(painter, QRectF(0, offset, self.width(), GLYPH_BOX_HEIGHT))


def install_band_caption_buttons(title_bar) -> None:
    """Swap a title bar's three caption buttons for ones that fill the band.

    The library wires the originals inside ``TitleBarBase.__init__``, so the replacements
    are connected here to the same three things, and the ``minBtn`` / ``maxBtn`` /
    ``closeBtn`` attributes are repointed -- the base class' window-state event filter looks
    up ``self.maxBtn`` to switch the maximize/restore glyph.
    """
    window = title_bar.window()
    layout = title_bar.hBoxLayout
    replacements = (
        ("minBtn", BandMinimizeButton, window.showMinimized),
        ("maxBtn", BandMaximizeButton, lambda: toggleMaxState(window)),
        ("closeBtn", BandCloseButton, window.close),
    )
    for attribute, button_class, slot in replacements:
        old = getattr(title_bar, attribute)
        index = layout.indexOf(old)
        if index < 0:
            continue
        new = button_class(parent=title_bar)
        new.clicked.connect(slot)
        # No vertical alignment: the button is expected to fill the band's height.
        layout.insertWidget(index, new, 0, Qt.AlignRight)
        old.clicked.disconnect()
        old.setParent(None)
        old.deleteLater()
        setattr(title_bar, attribute, new)
