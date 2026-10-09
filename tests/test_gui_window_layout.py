"""Window chrome geometry: one row per element, and the title names the page.

The user's high-DPI screenshot of the running app showed the window title running
across the navigation divider while the Recording header was painted inside the split
title bar. These tests pin the architecture that fixes it, so neither can come back.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint                                      # noqa: E402
from PySide6.QtGui import QColor, QImage                               # noqa: E402
from PySide6.QtTest import QTest                                       # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel                     # noqa: E402

from qfluentwidgets.common.router import qrouter                        # noqa: E402

from app.gui.core.session import Session                               # noqa: E402
from app.gui.qt.caption_buttons import (                                # noqa: E402
    BandCloseButton,
    BandMaximizeButton,
    BandMinimizeButton,
)
from app.gui.qt.main_window import (                                    # noqa: E402
    PAGE_SLIDE_PX,
    TITLE_BAND_HEIGHT,
    MainWindow,
    _caption_rects,
)
from app.i18n import set_language, tr                                  # noqa: E402

SIZES = ((1366, 768), (1920, 1080))


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def _english_ui():
    """The UI language is global; pin it so the expected strings are stable."""
    set_language("en_US")
    yield


def _window(qapp, size=(1366, 768)) -> MainWindow:
    window = MainWindow(Session())
    window.resize(*size)
    window.show()
    QApplication.processEvents()
    return window


def _top_of(widget, window) -> int:
    return widget.mapTo(window, QPoint(0, 0)).y()


def _ink(image: QImage, x: int, y: int, base: QColor) -> bool:
    """Whether a pixel stands out from the button's own background."""
    colour = QColor(image.pixel(x, y))
    return (abs(colour.red() - base.red()) + abs(colour.green() - base.green())
            + abs(colour.blue() - base.blue())) > 90


def _assert_title_band_owns_its_row(window: MainWindow) -> int:
    """Everything the top strip shows has to stay on its own row.

    Returns the y the band ends at, so callers can keep checking against it.
    """
    bar = window.titleBar
    band_top = _top_of(bar, window)
    band_bottom = band_top + bar.height()
    assert band_top == 0, "the title bar left the window's top edge"

    label = bar.titleLabel
    assert _top_of(label, window) + label.height() <= band_bottom, \
        "the title text leaves its band"
    assert label.text() == window.windowTitle()

    nav = window.navigationInterface
    assert _top_of(nav, window) >= band_bottom, \
        "the navigation rail starts inside the title band; its divider would cross the title"
    for page in (window.project_page, window.recording_page, window.analysis_page,
                 window.review_page, window.export_page, window.settings_page):
        assert _top_of(page, window) >= band_bottom, \
            f"{page.objectName()} paints underneath the title bar"
    assert _top_of(window.job_panel, window) >= band_bottom, \
        "the job strip paints underneath the title bar"
    return band_bottom


def test_the_title_band_owns_its_row_at_both_mandatory_sizes(qapp):
    for size in SIZES:
        window = _window(qapp, size)
        try:
            _assert_title_band_owns_its_row(window)
        finally:
            window.deleteLater()


def test_the_recording_header_begins_below_the_title_bar(qapp):
    window = _window(qapp)
    try:
        band_bottom = _assert_title_band_owns_its_row(window)
        window.switchTo(window.recording_page)
        QApplication.processEvents()
        headings = [w for w in window.recording_page.findChildren(QLabel)
                    if w.text() == tr("nav_recording")]
        assert headings, "the page lost its header"
        assert _top_of(headings[0], window) >= band_bottom
    finally:
        window.deleteLater()


def test_the_band_survives_navigation_collapse_and_expand(qapp):
    window = _window(qapp)
    try:
        panel = window.navigationInterface.panel
        _assert_title_band_owns_its_row(window)

        panel.collapse()
        # Land the expand animation on its end value: the collapsed geometry is the
        # point of the test, waiting 150 ms for it is not.
        panel.expandAni.setCurrentTime(panel.expandAni.duration())
        QApplication.processEvents()
        assert panel.width() < 100, "the rail did not collapse"
        _assert_title_band_owns_its_row(window)

        window.navigationInterface.expand(useAni=False)
        QApplication.processEvents()
        assert panel.width() >= 150, "the rail did not expand again"
        _assert_title_band_owns_its_row(window)
    finally:
        window.deleteLater()


def test_the_window_and_its_title_bar_carry_the_brand_icon(qapp):
    """The logo has to reach the window, not just the file in Explorer.

    ``EXE(icon=...)`` paints only the shell's file icon; the top-left corner and the taskbar
    button come from the Qt window icon, and the Fluent title bar draws that into its own
    label. A bare default icon is the bug this pins.
    """
    window = _window(qapp)
    try:
        assert not window.windowIcon().isNull(), "the window has no brand icon"
        label = window.titleBar.iconLabel
        pixmap = label.pixmap()
        assert pixmap is not None and not pixmap.isNull(), \
            "the title bar's icon label is empty"
        assert pixmap.width() == 18
    finally:
        window.deleteLater()


def test_the_band_survives_resizing(qapp):
    window = _window(qapp, (1366, 768))
    try:
        for size in ((1920, 1080), (1366, 768), (1440, 900)):
            window.resize(*size)
            QApplication.processEvents()
            _assert_title_band_owns_its_row(window)
    finally:
        window.deleteLater()


def test_the_title_sits_at_the_windows_own_left_edge(qapp):
    """The bar is anchored to the window, not to a rail width this window does not have.

    ``FluentWindow.resizeEvent`` moves the split title bar 46 px in -- an inset sized for a
    46 px collapsed icon rail. This window's rail is 200 px, so that inset lined up with
    neither the window corner nor the rail and the caption looked like it was floating.
    """
    window = _window(qapp)
    try:
        bar = window.titleBar
        assert bar.x() == 0, f"the title bar starts {bar.x()} px inside the window"
        assert bar.width() == window.width(), "the bar does not span the window it titles"
        # The library's own 12 px leading spacer is the only inset left: the return button
        # hugs the corner, and the brand mark follows it instead of sitting on it.
        back = window.navigationInterface.panel.returnButton
        left = back.mapTo(window, QPoint(0, 0)).x()
        assert 0 <= left < 24, f"the return button is {left} px from the window edge"
        icon = bar.iconLabel.mapTo(window, QPoint(0, 0)).x()
        assert icon >= left + back.width(), "the brand icon overlaps the return button"
    finally:
        window.deleteLater()


def test_the_title_is_centred_against_the_content_panel(qapp):
    """Equal space above and below the caption -- measured to the panel, not to the bar.

    The reference the user named is the strip between the window's top edge and the top of
    the white content panel, so the band's height and that strip's height are one number:
    a caption centred in the band is centred in the strip.
    """
    window = _window(qapp)
    try:
        bar = window.titleBar
        assert bar.height() == TITLE_BAND_HEIGHT
        panel_top = _top_of(window.stackedWidget, window)
        assert panel_top == TITLE_BAND_HEIGHT, \
            f"the band ends at {bar.height()} but the content panel starts at {panel_top}"

        back = window.navigationInterface.panel.returnButton
        for widget in (back, bar.iconLabel, bar.titleLabel):
            top = _top_of(widget, window)
            centre = top + widget.height() / 2
            assert abs(centre - panel_top / 2) <= 1.5, (
                f"{widget.__class__.__name__} centres at {centre}, "
                f"the strip above the panel at {panel_top / 2}")
            assert top >= 0, f"{widget.__class__.__name__} leaves the band"
        # The three system buttons stay on the right: re-flagging the two labels must not
        # have dragged the whole row to the window's left edge.
        assert bar.closeBtn.mapTo(window, QPoint(0, 0)).x() > bar.titleLabel.mapTo(
            window, QPoint(0, 0)).x() + bar.titleLabel.width()
    finally:
        window.deleteLater()


def test_the_return_button_left_the_rail_for_the_band(qapp):
    """The rail's first row is the menu button: the return row moved into the band.

    A permanently visible row of its own above the menu button cost 40 px at the top of the
    rail on every page, and it is the same control the band now carries -- it still pops the
    route history, which is what makes it worth keeping rather than deleting.
    """
    window = _window(qapp)
    try:
        panel = window.navigationInterface.panel
        back = panel.returnButton
        assert back.parent() is window.titleBar, "the return button is not in the title band"
        assert panel.topLayout.indexOf(back) == -1, "the rail still carries a return row"
        assert panel.topLayout.indexOf(panel.menuButton) == 0, \
            "the menu button is no longer the rail's first row"
        assert back.isVisible()
        band_top = _top_of(window.titleBar, window)
        assert band_top <= _top_of(back, window) <= back.height(), \
            "the return button sits outside the band"

        # A click goes back one page (the pop animates, so wait for it to land).
        assert not back.isEnabled(), "nothing has been navigated yet: it should be greyed out"
        # The library's router is a process global and every window this file builds
        # pushes into it, so the history is scoped to this window before it is used.
        qrouter.history.clear()
        window.switchTo(window.analysis_page)
        _wait_for_animation(window)
        assert back.isEnabled(), "the band's button never wakes up once there is a page back"
        window.switchTo(window.review_page)
        _wait_for_animation(window)
        back.click()
        _wait_for_animation(window)
        assert window.stackedWidget.currentWidget() is window.analysis_page, \
            "the band's return button did not go back"
    finally:
        window.deleteLater()


def test_the_video_page_enters_without_sliding(qapp):
    """Only the page holding the video surface loses its entrance motion.

    The surface is a native child window, so it cannot follow the per-frame ``pos``
    animation the way the rest of the page does -- it lagged a frame and read as the black
    box twitching. Every other page keeps the slide.
    """
    window = _window(qapp)
    try:
        infos = {info.widget.objectName(): info
                 for info in window.stackedWidget.view.aniInfos}
        review = infos["review_page"]
        assert review.deltaX == 0 and review.deltaY == 0, \
            f"the video page still slides {review.deltaY} px on entrance"
        for route_key, info in infos.items():
            if route_key != "review_page":
                assert info.deltaY == PAGE_SLIDE_PX, f"{route_key} lost its slide"
    finally:
        window.deleteLater()


def _wait_for_animation(window: MainWindow) -> None:
    """Let a page transition land: the switch is a 300 ms animation, not an instant swap."""
    QTest.qWait(400)


def test_the_caption_buttons_fill_the_band_and_the_corner(qapp):
    """Each button spans the band top-to-bottom, and the window's corner is the close one.

    The user's reference was a native title bar: 「三个图标没占满顶部 鼠标放右上角关不掉」.
    Two separate things had to hold -- the widget has to reach the band's edges, and the
    corner pixel has to belong to the close button rather than to the window's 5 px resize
    strip -- so both are asserted here, in geometry terms. Whether the corner *click* lands
    is the ``nativeEvent`` answer to WM_NCHITTEST, which needs a real HWND and is checked by
    hand on the desktop.
    """
    window = _window(qapp)
    try:
        bar = window.titleBar
        band_top = _top_of(bar, window)
        for attribute, cls in (("minBtn", BandMinimizeButton), ("maxBtn", BandMaximizeButton),
                               ("closeBtn", BandCloseButton)):
            button = getattr(bar, attribute)
            assert type(button) is cls, (
                f"{attribute} is a {type(button).__name__}: the library's own button paints "
                f"its glyph for a 32 px box and cannot be stretched to the band")
            top = _top_of(button, window) - band_top
            assert top == 0, f"{attribute} starts {top} px below the window's top edge"
            assert button.height() == bar.height(), (
                f"{attribute} is {button.height()} px in a {bar.height()} px band")

        close = _caption_rects(window)[-1]
        assert close.topLeft() == QPoint(window.width() - close.width(), 0), \
            f"the close button does not reach the corner: {close.topLeft()}"
        assert close.bottom() == TITLE_BAND_HEIGHT - 1, \
            "the close button stops short of the content panel"
    finally:
        window.deleteLater()


def test_the_caption_glyphs_land_on_the_band_middle_line(qapp):
    """The icons stay the size the vendor drew them, and sit on the band's own middle.

    Growing the buttons is only half the fix: the library paints the minimize dash at y = 16
    and the maximize square at y = 11..21 for its 32 px box, and renders the close cross into
    whatever rect the widget has, so a stretched button shows both above the middle line and
    an elongated X -- the 「右上角三图标不正常」 the user rejected with a reference image.
    Measured from the painted pixels, because that is what a person sees.
    """
    window = _window(qapp)
    try:
        bar = window.titleBar
        for button in (bar.minBtn, bar.maxBtn, bar.closeBtn):
            image = button.grab().toImage().convertToFormat(QImage.Format_RGB32)
            base = QColor(image.pixel(1, 1))
            rows = [y for y in range(image.height())
                    if any(_ink(image, x, y, base) for x in range(image.width()))]
            assert rows, f"{type(button).__name__} painted nothing"
            centre = (rows[0] + rows[-1]) / 2
            assert abs(centre - image.height() / 2) <= 1.5, (
                f"{type(button).__name__} inks rows {rows[0]}..{rows[-1]}, centred at "
                f"{centre} in a {image.height()} px button")
            # The glyph keeps the vendor's proportions: never taller than the box it was
            # drawn for, however tall the button is.
            assert rows[-1] - rows[0] + 1 <= 12, (
                f"{type(button).__name__} glyph is {rows[-1] - rows[0] + 1} px tall")
    finally:
        window.deleteLater()


def test_the_window_title_names_the_page_on_screen(qapp):
    window = _window(qapp)
    try:
        window.switchTo(window.recording_page)
        QApplication.processEvents()
        assert window.windowTitle() == tr("window_title", page=tr("nav_recording"))
        assert window.titleBar.titleLabel.text() == window.windowTitle()

        window.switchTo(window.export_page)
        QApplication.processEvents()
        assert window.windowTitle() == tr("window_title", page=tr("nav_export"))

        set_language("zh_CN")
        window.retranslate()
        assert window.windowTitle() == "Orange BliveClip -- 导出"
    finally:
        set_language("en_US")
        window.deleteLater()
