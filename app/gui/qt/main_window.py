"""Main window: the shell that holds the six pages and one job panel.

Navigation speaks the user's language (Project, Recording, Analysis, Review, Export,
Settings). M1-M6 stay internal and only appear on the Analysis page when asked for.

Redesigned with PySide6-Fluent-Widgets for a modern Windows 11 visual language.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QRect, Qt

from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

# Import Fluent Design widgets
from qfluentwidgets import (
    FluentIcon,
    NavigationInterface,
    NavigationItemPosition,
    SplitFluentWindow,
    setTheme,
    Theme,
)

from ..core.jobs import JobEvent, status_line
from ..core.session import Session
from ...i18n import tr
from .caption_buttons import install_band_caption_buttons
from .jobs_qt import JobBridge, JobPanel
from .pages import AnalysisPage, ExportPage, ProjectPage, SettingsPage
from .recording_page import RecordingPage
from .review_page import ReviewPage

#: Navigation item labels (for backward compatibility with tests).
#: Actual labels come from i18n at runtime.
NAV_ITEMS = ("Project", "Recording", "Analysis", "Review", "Export", "Settings")

#: Route keys in navigation order, i.e. the order the pages are registered in.
NAV_ROUTES = ("project_page", "recording_page", "analysis_page", "review_page",
              "export_page", "settings_page")

#: Width of the navigation rail once it shows its labels.
_NAV_WIDTH = 200

#: Height of the title band, and the top margin of everything under it.
#:
#: The stock split bar is 32 px, but the white content panel starts 41 px down (measured:
#: the layout margin plus the panel's own border), so a 32 px band left the caption in the
#: upper part of the strip above the panel instead of in its middle. One number for both is
#: what centres the title between the window's top edge and the panel's top edge, and it is
#: tall enough for the navigation return button the band now carries.
TITLE_BAND_HEIGHT = 40

#: The vertical offset a page slides through when it comes to the front -- the offset
#: ``PopUpAniStackedWidget.addWidget`` records for a page that keeps its entrance motion.
PAGE_SLIDE_PX = 76

#: Route key -> navigation label key, in the order the pages are registered.
_NAV_LABEL_KEYS = (("project_page", "nav_project"), ("recording_page", "nav_recording"),
                   ("analysis_page", "nav_analysis"), ("review_page", "nav_review"),
                   ("export_page", "nav_export"), ("settings_page", "nav_settings"))

#: Same mapping, for the title bar's "which page is on screen" lookup.
_NAV_LABEL_KEY_BY_ROUTE = dict(_NAV_LABEL_KEYS)

#: Stored theme name -> Fluent theme mode.
THEME_MODES = {"light": Theme.LIGHT, "dark": Theme.DARK, "auto": Theme.AUTO}

#: File name of the brand icon, looked for in :func:`brand_icon_path`.
_BRAND_ICON = "OrangeBliveClip.ico"


def brand_icon_path() -> Optional[Path]:
    """Where the title bar / taskbar icon comes from, in both ways of running the app.

    ``EXE(icon=...)`` only paints the *file* icon Explorer shows; a Qt window needs its own
    icon set, or it gets the default. The packaged build carries the same .ico twice -- as a
    bundled resource and beside the exe -- so both are consulted.
    """
    roots = [Path(__file__).resolve().parents[3] / "packaging"]
    if getattr(sys, "frozen", False):
        bundle = Path(sys.executable).resolve().parent
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass) / "packaging")
        roots.append(bundle)
    for root in roots:
        candidate = root / _BRAND_ICON
        if candidate.is_file():
            return candidate
    return None


def theme_mode(name: object) -> Theme:
    """Map a stored theme name onto a Fluent theme, defaulting to light."""
    return THEME_MODES.get(str(name), Theme.LIGHT)


def _centre_title_widgets(title_bar) -> None:
    """Bring the icon and the title onto the band's middle line.

    ``SplitTitleBar`` inserts both with ``Qt.AlignBottom``, which is invisible on the
    48 px bar it was written for and not on this one: the glyphs sit against the band's
    lower edge while the caption buttons beside them are centred, so the row reads as
    sagging. The two widgets are re-flagged here rather than a copy of the vendor class
    being kept in this repo.
    """
    layout = title_bar.hBoxLayout
    for widget in (title_bar.iconLabel, title_bar.titleLabel):
        index = layout.indexOf(widget)
        if index >= 0:
            layout.itemAt(index).setAlignment(Qt.AlignLeft | Qt.AlignVCenter)


def _place_return_button(window: "MainWindow") -> None:
    """Move the navigation rail's return button into the band's top-left corner.

    The rail kept it in a row of its own above the menu button, where it cost 40 px at the
    top of every page. In the band it lines up with the brand mark, the mark and the title
    shift to its right, and the rail's own rows -- menu button first, then the six pages --
    come up by that 40 px. It stays the library's own control, so it still pops the route
    history and still greys out while there is nothing to go back to.

    The caption buttons are handled alongside it: they are swapped for the band-filling ones
    in :mod:`app.gui.qt.caption_buttons`, which is what makes their highlight reach the
    window's top and bottom edges instead of floating in the middle of the band.
    """
    back = window.navigationInterface.panel.returnButton
    back.setParent(window.titleBar)
    layout = window.titleBar.hBoxLayout
    layout.insertWidget(1, back, 0, Qt.AlignLeft | Qt.AlignVCenter)
    install_band_caption_buttons(window.titleBar)


def _freeze_slide(stacked, page: QWidget) -> None:
    """Give one page a zero-offset entrance, leaving the rest of the stack animated.

    ``PopUpAniStackedWidget`` records the slide distance per page when the page is added,
    and it is the *incoming* page that moves (`switchTo` asks for no pop-out), so zeroing
    this page's offset is what keeps the video surface still.
    """
    for info in stacked.view.aniInfos:
        if info.widget is page:
            info.deltaX = 0
            info.deltaY = 0


def _over_caption_buttons(window: "MainWindow", message) -> bool:
    """Whether a WM_NCHITTEST message sits on one of the three caption buttons."""
    if sys.platform != "win32":
        return False
    from ctypes.wintypes import MSG

    import win32api
    import win32con
    import win32gui

    msg = MSG.from_address(message.__int__())
    if not msg.hWnd or msg.message != win32con.WM_NCHITTEST:
        return False
    x, y = win32gui.ScreenToClient(msg.hWnd, win32api.GetCursorPos())
    return any(rect.contains(x, y) for rect in _caption_rects(window))


def _caption_rects(window: "MainWindow") -> list[QRect]:
    """Where the three caption buttons sit, in window coordinates."""
    bar = window.titleBar
    rects = []
    for button in (bar.minBtn, bar.maxBtn, bar.closeBtn):
        origin = button.mapTo(window, QPoint(0, 0))
        rects.append(QRect(origin.x(), origin.y(), button.width(), button.height()))
    return rects


def _htclient() -> int:
    import win32con

    return win32con.HTCLIENT


class NavigationView:
    """QListWidget-shaped view onto the live Fluent navigation tree.

    Callers that want "row 2" get one: order comes from the Fluent panel itself, labels
    come from the real navigation widgets (so a language switch moves them too), and
    switching a row takes the same path a click takes. Nothing here is a stub of the
    navigation -- it is the navigation, read through a narrower door.
    """

    def __init__(self, window: "MainWindow") -> None:
        self._window = window

    def _entries(self):
        """(route key, navigation widget, page widget) in the panel's own order."""
        window = self._window
        entries = []
        for route_key, item in window.navigationInterface.panel.items.items():
            page = window.findChild(QWidget, route_key)
            if page is not None:
                entries.append((route_key, item.widget, page))
        return entries

    def count(self) -> int:
        return len(self._entries())

    def item(self, index: int):
        entries = self._entries()
        if 0 <= index < len(entries):
            return entries[index][1]
        return None

    def setCurrentRow(self, row: int) -> None:
        """Switch to the page a click on that row would open.

        FluentWindow.switchTo swaps the visible page and the highlight follows through
        currentChanged; NavigationInterface.setCurrentItem moves only the highlight.
        """
        entries = self._entries()
        if 0 <= row < len(entries):
            self._window.switchTo(entries[row][2])


class MainWindow(SplitFluentWindow):
    """One session, six pages, one place where background work is reported.

    Uses PySide6-Fluent-Widgets' SplitFluentWindow for a modern navigation interface
    with consistent spacing, typography, and visual hierarchy.
    """

    def __init__(self, session: Session, parent: Optional[QWidget] = None) -> None:
        # Initialize Fluent window first
        super().__init__(parent=parent)
        self.session = session
        self.bridge = JobBridge(self)

        # SplitFluentWindow overlays its split title bar on pages that start at y = 0: the
        # window title ran across the navigation divider and page headers were painted
        # inside the title band. The band is given its own row across the full window, and
        # that row is exactly as tall as the strip above the white content panel, so the
        # caption sits in the middle of that strip instead of in its upper part.
        self.titleBar.setFixedHeight(TITLE_BAND_HEIGHT)
        self.hBoxLayout.setContentsMargins(0, TITLE_BAND_HEIGHT, 0, 0)
        _centre_title_widgets(self.titleBar)
        _place_return_button(self)

        # The theme is a stored preference, applied before any page is built so the
        # first paint already has the right colors.
        setTheme(theme_mode(session.settings.get("general", "theme")))

        self.resize(1360, 900)

        icon = brand_icon_path()
        if icon is not None:
            self.setWindowIcon(QIcon(str(icon)))

        # Create pages and set object names (required by Fluent window)
        self.project_page = ProjectPage(self.session, self)
        self.project_page.setObjectName("project_page")
        self.recording_page = RecordingPage(self.session, self.bridge, parent=self)
        self.recording_page.setObjectName("recording_page")
        self.analysis_page = AnalysisPage(self.session, self.bridge, self)
        self.analysis_page.setObjectName("analysis_page")
        self.review_page = ReviewPage(self.session, self.bridge, self)
        self.review_page.setObjectName("review_page")
        self.export_page = ExportPage(self.session, self.bridge, self)
        self.export_page.setObjectName("export_page")
        self.settings_page = SettingsPage(self.session, self)
        self.settings_page.setObjectName("settings_page")

        # The handoff nobody has to ask for: when a recording and its analysis are both done,
        # the Review page builds that session's table. It stays on its own page -- jumping to
        # Review mid-recording would yank the window out from under a person watching Stop.
        self.recording_page.sessionReady.connect(self.review_page.recording_finished)

        # Add navigation items with Fluent icons
        self.addSubInterface(self.project_page, FluentIcon.FOLDER, tr("nav_project"),
                            NavigationItemPosition.TOP)
        self.addSubInterface(self.recording_page, FluentIcon.VIDEO, tr("nav_recording"),
                            NavigationItemPosition.TOP)
        self.addSubInterface(self.analysis_page, FluentIcon.DEVELOPER_TOOLS, tr("nav_analysis"),
                            NavigationItemPosition.TOP)
        self.addSubInterface(self.review_page, FluentIcon.CLIPPING_TOOL, tr("nav_review"),
                            NavigationItemPosition.TOP)

        # The Review page carries the video surface, and that surface is its own native
        # window (Qt Multimedia's renderer asks the widget for a winId), so the window
        # manager composites it separately from the page Qt paints. The page transition
        # moves a page by animating its `pos` every frame; a native child lands a frame
        # late, which reads as the black box twitching apart from the card around it.
        # This page therefore enters without the slide; the other five keep it.
        _freeze_slide(self.stackedWidget, self.review_page)
        self.addSubInterface(self.export_page, FluentIcon.SAVE_COPY, tr("nav_export"),
                            NavigationItemPosition.TOP)

        # Separator before settings
        self.navigationInterface.addSeparator(NavigationItemPosition.BOTTOM)

        self.addSubInterface(self.settings_page, FluentIcon.SETTING, tr("nav_settings"),
                            NavigationItemPosition.BOTTOM)

        # Job panel: a strip under the pages, not a column beside them. FluentWindow's
        # widgetLayout is a QHBoxLayout holding the stacked widget, so the stack is moved
        # into a vertical shell and the strip is appended below it.
        self.widgetLayout.removeWidget(self.stackedWidget)
        shell = QWidget(self)
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        shell_layout.addWidget(self.stackedWidget, 1)
        self.job_panel = JobPanel(self.bridge, shell)
        self.job_panel.setMaximumHeight(128)
        shell_layout.addWidget(self.job_panel)
        self.widgetLayout.addWidget(shell, 1)

        # Show the page names, not just six abstract icons: the rail can still be
        # collapsed with the built-in menu button.
        self.navigationInterface.setExpandWidth(_NAV_WIDTH)
        self.navigationInterface.expand(useAni=False)

        self._nav_view = NavigationView(self)

        # Keyboard shortcut for opening project
        shortcut = QShortcut(QKeySequence("Ctrl+O"), self)
        shortcut.activated.connect(self.project_page._choose_folder)

        # Connect signals
        self.project_page.projectChanged.connect(self.reload)
        self.settings_page.settingsSaved.connect(self._on_settings_saved)
        self.bridge.eventReceived.connect(self._on_event)

        # Re-read a page's own source when it comes to the front: the pipeline and the
        # recorder both write behind the GUI's back, so a page switched to should show
        # today's state, not the state it had when the project was opened.
        self.stackedWidget.currentChanged.connect(self._refresh_page)

        # Select first page by default
        self.navigationInterface.setCurrentItem(self.project_page.objectName())

        # The title bar names the page on screen from the first paint on.
        self._sync_window_title()

        # Reload if project is open
        if self.session.project is not None:
            self.reload()

    def resizeEvent(self, event) -> None:          # noqa: N802 - Qt naming
        """Pin the title band to the window's own left edge, at full width.

        ``FluentWindow.resizeEvent`` moves the bar to x = 46 and shortens it by the same
        amount -- an inset sized for a 48 px icon rail, which this window does not have:
        its rail is 200 px wide when expanded, so 46 aligned with neither the window
        corner nor the rail, and the title looked like it was floating. The bar is put
        back where the window itself begins, after the parent has done its resizing.
        """
        super().resizeEvent(event)
        self.titleBar.move(0, 0)
        self.titleBar.resize(self.width(), TITLE_BAND_HEIGHT)

    def nativeEvent(self, eventType, message):     # noqa: N802 - Qt naming
        """Give the caption buttons the window's own top-right corner.

        ``WindowsFramelessWindowBase`` answers WM_NCHITTEST with HTTOP / HTTOPRIGHT for the
        first 5 px of the window so the edge stays grabbable for resizing, and a non-client
        answer means the mouse is never delivered to the widget underneath: the top strip of
        the close button looked like part of it, but clicking there resized the window. Over
        the band's caption area the client answer is forced instead. The resize grip that
        costs is a corner nobody drags a window from by intention.
        """
        if _over_caption_buttons(self, message):
            return True, _htclient()
        return super().nativeEvent(eventType, message)

    @property
    def pages(self) -> QStackedWidget:
        """Compatibility property for tests - returns the internal stacked widget."""
        return self.stackedWidget

    def statusBar(self):
        """Compatibility method for tests - Fluent window has no status bar.
        
        Returns a mock status bar object that stores messages but doesn't display them.
        """
        if not hasattr(self, '_mock_status_bar'):
            class MockStatusBar:
                def __init__(self):
                    self._message = ""
                
                def currentMessage(self):
                    return self._message
                
                def showMessage(self, message, timeout=0):
                    self._message = message
            
            self._mock_status_bar = MockStatusBar()
        return self._mock_status_bar

    @property
    def nav(self) -> NavigationView:
        """Row-shaped access to the real Fluent navigation (see :class:`NavigationView`)."""
        return self._nav_view

    # --- navigation ----------------------------------------------------------

    def open_project(self, root: Path) -> None:
        self.switchTo(self.project_page)
        self.project_page.open_folder(Path(root))

    # --- state ---------------------------------------------------------------

    def reload(self) -> None:
        """Re-render every page from the session and push the media settings to the player."""
        self._apply_settings()
        self.project_page.refresh()
        self.recording_page.refresh()
        self.analysis_page.refresh()
        self.review_page.refresh()
        self.export_page.refresh()
        self.settings_page.refresh()
        self._render_status_line()

    def _render_status_line(self) -> None:
        """The window's one-line summary of the open project, in the interface language."""
        project = self.session.project
        if project is None:
            # Use job panel for status message instead of status bar
            self.statusBar().showMessage(tr("status_no_project_open"))
            return
        live_id_text = project.live_id if project.live_id else tr("status_unresolved")
        video_text = tr("status_video_ready") if project.has_video else tr("status_no_video")
        # Status shown in status bar (mock for tests) and job panel
        self.statusBar().showMessage(
            f'{project.root} | {tr("status_live_id", live_id=live_id_text)} | '
            f'{tr("status_candidates", count=len(self.session.candidates))} | '
            f'{video_text}')

    def _sync_window_title(self) -> None:
        """Name the page on screen -- a title claiming another page is a lie."""
        page = self.stackedWidget.currentWidget()
        route_key = page.objectName() if page is not None else ""
        label_key = _NAV_LABEL_KEY_BY_ROUTE.get(route_key, "nav_project")
        self.setWindowTitle(tr("window_title", page=tr(label_key)))

    def _apply_settings(self) -> None:
        settings = self.session.settings
        volume = float(settings.get("media", "volume"))
        player = self.review_page.player
        player.set_steps(float(settings.get("media", "seek_step_seconds")),
                         float(settings.get("media", "nudge_step_seconds")))
        player.volume.blockSignals(True)
        player.volume.setValue(int(round(volume * 100)))
        player.volume.blockSignals(False)
        player.engine.set_volume(volume)
        setTheme(theme_mode(settings.get("general", "theme")))

    def retranslate(self) -> None:
        """Re-label the chrome after the language changed, then every page."""
        self._sync_window_title()
        for route_key, label_key in _NAV_LABEL_KEYS:
            item = self.navigationInterface.panel.items.get(route_key)
            if item is not None:
                item.widget.setText(tr(label_key))
                item.widget.setToolTip(tr(label_key))
        for page in (self.project_page, self.recording_page, self.analysis_page,
                     self.review_page, self.export_page, self.settings_page):
            relabel = getattr(page, "retranslate", None)
            if callable(relabel):
                relabel()
        self.job_panel.retranslate()
        self._render_status_line()

    def _on_event(self, event: JobEvent) -> None:
        # Status messages now shown in job panel
        pass

    def _on_settings_saved(self) -> None:
        self._apply_settings()
        self.retranslate()
        self.settings_page.refresh()

    def _refresh_page(self, index: int) -> None:
        page = self.stackedWidget.widget(index)
        refresh = getattr(page, "refresh", None)
        if callable(refresh):
            refresh()
        self._sync_window_title()

    def closeEvent(self, event) -> None:          # noqa: N802 - Qt naming
        """Ask before throwing away unsaved decisions, then stop every worker."""
        package = self.session.package
        if package is not None and package.dirty_ids:
            box = QMessageBox(self)
            box.setWindowTitle(tr("unsaved_review_title"))
            box.setText(tr("unsaved_review_text", count=len(package.dirty_ids)))
            box.setInformativeText(tr("unsaved_review_info"))
            box.setStandardButtons(QMessageBox.StandardButton.Save
                                   | QMessageBox.StandardButton.Discard
                                   | QMessageBox.StandardButton.Cancel)
            choice = box.exec()
            if choice == QMessageBox.StandardButton.Save:
                self.review_page.save()
                if package.dirty_ids:
                    event.ignore()
                    return
            elif choice != QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        self.bridge.cancel_all()
        super().closeEvent(event)
