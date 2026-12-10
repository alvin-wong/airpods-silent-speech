"""Qt Widgets UI. Patient storage and corpus fingerprints remain in flashcards.py."""

from __future__ import annotations

import math
import sqlite3
import time
import uuid
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap,
    QTextLayout, QTextOption,
)
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSizePolicy, QStyle, QVBoxLayout, QWidget,
)

if TYPE_CHECKING:
    from flashcards import PatientStore


COUNTDOWN_SECONDS = 3
CARD_WAIT_MS = 300


STYLE = """
QWidget { color: #30343b; font-size: 16px; }
QWidget#window, QWidget#toolbar { background: #f3f4f6; }
QWidget#titlebar { background: #ffffff; }
QLabel { background: transparent; }
QLabel#muted { color: #68707c; }
QFrame#divider { background: #f3f4f6; border: none; }
QPushButton#patientAction {
    background: #ffffff; color: #384150; border: 2px solid #b8bec8;
    border-radius: 7px; padding: 8px 10px; font-size: 14px;
}
QPushButton#patientAction:hover { background: #eaf2fb; }
QPushButton#patientAction:disabled { color: #a7adb6; border-color: #d2d7df; }
QPushButton#patientAction:focus { border-color: #168bdf; }
QPushButton#play {
    background: #e8f2fc; color: #165d97; border: 3px solid #8db6db;
    border-radius: 8px; font-size: 18px; font-weight: 600;
}
QPushButton#play:hover { background: #d8eafa; }
QPushButton#play:focus { border-color: #168bdf; }
QPushButton#play:disabled { background: #eef0f3; color: #9299a3; border-color: #d2d7df; }
QLineEdit {
    background: #ffffff; color: #252a32;
    border: 3px solid #b8bec8; border-radius: 7px;
    padding: 8px 12px; selection-background-color: #cde5fa; selection-color: #172b40;
}
QLineEdit:focus { border-color: #168bdf; }
QLineEdit:disabled { color: #9299a3; background: #eef0f3; border-color: #d2d7df; }
QPushButton#navigation {
    background: #ffffff; color: #384150;
    border: 3px solid #b8bec8; border-radius: 8px;
    font-size: 24px;
}
QPushButton#navigation:hover { background: #eaf2fb; border-color: #8797ac; }
QPushButton#navigation:pressed { background: #dbe9f8; }
QPushButton#navigation:focus { border-color: #168bdf; }
QPushButton#navigation:disabled { color: #a7adb6; border-color: #d2d7df; }
QPushButton#windowButton, QPushButton#closeButton {
    background: transparent; border: none; border-radius: 0; padding: 0;
}
QPushButton#windowButton:hover { background: #e5e8ed; }
QPushButton#closeButton:hover { background: #c42b1c; }
QPushButton#windowButton:focus, QPushButton#closeButton:focus {
    border: 1px solid #168bdf;
}
QMessageBox { background: #ffffff; }
QMessageBox QPushButton { padding: 8px 18px; }
"""


def configure_application(app: QApplication) -> None:
    app.setApplicationName("Utterances")
    app.setOrganizationName("SilentSpeech")
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, "#f3f4f6"),
        (QPalette.ColorRole.WindowText, "#30343b"),
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.Text, "#252a32"),
        (QPalette.ColorRole.Button, "#ffffff"),
        (QPalette.ColorRole.ButtonText, "#384150"),
        (QPalette.ColorRole.Highlight, "#cde5fa"),
        (QPalette.ColorRole.HighlightedText, "#172b40"),
        (QPalette.ColorRole.ToolTipBase, "#ffffff"),
        (QPalette.ColorRole.ToolTipText, "#252a32"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)


class Flashcard(QWidget):
    """Antialiased rounded card with text fitted using Qt's actual line layout."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.text = ""
        self.text_layout: QTextLayout | None = None
        self.text_height = 0.0
        self.padding = 36
        self.recording_state = "paused"
        self.countdown_number = COUNTDOWN_SECONDS
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(200, 120)
        self.setAccessibleName("Utterance flash card")

    def set_text(self, text: str) -> None:
        self.text = text
        self.setAccessibleDescription(text)
        self.fit_text()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit_text()

    def fit_text(self) -> None:
        scale = max(0.65, min(self.width() / 1100, self.height() / 550, 2.0))
        self.padding = max(24, round(36 * scale))
        width = max(1, self.width() - 2 * self.padding)
        height = max(1, self.height() - 2 * self.padding)
        for size in range(max(32, round(42 * scale)), 11, -1):
            font = QFont(self.font())
            font.setPixelSize(size)
            layout = QTextLayout(self.text, font)
            options = QTextOption(Qt.AlignmentFlag.AlignHCenter)
            options.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            layout.setTextOption(options)
            layout.beginLayout()
            total_height = 0.0
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(width)
                line.setPosition(QPointF(0, total_height))
                total_height += line.height()
            layout.endLayout()
            if total_height <= height or size == 12:
                self.text_layout = layout
                self.text_height = total_height
                break

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing |
                               QPainter.RenderHint.TextAntialiasing)
        painter.setPen(QPen(QColor("#b8bec8"), 4))
        painter.setBrush(QColor("#ffffff"))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(3, 3, -3, -3), 12, 12)
        if self.recording_state != "countdown":
            if self.text_layout is None:
                self.fit_text()
            painter.setPen(QColor("#252a32"))
            self.text_layout.draw(painter, QPointF(self.padding, (self.height() - self.text_height) / 2))
        if self.recording_state != "recording":
            painter.save()
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(self.rect()).adjusted(5, 5, -5, -5), 10, 10)
            painter.setClipPath(clip)
            painter.fillRect(self.rect(), QColor(190, 196, 205, 175))
            painter.setPen(QPen(QColor(130, 140, 155, 65), 7))
            for x in range(-self.height(), self.width(), 30):
                painter.drawLine(x, self.height(), x + self.height(), 0)
            painter.restore()
            if self.recording_state == "countdown":
                painter.fillRect(self.rect().adjusted(8, 8, -8, -8), QColor(243, 244, 246, 210))
                font = QFont(self.font())
                font.setPixelSize(max(32, min(80, self.height() // 3)))
                font.setBold(True)
                painter.setFont(font)
                painter.setPen(QColor("#165d97"))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                                 str(self.countdown_number))
            font = QFont(self.font())
            font.setPixelSize(14)
            painter.setFont(font)
            painter.setPen(QColor("#384150"))

    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        super().mousePressEvent(event)


class TitleBar(QWidget):
    def __init__(self, window: FlashcardApp):
        super().__init__(window)
        self.window = window
        self.drag_offset = None
        self.setObjectName("titlebar")
        self.setFixedHeight(42)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 0, 0)
        layout.setSpacing(0)
        title = QLabel("Air Pods Silent Speech")
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(title)
        layout.addStretch()
        self.add_button(layout, QStyle.StandardPixmap.SP_TitleBarMinButton,
                        "Minimize", window.showMinimized)
        self.maximize_button = self.add_button(
            layout, QStyle.StandardPixmap.SP_TitleBarMaxButton,
            "Maximize", window.toggle_maximize)
        self.add_button(layout, QStyle.StandardPixmap.SP_TitleBarCloseButton,
                        "Close", window.close, close=True)

    def add_button(self, layout, icon, label, action, *, close=False):
        button = QPushButton()
        button.setObjectName("closeButton" if close else "windowButton")
        button.setIcon(self.style().standardIcon(icon))
        button.setFixedSize(48, 42)
        button.setToolTip(label)
        button.setAccessibleName(label)
        button.clicked.connect(action)
        layout.addWidget(button)
        return button

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window.windowHandle()
            if handle and handle.startSystemMove():
                return
            if not self.window.isMaximized():
                self.drag_offset = event.globalPosition().toPoint() - self.window.pos()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self.drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.window.move(event.globalPosition().toPoint() - self.drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self.drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_offset = None
            self.window.toggle_maximize()
            event.accept()


class ResizeGrip(QWidget):
    """Delegate edge resizing to the compositor, with a manual fallback."""

    def __init__(self, window: FlashcardApp, edges, cursor):
        super().__init__(window)
        self.window = window
        self.edges = edges
        self.origin = None
        self.setCursor(cursor)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.window.isMaximized():
            return
        handle = self.window.windowHandle()
        if handle and handle.startSystemResize(self.edges):
            return
        self.origin = (event.globalPosition().toPoint(), self.window.geometry())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self.origin is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        pointer, geometry = self.origin
        delta = event.globalPosition().toPoint() - pointer
        rect = type(geometry)(geometry)
        if self.edges & Qt.Edge.LeftEdge:
            rect.setLeft(min(geometry.left() + delta.x(),
                             geometry.right() - self.window.minimumWidth() + 1))
        if self.edges & Qt.Edge.RightEdge:
            rect.setRight(max(geometry.right() + delta.x(),
                              geometry.left() + self.window.minimumWidth() - 1))
        if self.edges & Qt.Edge.TopEdge:
            rect.setTop(min(geometry.top() + delta.y(),
                            geometry.bottom() - self.window.minimumHeight() + 1))
        if self.edges & Qt.Edge.BottomEdge:
            rect.setBottom(max(geometry.bottom() + delta.y(),
                               geometry.top() + self.window.minimumHeight() - 1))
        self.window.setGeometry(rect)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self.origin = None
        super().mouseReleaseEvent(event)


class FlashcardApp(QWidget):
    def __init__(self, utterances: list[str], corpus: str, store: PatientStore,
                 *, native_frame: bool = False):
        # A normal top-level window retains taskbar/Alt+Tab integration. Never
        # use Tool, Popup or BypassWindowManagerHint for this application.
        flags = Qt.WindowType.Window
        if not native_frame:
            flags |= Qt.WindowType.FramelessWindowHint
        super().__init__(None, flags)
        self.utterances = utterances
        self.card_order = list(range(1, len(utterances) + 1))
        self.corpus = corpus
        self.store = store
        self.patient_id: str | None = None
        self.card_number = 1
        self.committing_jump = False
        self.committing_patient = False
        self.recording_state = "paused"
        self.recording_id: str | None = None
        self.view_started_at: int | None = None
        self.countdown_deadline = 0.0
        self.countdown_timer = QTimer(self)
        self.countdown_timer.setInterval(100)
        self.countdown_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.countdown_timer.timeout.connect(self.countdown_tick)
        self.navigation_timer = QTimer(self)
        self.navigation_timer.setSingleShot(True)
        self.navigation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.navigation_timer.timeout.connect(self.complete_navigation)
        self.pending_navigation: tuple[str, int, int, int] | None = None
        self.native_frame = native_frame
        self.titlebar = None
        self.grips = []
        self.setObjectName("window")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setWindowTitle("Utterances")
        self.setMinimumSize(720, 520)
        self.setStyleSheet(STYLE)
        families = set(QFontDatabase.families())
        family = next((name for name in ("Segoe UI", "DejaVu Sans", "Noto Sans", "Ubuntu")
                       if name in families), self.font().family())
        self.setFont(QFont(family))
        self.setWindowIcon(self.make_icon())

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        if not native_frame:
            self.titlebar = TitleBar(self)
            outer.addWidget(self.titlebar)

        toolbar = QWidget()
        toolbar.setObjectName("toolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(32, 14, 32, 14)
        toolbar_layout.setSpacing(12)
        self.randomize_button = QPushButton("Shuffle")
        self.randomize_button.setObjectName("patientAction")
        self.randomize_button.setFixedHeight(42)
        self.randomize_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.randomize_button.setToolTip("Shuffle this patient's cards and return to card 1")
        self.randomize_button.clicked.connect(self.randomize_cards)
        patient_label = self.muted_label("Patient")
        toolbar_layout.addWidget(patient_label)
        self.patient_entry = QLineEdit()
        self.patient_entry.setFixedHeight(50)
        self.patient_entry.setMinimumWidth(120)
        self.patient_entry.setMaximumWidth(220)
        self.patient_entry.setAccessibleName("Patient ID")
        self.patient_entry.setToolTip("Enter a patient ID, then click away or press Enter or Escape to load")
        self.patient_entry.returnPressed.connect(self.select_patient)
        self.patient_entry.editingFinished.connect(self.commit_patient)
        self.patient_entry.textChanged.connect(self.update_controls)
        patient_label.setBuddy(self.patient_entry)
        toolbar_layout.addWidget(self.patient_entry)
        self.clear_data_button = QPushButton("Clear data")
        self.delete_patient_button = QPushButton("Delete patient")
        for button, keep_patient in ((self.clear_data_button, True), (self.delete_patient_button, False)):
            button.setObjectName("patientAction")
            button.setFixedHeight(42)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, keep=keep_patient: self.manage_patient(keep_patient=keep))
            toolbar_layout.addWidget(button)
        toolbar_layout.addStretch()
        toolbar_layout.addWidget(self.randomize_button)
        outer.addWidget(toolbar)
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        outer.addWidget(divider)

        self.stage = QVBoxLayout()
        self.stage.setContentsMargins(56, 40, 56, 40)
        self.stage.setSpacing(24)
        self.card = Flashcard(self)
        self.stage.addWidget(self.card, 1)
        navigation = QHBoxLayout()
        navigation.setSpacing(16)
        navigation.addStretch()
        self.previous = self.navigation_button("◀", "Previous card", lambda: self.move_card(-1))
        navigation.addWidget(self.previous)
        self.play_button = QPushButton("▶  Play")
        self.play_button.setObjectName("play")
        self.play_button.setFixedSize(140, 64)
        self.play_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_button.clicked.connect(self.toggle_recording)
        navigation.addWidget(self.play_button)
        self.next = self.navigation_button("▶", "Next card", lambda: self.move_card(1))
        navigation.addWidget(self.next)
        navigation.addStretch()
        self.stage.addLayout(navigation)
        index_row = QHBoxLayout()
        index_row.setSpacing(12)
        index_row.addStretch()
        index_row.addWidget(self.muted_label("Card"))
        self.jump_entry = QLineEdit()
        self.jump_entry.setFixedSize(104, 58)
        self.jump_entry.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.jump_entry.setAccessibleName("Card number")
        self.jump_entry.setToolTip("Enter a card number, then click away or press Enter to jump")
        self.jump_entry.returnPressed.connect(self.jump)
        self.jump_entry.editingFinished.connect(self.commit_jump)
        index_row.addWidget(self.jump_entry)
        index_row.addWidget(self.muted_label(f"/ {len(utterances)}"))
        index_row.addStretch()
        self.stage.addLayout(index_row)
        outer.addLayout(self.stage, 1)
        if not native_frame:
            edge = Qt.Edge
            cursor = Qt.CursorShape
            for edges, shape in (
                (edge.LeftEdge, cursor.SizeHorCursor),
                (edge.RightEdge, cursor.SizeHorCursor),
                (edge.TopEdge, cursor.SizeVerCursor),
                (edge.BottomEdge, cursor.SizeVerCursor),
                (edge.TopEdge | edge.LeftEdge, cursor.SizeFDiagCursor),
                (edge.TopEdge | edge.RightEdge, cursor.SizeBDiagCursor),
                (edge.BottomEdge | edge.LeftEdge, cursor.SizeBDiagCursor),
                (edge.BottomEdge | edge.RightEdge, cursor.SizeFDiagCursor),
            ):
                self.grips.append(ResizeGrip(self, edges, shape))
        self.update_controls()
        self.patient_entry.setFocus()
        # Buttons can consume arrow keys for focus traversal, so intercept
        # navigation before dispatch, including inputs, scoped to this window.
        QApplication.instance().installEventFilter(self)

    @staticmethod
    def muted_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("muted")
        return label

    def navigation_button(self, text, label, action) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("navigation")
        button.setFixedSize(80, 64)
        button.setAccessibleName(label)
        button.setToolTip(label)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(action)
        return button

    @staticmethod
    def make_icon() -> QIcon:
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QPen(QColor("#168bdf"), 4))
        painter.drawRoundedRect(QRectF(5, 10, 54, 44), 6, 6)
        painter.setPen(QPen(QColor("#384150"), 3))
        painter.drawLine(18, 26, 46, 26)
        painter.drawLine(18, 38, 38, 38)
        painter.end()
        return QIcon(pixmap)

    def toggle_maximize(self) -> None:
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if self.isMinimized() and self.recording_state != "paused":
                self.pause_recording()
            if self.titlebar is not None:
                maximized = self.isMaximized()
                button = self.titlebar.maximize_button
                button.setIcon(self.style().standardIcon(
                    QStyle.StandardPixmap.SP_TitleBarNormalButton if maximized
                    else QStyle.StandardPixmap.SP_TitleBarMaxButton))
                button.setToolTip("Restore" if maximized else "Maximize")
                button.setAccessibleName(button.toolTip())
            self.position_grips()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        scale = max(0.65, min(self.width() / 1280, self.height() / 800, 2.0))
        self.stage.setContentsMargins(round(56 * scale), round(40 * scale),
                                     round(56 * scale), round(40 * scale))
        self.stage.setSpacing(round(16 * scale))
        self.position_grips()

    def position_grips(self) -> None:
        width, height = self.width(), self.height()
        for grip in self.grips:
            grip.setVisible(not self.isMaximized())
            left = bool(grip.edges & Qt.Edge.LeftEdge)
            right = bool(grip.edges & Qt.Edge.RightEdge)
            top = bool(grip.edges & Qt.Edge.TopEdge)
            bottom = bool(grip.edges & Qt.Edge.BottomEdge)
            if (left or right) and (top or bottom):
                grip.setGeometry(0 if left else width - 10, 0 if top else height - 10, 10, 10)
            elif left or right:
                grip.setGeometry(0 if left else width - 5, 10, 5, max(0, height - 20))
            else:
                grip.setGeometry(10, 0 if top else height - 5, max(0, width - 20), 5)
            grip.raise_()

    def update_controls(self, _text: str = "") -> None:
        # Patient edits take effect on commit; navigation stays disabled until
        # the displayed ID matches the loaded patient.
        active = self.patient_id is not None and self.patient_entry.text().strip() == self.patient_id
        if not self.patient_entry.text().strip() and self.card.text:
            self.card.set_text("")
        elif active and not self.card.text and self.pending_navigation is None:
            self.card.set_text(self.utterances[self.card_order[self.card_number - 1] - 1])
        navigating = active and self.recording_state != "countdown" and not self.navigation_timer.isActive()
        self.previous.setEnabled(navigating and self.card_number > 1)
        self.next.setEnabled(navigating and self.card_number < len(self.utterances))
        self.jump_entry.setEnabled(active and self.recording_state != "countdown"
                                   and not self.navigation_timer.isActive())
        self.patient_entry.setEnabled(self.recording_state == "paused")
        managing = active and self.recording_state == "paused" and not self.navigation_timer.isActive()
        self.randomize_button.setEnabled(managing and len(self.utterances) > 1)
        self.clear_data_button.setEnabled(managing)
        self.delete_patient_button.setEnabled(managing)
        self.play_button.setEnabled(active or self.recording_state != "paused")
        self.play_button.setText("▶  Play" if self.recording_state == "paused" else "Ⅱ  Pause")
        self.play_button.setAccessibleName("Play recording" if self.recording_state == "paused"
                                          else "Pause recording")
        self.play_button.setToolTip("Start after a three-second countdown (Space)" if self.recording_state == "paused"
                                   else "Pause and discard the current card's timestamps (Space)")

    def toggle_recording(self) -> None:
        if self.recording_state != "paused":
            self.pause_recording()
            return
        if self.patient_id is None or self.patient_entry.text().strip() != self.patient_id:
            return
        self.cancel_navigation()
        self.recording_state = "countdown"
        self.countdown_deadline = time.monotonic() + COUNTDOWN_SECONDS
        self.card.recording_state = "countdown"
        self.card.countdown_number = COUNTDOWN_SECONDS
        self.countdown_timer.start()
        self.card.update()
        self.update_controls()
        self.card.setFocus()

    def manage_patient(self, *, keep_patient: bool) -> None:
        patient_id = self.patient_id
        if (patient_id is None or self.patient_entry.text().strip() != patient_id
                or self.recording_state != "paused" or self.navigation_timer.isActive()):
            return
        title = "Clear patient data" if keep_patient else "Delete patient"
        message = (f"Clear all progress and recorded timestamps for patient {patient_id!r} "
                   "and saved card orders across all utterance lists?\n\n"
                   "The patient ID will be kept and reset to card 1 in the original order."
                   if keep_patient else
                   f"Delete patient {patient_id!r} and all their progress and recorded "
                   "timestamps and saved card orders across all utterance lists?")
        answer = QMessageBox.question(self, title, message + "\n\nThis cannot be undone.",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.remove_patient_data(patient_id, keep_patient=keep_patient)
        except (sqlite3.Error, ValueError) as exc:
            QMessageBox.critical(self, "Could not delete patient data", str(exc))
            return
        self.cancel_navigation()
        self.card_order = list(range(1, len(self.utterances) + 1))
        if keep_patient:
            self.render(1)
        else:
            self.patient_id = None
            self.card_number = 1
            self.patient_entry.clear()
            self.jump_entry.clear()
            self.card.set_text("")
            self.update_controls()
        self.deselect_controls()

    def randomize_cards(self) -> None:
        if (self.patient_id is None or self.patient_entry.text().strip() != self.patient_id
                or self.recording_state != "paused" or self.navigation_timer.isActive()):
            return
        answer = QMessageBox.question(
            self, "Shuffle patient cards",
            f"Shuffle cards for patient {self.patient_id!r}?\n\n"
            "This will reset their saved ordering to a new shuffled order and return to index 1. "
            "Existing recordings will be kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            order = self.store.randomize_order(self.patient_id, self.corpus, len(self.utterances))
        except (sqlite3.Error, ValueError) as exc:
            QMessageBox.critical(self, "Could not randomize cards", str(exc))
            return
        self.card_order = order
        self.render(1)
        self.deselect_controls()

    def countdown_tick(self) -> None:
        if self.recording_state != "countdown":
            return
        remaining = self.countdown_deadline - time.monotonic()
        if remaining > 0:
            self.card.countdown_number = math.ceil(remaining)
        else:
            self.countdown_timer.stop()
            self.recording_state = "recording"
            self.card.recording_state = "recording"
            self.recording_id = uuid.uuid4().hex
            self.view_started_at = round(time.time() * 1000)
            self.update_controls()
        self.card.update()

    def pause_recording(self) -> None:
        self.countdown_timer.stop()
        self.cancel_navigation()
        self.recording_state = "paused"
        self.card.recording_state = "paused"
        # Only completed cards are persisted. Dropping this pending interval
        # deletes the current card's timestamps without touching earlier visits.
        self.view_started_at = None
        self.recording_id = None
        self.card.update()
        self.update_controls()

    def closeEvent(self, event) -> None:
        self.pause_recording()
        self.cancel_navigation()
        super().closeEvent(event)

    def commit_patient(self) -> None:
        if self.committing_patient or self.recording_state != "paused":
            return
        if not self.patient_entry.text().strip():
            self.cancel_navigation()
            self.patient_id = None
            self.card_number = 1
            self.card.set_text("")
            self.jump_entry.clear()
            self.update_controls()
            return
        self.select_patient(focus_card=False)

    def select_patient(self, *, focus_card: bool = True) -> None:
        if self.committing_patient:
            return
        patient_id = self.patient_entry.text().strip()
        if patient_id == self.patient_id:
            self.patient_entry.setText(patient_id)
            if focus_card:
                self.card.setFocus()
            return
        self.committing_patient = True
        try:
            if not patient_id or len(patient_id) > 80 or any(ord(c) < 32 for c in patient_id):
                self.patient_entry.setText(self.patient_id or "")
                QMessageBox.warning(self, "Invalid patient", "Enter a patient ID of 1–80 printable characters.")
                return
            if self.recording_state != "paused":
                self.pause_recording()
            self.cancel_navigation()
            try:
                if patient_id not in self.store.patients():
                    self.store.add_patient(patient_id)
                card_number = self.store.position(patient_id, self.corpus)
                if not 1 <= card_number <= len(self.utterances):
                    raise ValueError("Saved card number is outside the utterance list.")
                order = self.store.card_order(patient_id, self.corpus, len(self.utterances))
                self.store.save(patient_id, self.corpus, card_number)
            except (sqlite3.Error, ValueError) as exc:
                self.patient_entry.setText(self.patient_id or "")
                self.update_controls()
                self.database_error(exc)
                return
            self.patient_id = patient_id
            self.card_order = order
            self.patient_entry.setText(patient_id)
            self.render(card_number)
            if focus_card:
                self.card.setFocus()
        finally:
            self.committing_patient = False

    def render(self, card_number: int) -> None:
        self.card_number = card_number
        self.card.set_text(self.utterances[self.card_order[card_number - 1] - 1])
        self.jump_entry.setText(str(card_number))
        self.update_controls()

    def show_card(self, card_number: int, *, ended_at_ms: int | None = None) -> None:
        self.cancel_navigation()
        if (self.patient_id is None or self.patient_entry.text().strip() != self.patient_id
                or not 1 <= card_number <= len(self.utterances)
                or self.recording_state == "countdown" or card_number == self.card_number):
            return
        try:
            now = round(time.time() * 1000)
            if self.recording_state == "recording":
                self.store.save_recorded_transition(
                    self.patient_id, self.corpus, card_number, self.recording_id,
                    self.card_number, self.utterances[self.card_order[self.card_number - 1] - 1],
                    self.view_started_at, now if ended_at_ms is None else ended_at_ms,
                    source_card_number=self.card_order[self.card_number - 1])
            else:
                self.store.save(self.patient_id, self.corpus, card_number)
        except sqlite3.Error as exc:
            self.database_error(exc)
            return
        if self.recording_state == "recording":
            self.view_started_at = now if ended_at_ms is None else ended_at_ms
        self.render(card_number)

    def move_card(self, step: int) -> None:
        pressed_at_ms = round(time.time() * 1000)
        if self.navigation_timer.isActive() or self.recording_state == "countdown":
            return
        self.deselect_controls()
        target = self.card_number + step
        if (self.patient_id is None or self.patient_entry.text().strip() != self.patient_id
                or not 1 <= target <= len(self.utterances)):
            return
        if self.recording_state == "paused":
            self.show_card(target)
            return
        # Split the blank transition evenly between the two recorded cards.
        boundary_ms = pressed_at_ms + round(CARD_WAIT_MS / 2)
        self.pending_navigation = (self.patient_id, self.card_number, target, boundary_ms)
        self.card.set_text("")
        self.navigation_timer.start(CARD_WAIT_MS)
        self.update_controls()

    def complete_navigation(self) -> None:
        pending = self.pending_navigation
        self.pending_navigation = None
        if pending is not None:
            patient_id, source, target, boundary_ms = pending
            self.card.set_text(self.utterances[self.card_order[self.card_number - 1] - 1])
            if self.patient_id == patient_id and self.card_number == source:
                self.show_card(target, ended_at_ms=boundary_ms)
        self.update_controls()

    def cancel_navigation(self) -> None:
        pending = self.pending_navigation is not None
        self.navigation_timer.stop()
        self.pending_navigation = None
        if pending:
            self.card.set_text(self.utterances[self.card_order[self.card_number - 1] - 1])
            self.update_controls()

    def deselect_controls(self) -> None:
        self.patient_entry.deselect()
        self.jump_entry.deselect()
        # Moving focus to the window commits fields via editingFinished without
        # leaving another control selected.
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def eventFilter(self, watched, event) -> bool:
        if event.type() not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
                               QEvent.Type.MouseButtonPress):
            return super().eventFilter(watched, event)
        in_window = isinstance(watched, QWidget) and QWidget.window(watched) is self
        if event.type() == QEvent.Type.MouseButtonPress:
            if in_window:
                control = watched
                while control is not None and control is not self:
                    if isinstance(control, (QPushButton, QLineEdit)):
                        break
                    control = control.parentWidget()
                else:
                    self.deselect_controls()
            return super().eventFilter(watched, event)
        if (in_window and event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and event.key() == Qt.Key.Key_Space):
            if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
                if self.patient_entry.hasFocus():
                    self.commit_patient()
                if self.jump_entry.hasFocus():
                    self.commit_jump()
                if self.play_button.isEnabled():
                    self.toggle_recording()
            event.accept()
            return True
        if (in_window and event.type() == QEvent.Type.KeyPress
                and event.key() == Qt.Key.Key_Escape):
            self.deselect_controls()
            event.accept()
            return True
        if (event.type() == QEvent.Type.KeyPress
                and in_window
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)):
            if self.jump_entry.hasFocus():
                self.commit_jump()
            self.move_card(-1 if event.key() == Qt.Key.Key_Left else 1)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def jump(self) -> None:
        self.commit_jump()
        self.card.setFocus()

    def commit_jump(self) -> None:
        if self.committing_jump:
            return
        if self.patient_id is None or self.patient_entry.text().strip() != self.patient_id:
            self.jump_entry.setText(str(self.card_number) if self.patient_id else "")
            return
        value = self.jump_entry.text().strip()
        if value == str(self.card_number):
            self.jump_entry.setText(str(self.card_number))
            return
        self.committing_jump = True
        try:
            try:
                card_number = int(value)
                if not 1 <= card_number <= len(self.utterances):
                    raise ValueError
            except ValueError:
                self.jump_entry.setText(str(self.card_number))
                QMessageBox.warning(self, "Invalid card number",
                                    f"Enter a whole number from 1 to {len(self.utterances):,}.")
                return
            self.show_card(card_number)
            # Failed saves must leave both the text and index on the saved card.
            self.jump_entry.setText(str(self.card_number))
        finally:
            self.committing_jump = False

    def database_error(self, exc: Exception) -> None:
        QMessageBox.critical(self, "Could not save or restore progress",
                             f"The card was not changed.\n\n{exc}")
