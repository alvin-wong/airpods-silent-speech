"""Headless regression checks: python -m unittest discover -s src/data_collection -v."""

import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from flashcards import PatientStore, load_utterances
from qt_ui import CARD_WAIT_MS, FlashcardApp, configure_application


class FlashcardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_application(cls.app)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.database = Path(self.directory.name) / "patients.sqlite3"
        self.store = PatientStore(self.database)
        self.window = FlashcardApp(["first", "second", "third"], "corpus", self.store)
        self.window.resize(1000, 625)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.store.close()
        self.directory.cleanup()

    def select(self, patient="P001"):
        self.window.patient_entry.setText(patient)
        QTest.keyClick(self.window.patient_entry, Qt.Key.Key_Return)
        self.app.processEvents()

    def test_window_positioning_does_not_trigger_card_navigation(self):
        self.select()
        self.window.move(100, 120)
        self.assertEqual(self.window.pos(), QPoint(100, 120))
        self.window.move(QPoint(140, 160))
        self.assertEqual(self.window.pos(), QPoint(140, 160))
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.store.position("P001", "corpus"), 1)

    def test_normal_frameless_window_keeps_window_manager_integration(self):
        flags = self.window.windowFlags()
        self.assertTrue(flags & Qt.WindowType.FramelessWindowHint)
        self.assertFalse(flags & Qt.WindowType.X11BypassWindowManagerHint)
        self.assertEqual(self.window.windowType(), Qt.WindowType.Window)
        self.window.showMinimized()
        self.assertTrue(self.window.isMinimized())
        self.window.showNormal()
        self.window.toggle_maximize()
        self.assertTrue(self.window.isMaximized())
        self.window.toggle_maximize()
        self.assertFalse(self.window.isMaximized())

    def test_navigation_and_progress_survive_restart(self):
        self.assertFalse(self.window.next.isEnabled())
        self.select()
        self.assertFalse(self.window.previous.isEnabled())
        QTest.mouseClick(self.window.next, Qt.MouseButton.LeftButton)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card.text, "second")
        self.assertEqual(self.store.position("P001", "corpus"), 2)
        reader = PatientStore(self.database)
        try:
            self.assertEqual(reader.position("P001", "corpus"), 2)
        finally:
            reader.close()
        self.select("P002")
        self.assertEqual(self.window.card_number, 1)
        self.select()
        self.assertEqual(self.window.card_number, 2)
        self.window.jump_entry.setText("3")
        QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Return)
        self.assertEqual(self.window.card.text, "third")
        self.assertFalse(self.window.next.isEnabled())

    def test_arrow_keys_navigate_even_when_inputs_have_focus(self):
        self.select()
        QTest.keyClick(self.window.card, Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 2)
        QTest.qWait(270)
        self.window.jump_entry.setFocus()
        QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 3)
        QTest.qWait(270)
        self.window.patient_entry.setFocus()
        QTest.keyClick(self.window.patient_entry, Qt.Key.Key_Left)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 2)
        self.window.patient_entry.setText("P002")
        self.assertFalse(self.window.next.isEnabled())
        self.window.patient_entry.setFocus()
        QTest.keyClick(self.window.patient_entry, Qt.Key.Key_Right)
        self.assertEqual(self.store.position("P001", "corpus"), 2)

    def test_arrow_from_card_input_commits_edited_number_before_navigation(self):
        self.select()
        self.edit_card_number("2")
        QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 3)
        self.assertEqual(self.window.jump_entry.text(), "3")
        self.assertEqual(self.store.position("P001", "corpus"), 3)

    def test_invalid_jump_and_save_error_leave_current_card(self):
        self.select()
        with patch("qt_ui.QMessageBox.warning") as warning:
            for value in ("0", "4", "abc", "1.5"):
                self.window.jump_entry.setText(value)
                self.window.jump()
            self.assertEqual(warning.call_count, 4)
        with patch.object(self.store, "save", side_effect=sqlite3.OperationalError("disk full")):
            with patch("qt_ui.QMessageBox.critical") as error:
                self.window.move_card(1)
                QTest.qWait(CARD_WAIT_MS + 50)
                error.assert_called_once()
        self.assertEqual(self.window.card_number, 1)

    def test_arrows_navigate_from_buttons_and_at_list_boundaries(self):
        self.select()
        self.window.next.setFocus()
        QTest.keyClick(self.window.next, Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 2)
        QTest.qWait(270)
        QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 3)
        QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 3)
        QTest.qWait(270)
        QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Left)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 2)

    def edit_card_number(self, value):
        self.window.jump_entry.setFocus()
        self.window.jump_entry.selectAll()
        QTest.keyClicks(self.window.jump_entry, value)

    def test_card_number_commits_on_focus_loss_and_enter_only_once(self):
        self.select()
        self.edit_card_number("3")
        with patch.object(self.store, "save", wraps=self.store.save) as save:
            QTest.mouseClick(self.window.card, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            save.assert_called_once_with("P001", "corpus", 3)
        self.assertEqual(self.window.card_number, 3)
        self.assertEqual(self.window.jump_entry.text(), "3")
        self.edit_card_number("2")
        with patch.object(self.store, "save", wraps=self.store.save) as save:
            QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Return)
            self.app.processEvents()
            save.assert_called_once_with("P001", "corpus", 2)

    def test_invalid_or_unsaved_card_number_reverts_on_focus_loss(self):
        self.select()
        self.edit_card_number("999")
        with patch("qt_ui.QMessageBox.warning") as warning:
            self.window.card.setFocus()
            self.app.processEvents()
            warning.assert_called_once()
        self.assertEqual(self.window.jump_entry.text(), "1")
        self.edit_card_number("2")
        with patch.object(self.store, "save", side_effect=sqlite3.OperationalError("disk full")):
            with patch("qt_ui.QMessageBox.critical") as error:
                self.window.card.setFocus()
                self.app.processEvents()
                error.assert_called_once()
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.window.jump_entry.text(), "1")
        self.assertEqual(self.store.position("P001", "corpus"), 1)

    def test_controls_stay_below_card_and_long_text_fits(self):
        self.select()
        for width, height in ((640, 400), (1000, 625), (1600, 1000)):
            self.window.resize(width, height)
            self.window.card.set_text("A long utterance with several words to wrap. " * 12)
            self.app.processEvents()
            self.assertGreater(self.window.previous.y(), self.window.card.geometry().bottom())
            self.assertLessEqual(self.window.card.text_height,
                                 self.window.card.height() - 2 * self.window.card.padding)
            # Exercise the real QPainter path without opening a display.
            image = self.window.card.grab().toImage()
            self.assertFalse(image.isNull())

    def test_corpus_order_and_fingerprint_remain_compatible(self):
        path = Path(self.directory.name) / "utterances.txt"
        path.write_text("first\nsecond\n", encoding="utf-8")
        cards, original = load_utterances(path)
        self.assertEqual(cards, ["first", "second"])
        path.write_text("second\nfirst\n", encoding="utf-8")
        self.assertNotEqual(load_utterances(path)[1], original)
        path.write_text("first\n\nsecond\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_utterances(path)

    def views(self):
        return self.store.connection.execute(
            "SELECT patient_id, card_number, started_unix_ms, ended_unix_ms, recording_id "
            "FROM card_views ORDER BY id"
        ).fetchall()

    def start_recording(self, unix_time=1700000000.25):
        with patch("qt_ui.time.monotonic", return_value=100):
            self.window.toggle_recording()
        with patch("qt_ui.time.monotonic", return_value=103):
            with patch("qt_ui.time.time", return_value=unix_time):
                self.window.countdown_tick()

    def test_navigation_waits_before_changing_card_and_ignores_extra_presses(self):
        self.select()
        self.start_recording()
        QTest.mouseClick(self.window.next, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.card.text, "")
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.store.position("P001", "corpus"), 1)
        self.assertFalse(self.window.next.isEnabled())
        QTest.qWait(150)
        self.assertEqual(self.window.card.text, "")
        self.assertEqual(self.window.card_number, 1)
        QTest.keyClick(self.window, Qt.Key.Key_Right)
        QTest.qWait(CARD_WAIT_MS)
        self.assertEqual(self.window.card_number, 2)
        self.assertEqual(self.window.card.text, "second")
        self.assertTrue(self.window.next.isEnabled())
        QTest.keyClick(self.window, Qt.Key.Key_Left)
        self.assertEqual(self.window.card_number, 2)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 1)

    def test_countdown_is_three_seconds_and_can_be_cancelled(self):
        self.select()
        self.assertEqual(self.window.card.recording_state, "paused")
        with patch("qt_ui.time.monotonic", return_value=100):
            self.window.toggle_recording()
        self.assertEqual(self.window.card.countdown_number, 3)
        self.assertFalse(self.window.next.isEnabled())
        self.window.show_card(2)
        self.assertEqual(self.window.card_number, 1)
        for now, expected in ((101, 2), (102, 1), (102.99, 1)):
            with patch("qt_ui.time.monotonic", return_value=now):
                self.window.countdown_tick()
            self.assertEqual(self.window.card.countdown_number, expected)
            self.assertEqual(self.window.recording_state, "countdown")
            self.assertIsNone(self.window.view_started_at)
        self.assertEqual(self.views(), [])
        self.window.toggle_recording()
        self.window.countdown_tick()
        self.assertEqual(self.window.recording_state, "paused")
        self.assertFalse(self.window.countdown_timer.isActive())
        self.assertEqual(self.views(), [])

    def test_recorded_intervals_persist_and_pause_discards_only_current_visit(self):
        self.select()
        self.start_recording()
        self.assertEqual(self.window.recording_state, "recording")
        self.assertEqual(self.window.card.recording_state, "recording")
        self.assertEqual(self.views(), [])
        with patch("qt_ui.time.time", return_value=1700000002.5):
            self.window.show_card(2)
        rows = self.views()
        self.assertEqual(rows[0][:4], ("P001", 1, 1700000000250, 1700000002500))
        recording_id = rows[0][4]
        with patch("qt_ui.time.time", return_value=1700000004.75):
            self.window.show_card(1)
        self.window.toggle_recording()
        self.assertIsNone(self.window.view_started_at)
        self.assertEqual(self.window.card.recording_state, "paused")
        self.assertEqual([row[1] for row in self.views()], [1, 2])
        self.assertEqual(self.views()[1][2:4], (1700000002500, 1700000004750))
        self.assertEqual(self.views()[1][4], recording_id)
        self.window.show_card(3)
        self.assertEqual(len(self.views()), 2)
        reader = PatientStore(self.database)
        try:
            self.assertEqual(reader.connection.execute("SELECT count(*) FROM card_views").fetchone()[0], 2)
        finally:
            reader.close()
        self.start_recording(1700000010)
        self.assertEqual(self.window.view_started_at, 1700000010000)
        self.assertNotEqual(self.window.recording_id, recording_id)

    def test_recording_transition_rolls_back_if_progress_save_fails(self):
        self.select()
        self.start_recording()
        with patch.object(self.store, "_save_position", side_effect=sqlite3.OperationalError("disk full")):
            with patch("qt_ui.QMessageBox.critical"):
                self.window.show_card(2)
        self.assertEqual(self.views(), [])
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.window.view_started_at, 1700000000250)
        self.assertEqual(self.store.position("P001", "corpus"), 1)

    def test_close_and_minimize_discard_current_recording_and_countdown(self):
        self.select()
        self.start_recording()
        self.window.showMinimized()
        self.app.processEvents()
        self.assertEqual(self.window.recording_state, "paused")
        self.assertIsNone(self.window.view_started_at)
        self.assertEqual(self.views(), [])
        self.window.showNormal()
        self.start_recording()
        self.window.close()
        self.assertIsNone(self.window.view_started_at)
        self.assertEqual(self.views(), [])

    def test_recording_controls_share_row_and_index_is_below(self):
        self.select()
        self.assertEqual(self.window.previous.y(), self.window.play_button.y())
        self.assertEqual(self.window.next.y(), self.window.play_button.y())
        self.assertGreater(self.window.jump_entry.y(), self.window.play_button.geometry().bottom())

    def test_card_is_blank_until_patient_loads_and_when_id_is_cleared(self):
        self.assertEqual(self.window.card.text, "")
        self.assertIsNone(self.window.patient_id)
        QTest.mouseClick(self.window.card, Qt.MouseButton.LeftButton)
        self.assertIsNone(self.window.patient_id)
        self.select()
        self.assertEqual(self.window.card.text, "first")
        self.window.patient_entry.setFocus()
        self.window.patient_entry.clear()
        self.assertEqual(self.window.card.text, "")
        self.window.card.setFocus()
        self.assertIsNone(self.window.patient_id)
        self.assertFalse(self.window.play_button.isEnabled())

    def test_countdown_image_does_not_contain_utterance_text(self):
        self.select()
        self.window.toggle_recording()
        self.window.card.set_text("A secret utterance that must not show through")
        first = self.window.card.grab().toImage()
        self.window.card.set_text("Entirely different hidden words")
        second = self.window.card.grab().toImage()
        self.assertEqual(first, second)
        self.window.pause_recording()
        self.assertNotEqual(first, self.window.card.grab().toImage())

    def test_patient_loads_on_focus_loss_and_escape_without_duplicate_saves(self):
        self.store.add_patient("P002")
        self.store.save("P002", "corpus", 3)
        self.window.patient_entry.setText("P002")
        with patch.object(self.store, "save", wraps=self.store.save) as save:
            QTest.mouseClick(self.window.card, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            save.assert_called_once_with("P002", "corpus", 3)
        self.assertEqual(self.window.patient_id, "P002")
        self.assertEqual(self.window.card_number, 3)
        self.window.patient_entry.setFocus()
        self.window.patient_entry.setText("P003")
        with patch.object(self.store, "save", wraps=self.store.save) as save:
            QTest.keyClick(self.window.patient_entry, Qt.Key.Key_Escape)
            self.app.processEvents()
            save.assert_called_once_with("P003", "corpus", 1)
        self.assertEqual(self.window.patient_id, "P003")
        self.assertEqual(self.window.card_number, 1)
        self.window.patient_entry.setFocus()
        self.window.patient_entry.setText("P004")
        with patch.object(self.store, "save", wraps=self.store.save) as save:
            QTest.keyClick(self.window.patient_entry, Qt.Key.Key_Return)
            self.app.processEvents()
            save.assert_called_once_with("P004", "corpus", 1)

    def test_space_toggles_recording_from_inputs_and_buttons_once_per_press(self):
        self.select()
        for widget in (self.window.card, self.window.patient_entry,
                       self.window.jump_entry, self.window.play_button, self.window.next):
            widget.setFocus()
            QTest.keyClick(widget, Qt.Key.Key_Space)
            self.assertEqual(self.window.recording_state, "countdown")
            repeat = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space,
                               Qt.KeyboardModifier.NoModifier, " ", True)
            self.app.sendEvent(self.window.card, repeat)
            self.assertEqual(self.window.recording_state, "countdown")
            QTest.keyClick(self.window.card, Qt.Key.Key_Space)
            self.assertEqual(self.window.recording_state, "paused")
        self.start_recording()
        self.window.next.setFocus()
        QTest.keyClick(self.window.next, Qt.Key.Key_Space)
        self.assertEqual(self.window.recording_state, "paused")
        self.assertIsNone(self.window.view_started_at)

    def test_background_click_and_escape_deselect_controls_and_commit_edits(self):
        self.select()
        self.window.play_button.setFocus()
        self.assertTrue(self.window.play_button.hasFocus())
        QTest.mouseClick(self.window, Qt.MouseButton.LeftButton, pos=QPoint(20, 200))
        self.assertTrue(self.window.hasFocus())
        self.window.patient_entry.setFocus()
        self.window.patient_entry.setText("P002")
        self.window.patient_entry.selectAll()
        QTest.keyClick(self.window.patient_entry, Qt.Key.Key_Escape)
        self.assertEqual(self.window.patient_id, "P002")
        self.assertTrue(self.window.hasFocus())
        self.assertFalse(self.window.patient_entry.hasSelectedText())
        self.edit_card_number("3")
        QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Escape)
        self.assertEqual(self.window.card_number, 3)
        self.assertTrue(self.window.hasFocus())
        self.window.play_button.setFocus()
        QTest.keyClick(self.window.play_button, Qt.Key.Key_Escape)
        self.assertTrue(self.window.hasFocus())

    def test_pending_navigation_is_cancelled_by_patient_change_and_direct_jump(self):
        self.select()
        self.start_recording()
        self.window.move_card(1)
        self.window.pause_recording()
        self.select("P002")
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.store.position("P001", "corpus"), 1)
        self.start_recording()
        self.window.move_card(1)
        self.window.show_card(3)
        QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.window.card_number, 3)

    def test_paused_arrows_change_card_and_bookmark_immediately(self):
        self.select()
        QTest.keyClick(self.window, Qt.Key.Key_Right)
        self.assertEqual(self.window.card_number, 2)
        self.assertEqual(self.store.position("P001", "corpus"), 2)
        self.assertFalse(self.window.navigation_timer.isActive())
        QTest.mouseClick(self.window.previous, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.store.position("P001", "corpus"), 1)

    def test_recording_splits_transition_gap_and_stores_integer_milliseconds(self):
        self.select()
        self.start_recording()
        with patch("qt_ui.time.time", return_value=1700000002.0):
            self.window.move_card(1)
        self.assertEqual(self.views(), [])
        with patch("qt_ui.time.time", return_value=1700000002.25):
            QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.views()[0][2:4], (1700000000250, 1700000002000 + round(CARD_WAIT_MS / 2)))
        self.assertEqual(self.window.view_started_at, self.views()[0][3])
        with patch("qt_ui.time.time", return_value=1700000004.0):
            self.window.move_card(1)
        with patch("qt_ui.time.time", return_value=1700000004.25):
            QTest.qWait(CARD_WAIT_MS + 50)
        self.assertEqual(self.views()[1][2:4], (1700000002000 + round(CARD_WAIT_MS / 2),
                                                    1700000004000 + round(CARD_WAIT_MS / 2)))
        self.assertEqual(self.views()[1][2] - self.views()[0][3], 0)
        self.assertTrue(all(type(value) is int for row in self.views() for value in row[2:4]))


    def test_patient_actions_confirm_before_clearing_or_deleting(self):
        self.select()
        self.store.add_patient("P002")
        self.store.save("P002", "corpus", 3)
        self.store.save_recorded_transition("P001", "corpus", 2, "recording", 1,
                                           "first", 1000, 1002)
        self.window.render(2)
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.No) as confirm:
            QTest.mouseClick(self.window.clear_data_button, Qt.MouseButton.LeftButton)
            confirm.assert_called_once()
            self.assertIn("P001", confirm.call_args.args[2])
            self.assertEqual(confirm.call_args.args[-1], QMessageBox.StandardButton.No)
        self.assertEqual(len(self.views()), 1)
        self.assertEqual(self.window.card_number, 2)
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            QTest.mouseClick(self.window.clear_data_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.patient_id, "P001")
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.views(), [])
        self.assertEqual(self.store.patients(), ["P001", "P002"])
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.No):
            QTest.mouseClick(self.window.delete_patient_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.store.patients(), ["P001", "P002"])
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            QTest.mouseClick(self.window.delete_patient_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.store.patients(), ["P002"])
        self.assertEqual(self.store.position("P002", "corpus"), 3)
        self.assertIsNone(self.window.patient_id)
        self.assertEqual(self.window.patient_entry.text(), "")
        self.assertEqual(self.window.card.text, "")

    def test_patient_actions_share_patient_row_and_are_locked_during_recording(self):
        self.assertFalse(self.window.clear_data_button.isEnabled())
        self.assertFalse(self.window.delete_patient_button.isEnabled())
        self.select()
        self.assertTrue(self.window.clear_data_button.isEnabled())
        self.assertEqual(self.window.clear_data_button.parentWidget(), self.window.patient_entry.parentWidget())
        self.start_recording()
        self.assertFalse(self.window.clear_data_button.isEnabled())
        self.assertFalse(self.window.delete_patient_button.isEnabled())
        with patch("qt_ui.QMessageBox.question") as confirm:
            self.window.manage_patient(keep_patient=False)
            confirm.assert_not_called()

    def test_shuffle_is_right_of_patient_actions_and_restores_order_per_patient(self):
        self.select()
        self.assertGreater(self.window.randomize_button.x(), self.window.delete_patient_button.x())
        self.assertEqual(self.window.randomize_button.text(), "Shuffle")
        self.assertEqual(self.window.randomize_button.parentWidget(), self.window.patient_entry.parentWidget())
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes), patch("flashcards.random.SystemRandom.shuffle", side_effect=lambda order: order.reverse()):
            QTest.mouseClick(self.window.randomize_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.card_order, [3, 2, 1])
        self.assertEqual(self.window.card_number, 1)
        self.assertEqual(self.window.card.text, "third")
        self.window.show_card(3)
        self.assertEqual(self.window.card.text, "first")
        self.select("P002")
        self.assertEqual(self.window.card_order, [1, 2, 3])
        self.select()
        self.assertEqual(self.window.card_order, [3, 2, 1])
        self.assertEqual(self.window.card_number, 3)
        reader = PatientStore(self.database)
        try:
            self.assertEqual(reader.card_order("P001", "corpus", 3), [3, 2, 1])
            self.assertEqual(reader.position("P001", "corpus"), 3)
        finally:
            reader.close()
        self.start_recording()
        self.assertFalse(self.window.randomize_button.isEnabled())
        self.window.randomize_cards()
        self.assertEqual(self.window.card_order, [3, 2, 1])

    def test_shuffle_confirmation_cancel_preserves_order_and_position(self):
        self.select()
        self.window.show_card(2)
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.No) as confirm:
            self.window.randomize_cards()
        self.assertIn("reset their saved ordering", confirm.call_args.args[2])
        self.assertEqual(confirm.call_args.args[-1], QMessageBox.StandardButton.No)
        self.assertEqual(self.window.card_order, [1, 2, 3])
        self.assertEqual(self.window.card_number, 2)
        self.assertEqual(self.store.position("P001", "corpus"), 2)

    def test_shuffled_recording_keeps_source_card_identity(self):
        self.select()
        with patch("qt_ui.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes), patch("flashcards.random.SystemRandom.shuffle", side_effect=lambda order: order.reverse()):
            self.window.randomize_cards()
        self.start_recording()
        self.window.show_card(2)
        row = self.store.connection.execute(
            "SELECT card_number, source_card_number, utterance FROM card_views"
        ).fetchone()
        self.assertEqual(row, (1, 3, "third"))

    def test_revisiting_card_ten_in_later_session_appends_both_timestamp_rows(self):
        words = [f"utterance {number}" for number in range(1, 13)]
        self.window.utterances = words
        self.window.card_order = list(range(1, 13))
        self.select()
        self.edit_card_number("10")
        QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Return)
        self.start_recording(1700000000)
        self.edit_card_number("11")
        with patch("qt_ui.time.time", return_value=1700000002):
            QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Return)
        original = self.views()[0]
        self.window.close()
        self.window = FlashcardApp(words, "corpus", self.store)
        self.window.show()
        self.app.processEvents()
        self.select()
        self.edit_card_number("10")
        QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Return)
        self.start_recording(1700000100)
        self.edit_card_number("11")
        with patch("qt_ui.time.time", return_value=1700000103):
            QTest.keyClick(self.window.jump_entry, Qt.Key.Key_Return)
        rows = self.views()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], original)
        self.assertEqual(rows[0][1:4], (10, 1700000000000, 1700000002000))
        self.assertEqual(rows[1][1:4], (10, 1700000100000, 1700000103000))
        self.assertNotEqual(rows[0][4], rows[1][4])


class PatientManagementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.database = Path(self.directory.name) / "patients.sqlite3"
        self.store = PatientStore(self.database)
        for patient in ("P001", "P002"):
            self.store.add_patient(patient)
            for corpus in ("original", "reordered"):
                self.store.save_recorded_transition(patient, corpus, 2, "recording", 1,
                                                     "first", 1000.25, 1002.5)

    def tearDown(self):
        self.store.close()
        self.directory.cleanup()

    def test_clear_keeps_profile_and_other_patient_data(self):
        self.assertEqual(self.store.remove_patient_data("P001", keep_patient=True), (2, 2))
        self.assertEqual(self.store.patients(), ["P001", "P002"])
        self.assertEqual(self.store.position("P001", "original"), 1)
        self.assertEqual(self.store.position("P002", "original"), 2)
        rows = self.store.connection.execute("SELECT patient_id FROM card_views").fetchall()
        self.assertEqual(rows, [("P002",), ("P002",)])

    def test_delete_removes_profile_and_handles_missing_ids(self):
        self.assertEqual(self.store.remove_patient_data("P001", keep_patient=False), (2, 2))
        self.assertEqual(self.store.patients(), ["P002"])
        with self.assertRaises(ValueError):
            self.store.remove_patient_data("missing", keep_patient=False)
        self.assertEqual(self.store.position("P002", "original"), 2)

    def test_saved_orders_are_scoped_to_patient_and_corpus_and_clear_with_data(self):
        order = self.store.randomize_order("P001", "original", 12)
        self.assertEqual(sorted(order), list(range(1, 13)))
        self.assertNotEqual(order, list(range(1, 13)))
        self.assertEqual(self.store.card_order("P001", "reordered", 12), list(range(1, 13)))
        other = self.store.randomize_order("P002", "original", 12)
        self.store.remove_patient_data("P001", keep_patient=True)
        self.assertEqual(self.store.card_order("P001", "original", 12), list(range(1, 13)))
        self.assertEqual(self.store.card_order("P002", "original", 12), other)

    def test_shuffle_rolls_back_order_if_progress_save_fails(self):
        original = self.store.card_order("P001", "original", 12)
        with patch.object(self.store, "_save_position", side_effect=sqlite3.OperationalError("disk full")):
            with self.assertRaises(sqlite3.OperationalError):
                self.store.randomize_order("P001", "original", 12)
        self.assertEqual(self.store.card_order("P001", "original", 12), original)
        self.assertEqual(self.store.position("P001", "original"), 2)

    def test_existing_timestamp_database_migrates_without_losing_visits(self):
        path = Path(self.directory.name) / "old.sqlite3"
        old = sqlite3.connect(path)
        old.executescript("""
            CREATE TABLE patients (patient_id TEXT PRIMARY KEY);
            CREATE TABLE card_views (
                id INTEGER PRIMARY KEY, recording_id TEXT NOT NULL,
                patient_id TEXT NOT NULL, corpus_sha256 TEXT NOT NULL,
                card_number INTEGER NOT NULL, utterance TEXT NOT NULL,
                started_unix REAL NOT NULL, ended_unix REAL NOT NULL
            );
            INSERT INTO patients VALUES ('P001');
            INSERT INTO card_views VALUES (1, 'old', 'P001', 'corpus', 10, 'tenth', 1000, 1002);
        """)
        old.close()
        migrated = PatientStore(path)
        try:
            self.assertEqual(migrated.connection.execute(
                "SELECT card_number, source_card_number, started_unix_ms, ended_unix_ms FROM card_views"
            ).fetchone(), (10, 10, 1000000, 1002000))
            migrated.save_recorded_transition("P001", "corpus", 11, "new", 10, "tenth", 2000, 2003)
            self.assertEqual(migrated.connection.execute("SELECT count(*) FROM card_views").fetchone()[0], 2)
        finally:
            migrated.close()



if __name__ == "__main__":
    unittest.main()
