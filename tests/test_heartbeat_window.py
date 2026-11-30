"""Heartbeat ↔ ChirpWindow wiring: the ♥ Heartbeat dialog, stream-rename
carry-over, and the UI-tick publish (throttle + button state).

Same harness as tests/test_advanced_dialog.py: a ``__new__`` window with
only the QMainWindow base initialised and ``QDialog.exec_`` patched, so
the real dialog body runs without opening audio devices. Prefs I/O is
isolated by the autouse conftest fixture (no registry access).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QApplication, QDialog, QMainWindow, QPushButton,
                             QTableWidget)

from chirp.config.schema import DEFAULT_AUDIO
from chirp.heartbeat import prefs
from chirp.heartbeat.health import HealthPublisher
from chirp.heartbeat.pinger import HeartbeatPinger
from chirp.heartbeat.prefs import HeartbeatCheck, HeartbeatSettings
from chirp.ui.window import ChirpWindow

URL_A = 'https://hc-ping.com/aaaaaaaa-1111'


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _ent(name):
    return SimpleNamespace(name=name, stream_enabled=True, acq_running=True,
                           rec_enabled=True, capture_stalled=False,
                           _ingest_dead_latched=False, zero_sample_frac=0.0,
                           saturated_ever=False, output_dir='out')


def _win(qapp, names=('S1', 'S2', 'S3'), checks=()):
    win = ChirpWindow.__new__(ChirpWindow)
    QMainWindow.__init__(win)
    win._audio_cfg = dict(DEFAULT_AUDIO)
    win._entities = [_ent(n) for n in names]
    win._btn_heartbeat = QPushButton()
    win._hb_btn_base_style = ''
    win._hb_publisher = HealthPublisher('t')
    win._hb_last_publish = 0.0
    win._hb_btn_state = None
    # Never started: tick() is driven by hand where needed.
    win._hb_pinger = HeartbeatPinger(
        HeartbeatSettings(checks=list(checks)), win._hb_publisher.snapshot,
        post=lambda u, b, t: 200)
    return win


def _run_dialog(win, accept, tweak=None):
    def _fake_exec(self):
        if self.windowTitle().startswith('Heartbeat'):
            if tweak is not None:
                tweak(self)
            return QDialog.Accepted if accept else QDialog.Rejected
        return QDialog.Rejected
    with patch.object(QDialog, 'exec_', _fake_exec):
        win._open_heartbeat_settings()


def test_dialog_ok_applies_and_saves(qapp, monkeypatch):
    saved = []
    monkeypatch.setattr(prefs, 'save_settings', lambda s: saved.append(s) or True)
    win = _win(qapp, checks=[HeartbeatCheck('Tamir', URL_A, True, ['S1'])])

    def tweak(dlg):
        table = dlg.findChild(QTableWidget)
        assert table.rowCount() == 1
        assert table.cellWidget(0, 1).text() == 'Tamir'
        assert table.cellWidget(0, 3).text() == 'S1'
        table.cellWidget(0, 1).setText('Tamir E')

    _run_dialog(win, True, tweak)
    assert len(saved) == 1
    got = win._hb_pinger.settings
    assert got.checks[0].to_dict() == {'name': 'Tamir E', 'url': URL_A,
                                       'enabled': True, 'streams': ['S1']}
    assert saved[0] is got


def test_dialog_cancel_changes_nothing(qapp, monkeypatch):
    saved = []
    monkeypatch.setattr(prefs, 'save_settings', lambda s: saved.append(s) or True)
    win = _win(qapp, checks=[HeartbeatCheck('Tamir', URL_A)])
    before = win._hb_pinger.settings

    def tweak(dlg):
        dlg.findChild(QTableWidget).cellWidget(0, 1).setText('changed')
    _run_dialog(win, False, tweak)
    assert saved == [] and win._hb_pinger.settings is before
    assert before.checks[0].name == 'Tamir'


def test_dialog_drops_blank_rows_and_keeps_unchecked(qapp):
    win = _win(qapp, checks=[HeartbeatCheck('A', URL_A, True, []),
                             HeartbeatCheck('', '', True, [])])

    def tweak(dlg):
        table = dlg.findChild(QTableWidget)
        table.item(0, 0).setCheckState(Qt.Unchecked)

    with patch('PyQt5.QtWidgets.QMessageBox.warning'):
        _run_dialog(win, True, tweak)
    got = win._hb_pinger.settings.checks
    assert len(got) == 1 and got[0].enabled is False


def test_rename_carries_into_checks(qapp):
    win = _win(qapp, names=('S1', 'S2'),
               checks=[HeartbeatCheck('me', URL_A, True, ['S1'])])
    win._entities[0].name = 'Bird1'
    win._heartbeat_rename_stream('S1', 'Bird1')
    assert win._hb_pinger.settings.checks[0].streams == ['Bird1']


def test_rename_with_duplicate_old_name_keeps_both(qapp):
    win = _win(qapp, names=('S1', 'S1'),
               checks=[HeartbeatCheck('me', URL_A, True, ['S1'])])
    win._entities[0].name = 'Bird1'
    win._heartbeat_rename_stream('S1', 'Bird1')
    assert win._hb_pinger.settings.checks[0].streams == ['S1', 'Bird1']


def test_publish_is_throttled_and_updates_button(qapp):
    win = _win(qapp, checks=[HeartbeatCheck('me', URL_A)])
    win._heartbeat_publish()
    first = win._hb_publisher.snapshot()
    assert first is not None and len(first.streams) == 3
    win._heartbeat_publish()                 # within 1 s: no new snapshot
    assert win._hb_publisher.snapshot() is first
    win._heartbeat_publish(force=True)
    assert win._hb_publisher.snapshot() is not first
    assert win._btn_heartbeat.text() == '♥ Heartbeat: starting'
    win._hb_pinger.tick()
    win._heartbeat_publish(force=True)
    assert win._btn_heartbeat.text() == '♥ Heartbeat: OK'
    assert 'me: OK' in win._btn_heartbeat.toolTip()


def test_button_off_without_checks(qapp):
    win = _win(qapp)
    win._refresh_heartbeat_button()
    assert win._btn_heartbeat.text() == '♥ Heartbeat: off'


# ── the "URL is not valid" field report ─────────────────────────────────────

def _press(dlg, text):
    for b in dlg.findChildren(QPushButton):
        if b.text() == text:
            b.click()
            return
    raise AssertionError(f'no button {text!r}')


def test_url_pasted_into_name_after_add_check_lands_in_url(qapp, monkeypatch):
    """Field report: Add check focuses the Name box, the user pastes the
    ping URL, OK says the URL is invalid (the warning named the check by
    its Name — which was the URL). The paste must land in the URL box."""
    warned = []
    monkeypatch.setattr('PyQt5.QtWidgets.QMessageBox.warning',
                        lambda *a, **k: warned.append(a))
    win = _win(qapp)
    url = 'https://hc-ping.com/5f0c2a7e-3b1d-4e8a-9c6f-2d4b8e1a7c30'

    def tweak(dlg):
        _press(dlg, 'Add check')
        table = dlg.findChild(QTableWidget)
        table.cellWidget(0, 1).setText(url)          # pasted into Name
        assert table.cellWidget(0, 2).text() == url  # moved at once
        assert table.cellWidget(0, 1).text() == ''

    _run_dialog(win, True, tweak)
    assert warned == []
    c = win._hb_pinger.settings.checks[0]
    assert (c.name, c.url, c.active) == ('', url, True)


def test_url_with_invisible_characters_is_cleaned(qapp, monkeypatch):
    warned = []
    monkeypatch.setattr('PyQt5.QtWidgets.QMessageBox.warning',
                        lambda *a, **k: warned.append(a))
    win = _win(qapp)
    url = 'https://hc-ping.com/5f0c2a7e-3b1d-4e8a-9c6f-2d4b8e1a7c30'

    def tweak(dlg):
        _press(dlg, 'Add check')
        table = dlg.findChild(QTableWidget)
        table.cellWidget(0, 1).setText('Tamir')
        table.cellWidget(0, 2).setText('\ufeff ' + url + '\u200b\r\n')

    _run_dialog(win, True, tweak)
    assert warned == []
    assert win._hb_pinger.settings.checks[0].url == url


def test_invalid_url_warning_says_why(qapp, monkeypatch):
    warned = []
    monkeypatch.setattr('PyQt5.QtWidgets.QMessageBox.warning',
                        lambda *a, **k: warned.append(a))
    win = _win(qapp)

    def tweak(dlg):
        _press(dlg, 'Add check')
        table = dlg.findChild(QTableWidget)
        table.cellWidget(0, 1).setText('Tamir')
        table.cellWidget(0, 2).setText('http://hc-ping.com/abc')
        assert 'border' in table.cellWidget(0, 2).styleSheet()   # red

    _run_dialog(win, True, tweak)
    assert len(warned) == 1
    assert 'Tamir: the Ping URL must start with https:// (not http://)' in warned[0][2]
    assert win._hb_pinger.settings.checks[0].active is False
