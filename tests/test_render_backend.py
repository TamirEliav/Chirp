"""Render backend: raster by default, OpenGL only on explicit opt-in.

Why this matters (v3.10.0): OpenGL viewports are what froze Chirp under
AnyDesk. Every GL plot made the GUI thread wait one display refresh per
frame (measured on an RTX A4500: 8 view-mode tiles = 124 ms per frame vs
20 ms raster, against a 50 ms UI tick), and a remote viewer's display
churn stretches or wedges that wait. These tests pin:

* every panel builds the viewport the CALLER asked for, regardless of
  pyqtgraph's global ``useOpenGL`` option (the old code flipped the
  global after construction, so panels got whatever the previous one
  had left behind) — and the default is raster;
* plot paint time is accounted, so the adaptive frame-skip sees the
  real cost of a frame (it used to time only ``setData``);
* the frame-skip arithmetic backs off on a paint-dominated frame;
* ⚙ Advanced → DISPLAY RENDERING applies the opt-in (and Cancel doesn't).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

pg = pytest.importorskip('pyqtgraph')

from PyQt5.QtWidgets import QApplication, QDialog, QMainWindow, QWidget  # noqa: E402

from chirp.ui import pg_panel  # noqa: E402
from chirp.ui.central_plots import MultiStreamGrid, StreamTile  # noqa: E402
from chirp.ui.config_panel import ConfigPlotPanel  # noqa: E402
from chirp.ui.pg_panel import StreamPlotPanel  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def global_gl_on():
    """Leave pyqtgraph's global option at True — the state the old
    panels left behind — to prove the panels ignore it."""
    before = pg.getConfigOption('useOpenGL')
    pg.setConfigOptions(useOpenGL=True)
    yield
    pg.setConfigOptions(useOpenGL=before)


def _is_raster(view) -> bool:
    return type(view.viewport()) is QWidget


# ── Default + explicit raster ────────────────────────────────────────────────

@pytest.mark.parametrize('factory', [
    lambda: StreamPlotPanel(),
    lambda: ConfigPlotPanel(),
])
def test_default_backend_is_raster(qapp, factory):
    assert _is_raster(factory())


def test_view_tile_default_is_raster(qapp):
    tile = StreamTile(0, 'S')     # keep the tile alive: it owns the panel
    assert _is_raster(tile.panel)


@pytest.mark.parametrize('factory', [
    lambda: StreamPlotPanel(use_opengl=False),
    lambda: ConfigPlotPanel(use_opengl=False),
])
def test_raster_request_wins_over_global_option(qapp, global_gl_on, factory):
    assert _is_raster(factory())


def test_grid_tiles_follow_set_use_opengl(qapp):
    grid = MultiStreamGrid()
    assert grid._use_opengl is False
    grid.set_use_opengl(True)
    assert grid._use_opengl is True
    grid.set_use_opengl(False)
    e = MagicMock()
    e.name = 'S1'
    e.color = ''
    grid.rebuild([e])
    assert _is_raster(grid._tiles[0].panel)


# ── Paint-cost accounting ────────────────────────────────────────────────────

def test_paint_time_is_accumulated_and_consumed(qapp):
    panel = StreamPlotPanel()
    panel.resize(400, 300)
    pg_panel.consume_paint_ms()          # discard anything from earlier tests
    panel.grab()                         # synchronous paint of the panel
    got = pg_panel.consume_paint_ms()
    assert got > 0.0
    assert pg_panel.consume_paint_ms() == 0.0


def test_config_panel_paint_is_accounted_too(qapp):
    panel = ConfigPlotPanel()
    panel.resize(400, 300)
    pg_panel.consume_paint_ms()
    panel.grab()
    assert pg_panel.consume_paint_ms() > 0.0


# ── Frame-skip arithmetic ────────────────────────────────────────────────────

def test_frame_skip_backs_off_on_paint_dominated_frame():
    from chirp.ui.window import _frame_skip_update
    # setData alone (5 ms) is cheap — the old measurement stopped there.
    _, skip_update_only = _frame_skip_update(0.0, 5.0)
    assert skip_update_only == 0
    # The same frame with its 120 ms OpenGL paint (8 tiles × 1 vsync).
    ema, skip = _frame_skip_update(0.0, 5.0 + 120.0)
    assert skip == 3                      # capped at ~1/4 rate
    # And it relaxes again once frames are cheap.
    for _ in range(20):
        ema, skip = _frame_skip_update(ema, 4.0)
    assert skip == 0


# ── ⚙ Advanced → DISPLAY RENDERING ──────────────────────────────────────────

def _win(use_gl=False):
    from chirp.config.schema import DEFAULT_AUDIO
    from chirp.ui.window import ChirpWindow
    win = ChirpWindow.__new__(ChirpWindow)
    QMainWindow.__init__(win)
    win._audio_cfg = dict(DEFAULT_AUDIO)
    win._zero_high_since = {}
    win._config_dirty = False
    win._update_title = MagicMock()
    win._update_save_tooltip = MagicMock()
    win._update_save_button = MagicMock()
    win._pg_use_opengl = use_gl
    win._remote_display_active = False
    win._pg_grid = None
    return win


@pytest.fixture
def _restore_globals():
    import chirp.audio.shared_stream as shared
    from chirp.dsp import envelope as env_mod
    env_before = env_mod.current_params()
    cap_before = shared.current_params()
    gl_before = pg.getConfigOption('useOpenGL')
    yield
    env_mod.configure(*env_before)
    shared.configure(*cap_before)
    pg.setConfigOptions(useOpenGL=gl_before)


def _run_dialog(win, accept, check_gl=None):
    from PyQt5.QtWidgets import QCheckBox, QGroupBox
    seen = {}

    def _fake_exec(dlg):
        boxes = {b.title(): b for b in dlg.findChildren(QGroupBox)}
        seen['titles'] = set(boxes)
        chk = boxes['DISPLAY RENDERING'].findChildren(QCheckBox)[0]
        seen['initial'] = chk.isChecked()
        if check_gl is not None:
            chk.setChecked(check_gl)
        return QDialog.Accepted if accept else QDialog.Rejected

    with patch.object(QDialog, 'exec_', _fake_exec):
        win._open_advanced_settings()
    return seen


def test_dialog_shows_raster_by_default(qapp, _restore_globals):
    win = _win(use_gl=False)
    seen = _run_dialog(win, accept=False)
    assert 'DISPLAY RENDERING' in seen['titles']
    assert seen['initial'] is False


def test_ok_opts_into_opengl_and_swaps_live_views(qapp, _restore_globals):
    win = _win(use_gl=False)
    win._apply_render_backend = MagicMock()
    _run_dialog(win, accept=True, check_gl=True)
    assert win._pg_use_opengl is True
    win._apply_render_backend.assert_called_once()
    assert win._config_dirty is True


def test_cancel_keeps_raster(qapp, _restore_globals):
    win = _win(use_gl=False)
    win._apply_render_backend = MagicMock()
    _run_dialog(win, accept=False, check_gl=True)
    assert win._pg_use_opengl is False
    win._apply_render_backend.assert_not_called()


def test_remote_session_still_clamps_opted_in_opengl(qapp):
    win = _win(use_gl=True)
    assert win._gl_effective is True
    win._remote_display_active = True
    assert win._gl_effective is False
