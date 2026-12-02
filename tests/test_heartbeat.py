"""Heartbeat (healthchecks.io dead-man's switch) — chirp/heartbeat/.

Pins the contract that makes a dead-man's switch worth trusting:

* per-check stream assignment (all streams vs a named subset; Off
  streams excluded; a named stream missing from the config is reported);
* problems are debounced by ``fail_after_sec`` and keyed by entity
  identity, so renames/reorders don't reset or transfer them;
* a stale snapshot (GUI thread not publishing) WITHHOLDS the ping —
  silence is the message — while a lasting stream problem sends /fail;
* the pinger never raises, never logs the URL, says once when the check
  becomes unreachable, reports write failures once per check, and only
  says goodbye (/log) to checks it knows it can reach;
* the HTTP poster reads only the status code and follows no redirect;
* settings round-trip, clamp, and carry stream renames.
"""

from __future__ import annotations

import http.server
import threading
from types import SimpleNamespace

import pytest

from chirp.heartbeat import health as H
from chirp.heartbeat import pinger as P
from chirp.heartbeat import prefs
from chirp.heartbeat.prefs import HeartbeatCheck, HeartbeatSettings

URL_A = 'https://hc-ping.com/aaaaaaaa-1111'
URL_B = 'https://hc-ping.com/bbbbbbbb-2222'


def ent(name='S1', *, enabled=True, acq=True, rec=True, stalled=False,
        dead=False, zero=0.0, out='rec_out'):
    return SimpleNamespace(name=name, stream_enabled=enabled, acq_running=acq,
                           rec_enabled=rec, capture_stalled=stalled,
                           _ingest_dead_latched=dead, zero_sample_frac=zero,
                           saturated_ever=False, output_dir=out)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


# ── prefs ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('url,ok', [
    (URL_A, True), ('  ' + URL_A + '  ', True), ('HTTPS://x.example/abc', True),
    ('http://hc-ping.com/abc', False), ('ftp://x/y', False), ('', False),
    ('https://', False), ('https://hc ping.com/x', False),
])
def test_url_validation_is_https_only(url, ok):
    assert prefs.is_valid_url(url) is ok


def test_url_problem_messages_and_normalize():
    assert prefs.url_problem('') == 'the Ping URL is empty'
    assert 'https://' in prefs.url_problem('http://hc-ping.com/x')
    assert 'spaces' in prefs.url_problem('https://hc ping.com/x')
    assert prefs.normalize_url('\ufeff' + URL_A + '\u200b\n') == URL_A
    assert prefs.is_valid_url('\u200b' + URL_A)
    assert prefs.looks_like_url(' https://x') and not prefs.looks_like_url('Tamir')
    assert HeartbeatCheck.from_dict({'url': URL_A + '\u200b'}).url == URL_A


def test_settings_json_round_trip():
    s = HeartbeatSettings(
        checks=[HeartbeatCheck('Tamir', URL_A, True, ['S1', 'S2']),
                HeartbeatCheck('Lab', URL_B, False, [])],
        interval_sec=90, fail_after_sec=60, min_free_gb=2.5)
    back = HeartbeatSettings.from_json(s.to_json())
    assert back.to_dict() == s.to_dict()
    assert [c.label for c in back.active_checks] == ['Tamir']


def test_settings_tolerate_garbage_and_clamp():
    assert HeartbeatSettings.from_json('not json').checks == []
    assert HeartbeatSettings.from_json('[1,2]').checks == []
    s = HeartbeatSettings.from_dict({
        'checks': [{'name': 'x', 'url': URL_A, 'streams': 'S1'}, 7],
        'interval_sec': 1, 'fail_after_sec': 'abc', 'min_free_gb': -3})
    assert len(s.checks) == 1 and s.checks[0].streams == []
    assert s.interval_sec == prefs.INTERVAL_MIN_SEC
    assert s.fail_after_sec == prefs.DEFAULT_FAIL_AFTER_SEC
    assert s.min_free_gb == 0.0


def test_rename_stream_updates_and_dedupes():
    s = HeartbeatSettings(checks=[HeartbeatCheck('a', URL_A, True, ['S1', 'S2']),
                                  HeartbeatCheck('b', URL_B, True, ['S3'])])
    assert prefs.rename_stream(s, 'S1', 'Bird1')
    assert s.checks[0].streams == ['Bird1', 'S2']
    assert prefs.rename_stream(s, 'Bird1', 'S2')
    assert s.checks[0].streams == ['S2']
    assert not prefs.rename_stream(s, 'nope', 'x')
    assert not prefs.rename_stream(s, 'S3', 'S3')


# ── health: problems + publisher ─────────────────────────────────────────────

def test_stream_problems():
    assert H.stream_problems(ent(), 5.0) == []
    assert H.stream_problems(ent(acq=False, stalled=True), 5.0) == [
        'acquisition stopped']
    assert 'recording not armed' in H.stream_problems(ent(rec=False), 5)[0]
    probs = H.stream_problems(ent(stalled=True, dead=True, zero=0.2), 5.0)
    assert len(probs) == 3 and 'inserted silence: 20%' in probs[2]
    assert H.stream_problems(ent(zero=0.04), 5.0) == []


def test_publisher_debounce_keyed_by_identity():
    clk = Clock()
    pub = H.HealthPublisher('9.9', clock=clk)
    e1, e2 = ent('S1', acq=False), ent('S2')
    s = pub.publish([e1, e2])
    assert s.streams[0].bad_since == 1000.0 and s.streams[1].bad_since is None
    clk.t = 1100
    e1.name = 'Renamed'                       # rename keeps the clock
    s = pub.publish([e2, e1])                 # reorder keeps the clock
    assert s.streams[1].name == 'Renamed' and s.streams[1].bad_since == 1000.0
    e1.acq_running = True
    s = pub.publish([e1, e2])
    assert s.streams[0].bad_since is None     # healthy clears it
    e1.acq_running = False
    clk.t = 1200
    assert pub.publish([e1]).streams[0].bad_since == 1200.0  # fresh run
    assert pub.snapshot().at == 1200


def test_publisher_ignores_off_streams_and_records_file_folder():
    pub = H.HealthPublisher(clock=Clock())
    e = ent('S1', enabled=False, acq=False, out='base')
    e.filename_prefix, e.filename_suffix = 'bird', 'ctl'
    e._effective_output_dir = lambda: 'base/day_12'
    f = pub.publish([e]).streams[0]
    assert f.problems == () and f.bad_since is None
    assert (f.output_dir, f.rec_dir) == ('base', 'base/day_12')
    assert (f.file_prefix, f.file_suffix) == ('bird', 'ctl')
    # No _effective_output_dir (or it raises) → the base output dir.
    assert pub.publish([ent('S2', out='o')]).streams[0].rec_dir == 'o'


# ── health: verdict ──────────────────────────────────────────────────────────

def _snap(entities, *, at=1000.0, write_total=0, last_err=''):
    pub = H.HealthPublisher('9.9', clock=Clock(at), wall=lambda: 0.0)
    return pub.publish(entities, write_errors=(bool(write_total),
                                               write_total, last_err))


def _verdict(snap, check, now=1000.0, **kw):
    kw.setdefault('fail_after_sec', 180.0)
    return H.check_verdict(snap, check, now=now, wall_now=3600.0, **kw)


def test_select_streams_all_vs_named():
    snap = _snap([ent('S1'), ent('S2', enabled=False), ent('S3'), ent('S3')])
    w, off, miss = H.select_streams(snap, HeartbeatCheck('a', URL_A))
    assert [s.name for s in w] == ['S1', 'S3', 'S3'] and off == ['S2']
    w, off, miss = H.select_streams(
        snap, HeartbeatCheck('a', URL_A, True, ['S2', 'S3', 'Gone']))
    assert [s.name for s in w] == ['S3', 'S3']   # duplicates both count
    assert off == ['S2'] and miss == ['Gone']


def test_verdict_ok_body():
    v = _verdict(_snap([ent('S1'), ent('S2', enabled=False)]),
                 HeartbeatCheck('a', URL_A), disk_free_gb={'rec_out': 250.0})
    assert v.kind == H.KIND_OK
    assert 'Chirp 9.9 — up 60 min — OK — 1 stream (all)' in v.body
    assert '- S1: ACQ+REC, 250 GB free' in v.body   # files not counted
    assert 'Switched off: S2' in v.body
    assert 'https://' not in v.body


def test_verdict_pending_then_due():
    snap = _snap([ent('S1', acq=False)], at=1000.0)
    check = HeartbeatCheck('a', URL_A)
    v = _verdict(snap, check, now=1060.0)
    assert v.kind == H.KIND_OK and 'pending: acquisition stopped' in v.body
    v = _verdict(snap, check, now=1000.0 + 100, fail_after_sec=60)
    assert v.kind == H.KIND_FAIL
    assert v.reasons == ('S1: acquisition stopped (for 2 min)',)
    assert 'PROBLEM' in v.body


def test_verdict_only_fails_the_checks_watching_the_stream():
    snap = _snap([ent('S1', acq=False), ent('S4')])
    mine = HeartbeatCheck('me', URL_A, True, ['S1'])
    theirs = HeartbeatCheck('colleague', URL_B, True, ['S4'])
    assert _verdict(snap, mine, fail_after_sec=0).kind == H.KIND_FAIL
    assert _verdict(snap, theirs, fail_after_sec=0).kind == H.KIND_OK


def test_verdict_missing_stream_disk_and_write_errors_fail():
    snap = _snap([ent('S1')], write_total=3, last_err='disk full')
    v = _verdict(snap, HeartbeatCheck('a', URL_A, True, ['Gone']))
    assert v.kind == H.KIND_FAIL and 'Gone: not in the loaded' in v.reasons[0]
    v = _verdict(snap, HeartbeatCheck('a', URL_A), disk_free_gb={'rec_out': 1.2},
                 min_free_gb=5.0)
    assert v.kind == H.KIND_FAIL and 'nearly full (1.2 GB free)' in v.reasons[0]
    v = _verdict(snap, HeartbeatCheck('a', URL_A), new_write_errors=2)
    assert v.kind == H.KIND_FAIL and 'last: disk full' in v.reasons[0]


def test_verdict_withholds_when_not_publishing():
    assert _verdict(None, HeartbeatCheck('a', URL_A)).kind == H.KIND_WITHHOLD
    snap = _snap([ent('S1')], at=1000.0)
    v = _verdict(snap, HeartbeatCheck('a', URL_A), now=1000.0 + 121)
    assert v.kind == H.KIND_WITHHOLD and 'not published' in v.reasons[0]


def test_verdict_no_streams_is_ok_with_note():
    v = _verdict(_snap([ent('S1', enabled=False)]), HeartbeatCheck('a', URL_A))
    assert v.kind == H.KIND_OK and 'No enabled streams' in v.body


# ── pinger ───────────────────────────────────────────────────────────────────

class FakePost:
    def __init__(self, codes=None, exc=None):
        self.calls = []
        self.codes = list(codes or [])
        self.exc = exc

    def __call__(self, url, body, timeout):
        self.calls.append((url, body, timeout))
        if self.exc is not None:
            raise self.exc
        return self.codes.pop(0) if self.codes else 200


def _pinger(checks, entities, *, post=None, clk=None, write_total=0, **kw):
    clk = clk or Clock()
    # Keep the real PC and the process-wide clipped registry out of the
    # bodies unless a test asks for them.
    kw.setdefault('machine_fn', lambda: None)
    kw.setdefault('clipped_fn', frozenset)
    pub = H.HealthPublisher('9.9', clock=clk)
    pub.publish(entities, write_errors=(False, write_total, None))
    logs = []
    p = P.HeartbeatPinger(
        HeartbeatSettings(checks=checks, fail_after_sec=0), pub.snapshot,
        post=post or FakePost(), disk_fn=lambda d: 100.0,
        log=lambda c, s, m: logs.append((c, s, m)), clock=clk,
        wall=lambda: 3600.0, **kw)
    return p, pub, logs, clk


def test_tick_routes_ok_fail_and_skips_inactive():
    post = FakePost()
    checks = [HeartbeatCheck('me', URL_A, True, ['S1']),
              HeartbeatCheck('them', URL_B + '/', True, ['S2']),
              HeartbeatCheck('off', URL_A, False, []),
              HeartbeatCheck('bad', 'http://x.example/1', True, [])]
    p, _, logs, _ = _pinger(checks, [ent('S1'), ent('S2', acq=False)], post=post)
    p.tick()
    assert [c[0] for c in post.calls] == [URL_A, URL_B + '/fail']
    assert p.stats['fail_sent'] == 1
    assert any('reporting a problem' in m and s == 'them' for _, s, m in logs)


def test_stale_snapshot_withholds_and_logs_once():
    post = FakePost()
    p, _, logs, clk = _pinger([HeartbeatCheck('me', URL_A)], [ent()], post=post)
    clk.t += 500
    p.tick()
    p.tick()
    assert post.calls == []
    assert p.stats['withheld'] == 2
    assert sum('withholding' in m for _, _, m in logs) == 1
    assert p.summary()[0] == 'silent'


def test_unreachable_logged_once_without_url_then_recovery():
    post = FakePost(exc=OSError('failed to reach https://hc-ping.com/aaaaaaaa-1111'))
    p, _, logs, _ = _pinger([HeartbeatCheck('me', URL_A)], [ent()], post=post)
    for _ in range(5):
        p.tick()   # must never raise
    unreachable = [m for _, _, m in logs if 'cannot reach' in m]
    assert len(unreachable) == 1 and 'OSError' in unreachable[0]
    assert all('hc-ping' not in m for _, _, m in logs)
    assert p.summary()[0] == 'unreachable'
    post.exc = None
    p.tick()
    assert any('reachable again' in m for _, _, m in logs)
    assert p.summary()[0] == 'ok'


def test_non_2xx_is_a_failed_delivery():
    p, _, _, _ = _pinger([HeartbeatCheck('me', URL_A)], [ent()],
                         post=FakePost(codes=[404, 302]))
    p.tick()
    p.tick()
    st = p.status()[('me', URL_A)]
    assert st.delivered is False and st.failures == 2 and st.detail == 'HTTP 302'


def test_write_errors_reported_once_per_check_and_rebased_on_reset():
    post = FakePost()
    checks = [HeartbeatCheck('a', URL_A), HeartbeatCheck('b', URL_B)]
    p, pub, _, _ = _pinger(checks, [ent()], post=post, write_total=5)
    p.tick()                                   # seeds at 5, no replay
    assert all(not u.endswith('/fail') for u, _, _ in post.calls)
    pub.publish([ent()], write_errors=(True, 7, 'boom'))
    post.calls.clear()
    p.tick()
    assert [u for u, _, _ in post.calls] == [URL_A + '/fail', URL_B + '/fail']
    post.calls.clear()
    p.tick()
    assert [u for u, _, _ in post.calls] == [URL_A, URL_B]
    pub.publish([ent()], write_errors=(False, 0, None))   # badge cleared
    p.tick()
    pub.publish([ent()], write_errors=(True, 1, 'again'))
    post.calls.clear()
    p.tick()
    assert [u for u, _, _ in post.calls] == [URL_A + '/fail', URL_B + '/fail']


def test_write_error_not_consumed_when_undelivered():
    post = FakePost()
    p, pub, _, _ = _pinger([HeartbeatCheck('a', URL_A)], [ent()], post=post)
    p.tick()
    pub.publish([ent()], write_errors=(True, 1, 'x'))
    post.exc = OSError()
    p.tick()
    post.exc = None
    post.calls.clear()
    p.tick()
    assert post.calls[0][0] == URL_A + '/fail'


def test_farewell_only_to_reachable_checks_and_thread_lifecycle():
    post = FakePost(codes=[200, 500])
    checks = [HeartbeatCheck('a', URL_A), HeartbeatCheck('b', URL_B)]
    p, _, _, _ = _pinger(checks, [ent()], post=post, first_delay_sec=0.0)
    p.start()
    for _ in range(200):
        if len(post.calls) >= 2:
            break
        threading.Event().wait(0.01)
    p.stop(farewell=True, timeout=5)
    urls = [u for u, _, _ in post.calls]
    assert urls[:2] == [URL_A, URL_B]
    assert urls[2:] == [URL_A + '/log']
    assert post.calls[-1][2] == P.FAREWELL_TIMEOUT


def test_update_settings_keeps_surviving_state():
    p, _, _, _ = _pinger([HeartbeatCheck('a', URL_A), HeartbeatCheck('b', URL_B)],
                         [ent()])
    p.tick()
    p.update_settings(HeartbeatSettings(checks=[HeartbeatCheck('a', URL_A)]))
    assert set(p.status()) == {('a', URL_A)}
    assert p.summary()[0] == 'ok'
    p.update_settings(HeartbeatSettings())
    assert p.summary() == ('off', 'no checks configured')


# ── HTTP ─────────────────────────────────────────────────────────────────────

class _Handler(http.server.BaseHTTPRequestHandler):
    hits: list = []

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        _Handler.hits.append((self.path, self.rfile.read(n).decode(),
                              self.headers.get('Content-Type')))
        if self.path == '/redirect':
            self.send_response(302)
            self.send_header('Location', '/elsewhere')
        else:
            self.send_response(200)
        self.end_headers()
        self.wfile.write(b'OK')

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    _Handler.hits = []
    srv = http.server.HTTPServer(('127.0.0.1', 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f'http://127.0.0.1:{srv.server_port}'
    srv.shutdown()
    srv.server_close()


def test_post_text_sends_text_and_follows_no_redirect(server):
    assert P.post_text(server + '/ping', 'hello ✓', 5) == 200
    assert P.post_text(server + '/redirect', 'x', 5) == 302
    paths = [h[0] for h in _Handler.hits]
    assert paths == ['/ping', '/redirect']           # /elsewhere never hit
    assert _Handler.hits[0][1] == 'hello ✓'
    assert _Handler.hits[0][2].startswith('text/plain')


def test_send_test_ping_refuses_non_https():
    ok, detail = P.send_test_ping('http://127.0.0.1:1/x')
    assert not ok and 'https' in detail


def test_disk_free_walks_up_to_existing_parent(tmp_path):
    assert P.disk_free_gb(str(tmp_path / 'not' / 'yet' / 'made')) > 0


# ── per-stream file count (from disk, current folder) ───────────────────────

def _wav(folder, prefix='', suffix='', ms=1700000000000, rnn='', mtime=None,
         nbytes=44 + 48000 * 2):
    """A WAV-named file of ``nbytes`` (default: 1 s of 48 kHz mono)."""
    import os
    from chirp.recording import writer
    import datetime
    name = writer._compose_filename(
        prefix, suffix, datetime.datetime.fromtimestamp(ms / 1000))
    if rnn:
        name = name[:-4] + rnn + '.wav'
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / name
    f.write_bytes(b'\0' * nbytes)
    if mtime is not None:
        os.utime(f, (mtime, mtime))
    return name


def test_name_pattern_matches_only_its_streams_files(tmp_path):
    from chirp.recording import writer
    a = _wav(tmp_path)
    b = _wav(tmp_path, 'bird')
    c = _wav(tmp_path, 'bird', 'ctl', ms=1700000000001)
    d = _wav(tmp_path, 'bird', '', ms=1700000000002, rnn='_r02')
    plain = writer.recording_name_pattern('', '')
    bird = writer.recording_name_pattern('bird', '')
    bird_ctl = writer.recording_name_pattern('bird', 'ctl')
    assert [bool(plain.fullmatch(n)) for n in (a, b, c, d)] == [
        True, False, False, False]
    assert [bool(bird.fullmatch(n)) for n in (a, b, c, d)] == [
        False, True, False, True]
    assert [bool(bird_ctl.fullmatch(n)) for n in (a, b, c, d)] == [
        False, False, True, False]
    assert not bird.fullmatch(b + '.1.tmp')
    # The pattern sanitizes like the writer does.
    assert writer.recording_name_pattern('a b', '').fullmatch(
        _wav(tmp_path, 'a b', ms=1700000000003))


def test_list_wavs_missing_and_unreadable(tmp_path):
    assert P.list_wavs(str(tmp_path / 'not_yet')) == []
    assert P.list_wavs('') == []
    (tmp_path / 'x.txt').write_text('no')
    (tmp_path / 'sub.wav').mkdir()            # a folder is not a file
    n = _wav(tmp_path, mtime=500.0, nbytes=100)
    assert P.list_wavs(str(tmp_path)) == [(n, 500.0, 100)]
    assert P.count_stream_files(None, '', '') is None


def _ents_with(tmp_path, specs):
    out = []
    for name, prefix, folder in specs:
        e = ent(name, out=str(tmp_path))
        e.filename_prefix, e.filename_suffix = prefix, ''
        e._effective_output_dir = (lambda f=folder: str(f))
        e.sample_rate, e.channel_mode = 48000, 'Mono'
        out.append(e)
    return out


def test_pinger_counts_current_folder_files(tmp_path):
    day = tmp_path / 'day_12'
    for i in range(3):
        _wav(day, 'A', ms=1700000000000 + i, mtime=3000.0 + i)
    _wav(day, 'B', mtime=3500.0, nbytes=44 + 48000 * 2 * 120)
    _wav(tmp_path / 'day_11', 'A', mtime=100.0)       # yesterday: not counted
    a, b = _ents_with(tmp_path, [('S1', 'A', day), ('S2', 'B', day)])
    post = FakePost()
    listed = []

    def lister(d):
        listed.append(d)
        return P.list_wavs(d)

    p, *_ = _pinger([HeartbeatCheck('me', URL_A),
                     HeartbeatCheck('them', URL_B)], [a, b], post=post,
                    list_fn=lister)
    p.tick()
    body = post.calls[0][1]
    assert ('- S1: ACQ+REC, 3 files in day_12 (0.3 MB, 3 s audio; '
            'last 10 min ago)') in body
    assert ('- S2: ACQ+REC, 1 file in day_12 (12 MB, 2 min audio; '
            'last 2 min ago)') in body
    assert listed == [str(day)]      # one listing per folder per round


def test_audio_length_uses_rate_and_channels(tmp_path):
    _wav(tmp_path, nbytes=44 + 44100 * 4 * 3600, mtime=3000.0)  # 1 h stereo
    (e,) = _ents_with(tmp_path, [('S1', '', tmp_path)])
    e.sample_rate, e.channel_mode = 44100, 'Stereo'
    post = FakePost()
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [e], post=post)
    p.tick()
    assert '(0.6 GB, 60 min audio; last 10 min ago)' in post.calls[-1][1]


def test_pinger_file_count_shared_name_missing_and_unreadable(tmp_path):
    a, b = ent('S1', out=str(tmp_path)), ent('S2', out=str(tmp_path))
    _wav(tmp_path, mtime=3000.0)
    post = FakePost()
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [a, b], post=post)
    p.tick()
    body = post.calls[-1][1]
    folder = tmp_path.name
    assert (f'- S1: ACQ+REC, 1 file in {folder} (0.1 MB; last 10 min ago) '
            f'incl. S2 (same folder + name)') in body
    # Today's folder not created yet → 0 files, no "last".
    c = ent('S3', out=str(tmp_path / 'new'))
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [c], post=post)
    p.tick()
    assert '- S3: ACQ+REC, 0 files in new, 100 GB free' in post.calls[-1][1]
    # Unreadable folder is said, not reported as 0.
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [c], post=post,
                    list_fn=lambda d: None)
    p.tick()
    assert 'files in new: unreadable' in post.calls[-1][1]
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [c], post=post,
                    list_fn=lambda d: 1 / 0)
    p.tick()
    assert 'files in new: unreadable' in post.calls[-1][1]


# ── clipped files ────────────────────────────────────────────────────────────

def test_writer_records_clipped_paths(tmp_path):
    from chirp.recording import writer
    path = str(tmp_path / 'x.wav')
    writer.note_saturated_file('hb-clip', path, 1.0)
    import os
    assert os.path.normcase(os.path.abspath(path)) in writer.clipped_paths()
    # The badge registry is popped; the heartbeat set is not.
    writer.consume_saturated_file('hb-clip')
    assert os.path.normcase(os.path.abspath(path)) in writer.clipped_paths()


def test_clipped_count_in_current_folder(tmp_path):
    import os
    day = tmp_path / 'day_3'
    names = [_wav(day, 'A', ms=1700000000000 + i, mtime=3000.0) for i in range(3)]
    clipped = frozenset(os.path.normcase(os.path.abspath(str(day / n)))
                        for n in names[:2])
    # One clipped file of ANOTHER stream in the same folder doesn't count.
    other = _wav(day, 'B', mtime=3000.0)
    clipped |= {os.path.normcase(os.path.abspath(str(day / other)))}
    (e,) = _ents_with(tmp_path, [('S1', 'A', day)])
    post = FakePost()
    # Files older than this Chirp's launch → "since Chirp started".
    p, pub, _, _ = _pinger([HeartbeatCheck('me', URL_A)], [e], post=post,
                           clipped_fn=lambda: clipped)
    pub.started_wall = 3500.0
    pub.publish([e])
    p.tick()
    assert ', 2 clipped since Chirp started,' in post.calls[-1][1]
    pub.started_wall = 0.0
    pub.publish([e])
    p.tick()
    body = post.calls[-1][1]
    assert ', 2 clipped,' in body and 'input clipped' not in body
    # No clipped file but the live flag latched → the old wording.
    e.saturated_ever = True
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [e], post=post)
    p.tick()
    assert 'input clipped' in post.calls[-1][1]


# ── input level + events (entity side, real ingest) ──────────────────────────

@pytest.fixture
def no_flush(monkeypatch):
    from chirp.recording.trigger import ThresholdRecorder
    flushes = []
    monkeypatch.setattr(ThresholdRecorder, '_start_flush', staticmethod(
        lambda *a, **k: flushes.append(1)))
    return flushes


def _real_entity():
    from chirp.recording.entity import RecordingEntity
    e = RecordingEntity(name='hb-level', device_id=None, sample_rate=44100)
    e.threshold = 0.5
    e.min_cross_sec = e.hold_sec = e.pre_trig_sec = e.post_trig_sec = 0.0
    e.max_rec_sec = 10.0
    e.rec_enabled = True
    return e


def test_level_stats_floor_and_peak(no_flush):
    import numpy as np
    from chirp.constants import CHUNK_FRAMES
    e = _real_entity()
    try:
        assert e.level_stats() is None             # nothing ingested yet
        rng = np.random.default_rng(0)
        quiet = (rng.standard_normal(CHUNK_FRAMES) * 0.001).astype(np.float32)
        for _ in range(30):
            e.ingest_chunk(quiet)
        call = np.zeros(CHUNK_FRAMES, dtype=np.float32)
        call[:100] = 0.25
        e.ingest_chunk(call)
        floor, peak = e.level_stats()
        assert -62 < floor < -58                    # 0.001 RMS = -60 dBFS
        assert abs(peak - 20 * np.log10(0.25)) < 0.01
        # A fresh Start Acq forgets the previous run's level.
        e._level_rms[:] = np.nan
        e._level_peak[:] = np.nan
        for _ in range(5):
            e.ingest_chunk(np.zeros(CHUNK_FRAMES, dtype=np.float32))
        floor, peak = e.level_stats()
        assert floor == float('-inf') and peak == float('-inf')
    finally:
        e.close()


def test_event_counts_saved_and_dropped(no_flush):
    import numpy as np
    import time as _t
    from chirp.constants import CHUNK_FRAMES
    e = _real_entity()
    loud = np.full(CHUNK_FRAMES, 0.9, dtype=np.float32)
    silent = np.zeros(CHUNK_FRAMES, dtype=np.float32)
    try:
        t0 = _t.time() - 1
        e.min_total_cross_sec = 0.0
        e.ingest_chunk(loud); e.ingest_chunk(silent)       # saved
        e.ingest_chunk(loud); e.ingest_chunk(silent)       # saved
        e.min_total_cross_sec = 2 * CHUNK_FRAMES / e.sample_rate
        e.ingest_chunk(loud); e.ingest_chunk(silent)       # dropped
        assert e.event_counts(t0) == (2, 1)
        assert len(no_flush) == 2
        # Older than the window → pruned, not counted.
        assert e.event_counts(_t.time() + 10) == (0, 0)
        assert e.event_counts(t0) == (0, 0)
    finally:
        e.close()


def test_level_and_events_in_body():
    e = ent('S1')
    e.level_stats = lambda: (-63.4, -20.6)
    e.event_counts = lambda since: (12, 3)
    pub = H.HealthPublisher('9.9', clock=Clock(1000.0), wall=lambda: 0.0)
    pub.started_wall = -7200.0
    snap = pub.publish([e])
    assert snap.streams[0].events_window_sec == 3600.0
    v = _verdict(snap, HeartbeatCheck('a', URL_A))
    assert ('- S1: ACQ+REC, level -63 dBFS (peak -21), last 60 min: '
            '12 saved, 3 dropped (min total crossing)') in v.body
    e.level_stats = lambda: (float('-inf'), float('-inf'))
    e.event_counts = lambda since: (0, 0)
    v = _verdict(pub.publish([e]), HeartbeatCheck('a', URL_A))
    assert 'level: digital silence, last 60 min: 0 saved' in v.body
    assert 'dropped' not in v.body
    # Stopped acquisition: neither is reported (nothing is measured).
    e.acq_running = False
    v = _verdict(pub.publish([e]), HeartbeatCheck('a', URL_A))
    assert 'level' not in v.body and 'saved' not in v.body


# ── disk trend + machine ─────────────────────────────────────────────────────

def test_disk_trend_days_to_full():
    t = P.DiskTrend()
    assert t.add('d', 0.0, 100.0) is None
    assert t.add('d', 600.0, 99.9) is None          # < 30 min of history
    # 10 GB used in 1 h → 90 GB left lasts 9 h.
    days = t.add('d', 3600.0, 90.0)
    assert days == pytest.approx(9 / 24)
    assert t.add('d', 3660.0, 90.0) == pytest.approx(90 / (10 / 3660) / 86400)
    assert t.add('x', 0.0, None) is None
    # Not filling → nothing; a cleanup (free jumps up) restarts history.
    t2 = P.DiskTrend()
    t2.add('d', 0.0, 50.0)
    assert t2.add('d', 4000.0, 50.0) is None
    t2.add('d', 4100.0, 80.0)                       # files moved off
    assert t2.add('d', 4200.0, 79.0) is None        # fresh history
    # Old samples age out of the 24 h window.
    t3 = P.DiskTrend()
    t3.add('d', 0.0, 200.0)                         # fast early fill...
    t3.add('d', 3600.0, 100.0)
    for k in range(2, 30):                          # ...then slow
        d = t3.add('d', k * 3600.0, 100.0 - (k - 1) * 0.1)
    assert d > 30                                    # early burst forgotten
    t3.forget_except({'other'})
    assert t3.add('d', 0.0, 1.0) is None


def test_days_to_full_in_body():
    snap = _snap([ent('S1')])
    v = _verdict(snap, HeartbeatCheck('a', URL_A),
                 disk_free_gb={'rec_out': 250.0},
                 disk_days_left={'rec_out': 12.4})
    assert '250 GB free (~12 d to full)' in v.body
    v = _verdict(snap, HeartbeatCheck('a', URL_A),
                 disk_free_gb={'rec_out': 5.0},
                 disk_days_left={'rec_out': 0.5})
    assert '5.0 GB free (~12 h to full)' in v.body
    v = _verdict(snap, HeartbeatCheck('a', URL_A),
                 disk_free_gb={'rec_out': 900.0},
                 disk_days_left={'rec_out': 4000.0})
    assert '900 GB free (> 1 yr to full)' in v.body


def test_machine_line():
    snap = _snap([ent('S1')])
    m = H.MachineFacts(boot_wall=3600.0 - 2 * 86400, reboot_pending='Windows Update')
    v = _verdict(snap, HeartbeatCheck('a', URL_A), machine=m)
    lines = v.body.splitlines()
    assert lines[1].startswith('PC: up 2.0 d')
    assert lines[1].endswith('; Windows reboot pending (Windows Update)')
    v = _verdict(snap, HeartbeatCheck('a', URL_A),
                 machine=H.MachineFacts(reboot_pending=None))
    assert 'PC:' not in v.body
    v = H.check_verdict(snap, HeartbeatCheck('a', URL_A), now=1000.0,
                        wall_now=1.8e9, fail_after_sec=180.0,
                        machine=H.MachineFacts(boot_wall=1.8e9 - 7200))
    assert '\nPC: up 2.0 h (since ' in v.body


def test_machine_facts_real():
    import os
    import time as _t
    m = P.machine_facts()
    if os.name != 'nt':
        assert m is None
        return
    assert m.boot_wall is not None and m.boot_wall < _t.time()
    assert m.reboot_pending in (None, 'Windows Update', 'servicing')


def test_pinger_passes_machine_and_disk_trend():
    post = FakePost()
    free = iter([100.0, 90.0])
    clk = Clock()
    walls = iter([0.0, 3600.0])
    p, *_ = _pinger([HeartbeatCheck('me', URL_A)], [ent('S1')], post=post,
                    clk=clk,
                    machine_fn=lambda: H.MachineFacts(boot_wall=0.0))
    p._disk_fn = lambda d: next(free)
    p._wall = lambda: next(walls)
    p.tick()
    assert 'PC: up 0 s' in post.calls[-1][1]
    assert 'to full' not in post.calls[-1][1]
    p.tick()
    assert '90 GB free (~9 h to full)' in post.calls[-1][1]
