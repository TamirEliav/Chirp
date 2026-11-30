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


def test_publisher_ignores_off_streams_and_reads_files():
    pub = H.HealthPublisher(clock=Clock())
    s = pub.publish([ent('S1', enabled=False, acq=False)],
                    files_lookup=lambda n: (4, 123.0))
    f = s.streams[0]
    assert f.problems == () and f.bad_since is None
    assert (f.files, f.last_file_wall) == (4, 123.0)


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
    assert '- S1: ACQ+REC, 0 files, 250 GB free' in v.body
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


# ── writer: published-file counter ───────────────────────────────────────────

def test_writer_published_counter():
    from chirp.recording import writer
    name = 'hb-test-stream-xyz'
    assert writer.published_stats(name) == (0, None)
    writer.note_published(name)
    writer.note_published(name)
    n, t = writer.published_stats(name)
    assert n == 2 and t > 0


def test_write_wav_sync_counts_publish(tmp_path):
    import numpy as np
    from chirp.recording import writer
    name = 'hb-wav-stream'
    before = writer.published_stats(name)[0]
    writer.write_wav_sync([np.zeros(480, dtype=np.float32)], str(tmp_path),
                          sample_rate=48000, filename_stream=name)
    assert writer.published_stats(name)[0] == before + 1
