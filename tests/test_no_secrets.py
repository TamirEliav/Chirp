"""No real heartbeat ping URL may enter the (public) repository.

Pins ``scripts/check_secrets.py``: the whole tracked tree is clean; real-
looking identifiers are caught in every URL form, fake ones are allowed;
this machine's own configured URL is caught in any form; output never
contains the secret; and the installed git hooks actually block a commit
(content and commit message).

Real-looking identifiers are GENERATED here (uuid4), never written as
literals — otherwise this file would trip the guard it is testing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import check_secrets as cs  # noqa: E402

HAVE_GIT = shutil.which('git') is not None


def _real() -> str:
    return str(uuid.uuid4())


@pytest.mark.skipif(not HAVE_GIT, reason='git not available')
def test_tracked_tree_has_no_ping_secrets():
    hits = cs.scan_tracked(str(ROOT))
    assert hits == [], '\n'.join(f'{p}:{n}: {w}' for p, n, w in hits)


@pytest.mark.parametrize('url', [
    lambda u: f'https://hc-ping.com/{u}',
    lambda u: f'https://hc-ping.com/{u}/fail',
    lambda u: f"url = 'https://hc-ping.com/{u}'",
    lambda u: f'https://hc.example.org/ping/{u}',
])
def test_real_looking_identifiers_are_caught(url):
    u = _real()
    hits = cs.scan_text('x\n' + url(u) + '\n')
    assert len(hits) == 1 and hits[0][0] == 2
    assert u not in hits[0][1] and u[:4] in hits[0][1]   # redacted


def test_ping_key_form_is_caught():
    key = uuid.uuid4().hex[:22]
    assert cs.scan_text(f'https://hc-ping.com/{key}/my-rig')


@pytest.mark.parametrize('text', [
    'https://hc-ping.com/00000000-0000-4000-8000-000000000000',
    'https://hc-ping.com/aaaaaaaa-1111',
    'https://hc-ping.com/…',
    'see https://healthchecks.io for setup',
])
def test_fake_and_placeholder_urls_are_allowed(text):
    assert cs.scan_text(text) == []


def test_configured_url_caught_in_any_form():
    u = _real()
    conf = {f'https://hc.example.org/x/{u}', u}
    assert cs.scan_text(f'the id is {u} here', conf)
    hit = cs.scan_text(f'curl https://hc.example.org/x/{u}', conf)
    assert hit and all(u not in why for _, why in hit)


def test_configured_identifiers_never_raise():
    assert isinstance(cs.configured_identifiers(), set)


# ── end to end: the hooks really block a commit ──────────────────────────────

def _git(repo, *args, check=True, env=None):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True,
                          text=True, check=check, env=env)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / 'r'
    r.mkdir()
    _git(r, 'init', '-q')
    _git(r, 'config', 'user.name', 'Test')
    _git(r, 'config', 'user.email', 'test@example.invalid')
    _git(r, 'config', 'core.hooksPath', '.git/hooks')
    (r / 'scripts').mkdir()
    shutil.copy(ROOT / 'scripts' / 'check_secrets.py', r / 'scripts')
    _git(r, 'add', '.')
    _git(r, 'commit', '-q', '-m', 'init')
    return r


def _env():
    env = dict(os.environ)
    env['CHIRP_PYTHON'] = sys.executable
    return env


@pytest.mark.skipif(not HAVE_GIT, reason='git not available')
def test_hooks_block_secret_in_content_and_message(repo):
    cwd = os.getcwd()
    try:
        os.chdir(repo)
        written = cs.install_hooks(str(repo))
    finally:
        os.chdir(cwd)
    assert {Path(p).name for p in written} == set(cs.HOOK_NAMES)

    (repo / 'a.py').write_text(f"URL = 'https://hc-ping.com/{_real()}'\n")
    _git(repo, 'add', 'a.py')
    r = _git(repo, 'commit', '-m', 'add', check=False, env=_env())
    assert r.returncode != 0 and 'real-looking' in r.stderr

    (repo / 'a.py').write_text(
        "URL = 'https://hc-ping.com/00000000-0000-4000-8000-000000000000'\n")
    _git(repo, 'add', 'a.py')
    r = _git(repo, 'commit', '-m', f'see https://hc-ping.com/{_real()}',
             check=False, env=_env())
    assert r.returncode != 0 and 'commit message' in r.stderr

    r = _git(repo, 'commit', '-q', '-m', 'fake url only', check=False,
             env=_env())
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(not HAVE_GIT, reason='git not available')
def test_install_refuses_to_overwrite_foreign_hook(repo):
    hooks = repo / '.git' / 'hooks'
    hooks.mkdir(exist_ok=True)
    (hooks / 'pre-commit').write_text('#!/bin/sh\necho mine\n')
    with pytest.raises(SystemExit):
        cs.install_hooks(str(repo))
    assert (hooks / 'pre-commit').read_text() == '#!/bin/sh\necho mine\n'
