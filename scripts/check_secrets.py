"""Refuse to let a real heartbeat ping URL into the repository.

A healthchecks ping URL is the check's only credential: anyone holding it
can report the check healthy (masking a dead rig) or failed (paging its
owner). The repo is public, and in v3.11.0 a real one nearly went out
inside a regression test. This script is the guard:

* ``python scripts/check_secrets.py``            scan every tracked file
* ``python scripts/check_secrets.py --staged``   scan what is about to be
  committed (pre-commit hook)
* ``python scripts/check_secrets.py --message F`` scan a commit message
  (commit-msg hook)
* ``python scripts/check_secrets.py --install-hooks``  install both hooks

What counts as a leak:

1. Any **healthchecks ping URL with a real-looking identifier**:
   ``hc-ping.com/<uuid>``, ``hc-ping.com/<22-char ping key>/<slug>``, or
   a self-hosted ``…/ping/<uuid>``. Tests and docs must use one of
   :data:`FAKE_UUIDS` (or a placeholder that is not UUID-shaped, such as
   ``hc-ping.com/aaaaaaaa-1111`` or ``hc-ping.com/…``).
2. **Any URL this machine's Chirp is actually configured to ping**, read
   from the heartbeat settings in the registry — in any form, including
   just its UUID. This catches the real thing even if it would slip past
   the pattern rules.

Matches are reported with the identifier redacted, so the guard never
prints the secret it is protecting. Standard library only, so the hooks
run without the chirp environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys

#: Identifiers that are allowed in ping URLs: obviously fake, for tests/docs.
FAKE_UUIDS = frozenset({
    '00000000-0000-4000-8000-000000000000',
    '11111111-1111-4111-8111-111111111111',
    '22222222-2222-4222-8222-222222222222',
})

_UUID = r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'
_PATTERNS = [
    # hc-ping.com/<uuid>
    re.compile(r'hc-ping\.com/(' + _UUID + r')'),
    # hc-ping.com/<ping-key>/<slug>  (ping keys are 22 url-safe chars)
    re.compile(r'hc-ping\.com/([A-Za-z0-9_-]{22})/'),
    # self-hosted Healthchecks: https://<host>/ping/<uuid>
    re.compile(r'https?://[^\s/\'"]+/ping/(' + _UUID + r')'),
]

#: Files never worth scanning (binary assets).
_SKIP_EXT = {'.ico', '.png', '.jpg', '.jpeg', '.gif', '.wav', '.exe', '.dll',
             '.pyd', '.so', '.zip', '.pdf'}

HOOK_NAMES = ('pre-commit', 'commit-msg')


def redact(identifier: str) -> str:
    return identifier[:4] + '…' if len(identifier) > 4 else '…'


def configured_identifiers() -> set[str]:
    """UUIDs / ping keys of the checks this machine's Chirp pings.

    Read straight from the registry (``HKCU\\Software\\Chirp\\Chirp\\
    heartbeat\\settings``, where QSettings keeps them) so this needs no
    Qt. Empty off Windows or when nothing is configured."""
    out: set[str] = set()
    if sys.platform != 'win32':
        return out
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r'Software\Chirp\Chirp\heartbeat') as k:
            raw, _ = winreg.QueryValueEx(k, 'settings')
        data = json.loads(raw)
    except Exception:
        return out
    for check in (data.get('checks') or []) if isinstance(data, dict) else []:
        url = str((check or {}).get('url', '') or '').strip().rstrip('/')
        if not url:
            continue
        out.add(url)
        for part in url.split('/'):
            if re.fullmatch(_UUID, part) or re.fullmatch(r'[A-Za-z0-9_-]{22}', part):
                out.add(part)
    return out


def scan_text(text: str, configured: set[str] | None = None) -> list[tuple[int, str]]:
    """``[(line_no, reason), …]`` for every leak in ``text``."""
    configured = configured or set()
    hits: list[tuple[int, str]] = []
    for n, line in enumerate(text.splitlines(), 1):
        for pat in _PATTERNS:
            for m in pat.finditer(line):
                ident = m.group(1)
                if ident.lower() in FAKE_UUIDS:
                    continue
                hits.append((n, f'healthchecks ping URL with a real-looking '
                                f'identifier ({redact(ident)})'))
        for secret in configured:
            if secret and secret in line:
                hits.append((n, f'this machine\'s configured heartbeat URL '
                                f'({redact(secret.split("/")[-1])})'))
    return hits


def _git(*args: str) -> str:
    return subprocess.run(['git', *args], capture_output=True, text=True,
                          encoding='utf-8', errors='replace',
                          check=True).stdout


def _scannable(path: str) -> bool:
    return os.path.splitext(path)[1].lower() not in _SKIP_EXT


def scan_tracked(root: str = '.') -> list[tuple[str, int, str]]:
    configured = configured_identifiers()
    out = []
    for path in _git('-C', root, 'ls-files', '-z').split('\0'):
        if not path or not _scannable(path):
            continue
        full = os.path.join(root, path)
        try:
            with open(full, encoding='utf-8', errors='replace') as f:
                text = f.read()
        except OSError:
            continue
        out += [(path, n, why) for n, why in scan_text(text, configured)]
    return out


def scan_staged() -> list[tuple[str, int, str]]:
    configured = configured_identifiers()
    out = []
    names = _git('diff', '--cached', '--name-only', '-z',
                 '--diff-filter=ACMR').split('\0')
    for path in names:
        if not path or not _scannable(path):
            continue
        try:
            text = _git('show', f':{path}')
        except subprocess.CalledProcessError:
            continue
        out += [(path, n, why) for n, why in scan_text(text, configured)]
    return out


def scan_message(path: str) -> list[tuple[str, int, str]]:
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    # Lines git strips from the final message (comments) still count:
    # a URL in a comment is one edit away from being committed.
    return [('commit message', n, why)
            for n, why in scan_text(text, configured_identifiers())]


# ── hooks ────────────────────────────────────────────────────────────────────

_HOOK = """#!/bin/sh
# Installed by scripts/check_secrets.py --install-hooks.
# Blocks commits that would publish a real heartbeat ping URL.
root="$(git rev-parse --show-toplevel)"
for py in "$CHIRP_PYTHON" "$CONDA_PREFIX/python.exe" "$CONDA_PREFIX/bin/python" \\
          "$HOME/AppData/Local/anaconda3/envs/chirp/python.exe" \\
          "$HOME/anaconda3/envs/chirp/python.exe" \\
          "$HOME/miniforge3/envs/chirp/python.exe" \\
          "$HOME/miniconda3/envs/chirp/python.exe" \\
          python3 python py; do
  [ -n "$py" ] || continue
  if "$py" -c "import sys" >/dev/null 2>&1; then
    exec "$py" "$root/scripts/check_secrets.py" {args}
  fi
done
echo "check_secrets: no working Python found; set CHIRP_PYTHON. NOT CHECKED." >&2
exit 0
"""


def install_hooks(root: str = '.') -> list[str]:
    hooks_dir = _git('-C', root, 'rev-parse', '--git-path', 'hooks').strip()
    if not os.path.isabs(hooks_dir):
        hooks_dir = os.path.join(root, hooks_dir)
    os.makedirs(hooks_dir, exist_ok=True)
    written = []
    for name, args in (('pre-commit', '--staged'),
                       ('commit-msg', '--message "$1"')):
        path = os.path.join(hooks_dir, name)
        if os.path.exists(path):
            with open(path, encoding='utf-8', errors='replace') as f:
                if 'check_secrets.py' not in f.read():
                    raise SystemExit(f'{path} exists and is not ours; '
                                     f'refusing to overwrite it.')
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(_HOOK.replace('{args}', args))
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP
                 | stat.S_IXOTH)
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--staged', action='store_true')
    g.add_argument('--message', metavar='FILE')
    g.add_argument('--install-hooks', action='store_true')
    a = ap.parse_args(argv)
    if a.install_hooks:
        for p in install_hooks():
            print(f'installed {p}')
        return 0
    if a.message:
        hits = scan_message(a.message)
    elif a.staged:
        hits = scan_staged()
    else:
        hits = scan_tracked()
    if not hits:
        return 0
    print('Refusing: a heartbeat ping URL is the check\'s credential and must '
          'not be committed.', file=sys.stderr)
    for path, n, why in hits:
        print(f'  {path}:{n}: {why}', file=sys.stderr)
    print(f'Use a fake identifier in tests/docs, e.g. '
          f'https://hc-ping.com/{sorted(FAKE_UUIDS)[0]}', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
