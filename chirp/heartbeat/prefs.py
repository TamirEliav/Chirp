"""Heartbeat settings — persisted per machine via ``QSettings``.

Deliberately NOT in the config ``.json``. A ping URL says "this rig is
alive", so it must belong to the rig, not to the experiment:

* Config files get copied between rigs ("load the same setup in room
  B"). If the URLs travelled with them, a second rig would ping the
  first rig's checks, and the live rig would mask the dead one — the
  one failure a dead-man's switch exists to catch. A copied config
  instead arrives with no heartbeat, which fails safe (nothing is
  claimed).
* A ping URL is the check's only credential: anyone holding it can
  report the check as healthy. Config files are emailed and committed;
  the registry is not.

The stream assignment is stored with the checks, by stream NAME. A
check that names a stream the loaded config doesn't have reports it
("not in the loaded configuration") rather than quietly watching
nothing — if the wrong config came up after a reboot, its owner should
hear about it. Renames inside Chirp are carried through by
:func:`rename_stream`.

Every accessor is best-effort, like :mod:`chirp.config.startup`: a
headless context without a ``QApplication`` gets the defaults.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

_ORG = 'Chirp'
_APP = 'Chirp'
_KEY = 'heartbeat/settings'

#: How often each check is pinged. healthchecks.io's own guidance is a
#: period comfortably longer than the ping interval; 60 s against a
#: 5-minute period + grace gives several misses of slack.
DEFAULT_INTERVAL_SEC = 60.0
INTERVAL_MIN_SEC = 15.0
INTERVAL_MAX_SEC = 3600.0

#: How long a stream problem must persist before a check is failed.
#: Absorbs everything Chirp already fixes by itself — a transient
#: capture stall, an inserted-silence auto-restart (stop → 0.75 s →
#: start), a config load — so the owner is woken only for problems
#: that stuck. Also the grace at launch for pressing Start Acq/Rec.
DEFAULT_FAIL_AFTER_SEC = 180.0
FAIL_AFTER_MIN_SEC = 0.0
FAIL_AFTER_MAX_SEC = 3600.0

#: Free space on a stream's output drive below which its checks fail.
DEFAULT_MIN_FREE_GB = 5.0
MIN_FREE_GB_MAX = 10000.0


def normalize_url(url) -> str:
    """Strip surrounding whitespace and invisible characters.

    Copying a URL out of a web page or chat can carry zero-width spaces,
    a BOM or a trailing newline; none of them can be part of a real ping
    URL, and each would otherwise make a correct-looking URL "invalid"."""
    return ''.join(ch for ch in str(url or '')
                   if ch.isprintable() or ch.isspace()).strip()


def url_problem(url) -> str:
    """Why ``url`` can't be pinged, in words for the user; '' if fine.

    ``https://`` only. A typo'd ``http://`` would put the check's only
    credential on the wire in clear text, and ``file://`` / ``ftp://``
    have no business here — so those read as "not configured", the way
    npxkeeper treats them."""
    u = normalize_url(url)
    if not u:
        return 'the Ping URL is empty'
    if any(ch.isspace() for ch in u):
        return 'the Ping URL contains spaces'
    if not u.lower().startswith('https://'):
        if u.lower().startswith('http://'):
            return 'the Ping URL must start with https:// (not http://)'
        return 'the Ping URL must start with https://'
    if len(u) <= len('https://') + 3:
        return 'the Ping URL is incomplete'
    return ''


def is_valid_url(url) -> bool:
    return not url_problem(url)


def looks_like_url(text) -> bool:
    """True for text that is a URL rather than a name (used to catch a
    URL pasted into the Name field)."""
    t = normalize_url(text).lower()
    return t.startswith('https://') or t.startswith('http://')


@dataclass
class HeartbeatCheck:
    """One external check — typically one person's."""

    name: str = ''
    url: str = ''
    enabled: bool = True
    #: Stream names this check watches. EMPTY = every stream in whatever
    #: config is loaded, including streams added later.
    streams: list[str] = field(default_factory=list)

    @property
    def all_streams(self) -> bool:
        return not self.streams

    @property
    def active(self) -> bool:
        return bool(self.enabled and is_valid_url(self.url))

    @property
    def label(self) -> str:
        """What logs and the UI call it. Never the URL."""
        return self.name.strip() or 'unnamed check'

    def key(self) -> tuple[str, str]:
        return (self.name, normalize_url(self.url))

    def to_dict(self) -> dict:
        return {'name': self.name, 'url': normalize_url(self.url),
                'enabled': bool(self.enabled),
                'streams': [str(s) for s in self.streams]}

    @classmethod
    def from_dict(cls, d) -> 'HeartbeatCheck':
        if not isinstance(d, dict):
            return cls()
        streams = d.get('streams') or []
        if not isinstance(streams, (list, tuple)):
            streams = []
        return cls(name=str(d.get('name', '') or ''),
                   url=normalize_url(d.get('url', '')),
                   enabled=bool(d.get('enabled', True)),
                   streams=[str(s) for s in streams if str(s)])


def _clamp(value, lo: float, hi: float, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return min(max(v, lo), hi)


@dataclass
class HeartbeatSettings:
    checks: list[HeartbeatCheck] = field(default_factory=list)
    interval_sec: float = DEFAULT_INTERVAL_SEC
    fail_after_sec: float = DEFAULT_FAIL_AFTER_SEC
    min_free_gb: float = DEFAULT_MIN_FREE_GB

    @property
    def active_checks(self) -> list[HeartbeatCheck]:
        return [c for c in self.checks if c.active]

    def to_dict(self) -> dict:
        return {'checks': [c.to_dict() for c in self.checks],
                'interval_sec': float(self.interval_sec),
                'fail_after_sec': float(self.fail_after_sec),
                'min_free_gb': float(self.min_free_gb)}

    @classmethod
    def from_dict(cls, d) -> 'HeartbeatSettings':
        if not isinstance(d, dict):
            return cls()
        raw = d.get('checks') or []
        if not isinstance(raw, list):
            raw = []
        return cls(
            checks=[HeartbeatCheck.from_dict(c) for c in raw
                    if isinstance(c, dict)],
            interval_sec=_clamp(d.get('interval_sec'), INTERVAL_MIN_SEC,
                                INTERVAL_MAX_SEC, DEFAULT_INTERVAL_SEC),
            fail_after_sec=_clamp(d.get('fail_after_sec'), FAIL_AFTER_MIN_SEC,
                                  FAIL_AFTER_MAX_SEC, DEFAULT_FAIL_AFTER_SEC),
            min_free_gb=_clamp(d.get('min_free_gb'), 0.0, MIN_FREE_GB_MAX,
                               DEFAULT_MIN_FREE_GB),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, text) -> 'HeartbeatSettings':
        try:
            return cls.from_dict(json.loads(text))
        except (TypeError, ValueError):
            return cls()


def rename_stream(settings: HeartbeatSettings, old: str, new: str) -> bool:
    """Carry a stream rename into every check that names it. Returns
    True when anything changed (so the caller knows to save)."""
    if not old or old == new:
        return False
    changed = False
    for c in settings.checks:
        if old in c.streams:
            c.streams = [new if s == old else s for s in c.streams]
            # A rename onto a name the check already had would leave a
            # duplicate entry; collapse it, keeping order.
            seen: set[str] = set()
            c.streams = [s for s in c.streams
                         if not (s in seen or seen.add(s))]
            changed = True
    return changed


# ── QSettings persistence ────────────────────────────────────────────────────

def _settings():
    from PyQt5.QtCore import QSettings
    return QSettings(_ORG, _APP)


def load_settings() -> HeartbeatSettings:
    """The saved settings, or defaults (no checks). Never raises."""
    try:
        raw = _settings().value(_KEY, '')
    except Exception:
        return HeartbeatSettings()
    if not isinstance(raw, str) or not raw:
        return HeartbeatSettings()
    return HeartbeatSettings.from_json(raw)


def save_settings(settings: HeartbeatSettings) -> bool:
    """Persist ``settings``. Returns success; never raises."""
    try:
        s = _settings()
        s.setValue(_KEY, settings.to_json())
        s.sync()
        return True
    except Exception:
        return False
