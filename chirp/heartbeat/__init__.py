"""Heartbeat — an off-machine dead-man's switch (healthchecks.io).

Every warning Chirp can raise (badges, ``chirp_errors.log``) needs Chirp
to be alive to raise it, so none of them can report the failure that
actually loses the most audio: the rig itself going away — Windows
restarted by a forced IT update, the PC switched off, Chirp crashed or
frozen. From the outside that silence is indistinguishable from a quiet
night.

So the judging is moved off the rig. While Chirp is demonstrably alive
and its streams are recording, it pings one or more external checks
(healthchecks.io, or anything with the same URL convention, self-hosted
included). If the pings stop for longer than the grace period configured
*on that service*, the service notifies whoever owns the check. Nothing
running on this machine can report this machine's death — that is the
whole reason the judge lives elsewhere.

Ported from npxkeeper's ``alerts/watchdog.py`` + ``core/health.py``, with
one addition Chirp needs: a rig is usually shared, so each check (one
per person) watches either **all** streams or a named subset of them.
A crash silences every check at once; a stream-level problem (device
lost, acquisition stopped, inserted silence, disk full) fails only the
checks that watch that stream.

Modules:

* :mod:`chirp.heartbeat.prefs`  — the per-machine settings (QSettings).
* :mod:`chirp.heartbeat.health` — pure snapshot + verdict, no I/O.
* :mod:`chirp.heartbeat.pinger` — the background thread that sends.
"""

from chirp.heartbeat.prefs import (HeartbeatCheck, HeartbeatSettings,  # noqa: F401
                                   is_valid_url)
