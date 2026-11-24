"""Button events for Quest Touch controllers: press counters, long presses, and callbacks.

:class:`QuestButtons` is fed every frame on the ``QuestListener`` thread (about 72 Hz), so
presses are never missed by a slower control loop, the same way ``XboxController`` counts
presses on its evdev reader thread.

Event names:

==================  =======================================================================
``a`` ``b``         right controller A / B, counted on press
``right_stick``     right thumbstick click, counted on press
``x`` ``y``         left controller X / Y, counted on release of a tap (< ``hold_s``)
``left_stick``      left thumbstick click, counted on release of a tap (< ``hold_s``)
``x_hold``          X held for ``hold_s`` (fires once, while still held)
``y_hold``          Y held for ``hold_s``
``left_stick_hold`` left thumbstick click held for ``hold_s``
==================  =======================================================================

Buttons with a long-press variant fire their tap event on release, so one physical press
produces exactly one of the two events. A press interrupted by the controller losing
tracking is cancelled (no event), so a tracking drop can never register as a tap.
"""

import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from .quest_listener import controller

# Event-name prefix -> (controller side, key in the schema's "buttons" object).
BUTTONS: dict[str, tuple[str, str]] = {
    "a": ("right", "primary"),
    "b": ("right", "secondary"),
    "right_stick": ("right", "thumbstick"),
    "x": ("left", "primary"),
    "y": ("left", "secondary"),
    "left_stick": ("left", "thumbstick"),
}
LONG_PRESS_BUTTONS = ("x", "y", "left_stick")
HOLD_SUFFIX = "_hold"

# Human-readable names for banners.
EVENT_LABELS: dict[str, str] = {
    "a": "A",
    "b": "B",
    "right_stick": "Right-stick click",
    "x": "X",
    "y": "Y",
    "left_stick": "Left-stick click",
    "x_hold": "X (hold 1 s)",
    "y_hold": "Y (hold 1 s)",
    "left_stick_hold": "Left-stick click (hold 1 s)",
}


class QuestButtons:
    """Turns a stream of SCHEMA.md frames into counted button events and callbacks."""

    def __init__(self, hold_s: float = 1.0, long_press: Iterable[str] = LONG_PRESS_BUTTONS) -> None:
        self.hold_s = hold_s
        self._long = set(long_press)
        unknown = self._long - set(BUTTONS)
        if unknown:
            raise ValueError(f"Unknown long-press buttons {sorted(unknown)}.")
        self.events: tuple[str, ...] = tuple(BUTTONS) + tuple(f"{b}{HOLD_SUFFIX}" for b in BUTTONS if b in self._long)
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._callbacks: dict[str, Callable[[], None]] = {}
        self._down_since: dict[str, float] = {}  # button -> press time, while held
        self._hold_fired: set[str] = set()

    # ------------------------------------------------------------------
    def process(self, frame: dict[str, Any], now: float | None = None) -> list[str]:
        """Update from one frame; returns (and counts, and dispatches) the events it produced."""
        now = time.monotonic() if now is None else now
        sides = {side: controller(frame, side) for side in ("left", "right")}
        fired: list[str] = []
        for name, (side, key) in BUTTONS.items():
            ctrl = sides[side]
            if ctrl is None:  # untracked: cancel any press in progress, without an event
                self._down_since.pop(name, None)
                self._hold_fired.discard(name)
                continue
            pressed = bool(ctrl.get("buttons", {}).get(key, False))
            was_down = name in self._down_since
            if pressed and not was_down:
                self._down_since[name] = now
                if name not in self._long:
                    fired.append(name)
            elif pressed and name in self._long and name not in self._hold_fired:
                if now - self._down_since[name] >= self.hold_s:
                    self._hold_fired.add(name)
                    fired.append(f"{name}{HOLD_SUFFIX}")
            elif not pressed and was_down:
                del self._down_since[name]
                if name in self._long and name not in self._hold_fired:
                    fired.append(name)  # a tap
                self._hold_fired.discard(name)

        for event in fired:
            with self._lock:
                self._counts[event] = self._counts.get(event, 0) + 1
                callback = self._callbacks.get(event)
            if callback is not None:
                callback()
        return fired

    def is_down(self, name: str) -> bool:
        """Whether ``name`` (a button, not an event) is currently held."""
        return name in self._down_since

    # ------------------------------------------------------------------
    def press_count(self, event: str) -> int:
        """Number of times ``event`` has fired since construction (monotonic)."""
        with self._lock:
            return self._counts.get(event, 0)

    def add_callback(self, event: str, func: Callable[[], None], reserved: Iterable[str] = ()) -> None:
        """Run ``func`` on the listener thread whenever ``event`` fires."""
        if event not in self.events:
            raise ValueError(f"Unknown Quest button event {event!r}. Use one of {list(self.events)}.")
        if event in set(reserved):
            raise ValueError(f"Quest button {event!r} is already used by this device.")
        with self._lock:
            self._callbacks[event] = func
