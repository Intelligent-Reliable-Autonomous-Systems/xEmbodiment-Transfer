"""Shared plumbing for the Quest teleop devices (``VRHeadset``, ``VRJoystick``).

Owns the pose-stream listener and the :class:`QuestButtons` tracker, and gives both devices
the same button API as ``XboxController``:

- ``press_count(event)``: monotonic counters (used by ``LeRobotDeviceTeleop`` for recording
  controls, polled at the record rate without missing taps);
- ``add_callback(event, func)``: ``func`` runs on the listener thread when ``event`` fires;
  events the device uses itself (``reserved_buttons``) are rejected;
- ``button_bindings``: event -> description, shown in the startup banner.

A device's own buttons (e.g. A) are consumed on the control thread through
:meth:`_take_presses`, so device state is never mutated from the listener thread.
"""

from collections.abc import Callable

from .quest_buttons import EVENT_LABELS, QuestButtons
from .quest_listener import QuestListener

#: Quest event -> ``DeviceBase`` flag read by ``LfDModerator`` / ``MjViewer`` (standalone teleop).
#: Each flag is a one-step pulse per press (see ``_poll_moderator_buttons``). These events are not
#: reserved: LeRobot recording reads the same buttons through ``press_count``.
MODERATOR_EVENTS: dict[str, str] = {
    "left_stick_hold": "_home_flag",
    "left_stick": "_resume_flag",
    "x_hold": "_stop_flag",
    "y_hold": "_quit_flag",
}
MODERATOR_BANNER = (
    "\tHome: Left-stick click (hold 1 s) | Resume: Left-stick click (tap)\n"
    "\tStop: X (hold 1 s) | Quit: Y (hold 1 s)\n"
)


class QuestDeviceMixin:
    """Mixin for ``DeviceBase`` subclasses whose cfg has ``source``, ``headset_ip`` and ``port``."""

    #: Events this device binds itself; ``add_callback`` refuses them.
    reserved_buttons: tuple[str, ...] = ()

    def _init_quest(self) -> None:
        self._buttons = QuestButtons()
        self._seen_own: dict[str, int] = {}
        self.button_bindings: dict[str, str] = {}
        self._listener = self._make_listener()

    def _make_listener(self) -> QuestListener:
        cfg = self.cfg  # type: ignore[attr-defined]
        return QuestListener.from_source(cfg.source, cfg.headset_ip, cfg.port, on_frame=self._buttons.process)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """(Re)start the pose-stream listener (see the cfg's ``source``)."""
        if not self._listener.is_running:
            self._listener = self._make_listener()
        print(self)

    def stop(self) -> None:
        """Stop the pose-stream listener."""
        if hasattr(self, "_listener") and self._listener.is_running:
            self._listener.close()

    def __del__(self):
        self.stop()

    # ------------------------------------------------------------------ buttons
    def press_count(self, event: str) -> int:
        """Times ``event`` (e.g. ``"x"``, ``"y_hold"``) has fired since construction."""
        return self._buttons.press_count(event)

    def add_callback(self, button: str, func: Callable[[], None]) -> None:
        """Run ``func`` (on the listener thread) when ``button`` fires; see ``quest_buttons``."""
        self._buttons.add_callback(button.lower(), func, reserved=self.reserved_buttons)

    def _take_presses(self, event: str) -> int:
        """Presses of ``event`` since the last call (control thread only)."""
        count = self._buttons.press_count(event)
        new = count - self._seen_own.get(event, 0)
        self._seen_own[event] = count
        return new

    def _drop_pending_presses(self) -> None:
        """Forget own-button and moderator-button presses not yet consumed (used on reset)."""
        events = (*self.reserved_buttons, *MODERATOR_EVENTS)
        self._seen_own = {event: self._buttons.press_count(event) for event in events}

    def _poll_moderator_buttons(self) -> None:
        """Set the home / resume / stop / quit flags (control thread only).

        A flag is True for exactly one ``advance`` call after its gesture, so a tap is never
        missed by the consumer polling once per step and never repeats.
        """
        for event, flag in MODERATOR_EVENTS.items():
            setattr(self, flag, self._take_presses(event) > 0)

    def _bindings_banner(self) -> str:
        if not self.button_bindings:
            return ""
        lines = "".join(f"\t{EVENT_LABELS.get(b, b)}: {desc}\n" for b, desc in self.button_bindings.items())
        return "\n\tAdditional buttons\n" + lines
