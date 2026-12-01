"""Observation and decision values used by the recorded-video evaluator."""
from dataclasses import dataclass
from enum import Enum

ACTION_TTL_NS = 100_000_000


class LocomotionAction(str, Enum):
    MOVE_FORWARD = "MOVE_FORWARD"
    MOVE_BACKWARD = "MOVE_BACKWARD"
    STRAFE_LEFT = "STRAFE_LEFT"
    STRAFE_RIGHT = "STRAFE_RIGHT"
    MOVE_FORWARD_LEFT = "MOVE_FORWARD_LEFT"
    MOVE_FORWARD_RIGHT = "MOVE_FORWARD_RIGHT"
    MOVE_BACK_LEFT = "MOVE_BACK_LEFT"
    MOVE_BACK_RIGHT = "MOVE_BACK_RIGHT"
    HOLD_POSITION = "HOLD_POSITION"


class HeadingAction(str, Enum):
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    HOLD_HEADING = "HOLD_HEADING"
    SEARCH_TURN = "SEARCH_TURN"


class TriggerAction(str, Enum):
    FIRE_HOLD = "FIRE_HOLD"
    FIRE_RELEASE = "FIRE_RELEASE"


@dataclass(frozen=True)
class Stage1TrialObservation:
    observation_id: str
    capture_monotonic_ns: int
    received_monotonic_ns: int
    gameplay_valid: bool
    foreground_valid: bool
    identity_valid: bool
    capture_valid: bool
    watchdog_valid: bool
    ledger_consistent: bool
    terminal: bool
    locomotion: LocomotionAction
    heading: HeadingAction
    trigger: TriggerAction

    def validate(self) -> None:
        if not self.observation_id or self.capture_monotonic_ns <= 0:
            raise ValueError("trial observation identity or timestamp is invalid")
        if self.received_monotonic_ns < self.capture_monotonic_ns:
            raise ValueError("trial observation receive timestamp is invalid")
        if not isinstance(self.locomotion, LocomotionAction):
            raise ValueError("invalid replay locomotion")
