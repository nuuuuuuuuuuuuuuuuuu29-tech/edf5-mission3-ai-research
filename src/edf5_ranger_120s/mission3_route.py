"""Mission-3 route director, above reactive combat; desired channels only.

Enemy radar is not a navigation waypoint. A visible portal is still APPROACH.
Only repeated, spatially supported OPEN_AREA cues may finish the exit phase.
This module neither captures nor dispatches, and cannot arm a live permit.
"""
from dataclasses import dataclass, replace
from enum import Enum

from .replay_types import ACTION_TTL_NS, HeadingAction, LocomotionAction, TriggerAction


class RoutePhase(str, Enum):
    LOCALIZE = "LOCALIZE"
    RAMP_ASCENT = "RAMP_ASCENT"
    EXIT_CONFIRM = "EXIT_CONFIRM"
    COMBAT = "COMBAT"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class RouteView:
    capture_ns: int
    zone: str  # APPROACH / OPEN_AREA / UNKNOWN
    exit_heading: str  # LEFT / CENTER / RIGHT / UNKNOWN, not enemy bearing
    source_sha256: str
    reference_id: str | None = None


@dataclass(frozen=True)
class RouteDecision:
    observation: object
    phase: RoutePhase
    reason: str
    combat_allowed: bool


class Mission3RouteDirector:
    def __init__(self, *, session_id, mission_number, character_class):
        if type(session_id) is not str or not session_id or type(mission_number) is not int or mission_number != 3:
            raise ValueError("MISSION3_EXPLICIT_SESSION_CONTEXT_REQUIRED")
        if character_class != "Ranger":
            raise ValueError("MISSION3_RANGER_CONTEXT_REQUIRED")
        self.session_id = session_id
        self.phase = RoutePhase.LOCALIZE
        self.last_capture_ns = 0
        self.open_count = 0
        self.last_open_ns = 0
        self.observations = 0
        self.used_ids = set()

    @staticmethod
    def _safe(item):
        return all(getattr(item, name) is True for name in (
            "gameplay_valid", "foreground_valid", "identity_valid", "capture_valid",
            "watchdog_valid", "ledger_consistent")) and not item.terminal

    @staticmethod
    def _override(item, *, forward=False, heading=HeadingAction.HOLD_HEADING):
        fields = dict(locomotion=LocomotionAction.MOVE_FORWARD if forward
                      else LocomotionAction.HOLD_POSITION,
                      heading=heading, trigger=TriggerAction.FIRE_RELEASE)
        if "pitch_target_eligible" in item.__dataclass_fields__:
            fields["pitch_target_eligible"] = False
        return replace(item, **fields)

    def apply(self, item, view=None, *, controls_held=False, w_held=False):
        item.validate()
        stamp = item.capture_monotonic_ns
        if not self._safe(item) or self.phase is RoutePhase.STOPPED:
            self.phase = RoutePhase.STOPPED
            return RouteDecision(self._override(item), self.phase, "SYSTEM_OR_TERMINAL_STOP", False)
        if item.received_monotonic_ns-stamp > ACTION_TTL_NS:
            raise ValueError("MISSION3_STALE_OBSERVATION")
        if item.observation_id in self.used_ids:
            raise ValueError("MISSION3_OBSERVATION_ID_REUSED")
        if stamp <= self.last_capture_ns:
            raise ValueError("MISSION3_OBSERVATION_NOT_NEW")
        if self.observations >= 2400:
            raise ValueError("MISSION3_OBSERVATION_CAPACITY")
        self.last_capture_ns = stamp
        self.used_ids.add(item.observation_id)
        self.observations += 1
        if self.phase is RoutePhase.COMBAT:
            # The waypoint is complete. Do not add a permanent landmark gate to
            # ordinary combat, or replace the existing combat safety contract.
            return RouteDecision(item, self.phase, "EXIT_ROUTE_COMPLETED_USE_COMBAT", True)
        if controls_held:
            # No image inspection/state advance, no new TURN. Preserve only an
            # existing W hold until its unchanged independent worker release.
            return RouteDecision(self._override(item, forward=w_held), self.phase,
                                 "HELD_SKIP_VISUAL_PRESERVE_EXISTING_W", False)
        if (not isinstance(view, RouteView) or view.capture_ns != stamp
                or not isinstance(view.source_sha256, str) or len(view.source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in view.source_sha256)
                or view.zone not in {"APPROACH", "OPEN_AREA", "UNKNOWN"}
                or view.exit_heading not in {"LEFT", "CENTER", "RIGHT", "UNKNOWN"}):
            raise ValueError("MISSION3_CURRENT_VISUAL_CUE_REQUIRED")
        if view.zone == "OPEN_AREA":
            if stamp-self.last_open_ns > 500_000_000:
                self.open_count = 0
            self.open_count += 1
            self.last_open_ns = stamp
            self.phase = RoutePhase.EXIT_CONFIRM
            if self.open_count >= 2:
                self.phase = RoutePhase.COMBAT
            # Drain navigation on the transition; combat starts only on the
            # next genuinely fresh observation, not a cached radar action.
            return RouteDecision(self._override(item), self.phase,
                                 "OPEN_AREA_CONFIRMATION" if self.open_count < 2
                                 else "EXIT_CONFIRMED_DRAIN_BEFORE_COMBAT", False)
        self.open_count = 0
        if view.zone == "APPROACH" and view.exit_heading != "UNKNOWN":
            self.phase = RoutePhase.RAMP_ASCENT
            heading = {"LEFT": HeadingAction.TURN_LEFT,
                       "CENTER": HeadingAction.HOLD_HEADING,
                       "RIGHT": HeadingAction.TURN_RIGHT}[view.exit_heading]
            return RouteDecision(self._override(item, forward=view.exit_heading == "CENTER",
                                                heading=heading), self.phase,
                                 "FOLLOW_PASSAGE_NOT_ENEMY", False)
        self.phase = RoutePhase.LOCALIZE
        return RouteDecision(self._override(item), self.phase, "ROUTE_LOCALIZATION_UNKNOWN", False)

    def diagnostics(self):
        return dict(policy_id="mission3-exit-before-combat-v1", phase=self.phase.value,
                    open_confirmation_count=self.open_count, observations=self.observations,
                    mission_number=3, mission_evidence="USER_GAMEPLAY_DESCRIPTION",
                    metric_position_known=False, collision_confirmed=False,
                    allowed_live_actions=[], input_enabled=False,
                    stage1_gate="NOT_RUN_NOT_PASSED")
