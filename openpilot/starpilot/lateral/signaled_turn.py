"""Driver-confirmed low-speed turns for the 2017 Genesis G90.

Signal one way below 20 mph and press the gap button. While armed, the requested
curvature may rise to what the model's own path already needs. It never invents a
turn: a straight path adds nothing. The normal curvature, jerk, torque and safety
limits still apply afterwards. It does not look for traffic or pedestrians.
"""
import math

from opendbc.car import structs
from opendbc.car.hyundai.values import CAR

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL
from openpilot.starpilot.lateral.controller_selection import turn_assist_supported
from openpilot.starpilot.lateral.model_turn_assist import _plan_dual_probe, _plan_positions_are_finite

BUTTON = structs.CarState.ButtonEvent.Type.gapAdjustCruise

MAX_SPEED = 20. * CV.MPH_TO_MS  # Lane changes own the signal at and above this speed.
MIN_SPEED = 1.0
FULL_SPEED = 2.0
LOOKAHEAD_SECONDS = 1.3
LOOKAHEAD_MIN = 4.0
LOOKAHEAD_MAX = 14.0
PROBE_SPACING = 3.0
MAX_REQUEST = 0.12  # 1/m, about a 27 ft radius
RISE_RATE = 0.10  # 1/m/s
FALL_RATE = 0.25
MODEL_OPPOSE = 0.01
TURNING = 0.003
DONE_HEADING = 1.4  # rad
STARTED_HEADING = 0.2  # From here the brake cancels instead of waiting.
START_TIMEOUT = 15.0  # s of rolling without starting the turn
STOPPED_NOISE = -0.1  # m/s. The speed estimate settles slightly below zero at a stop.
DISPLAY_HOLD = 0.5  # s. The request and the model's own can trade places every frame.


def supported(cp) -> bool:
  return bool(cp.brand == 'hyundai' and cp.carFingerprint == CAR.GENESIS_G90 and turn_assist_supported(cp))


class SignaledTurn:
  """Curvature and direction are positive to the right, as in controlsd."""

  def __init__(self):
    self.last_event_ns = 0
    self.reset()

  def reset(self):
    self.direction = 0
    self.request = 0.0
    self.heading = 0.0
    self.rolling_time = 0.0
    self.active = False
    self.shown = 0.0

  @property
  def state(self) -> int:
    """0 off, +-1 armed, +-2 adding to the model's request."""
    return self.direction * (2 if self.active or self.shown > 0. else 1)

  def _pressed(self, cs, event_ns: int) -> bool:
    if event_ns == self.last_event_ns:
      return False  # The same carState can be read twice.
    self.last_event_ns = event_ns
    return any(event.type == BUTTON and event.pressed for event in cs.buttonEvents)

  def update(self, cs, model, desired: float, *, curvature: float, valid: bool, lateral_active: bool, stopping: bool,
             event_ns: int) -> float:
    pressed = self._pressed(cs, event_ns)
    self.active = False
    self.shown = max(self.shown - DT_CTRL, 0.0)
    signal = int(cs.rightBlinker) - int(cs.leftBlinker)
    if not (valid and signal and all(math.isfinite(value) for value in (cs.vEgo, desired, curvature)) and STOPPED_NOISE < cs.vEgo < MAX_SPEED):
      self.reset()
      return desired
    if pressed:
      armed = self.direction == signal
      self.reset()
      if not armed:
        self.direction = signal
    if self.direction != signal:
      self.reset()
      return desired

    # Steering may be inactive while stopped. Losing it on the move cancels.
    if ((not lateral_active and cs.vEgo > FULL_SPEED) or (cs.brakePressed and self.heading > STARTED_HEADING) or
        (cs.steeringPressed and cs.steeringTorque * signal > 0)):
      self.reset()
      return desired

    if cs.vEgo > MIN_SPEED:
      self.rolling_time += DT_CTRL
      self.heading += cs.vEgo * curvature * signal * DT_CTRL
    if self.heading > DONE_HEADING or (self.heading < STARTED_HEADING and self.rolling_time > START_TIMEOUT):
      self.reset()
      return desired

    blindspot = cs.leftBlindspot if signal < 0 else cs.rightBlindspot
    if (not lateral_active or cs.standstill or cs.vEgo <= MIN_SPEED or cs.brakePressed or blindspot or stopping or
        desired * signal < -MODEL_OPPOSE):
      self.request = 0.0
      return desired

    target = 0.0
    if _plan_positions_are_finite(model):
      near = min(max(LOOKAHEAD_SECONDS * cs.vEgo, LOOKAHEAD_MIN), LOOKAHEAD_MAX)
      path = _plan_dual_probe(model, near, near + PROBE_SPACING) * signal
      weight = min((cs.vEgo - MIN_SPEED) / (FULL_SPEED - MIN_SPEED), 1.0)
      target = min(max(path, 0.0), MAX_REQUEST) * weight
    model_request = max(desired * signal, 0.0)
    start = max(self.request, min(model_request, MAX_REQUEST))
    self.request = min(target, start + RISE_RATE * DT_CTRL) if target > start else max(target, start - FALL_RATE * DT_CTRL)
    if self.request <= model_request:
      return desired
    self.active = self.request > TURNING
    if self.active:
      self.shown = DISPLAY_HOLD
    return self.request * signal
