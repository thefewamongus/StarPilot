"""Driver-confirmed low-speed turns for the 2017 Genesis G90.

Signal one way below 20 mph and press the gap button. While armed, the requested
curvature may rise to what the model's own path already needs, also on the brake and
from a crawl, so the wheel is already turning when the turn comes. It never invents a
turn: a straight path adds nothing. The normal curvature, jerk, torque and safety
limits still apply afterwards. It does not look for traffic or pedestrians.

The turn stays armed while the signal is on. Below 5 mph the wheel starts early, by no
more than would move the car sideways a few inches before the turn. A wheel the driver
has turned is followed and held, not steered back: on logged drives the motor pushed
against the driver in about half of the turns helped by hand.

Logged turns on this car: the model's path is about 25% tighter than the driver's,
so the path is scaled down, and a faster left also trims the model's own request.
"""
import math

from numpy import interp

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
CRAWL_SPEED = 0.3  # Where steering itself starts.
CRAWL_RAMP = 1.0
CRAWL_MAX = {-1: 0.03, 1: 0.08}  # 1/m below MIN_SPEED, about 80 and 215 degrees of wheel
PATH_SCALE = {-1: 0.8, 1: 0.9}
PATH_MIN_REACH = 5.0  # m. A plan that stops sooner says nothing about the turn.
TRIM = 0.8  # A left never gets less than this share of the model's request.
TRIM_SPEED = (3.5, 5.0)  # m/s, fades in
TRIM_RATE = 0.5  # share per second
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
STOPPED_NOISE = -0.1  # m/s. The speed estimate settles slightly below zero at a stop.
PRESTEER_SPEED = (5. * CV.MPH_TO_MS, 7. * CV.MPH_TO_MS)  # fades out
PRESTEER_DRIFT = 0.2  # m sideways before the turn starts
ONSET_HEADING = 0.17  # rad, where the path counts as turning
TURN_WINDOW = 5.0  # m of path used to measure how tight the turn is
VIEW = 25.0  # m
FOLLOW_SPEED = (10. * CV.MPH_TO_MS, 13. * CV.MPH_TO_MS)  # fades out
FOLLOW_MAX = 0.17  # 1/m, about full lock
FOLLOW_LEAD = 0.02  # Ask slightly past the driver's hands, so the motor helps them.
HOLD_DISTANCE = (3.0, 6.0)  # m after the hands let go, fades out
HOLD_HEADING = 0.35  # rad. Later in the turn the model's path decides when to unwind.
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
    self.share = 1.0
    self.heading = 0.0
    self.hold = 0.0
    self.hold_distance = 0.0
    self.active = False
    self.shown = 0.0

  @property
  def state(self) -> int:
    """0 off, +-1 armed, +-2 changing the model's request."""
    return self.direction * (2 if self.active or self.shown > 0. else 1)

  def _pressed(self, cs, event_ns: int) -> bool:
    if event_ns == self.last_event_ns:
      return False  # The same carState can be read twice.
    self.last_event_ns = event_ns
    return any(event.type == BUTTON and event.pressed for event in cs.buttonEvents)

  def update(self, cs, model, desired: float, *, curvature: float, valid: bool, lateral_active: bool, event_ns: int) -> float:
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
    if (not lateral_active and cs.vEgo > FULL_SPEED) or (cs.steeringPressed and cs.steeringTorque * signal > 0):
      self.reset()
      return desired

    if cs.vEgo > MIN_SPEED:
      self.heading += cs.vEgo * curvature * signal * DT_CTRL
    if self.heading > DONE_HEADING:
      self.reset()
      return desired

    wheel = max(curvature * signal, 0.0)
    by_hand = bool(cs.steeringPressed and cs.steeringTorque * signal < 0)
    if by_hand or cs.standstill:
      self.hold, self.hold_distance = min(wheel, FOLLOW_MAX), 0.0
    else:
      self.hold_distance += max(cs.vEgo, 0.0) * DT_CTRL
    if not lateral_active or cs.standstill or cs.vEgo <= CRAWL_SPEED:
      self.request, self.share = 0.0, 1.0
      return desired

    follow = self._follow(model, cs.vEgo, wheel, by_hand, signal)
    blindspot = cs.leftBlindspot if signal < 0 else cs.rightBlindspot
    model_request = max(desired * signal, 0.0)
    if blindspot or desired * signal < -MODEL_OPPOSE:
      self.request, self.share = 0.0, 1.0
      if follow <= max(model_request, TURNING):
        return desired
      self.active, self.shown = True, DISPLAY_HOLD
      return follow * signal

    path = self._path(model, cs.vEgo, signal)
    onset, turn = self._turn_ahead(model, signal)
    turn *= PATH_SCALE[signal]
    crawl = min(max((cs.vEgo - MIN_SPEED) / (FULL_SPEED - MIN_SPEED), 0.0), 1.0)
    limit = CRAWL_MAX[signal] + (MAX_REQUEST - CRAWL_MAX[signal]) * crawl
    presteer = min(turn, 2.0 * PRESTEER_DRIFT / max(onset, 1.0) ** 2) * float(interp(cs.vEgo, PRESTEER_SPEED, (1., 0.)))
    target = min(max(path, presteer), limit) * min((cs.vEgo - CRAWL_SPEED) / CRAWL_RAMP, 1.0)
    # Do not unwind a wheel that is already turned into the path.
    target = max(target, min(path, wheel))
    start = max(self.request, min(model_request, MAX_REQUEST), min(wheel, target))
    self.request = min(target, start + RISE_RATE * DT_CTRL) if target > start else max(target, self.request - FALL_RATE * DT_CTRL)
    if follow > max(self.request, model_request):
      self.share = 1.0
      self.active = follow > TURNING
      self.shown = DISPLAY_HOLD if self.active else self.shown
      return follow * signal
    share = 1.0
    if signal < 0 and path > TURNING and model_request > target:
      fade = min(max((cs.vEgo - TRIM_SPEED[0]) / (TRIM_SPEED[1] - TRIM_SPEED[0]), 0.0), 1.0)
      share -= (1.0 - max(target / model_request, TRIM)) * fade
    self.share = min(max(share, self.share - TRIM_RATE * DT_CTRL), self.share + TRIM_RATE * DT_CTRL)
    if self.request <= model_request:
      if self.share >= 1.0:
        return desired
      self.active, self.shown = model_request > TURNING, DISPLAY_HOLD
      return max(self.request, model_request * self.share) * signal
    self.active = self.request > TURNING
    if self.active:
      self.shown = DISPLAY_HOLD
    return self.request * signal

  def _follow(self, model, v_ego: float, wheel: float, by_hand: bool, signal: int) -> float:
    """Curvature that helps the driver's hands, then keeps the wheel where they left it."""
    weight = float(interp(v_ego, FOLLOW_SPEED, (1., 0.)))
    if by_hand:
      return min(wheel + FOLLOW_LEAD, FOLLOW_MAX) * weight
    hold = self.hold * float(interp(self.hold_distance, HOLD_DISTANCE, (1., 0.)))
    if self.heading > HOLD_HEADING:
      hold = min(hold, self._path(model, v_ego, signal) / PATH_SCALE[signal])
    return hold * weight

  @staticmethod
  def _turn_ahead(model, signal: int) -> tuple[float, float]:
    """Distance to where the path starts turning to the signaled side, and how tight it gets."""
    if not _plan_positions_are_finite(model):
      return VIEW, 0.0
    # Copy to plain lists: the model's capnp lists can be indexed but not sliced.
    xs, ys = list(model.position.x), list(model.position.y)
    points = [(0.0, 0.0)]  # distance, heading
    for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:], strict=False):
      step = math.hypot(x1 - x0, y1 - y0)
      if step > 0.05:
        points.append((points[-1][0] + step, math.atan2(y1 - y0, x1 - x0) * signal))
      if points[-1][0] > VIEW:
        break
    onset = next((distance for distance, heading in points if heading > ONSET_HEADING), None)
    if onset is None or points[-1][0] - onset < 1.0:
      return VIEW, 0.0
    distances, headings = zip(*points, strict=True)
    end = points[-1][0] - TURN_WINDOW
    tightest = max((float(interp(d + TURN_WINDOW, distances, headings)) - h for d, h in points if d <= end), default=0.0) / TURN_WINDOW
    return onset, max(tightest, 0.0)

  @staticmethod
  def _path(model, v_ego: float, signal: int) -> float:
    """Curvature toward the signaled side that reaches the model's path, or zero."""
    if not _plan_positions_are_finite(model) or not len(model.position.x):
      return 0.0
    if math.hypot(model.position.x[len(model.position.x) - 1], model.position.y[len(model.position.y) - 1]) < PATH_MIN_REACH:
      return 0.0
    near = min(max(LOOKAHEAD_SECONDS * v_ego, LOOKAHEAD_MIN), LOOKAHEAD_MAX)
    return min(max(_plan_dual_probe(model, near, near + PROBE_SPACING) * signal, 0.0) * PATH_SCALE[signal], MAX_REQUEST)
