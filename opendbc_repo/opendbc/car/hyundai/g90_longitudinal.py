from collections import deque
import numpy as np

from opendbc.car.structs import CarControl
from opendbc.car.hyundai.values import CAR

LongCtrlState = CarControl.Actuators.LongControlState

HOLD_SPEED = (0.0, 0.03, 0.08, 0.16, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0)
# The car answers about half a second late, so the brake eases off early enough that the last
# mph ends near -0.15 instead of -0.5. Brakes a little harder above 2.5 mph to stop in the same distance.
HOLD_ACCEL = (-0.10, -0.10, -0.10, -0.12, -0.17, -0.28, -0.55, -1.05, -1.55, -1.85)
RELAX_SPEED = (0.0, 0.08, 0.16, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0)
RELAX_STEP = (0.10, 0.10, 0.08, 0.06, 0.04, 0.035, 0.03, 0.022, 0.018)
RELEASE_SPEED = (0.0, 0.3, 0.6)
RELEASE_ACCEL_STEP = (0.05, 0.07, 0.11)
RELEASE_DECEL_STEP = (0.16, 0.18, 0.18)
RELEASE_MAX_SPEED = 0.8
# Behind a car below about 10 mph the G90 delivered only 55-80% of the braking asked for on logged
# drives, and nothing fed the shortfall back. Ask for more until the car actually slows as planned.
CATCH_UP_SPEED = (4.5, 5.5)  # m/s, fades out
CATCH_UP_MIN_ASK = -0.3  # m/s^2. Only while the plan is really braking.
CATCH_UP_RATE = 1.0  # extra m/s^2 per second for each m/s^2 missing
CATCH_UP_DEADBAND = 0.1  # m/s^2
CATCH_UP_DELAY = 50  # frames. Measured braking is compared with what was asked this long ago.
CATCH_UP_MAX = 0.8  # m/s^2 extra at most
CATCH_UP_RELEASE = 2.0  # m/s^2 per second
CATCH_UP_FLOOR = -3.5
DT = 0.01


def stopping_decel_rate(cp):
  return 0.55 if cp.carFingerprint == CAR.GENESIS_G90 and cp.openpilotLongitudinalControl else None


def forecast_should_stop(cp, speeds, time_indices, action_t):
  """G90's original two-horizon stopping decision; no acceleration shaping."""
  if cp.carFingerprint != CAR.GENESIS_G90 or not cp.openpilotLongitudinalControl:
    return None
  if len(speeds) == len(time_indices):
    target = np.interp(action_t, time_indices, speeds)
    target_one_second = np.interp(action_t + 1.0, time_indices, speeds)
  else:
    target = target_one_second = 0.0
  # The original CarParams field was Float32 before its planner toggle copy.
  threshold = float(np.float32(0.8))
  return bool(target < threshold and target_one_second < threshold)


class G90LongitudinalPolicy:
  """G90 stop hold and launch shaping at the controller's 100 Hz cadence."""

  def __init__(self):
    self.actual_accel = 0.0
    self.release_active = False
    self.last_state = LongCtrlState.off
    self.catch_up = 0.0
    self.asked = deque(maxlen=CATCH_UP_DELAY)

  def _catch_up(self, accel, speed, state, measured, lead):
    fade = float(np.interp(speed, CATCH_UP_SPEED, (1.0, 0.0)))
    self.asked.append(accel)
    asked = self.asked[0]
    if (state == LongCtrlState.pid and lead and fade > 0.0 and measured is not None and np.isfinite(measured) and
        accel < CATCH_UP_MIN_ASK and len(self.asked) == CATCH_UP_DELAY and max(self.asked) < CATCH_UP_MIN_ASK):
      missing = measured - asked
      missing = max(abs(missing) - CATCH_UP_DEADBAND, 0.0) * np.sign(missing)
      self.catch_up = float(np.clip(self.catch_up - CATCH_UP_RATE * missing * DT, -CATCH_UP_MAX, 0.0))
    elif accel >= 0.0:
      self.catch_up = 0.0  # Never brake into a launch. The stop hold below keeps its own limit.
    else:
      self.catch_up = min(self.catch_up + CATCH_UP_RELEASE * DT, 0.0)
      fade = 1.0
    return max(accel + self.catch_up * fade, CATCH_UP_FLOOR) if self.catch_up < 0.0 else accel

  def update(self, accel, speed, state, active, measured=None, lead=False):
    if active:
      accel = self._catch_up(accel, speed, state, measured, lead)
    if not active:
      self.actual_accel = 0.0
      self.release_active = False
      self.catch_up = 0.0
      self.asked.clear()
    elif state == LongCtrlState.stopping and speed <= HOLD_SPEED[-1]:
      self.release_active = False
      target = min(0.0, max(accel, float(np.interp(speed, HOLD_SPEED, HOLD_ACCEL))))
      if self.actual_accel < target:
        self.actual_accel = min(self.actual_accel + float(np.interp(speed, RELAX_SPEED, RELAX_STEP)), target)
      else:
        self.actual_accel = target
    else:
      if self.last_state == LongCtrlState.stopping and state == LongCtrlState.pid and accel > 0.0 and speed < RELEASE_MAX_SPEED:
        self.release_active = True
      if self.release_active:
        accel_step = float(np.interp(speed, RELEASE_SPEED, RELEASE_ACCEL_STEP))
        decel_step = float(np.interp(speed, RELEASE_SPEED, RELEASE_DECEL_STEP))
        self.actual_accel = float(np.clip(accel, self.actual_accel - decel_step, self.actual_accel + accel_step))
        if speed >= RELEASE_MAX_SPEED or accel <= 0.0 or self.actual_accel >= accel - 1e-3:
          self.release_active = False
      else:
        self.actual_accel = accel
    self.last_state = state
    return self.actual_accel
