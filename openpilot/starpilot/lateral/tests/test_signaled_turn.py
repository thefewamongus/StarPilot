import math
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR

from openpilot.common.constants import CV
from openpilot.starpilot.lateral.signaled_turn import BUTTON, MAX_REQUEST, RISE_RATE, SignaledTurn, supported

LEFT, RIGHT = -1, 1


def path(curvature, length=40):
  if curvature == 0:
    return SimpleNamespace(position=SimpleNamespace(x=[float(s) for s in range(length)], y=[0.0] * length))
  steps = [min(s, 1.5 / abs(curvature)) for s in range(length)]
  return SimpleNamespace(position=SimpleNamespace(x=[math.sin(s * curvature) / curvature for s in steps],
                                                  y=[(1 - math.cos(s * curvature)) / curvature for s in steps]))


class Drive:
  def __init__(self, direction=RIGHT, mph=10., curve=0.08):
    self.turn = SignaledTurn()
    self.cs = {'vEgo': mph * CV.MPH_TO_MS, 'leftBlinker': direction == LEFT, 'rightBlinker': direction == RIGHT, 'brakePressed': False,
                   'steeringPressed': False, 'steeringTorque': 0., 'standstill': False, 'leftBlindspot': False, 'rightBlindspot': False}
    self.model, self.frame = path(curve * direction), 0

  def step(self, frames=1, press=False, desired=0., curvature=0., valid=True, lateral_active=True, stopping=False, repeat=False, **changes):
    self.cs.update(changes)
    out = desired
    for i in range(frames):
      self.frame += not repeat
      events = [SimpleNamespace(type=BUTTON, pressed=True)] if press and i == 0 else []
      out = self.turn.update(SimpleNamespace(**self.cs, buttonEvents=events), self.model, desired, curvature=curvature,
                             valid=valid, lateral_active=lateral_active, stopping=stopping, event_ns=self.frame)
    return out


def test_only_the_g90():
  for car in (CAR.GENESIS_G90, CAR.GENESIS_G80, CAR.GENESIS_G70, CAR.HYUNDAI_IONIQ_6):
    assert supported(CarInterface.get_non_essential_params(car)) == (car == CAR.GENESIS_G90)


@pytest.mark.parametrize('direction', (LEFT, RIGHT))
def test_signal_alone_does_nothing_and_a_press_follows_the_path(direction):
  drive = Drive(direction)
  assert drive.step(300, desired=0.01 * direction) == 0.01 * direction
  assert drive.turn.state == 0
  drive.step(press=True)
  assert drive.turn.state in (direction, 2 * direction)
  assert drive.step(150) * direction == pytest.approx(0.08, rel=0.1)
  assert drive.turn.state == 2 * direction


def test_press_without_a_signal_or_at_lane_change_speed_does_nothing():
  for changes in ({'rightBlinker': False}, {'leftBlinker': True}, {'vEgo': 21 * CV.MPH_TO_MS}):
    drive = Drive()
    drive.step(press=True, **changes)
    assert drive.step(100) == 0. and drive.turn.state == 0


def test_never_invents_a_turn_on_a_straight_or_opposite_path():
  for curve in (0., -0.08):
    drive = Drive(curve=curve)
    drive.step(press=True)
    assert all(drive.step(desired=0.002) == 0.002 for _ in range(200))


def test_request_is_capped_ramped_and_never_below_the_model():
  drive = Drive(curve=0.2)
  previous = drive.step(press=True)
  for _ in range(200):
    value = drive.step()
    assert 0 <= value <= MAX_REQUEST and value - previous <= RISE_RATE * 0.01 + 1e-9
    previous = value
  assert drive.step(desired=0.15) == 0.15


@pytest.mark.parametrize('cancel', ({'rightBlinker': False}, {'leftBlinker': True, 'rightBlinker': False}, {'leftBlinker': True},
                                    {'lateral_active': False}, {'steeringPressed': True, 'steeringTorque': 200.},
                                    {'vEgo': 21 * CV.MPH_TO_MS}, {'valid': False}, {'press': True}))
def test_every_cancel_is_immediate_and_stays_cancelled(cancel):
  drive = Drive()
  drive.step(press=True)
  assert drive.step(100) > 0.05
  before = dict(drive.cs)
  assert drive.step(**cancel) == 0.
  assert drive.step(100, **before) == 0. and drive.turn.state == 0


def test_brake_waits_on_the_approach_and_cancels_in_the_turn():
  drive = Drive()
  drive.step(press=True)
  drive.step(50)
  assert drive.step(200, brakePressed=True) == 0. and drive.turn.state == RIGHT
  assert drive.step(100, brakePressed=False) > 0.05
  drive.step(100, curvature=0.08)
  assert drive.step(brakePressed=True) == 0. and drive.turn.state == 0
  assert drive.step(100, brakePressed=False) == 0.


def test_helping_by_hand_does_not_cancel():
  drive = Drive()
  drive.step(press=True)
  assert drive.step(100, steeringPressed=True, steeringTorque=-200.) > 0.05


def test_armed_at_a_stop_waits_for_the_brake_and_speed():
  drive = Drive(mph=0.)
  drive.step(press=True, brakePressed=True, standstill=True, lateral_active=False)
  assert drive.step(6000, lateral_active=False) == 0. and drive.turn.state == RIGHT
  drive.step(50, brakePressed=False)
  assert drive.step(100, standstill=False, vEgo=4.) > 0.05


@pytest.mark.parametrize('pause', ({'rightBlindspot': True}, {'stopping': True}, {'desired': -0.02}))
def test_pause_removes_the_request(pause):
  drive = Drive()
  drive.step(press=True)
  drive.step(100)
  assert drive.step(**pause) == pause.get('desired', 0.)


def test_finishes_after_the_turn_or_when_no_turn_starts():
  drive = Drive()
  drive.step(press=True)
  drive.step(450, curvature=0.08)
  assert drive.turn.state == 0
  drive = Drive(curve=0.)
  drive.step(press=True)
  drive.step(1600)
  assert drive.turn.state == 0


def test_one_press_read_twice_counts_once():
  drive = Drive()
  drive.step(press=True)
  drive.step(press=True, repeat=True)
  assert drive.turn.state != 0


def test_bad_inputs_fall_back_to_the_model():
  drive = Drive()
  drive.step(press=True)
  for model in (path(0.08), SimpleNamespace(position=SimpleNamespace(x=[], y=[])),
                SimpleNamespace(position=SimpleNamespace(x=[math.nan] * 33, y=[0.] * 33))):
    drive.model = model
    assert math.isfinite(drive.step())
  assert drive.step(100) == 0.
  assert drive.step(vEgo=math.nan, desired=0.01) == 0.01 and drive.turn.state == 0


def test_button_is_the_one_the_g90_reports():
  assert BUTTON == structs.CarState.ButtonEvent.Type.gapAdjustCruise


def test_speed_noise_at_a_red_light_does_not_cancel():
  # Logged on the car: the speed estimate settles near -0.001 m/s while stopped.
  drive = Drive(LEFT)
  drive.step(press=True, vEgo=0., standstill=True, brakePressed=True, lateral_active=False)
  drive.step(6000, vEgo=-0.0013, lateral_active=False, stopping=True)
  assert drive.turn.state == LEFT
  assert drive.step(200, vEgo=4., standstill=False, brakePressed=False) < -0.05


def test_status_is_steady_while_the_model_and_the_request_trade_places():
  drive = Drive()
  drive.step(100, press=True)
  states = []
  for frame in range(200):
    drive.step(desired=0.1 if frame % 4 < 2 else 0.)
    states.append(drive.turn.state)
  assert set(states) == {2 * RIGHT}
  drive.step(rightBlinker=False)
  assert drive.turn.state == 0
