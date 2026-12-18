import math
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR

from openpilot.common.constants import CV
from openpilot.starpilot.lateral.signaled_turn import (BUTTON, CRAWL_MAX, FOLLOW_LEAD, FOLLOW_MAX, MAX_REQUEST, PATH_SCALE, RISE_RATE, TRIM,
                                                       SignaledTurn, supported)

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

  def step(self, frames=1, press=False, desired=0., curvature=0., valid=True, lateral_active=True, repeat=False, **changes):
    self.cs.update(changes)
    out = desired
    for i in range(frames):
      self.frame += not repeat
      events = [SimpleNamespace(type=BUTTON, pressed=True)] if press and i == 0 else []
      out = self.turn.update(SimpleNamespace(**self.cs, buttonEvents=events), self.model, desired, curvature=curvature,
                             valid=valid, lateral_active=lateral_active, event_ns=self.frame)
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
  assert drive.turn.state * direction > 0
  assert drive.step(150) * direction == pytest.approx(0.08 * PATH_SCALE[direction], rel=0.1)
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


def test_request_is_capped_ramped_and_never_below_the_model_to_the_right():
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


def test_brake_neither_pauses_nor_cancels():
  # Logged: every right turn was driven on the brake, so the request never came.
  drive = Drive()
  drive.step(press=True, brakePressed=True)
  assert drive.step(100) > 0.05
  drive.step(100, curvature=0.08)
  assert drive.step(curvature=0.08) > 0.05 and drive.turn.state == 2 * RIGHT


@pytest.mark.parametrize('direction', (LEFT, RIGHT))
def test_crawl_turns_the_wheel_early_by_a_limited_amount(direction):
  drive = Drive(direction, mph=2., curve=0.15)
  drive.step(press=True, brakePressed=True)
  early = drive.step(200) * direction
  assert 0.01 < early <= CRAWL_MAX[direction]
  assert drive.step(200, vEgo=0.25) == 0.  # Steering is about to let go at a stop.


def test_crawl_does_not_unwind_a_wheel_the_driver_already_turned():
  drive = Drive(mph=2.)
  drive.step(press=True)
  assert drive.step(curvature=0.06) == pytest.approx(0.06)
  # A straight path still lets it unwind.
  drive = Drive(mph=2., curve=0.)
  drive.step(press=True)
  assert drive.step(50, curvature=0.06) == 0.


def test_a_plan_that_stops_short_adds_nothing():
  drive = Drive(mph=4.)
  drive.model = path(0.15, length=5)
  drive.step(press=True)
  assert drive.step(100) == 0.


def test_a_faster_left_trims_a_model_request_tighter_than_the_path():
  drive = Drive(LEFT, mph=15., curve=0.04)
  drive.step(press=True)
  assert drive.step(300, desired=-0.045) == pytest.approx(-0.045 * TRIM)
  assert drive.step(300, desired=-0.033) == pytest.approx(-0.04 * PATH_SCALE[LEFT], rel=0.1)
  assert drive.step(300, desired=-0.045, vEgo=3.) == -0.045  # Slow turns keep the model's request.
  drive.model = path(0.)
  assert drive.step(300, desired=-0.045, vEgo=6.) == -0.045


def test_the_trim_is_gradual():
  drive = Drive(LEFT, mph=15., curve=0.04)
  previous = drive.step(press=True, desired=-0.045)
  for _ in range(100):
    value = drive.step(desired=-0.045)
    assert abs(value - previous) < 0.0005
    previous = value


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


@pytest.mark.parametrize('pause', ({'rightBlindspot': True}, {'desired': -0.02}))
def test_pause_removes_the_request(pause):
  drive = Drive()
  drive.step(press=True)
  drive.step(100)
  assert drive.step(**pause) == pause.get('desired', 0.)


def test_finishes_after_the_turn():
  drive = Drive()
  drive.step(press=True)
  drive.step(450, curvature=0.08)
  assert drive.turn.state == 0


def test_stays_armed_as_long_as_the_signal_is_on():
  drive = Drive(curve=0.)
  drive.step(press=True)
  drive.step(20000, vEgo=3.)
  assert drive.turn.state == RIGHT
  drive.step(rightBlinker=False)
  assert drive.turn.state == 0


def late_path(straight, curvature, length=30):
  turn = path(curvature, length).position
  return SimpleNamespace(position=SimpleNamespace(x=[float(i) for i in range(straight)] + [x + straight for x in turn.x],
                                                  y=[0.] * straight + list(turn.y)))


@pytest.mark.parametrize('direction', (LEFT, RIGHT))
def test_presteer_is_smaller_the_farther_the_turn_and_only_below_5_mph(direction):
  asked = []
  for straight in (4, 8, 20):
    drive = Drive(direction, mph=4.)
    drive.model = late_path(straight, 0.15 * direction)
    drive.step(press=True)
    asked.append(drive.step(200) * direction)
  assert asked[0] > asked[1] > asked[2] >= 0. and asked[1] > 0.
  assert asked[1] < 0.01
  drive = Drive(direction, mph=8.)
  drive.model = late_path(14, 0.15 * direction)
  drive.step(press=True)
  assert drive.step(200) == 0.


@pytest.mark.parametrize('direction', (LEFT, RIGHT))
def test_hands_are_helped_then_the_wheel_is_held(direction):
  drive = Drive(direction, mph=3., curve=0.)  # The model does not see the turn.
  drive.step(press=True)
  hands = {'steeringPressed': True, 'steeringTorque': -200. * direction}
  assert drive.step(10, curvature=0.1 * direction, **hands) * direction == pytest.approx(0.1 + FOLLOW_LEAD)
  assert drive.step(10, curvature=0.165 * direction) * direction <= FOLLOW_MAX
  released = {'steeringPressed': False, 'steeringTorque': 0.}
  assert drive.step(50, curvature=0.1 * direction, **released) * direction > 0.1
  for _ in range(600):
    drive.step(curvature=0.02 * direction)
  assert drive.step(curvature=0.) == 0.  # Not held forever.


def test_a_wheel_turned_at_a_stop_is_still_held_at_launch():
  drive = Drive(mph=0., curve=0.)
  drive.step(press=True, standstill=True, brakePressed=True, lateral_active=False, curvature=0.08)
  drive.step(500, lateral_active=False, curvature=0.08)
  assert drive.step(100, standstill=False, vEgo=1.5, curvature=0.07) == pytest.approx(0.08)


def test_a_held_wheel_unwinds_when_the_path_leaves_the_turn():
  drive = Drive(mph=5.)
  drive.step(press=True)
  drive.step(260, curvature=0.1, steeringPressed=True, steeringTorque=-200.)
  assert drive.turn.state != 0
  drive.model = path(0.)
  assert drive.step(60, curvature=0.1, steeringPressed=False, steeringTorque=0.) == 0.


def test_steering_against_the_turn_still_cancels_a_held_wheel():
  drive = Drive(mph=3.)
  drive.step(press=True)
  drive.step(10, curvature=0.1, steeringPressed=True, steeringTorque=-200.)
  assert drive.step(curvature=0.1, steeringTorque=200.) == 0. and drive.turn.state == 0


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
  drive.step(6000, vEgo=-0.0013, lateral_active=False)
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


def real_model(model):
  """The same path as a logged modelV2 reader, whose lists cannot be sliced."""
  from openpilot.cereal import messaging
  msg = messaging.new_message('modelV2')
  msg.modelV2.position.x = list(model.position.x)
  msg.modelV2.position.y = list(model.position.y)
  return messaging.log_from_bytes(msg.to_bytes()).modelV2


@pytest.mark.parametrize('direction', (LEFT, RIGHT))
@pytest.mark.parametrize('mph', (3., 10.))
def test_a_real_model_message_gives_the_same_request(direction, mph):
  plain, real = Drive(direction, mph), Drive(direction, mph)
  real.model = real_model(real.model)
  with pytest.raises(TypeError):
    real.model.position.x[1:]
  for drive in (plain, real):
    drive.step(press=True)
  for _ in range(200):
    assert real.step() == pytest.approx(plain.step())
  assert real.turn.state == plain.turn.state != 0
