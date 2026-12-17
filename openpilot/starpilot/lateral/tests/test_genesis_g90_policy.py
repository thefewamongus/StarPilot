import math
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR
from opendbc.car.vehicle_model import VehicleModel

from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.starpilot.flm.native_baseline import effective_native_valid
from openpilot.starpilot.lateral.generic_torque_policy import GenericTorquePolicy
from openpilot.starpilot.lateral.genesis_g90_policy import GenesisG90TorquePolicy, response_factor, turn_in
from openpilot.starpilot.lateral.torque_extension import TorqueExtension, selected_policy


def controller(car=CAR.GENESIS_G90, generic=False):
  cp = CarInterface.get_non_essential_params(car)
  control = LatControlTorque(cp.as_reader(), CarInterface(cp), 0.01)
  if generic:
    control.starpilot_extension = TorqueExtension(GenericTorquePolicy(control, cp.as_reader()))
    control.pid._k_p = [[0.0], [0.6]]
  return cp, control


def run(cp, control, mph, lat_accel, frames=40, angle=0.0, pressed=False):
  speed = mph * CV.MPH_TO_MS
  cs = SimpleNamespace(vEgo=speed, aEgo=0.0, steeringAngleDeg=angle, steeringRateDeg=0.0, steeringPressed=pressed, steeringTorque=0.0,
                       leftBlinker=False, rightBlinker=False, standstill=False, brakePressed=False, gasPressed=False,
                       steerFaultTemporary=False, steerFaultPermanent=False,
                       gearShifter=structs.CarState.GearShifter.drive, canValid=True, canTimeout=False)
  params = SimpleNamespace(angleOffsetDeg=0.0, roll=0.0)
  vm = VehicleModel(cp)
  return [control.update(True, cs, vm, params, False, lat_accel / speed ** 2, False, 0.35)[0] for _ in range(frames)]


def test_only_the_g90_uses_this_policy():
  assert isinstance(selected_policy(controller()[1]), GenesisG90TorquePolicy)
  for car in (CAR.GENESIS_G80, CAR.GENESIS_G70):
    assert not isinstance(selected_policy(controller(car)[1]), GenesisG90TorquePolicy)


def test_factor_is_bounded_continuous_and_unchanged_on_the_highway():
  for selected in (3.852, 2.7, 1.8):
    values = [response_factor(selected, mph / 10 * CV.MPH_TO_MS) for mph in range(900)]
    assert all(min(1.5, selected) <= value <= selected for value in values)
    assert max(abs(b - a) for a, b in zip(values, values[1:], strict=False)) < 0.02
    assert all(value == pytest.approx(selected) for value in values[450:])


def test_low_speed_turn_gets_more_torque_in_both_directions():
  for mph in (12, 16, 20, 25):
    for request in (-0.1, 0.1):
      new, old = run(*controller(), mph, request)[-1], run(*controller(generic=True), mph, request)[-1]
      assert new * old > 0
      assert abs(old) < abs(new) <= 1.0


def test_turn_in_only_helps_a_tightening_turn_the_car_is_short_of():
  for side in (-1, 1):
    assert turn_in(1.5 * side, 1.0 * side, 0.5 * side, 8.0) * side == pytest.approx(0.6)
    assert turn_in(0.3 * side, 1.0 * side, 0.0, 8.0) == 0.0  # near center
    assert turn_in(1.5 * side, -1.0 * side, 0.5 * side, 8.0) == 0.0  # unwinding
    assert turn_in(1.5 * side, 1.0 * side, 1.6 * side, 8.0) == 0.0  # already there
    assert turn_in(1.5 * side, 1.0 * side, 0.5 * side, 45 * CV.MPH_TO_MS) == 0.0


def test_highway_output_matches_the_shared_policy():
  for mph in (45, 60, 75):
    assert run(*controller(), mph, 0.4) == pytest.approx(run(*controller(generic=True), mph, 0.4))


def test_output_is_always_finite_and_limited():
  for mph in (1, 3, 8, 12, 20, 30, 45, 80):
    for request in (-8.0, 0.0, 8.0):
      for angle in (-300.0, 0.0, 300.0):
        assert all(math.isfinite(value) and abs(value) <= 1.0 for value in run(*controller(), mph, request, angle=angle))


def test_selected_and_learned_parameters_survive_every_frame():
  cp, control = controller()
  for learned in (None, (2.78, -0.34, 0.1)):
    if learned is not None:
      control.update_torque_parameters(*learned)
    before = (control.torque_params.latAccelFactor, control.torque_params.latAccelOffset, control.torque_params.friction,
              control.pid.pos_limit, control.pid.neg_limit)
    run(cp, control, 15, 2.0)
    after = (control.torque_params.latAccelFactor, control.torque_params.latAccelOffset, control.torque_params.friction,
             control.pid.pos_limit, control.pid.neg_limit)
    assert after == before
    assert effective_native_valid(control, cp)


def test_parameters_are_restored_when_an_update_fails():
  cp, control = controller()
  before = control.torque_params.latAccelFactor, control.pid.pos_limit, control.pid.neg_limit
  with pytest.raises(AttributeError):
    control.starpilot_extension.policy.update(True, SimpleNamespace(vEgo=5.0), None, None, False, 0.0, False, 0.35)
  assert (control.torque_params.latAccelFactor, control.pid.pos_limit, control.pid.neg_limit) == before
