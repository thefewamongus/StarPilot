import unittest

from opendbc.can import CANParser
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.hyundai.g90_longitudinal import G90LongitudinalPolicy, LongCtrlState
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, DBC


def params(car=CAR.GENESIS_G90, alpha=True, release=False):
  return CarInterface.get_params(car, gen_empty_fingerprint(), [], alpha, release, False)


class TestG90Longitudinal(unittest.TestCase):
  def test_stop_hold_relaxes_braking_then_release_ramps(self):
    policy = G90LongitudinalPolicy()
    self.assertAlmostEqual(policy.update(-2, 2, LongCtrlState.stopping, True), -1.55)
    self.assertAlmostEqual(policy.update(-2, 0, LongCtrlState.stopping, True), -1.45)
    for _ in range(20):
      policy.update(-2, 0, LongCtrlState.stopping, True)
    self.assertAlmostEqual(policy.actual_accel, -0.1)
    self.assertAlmostEqual(policy.update(1, 0, LongCtrlState.pid, True), -0.05)
    self.assertTrue(policy.release_active)
    self.assertAlmostEqual(policy.update(1, 0, LongCtrlState.pid, True), 0)
    self.assertEqual(policy.update(1, 0, LongCtrlState.off, False), 0)
    self.assertFalse(policy.release_active)
    self.assertEqual(policy.update(1, 0, LongCtrlState.pid, True), 1)

  def test_only_g90_with_longitudinal_ownership_uses_policy(self):
    for car in (CAR.GENESIS_G90, CAR.GENESIS_G80):
      for alpha in (False, True):
        for release in (False, True):
          with self.subTest(car=car, alpha=alpha, release=release):
            cp = params(car, alpha, release)
            ci = CarInterface(cp)
            self.assertEqual(ci.CC.g90_longitudinal is not None, car == CAR.GENESIS_G90 and cp.openpilotLongitudinalControl)
            self.assertEqual(cp.pcmCruise, not cp.openpilotLongitudinalControl)

  def test_classic_can_uses_shaped_accel_and_inactive_messages_are_neutral(self):
    from opendbc.safety.tests.libsafety import libsafety_py
    from opendbc.safety.tests.libsafety.libsafety_py import make_CANPacket

    cp = params()
    native = libsafety_py.libsafety
    self.assertEqual(native.set_safety_hooks(cp.safetyConfigs[-1].safetyModel.raw, cp.safetyConfigs[-1].safetyParam), 0)
    native.init_tests()
    native.set_controls_allowed(True)
    ci = CarInterface(cp)
    ci.update([])
    parser = CANParser(DBC[CAR.GENESIS_G90][Bus.pt], [("SCC12", 0)], 0)
    command = structs.CarControl(enabled=True, longActive=True)
    command.hudControl.setSpeed = 20
    for frame in range(160):
      stopped = frame < 80
      command.actuators.longControlState = LongCtrlState.stopping if stopped else LongCtrlState.pid
      command.actuators.accel = -2 if stopped else 1
      ci.CS.out.vEgo = max(0, 2 - frame * 0.05)
      native.set_timer(frame * 10_000)
      actuators, messages = ci.CC.update(command.as_reader(), ci.CS, frame * 10_000_000)
      for address, data, bus in messages:
        self.assertTrue(native.safety_tx_hook(make_CANPacket(address, bus, data)), (frame, address, data))
      if frame % 2 == 0:
        parser.update((1_000_000_000 + frame * 10_000_000, messages))
        self.assertAlmostEqual(parser.vl["SCC12"]["aReqRaw"], actuators.accel, delta=0.011)
        self.assertAlmostEqual(parser.vl["SCC12"]["aReqValue"], actuators.accel, delta=0.011)
    command.enabled = command.longActive = False
    command.actuators.accel = 0
    _, messages = ci.CC.update(command.as_reader(), ci.CS, 1_600_000_000)
    parser.update((2_600_000_000, messages))
    self.assertEqual(parser.vl["SCC12"]["aReqRaw"], 0)
    self.assertEqual(parser.vl["SCC12"]["aReqValue"], 0)


class TestG90BrakingCatchUp(unittest.TestCase):
  PID = LongCtrlState.pid

  def drive(self, policy, seconds, ask=-1.0, speed=3.0, lead=True, delivered=0.55, state=None):
    sent = measured = 0.0
    pending = [0.0] * 40  # the car answers about half a second late
    for _ in range(int(seconds * 100)):
      sent = policy.update(ask, speed, state or self.PID, True, measured=measured, lead=lead)
      pending.append(sent * delivered)
      measured += (pending.pop(0) - measured) * 0.1
    return sent, measured

  def test_a_weak_car_behind_a_lead_is_asked_for_more_until_it_slows_as_planned(self):
    policy = G90LongitudinalPolicy()
    sent, measured = self.drive(policy, 6.0)
    self.assertLess(sent, -1.5)
    self.assertGreaterEqual(sent, -1.0 - 0.8 - 1e-6)
    self.assertLess(measured, -0.85)
    self.assertLess(self.drive(G90LongitudinalPolicy(), 6.0, delivered=0.55)[1], -0.85)
    # A car that brakes as asked is left alone, also while its brakes are still coming on.
    for seconds in (0.3, 0.8, 1.5, 6.0):
      with self.subTest(seconds=seconds):
        self.assertAlmostEqual(self.drive(G90LongitudinalPolicy(), seconds, delivered=1.0)[0], -1.0, delta=0.03)

  def test_nothing_changes_without_a_lead_above_10_mph_or_when_not_braking(self):
    for kwargs in ({'lead': False}, {'speed': 5.6}, {'ask': -0.2}):
      with self.subTest(**kwargs):
        self.assertEqual(self.drive(G90LongitudinalPolicy(), 2.0, **kwargs)[0], kwargs.get('ask', -1.0))

  def test_fades_out_between_10_and_12_mph(self):
    low, mid = self.drive(G90LongitudinalPolicy(), 2.0, speed=4.5)[0], self.drive(G90LongitudinalPolicy(), 2.0, speed=5.0)[0]
    self.assertLess(low, mid)
    self.assertLess(mid, -1.0)

  def test_releases_gradually_and_at_once_for_a_launch(self):
    policy = G90LongitudinalPolicy()
    sent, _ = self.drive(policy, 6.0)
    self.assertLess(sent, -1.3)
    first = policy.update(-1.0, 3.0, self.PID, True, measured=-0.5, lead=False)
    self.assertLess(first, -1.0)
    self.assertGreaterEqual(first - sent, 0.0)
    self.assertLessEqual(first - sent, 0.021)
    self.drive(policy, 6.0)
    self.assertEqual(policy.update(0.5, 3.0, self.PID, True, measured=-0.5, lead=True), 0.5)
    self.assertEqual(policy.catch_up, 0.0)

  def test_off_resets_and_the_floor_holds(self):
    policy = G90LongitudinalPolicy()
    self.drive(policy, 6.0, ask=-3.0)
    self.assertLess(policy.catch_up, -0.5)
    self.assertGreaterEqual(policy.update(-3.4, 3.0, self.PID, True, measured=0.0, lead=True), -3.5)
    self.assertEqual(policy.update(-1.0, 3.0, LongCtrlState.off, False, measured=0.0, lead=True), 0.0)
    self.assertEqual(policy.catch_up, 0.0)

  def test_stop_hold_still_limits_braking_at_a_crawl(self):
    policy = G90LongitudinalPolicy()
    self.drive(policy, 6.0, speed=2.0)
    self.assertLess(policy.catch_up, -0.5)
    for _ in range(100):
      sent = policy.update(-1.0, 1.2, LongCtrlState.stopping, True, measured=-0.5, lead=True)
    self.assertGreaterEqual(sent, -1.0)
    self.assertEqual(policy.catch_up, 0.0)


class TestG90SoftStop(unittest.TestCase):
  def test_a_lagging_car_ends_the_stop_softly_in_the_same_distance(self):
    old = (-0.10, -0.10, -0.12, -0.18, -0.30, -0.50, -0.75, -1.00, -1.40, -1.80)
    import numpy as np
    from opendbc.car.hyundai import g90_longitudinal as g

    def stop(curve):
      speed, distance, pending, last = 3.0, 0.0, [-1.85] * 50, None
      while speed > 0.02:
        pending.append(float(np.interp(speed, g.HOLD_SPEED, curve)))
        accel = pending.pop(0)  # the car answers half a second late
        speed = max(speed + accel * 0.01, 0.0)
        distance += speed * 0.01
        if speed < 0.13 and last is None:
          last = accel
      return distance, last

    old_distance, old_end = stop(old)
    distance, end = stop(g.HOLD_ACCEL)
    self.assertLess(distance, old_distance + 0.05)
    self.assertGreater(end, -0.2)
    self.assertLess(old_end, -0.4)
