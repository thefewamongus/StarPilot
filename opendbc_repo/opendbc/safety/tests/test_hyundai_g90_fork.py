#!/usr/bin/env python3
"""G90-only fork: the controller and the safety firmware must agree on every steering frame."""
import random
import unittest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, CarControllerParams, HyundaiSafetyFlags
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.structs import CarParams
from opendbc.safety.tests import test_hyundai_classic_long_aol as classic_long
from opendbc.safety.tests.common import CANPackerSafety
from opendbc.safety.tests.libsafety import libsafety_py

EPS_FAULT_FLOOR = 410  # lowest request seen to fault this EPS is 414; 410 is rejected on other HKG racks
AOL = 0x0400
LONG, LDA = int(HyundaiSafetyFlags.LONG), int(HyundaiSafetyFlags.HAS_LDA_BUTTON)
STOCK_PROFILES = (HyundaiSafetyFlags.EV_GAS, HyundaiSafetyFlags.HYBRID_GAS, HyundaiSafetyFlags.FCEV_GAS,
                  HyundaiSafetyFlags.CAMERA_SCC, HyundaiSafetyFlags.CAN_REFRESH_MSGS | HyundaiSafetyFlags.CAMERA_SCC)


class TestG90Fork(unittest.TestCase):
  def setUp(self):
    self.safety = libsafety_py.libsafety
    self.packer = CANPackerSafety("hyundai_can_generated")
    self.params = CarControllerParams(CarInterface.get_params(CAR.GENESIS_G90, gen_empty_fingerprint(), [], True, False, False))

  def _mode(self, param, experience=0, model=CarParams.SafetyModel.hyundai):
    self.safety.set_alternative_experience(experience)
    self.assertEqual(self.safety.set_safety_hooks(model, param), 0)
    self.safety.init_tests()
    self.safety.set_controls_allowed(True)

  def _driver(self, torque):
    for _ in range(6):
      self.safety.safety_rx_hook(self.packer.make_can_msg_safety("MDPS12", 0, {"CR_Mdps_StrColTq": torque}))

  def _steer(self, torque, req=1):
    return self.safety.safety_tx_hook(self.packer.make_can_msg_safety("LKAS11", 0, {"CR_Lkas_StrToqReq": torque, "CF_Lkas_ActToi": req}))

  def _peak(self, sign, driver=0):
    self._driver(driver)
    peak = 0
    for torque in range(1, 700):
      self.safety.set_desired_torque_last(sign * (torque - 1))
      self.safety.set_rt_torque_last(sign * (torque - 1))
      if not self._steer(sign * torque):
        break
      peak = torque
    return peak

  def test_never_reaches_the_eps_fault(self):
    self.assertEqual(self.params.STEER_MAX, 409)
    self.assertLess(self.params.STEER_MAX, EPS_FAULT_FLOOR)
    for sign in (-1, 1):
      for driver in (-400, 0, 400):
        with self.subTest(sign=sign, driver=driver):
          self._mode(LONG)
          self.assertEqual(self._peak(sign, driver), 0 if sign * driver < 0 else 409)

  def test_always_on_lateral_uses_the_same_limits(self):
    for param in (LONG | AOL, LONG | AOL | LDA):
      for sign in (-1, 1):
        for drag, expected in ((0, 409), (110, 409), (150, 329), (400, 0)):
          with self.subTest(param=hex(param), sign=sign, drag=drag):
            case = classic_long.TestHyundaiClassicLongAol(methodName="runTest")
            case.setUp()
            self.addCleanup(case.tearDown)
            case.reset(param)
            for _ in range(6):
              case.feed(param)
            case.feed(param, button=2)
            case.feed(param)
            self.assertEqual(case.request(1), 1)  # steering only, cruise off
            self.assertEqual(self._peak(sign, -sign * drag), expected)

  def test_hands_off_drag_keeps_torque_but_a_driver_still_wins(self):
    for sign in (-1, 1):
      for drag, expected in ((0, 409), (80, 409), (110, 409), (120, 389), (150, 329), (314, 1), (315, 0), (400, 0)):
        with self.subTest(sign=sign, drag=drag):
          self._mode(LONG)
          self.assertEqual(self._peak(sign, -sign * drag), expected)

  def test_other_profiles_keep_stock_limits(self):
    for param in STOCK_PROFILES:
      for extra in (0, LONG):
        with self.subTest(param=int(param), extra=extra):
          self._mode(int(param) | extra)
          self.assertEqual(self._peak(1), 384)
          self._mode(int(param) | extra)
          self.assertEqual(self._peak(1, -80), 324)
    self._mode(0, model=CarParams.SafetyModel.hyundaiLegacy)
    self.assertEqual(self._peak(1), 384)

  def test_only_the_g90_controller_changed(self):
    for car in CAR:
      if car != CAR.GENESIS_G90:
        cp = structs.CarParams(carFingerprint=car, flags=int(car.config.flags))
        self.assertNotEqual(CarControllerParams(cp).STEER_DRIVER_ALLOWANCE, 110, car)

  def test_controller_output_is_never_blocked(self):
    rng = random.Random(90)
    self._mode(LONG)
    last, wanted, driver = 0, 0, 0
    for frame in range(200000):
      if frame % 60 == 0:
        wanted = rng.choice((-1, -1, 1, 1, 0)) * rng.choice((409, 409, 200, rng.randint(0, 409)))
      if frame % 25 == 0:
        driver = rng.choice((-1, 1)) * rng.choice((0, 80, 110, 120, 200, rng.randint(0, 500)))
        self._driver(driver)
      self.safety.set_timer((frame + 1) * 10000)
      last = apply_driver_steer_torque_limits(wanted, last, driver, self.params)
      self.assertTrue(self._steer(last), (frame, last, wanted, driver))


if __name__ == "__main__":
  unittest.main()
