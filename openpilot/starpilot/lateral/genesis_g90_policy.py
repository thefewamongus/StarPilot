"""Low-speed torque response for the 2017 Genesis G90.

The G90 borrows the G70's lateral-acceleration factor (3.85 m/s^2 at full
torque). A logged drive measured about 1.1 at 12 mph, 1.5 at 16 mph, 1.7 at
20 mph and 1.9 at 24 mph, so tight turns reached full torque too late. The
on-car learner cannot correct that: it only samples above 15 m/s and is bounded
to 70% of the vehicle value. This lowers the factor at low speed only and
returns to the vehicle or learned value by 45 mph.

Steering limits, rate limits and the safety firmware are unchanged.
"""

from numpy import interp

from opendbc.car.hyundai.values import CAR

from openpilot.common.constants import CV
from openpilot.starpilot.lateral.controller_selection import generic_torque_supported
from openpilot.starpilot.lateral.generic_torque_policy import GenericTorquePolicy

# Kept above the measured response at every point, so the car is asked for less
# torque than the measurement alone would suggest.
RESPONSE_SPEEDS = [mph * CV.MPH_TO_MS for mph in (10., 15., 20., 25.)]
RESPONSE_FACTORS = [1.5, 1.7, 2.0, 2.2]
BLEND_SPEEDS = [25. * CV.MPH_TO_MS, 45. * CV.MPH_TO_MS]


def supported_cp(cp) -> bool:
  return bool(cp.brand == 'hyundai' and cp.carFingerprint == CAR.GENESIS_G90 and generic_torque_supported(cp))


def response_factor(factor: float, speed: float) -> float:
  """Effective lateral-acceleration factor, never above the selected one."""
  low_speed = min(factor, float(interp(speed, RESPONSE_SPEEDS, RESPONSE_FACTORS)))
  return float(interp(speed, BLEND_SPEEDS, [low_speed, factor]))


class GenesisG90TorquePolicy(GenericTorquePolicy):
  supported_cp = staticmethod(supported_cp)

  def update(self, active, cs, vm, params, safety_limited, curvature, curvature_limited, delay):
    parent = self.parent
    pid = parent.pid
    factor = parent.torque_params.latAccelFactor
    limits = pid.pos_limit, pid.neg_limit
    # The learner and settings own the stored factor, so it is restored every frame.
    try:
      parent.torque_params.latAccelFactor = response_factor(factor, cs.vEgo)
      parent.update_limits()
      return super().update(active, cs, vm, params, safety_limited, curvature, curvature_limited, delay)
    finally:
      parent.torque_params.latAccelFactor = factor
      pid.set_limits(*limits)
