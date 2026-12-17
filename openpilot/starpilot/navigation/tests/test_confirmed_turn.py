from types import SimpleNamespace as NS

import pytest

from opendbc.car import structs
from openpilot.cereal import log
from openpilot.starpilot.navigation import intent as intent_module
from openpilot.starpilot.navigation.intent import CONFIRM_SERVICE, TurnIntent

NOW = 20_000_000_000


class SM(dict):
  pass


@pytest.fixture
def case():
  cp = structs.CarParams.new_message(carFingerprint='GENESIS_G90', brand='hyundai', steerControlType='torque')
  cp.safetyConfigs = [structs.CarParams.SafetyConfig.new_message(safetyModel='hyundai')]
  sm = SM(carState=NS(canValid=True, canTimeout=False, gearShifter='drive', vEgo=5., standstill=False, steeringPressed=False,
                      leftBlinker=True, rightBlinker=False, leftBlindspot=False, rightBlindspot=False),
          carControl=NS(latActive=True), deviceState=NS(started=True, startedMonoTime=1),
          longitudinalPlan=NS(shouldStop=False, modelMonoTime=NOW), **{CONFIRM_SERVICE: NS(signaledTurn=-1)})
  sm.valid = dict.fromkeys(sm, True)
  sm.alive = dict.fromkeys(sm, True)
  sm.logMonoTime = dict.fromkeys(sm, NOW)
  owner = TurnIntent(None, cp)
  owner.guidance = NS(sample=lambda *_args, **_kwargs: False)  # Automatic Turn Initiation is off.
  return owner, sm


def select(owner, sm, desire=log.Desire.none, model_stop=False):
  return owner.select(sm, NOW, desire, supported=True, model_stop=model_stop)


@pytest.mark.parametrize('state,left,expected', [
  (-1, True, log.Desire.turnLeft), (-2, True, log.Desire.turnLeft),
  (1, False, log.Desire.turnRight), (2, False, log.Desire.turnRight),
  (0, True, log.Desire.none), (1, True, log.Desire.none), (-1, False, log.Desire.none),
])
def test_press_sends_only_the_signaled_direction(case, state, left, expected):
  owner, sm = case
  sm[CONFIRM_SERVICE].signaledTurn = state
  sm['carState'].leftBlinker, sm['carState'].rightBlinker = left, not left
  assert select(owner, sm) == expected


def test_cancel_drops_the_turn(case):
  owner, sm = case
  assert select(owner, sm) == log.Desire.turnLeft
  sm[CONFIRM_SERVICE].signaledTurn = 0
  assert select(owner, sm) == log.Desire.none
  assert not owner.automatic_turn_enabled


@pytest.mark.parametrize('fault', ['stale', 'future', 'invalid', 'dead', 'absent'])
def test_bad_confirmation_is_ignored(case, fault):
  owner, sm = case
  if fault == 'stale':
    sm.logMonoTime[CONFIRM_SERVICE] = NOW - 200_000_000
  elif fault == 'future':
    sm.logMonoTime[CONFIRM_SERVICE] = NOW + 1
  elif fault == 'invalid':
    sm.valid[CONFIRM_SERVICE] = False
  elif fault == 'dead':
    sm.alive[CONFIRM_SERVICE] = False
  else:
    for table in (sm, sm.valid, sm.alive, sm.logMonoTime):
      del table[CONFIRM_SERVICE]
  assert select(owner, sm) == log.Desire.none


def test_red_light_waits_then_turns(case):
  owner, sm = case
  sm['carState'].standstill, sm['carState'].vEgo = True, -0.001
  assert select(owner, sm, model_stop=True) == log.Desire.none
  # Logged: one more stop sample at launch withheld the hint for the whole turn.
  sm['carState'].standstill, sm['carState'].vEgo = False, 1.
  for model_stop in (True, False, True, False):
    assert select(owner, sm, model_stop=model_stop) == log.Desire.turnLeft


def test_hint_is_renewed_before_the_model_forgets_it(case):
  owner, sm = case
  sent = []
  for frame in range(400):  # 20 s at 20 Hz
    now = NOW + frame * 50_000_000
    sm.logMonoTime = dict.fromkeys(sm, now)
    sm['longitudinalPlan'].modelMonoTime = now
    sent.append(owner.select(sm, now, log.Desire.none, supported=True, model_stop=False) == log.Desire.turnLeft)
  gaps = [i for i, on in enumerate(sent) if not on]
  assert len(gaps) == 3 and all(b - a == 101 for a, b in zip(gaps, gaps[1:], strict=False))
  assert all(sent[i + 1] for i in gaps)


def test_existing_guards_still_apply(case):
  owner, sm = case
  sm['carState'].leftBlindspot = True
  assert select(owner, sm) == log.Desire.none
  sm['carState'].leftBlindspot = False
  sm['carControl'].latActive = False
  assert select(owner, sm) == log.Desire.none
  sm['carControl'].latActive = True
  assert select(owner, sm, log.Desire.laneChangeLeft) == log.Desire.laneChangeLeft


def test_press_does_not_enable_route_guidance(case, monkeypatch):
  owner, sm = case
  monkeypatch.setattr(intent_module, 'current_instruction', lambda *_args: pytest.fail('route guidance was read'))
  assert select(owner, sm) == log.Desire.turnLeft
