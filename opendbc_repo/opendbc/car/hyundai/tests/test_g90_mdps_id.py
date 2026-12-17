from types import SimpleNamespace as NS

import pytest

from opendbc.car.can_definitions import CanData
from opendbc.car.hyundai import g90_mdps_id
from opendbc.car.hyundai.g90_mdps_id import MDPS_ADDR, RECORDS, WHEEL_SPEEDS, read_identification
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR

PART = b'57700-D2000 1.05'


class FakeCar:
  """Answers like an older steering computer and records every frame it receives."""

  def __init__(self, answers, wheel=0):
    self.answers, self.wheel = answers, wheel
    self.sent, self.queue, self.rest = [], [], []

  def send(self, msgs):
    for msg in msgs:
      self.sent.append(msg)
      if msg.dat[0] == 0x30:
        self.queue += self.rest
        self.rest = []
        continue
      answer = self.answers.get(bytes(msg.dat[1:1 + msg.dat[0]]))
      if answer is None:
        continue
      if len(answer) < 8:
        self.queue.append(bytes([len(answer)]) + answer.ljust(7, b'\0'))
      else:
        self.queue.append(bytes([0x10, len(answer)]) + answer[:6])
        tail = answer[6:]
        self.rest = [bytes([0x20 | (i // 7 + 1)]) + tail[i:i + 7].ljust(7, b'\0') for i in range(0, len(tail), 7)]

  def recv(self, wait_for_one=False):
    packet = [CanData(WHEEL_SPEEDS, self.wheel.to_bytes(2, 'little') * 4, 0)]
    packet += [CanData(MDPS_ADDR + 8, dat, 0) for dat in self.queue]
    self.queue = []
    return [packet]


@pytest.fixture(autouse=True)
def short_timeout(monkeypatch):
  monkeypatch.setattr(g90_mdps_id, 'TIMEOUT', 0.01)


def requests(car):
  return [bytes(m.dat[1:1 + m.dat[0]]) for m in car.sent if m.dat[0] != 0x30]


def test_reads_multi_frame_records_and_skips_missing_ones():
  answers = {bytes([0x1A, record]): bytes([0x7F, 0x1A, 0x12]) for record in RECORDS}
  answers[b'\x1a\x87'] = b'\x5a\x87' + PART
  car = FakeCar(answers)
  assert read_identification(car.recv, car.send) == {0x87: PART}
  assert requests(car) == [bytes([0x1A, record]) for record in RECORDS]


@pytest.mark.parametrize('answer', [None, b'\x7f\x1a\x11', b'\x7f\x1a\x80', b'\x7f\x1a\x78'])
def test_stops_after_one_request_when_the_service_is_refused(answer):
  car = FakeCar({bytes([0x1A, RECORDS[0]]): answer})
  assert read_identification(car.recv, car.send) == {}
  assert len(requests(car)) == 1


def test_sends_nothing_while_the_wheels_turn():
  car = FakeCar({}, wheel=40)
  assert read_identification(car.recv, car.send) == {}
  assert not car.sent


def test_sends_nothing_without_wheel_speeds():
  car = FakeCar({})
  assert read_identification(lambda wait_for_one=False: [], car.send) == {}
  assert not car.sent


def test_only_read_requests_go_to_the_steering_computer():
  car = FakeCar({bytes([0x1A, record]): bytes([0x5A, record]) + PART for record in RECORDS})
  assert len(read_identification(car.recv, car.send)) == len(RECORDS)
  assert all(m.address == MDPS_ADDR and m.src == 0 and len(m.dat) == 8 for m in car.sent)
  assert all(request[0] == 0x1A for request in requests(car))
  assert 0x90 not in RECORDS and 0x8C not in RECORDS


@pytest.mark.parametrize('fingerprint,calls', [(CAR.GENESIS_G90, 1), (CAR.GENESIS_G80, 0)])
def test_only_the_g90_startup_asks(monkeypatch, fingerprint, calls):
  seen = []
  monkeypatch.setattr(g90_mdps_id, 'read_identification', lambda *args: seen.append(args))
  cp = NS(openpilotLongitudinalControl=False, carFingerprint=fingerprint, flags=0)
  CarInterface.init(cp, None, None)
  assert len(seen) == calls
  CarInterface.deinit(cp, None, None)
  assert len(seen) == calls


def test_a_failure_does_not_block_startup(monkeypatch):
  def fail(*_args):
    raise RuntimeError
  monkeypatch.setattr(g90_mdps_id, 'read_identification', fail)
  CarInterface.init(NS(openpilotLongitudinalControl=False, carFingerprint=CAR.GENESIS_G90, flags=0), None, None)
