"""Ask the 2017 G90 steering computer for its part number and software version.

It rejects the usual UDS version request (0x22) with "service not supported", so
this uses the older KWP2000 one. The only service sent is ReadECUIdentification
(0x1A): no session change, no security access and no writes. It runs at startup
while the panda is still in diagnostic mode, and only with the wheels stopped.
"""
from opendbc.car.carlog import carlog
from opendbc.car.isotp_parallel_query import IsoTpParallelQuery

BUS = 0
MDPS_ADDR = 0x7d4
WHEEL_SPEEDS = 0x386
READ_ECU_IDENTIFICATION = 0x1A
# Serial number (0x8C) and VIN (0x90) are left out on purpose.
RECORDS = (0x80, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x91, 0x92, 0x94, 0x95, 0x97, 0x9A)
# These answers only mean that one record is missing.
RECORD_MISSING = (0x12, 0x31)
TIMEOUT = 0.1


def wheels_stopped(can_recv) -> bool:
  for _ in range(10):
    for packet in can_recv(wait_for_one=True):
      for msg in packet:
        if msg.src == BUS and msg.address == WHEEL_SPEEDS and len(msg.dat) == 8:
          return all(int.from_bytes(msg.dat[i:i + 2], 'little') & 0x3FFF == 0 for i in range(0, 8, 2))
  return False


def read_identification(can_recv, can_send) -> dict[int, bytes]:
  found: dict[int, bytes] = {}
  if not wheels_stopped(can_recv):
    carlog.warning('G90 MDPS identification skipped: wheels not confirmed stopped')
    return found
  for record in RECORDS:
    query = IsoTpParallelQuery(can_send, can_recv, BUS, [MDPS_ADDR], [bytes([READ_ECU_IDENTIFICATION, record])], [b''])
    answer = query.get_data(TIMEOUT).get((MDPS_ADDR, None))
    if answer is not None and answer[:2] == bytes([READ_ECU_IDENTIFICATION + 0x40, record]):
      found[record] = answer[2:]
    elif answer is None or len(answer) < 3 or answer[0] != 0x7F or answer[2] not in RECORD_MISSING:
      carlog.warning(f'G90 MDPS identification stopped at 0x{record:02x}: {answer.hex() if answer else answer}')
      break
  carlog.warning(f'G90 MDPS identification: { {hex(key): value for key, value in found.items()} }')
  return found
