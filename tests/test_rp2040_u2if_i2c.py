# SPDX-FileCopyrightText: 2026 Joe Freeman
#
# SPDX-License-Identifier: MIT

"""u2if I2C writeto_then_readfrom, against a fake HID device that answers like
the u2if firmware with and without the write-then-read command."""

import importlib.util
import sys
from collections import deque
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

# Pytest supplies the named fixtures.
# pylint: disable=redefined-outer-name,protected-access

SOURCE = (
    Path(__file__).parents[1]
    / "src/adafruit_blinka/microcontroller/rp2040_u2if/rp2040_u2if.py"
)
OK, NOK, UNKNOWN = 0x01, 0x02, 0xFF
I2C0_WRITE, I2C0_READ, I2C0_WRITE_THEN_READ = 0x82, 0x83, 0x85
I2C1_WRITE, I2C1_READ, I2C1_WRITE_THEN_READ = 0x92, 0x93, 0x95
ADDR = 0x40


def report(*data):
    """A 64-byte HID input report, as a list of ints like hidapi returns."""
    return list(bytes(data) + bytes(64 - len(data)))


def read_data(count):
    """The bytes the fake device returns for a read: 0xA0, 0xA1, ..."""
    return bytes((0xA0 + i) & 0xFF for i in range(count))


class FakeHid:
    """Answers I2C reports like the u2if firmware.

    has_write_then_read: False answers 0x85/0x95 with "unknown command" (0xFF),
    like released firmware. True follows adafruit/u2if#12: lengths over 59 or
    62 get NOK. A report that isn't 64 bytes gets no reply, because the
    firmware drops it.
    """

    def __init__(self, has_write_then_read=True):
        self.has_write_then_read = has_write_then_read
        self.reports = []
        self.queue = deque()
        self.statuses = {}  # command ID: deque of statuses for the next ones

    def write(self, data):
        """Record the report (after hidapi's leading report-ID byte)."""
        assert data[0] == 0
        self.reports.append(bytes(data[1:]))
        if len(data) != 65:
            return len(data)  # the firmware drops it and never replies
        cmd = data[1]
        scripted = self.statuses.get(cmd)
        status = scripted.popleft() if scripted else OK
        if cmd in (I2C0_WRITE_THEN_READ, I2C1_WRITE_THEN_READ):
            nw, nr = data[4], data[5]
            if not self.has_write_then_read:
                self.queue.append(report(cmd, UNKNOWN))
            elif status != OK or nw > 59 or nr > 62:
                self.queue.append(report(cmd, NOK))
            else:
                self.queue.append(report(cmd, OK, *read_data(nr)))
        elif cmd in (I2C0_READ, I2C1_READ):
            # The firmware sends one 64-byte report whatever the size.
            self.queue.append(report(cmd, status, *read_data(min(data[4], 62))))
        else:
            self.queue.append(report(cmd, status))
        return len(data)

    def read(self, size, timeout_ms=None):  # pylint: disable=unused-argument
        """Return the next report. Fail where the driver would wait forever."""
        assert size == 64
        assert self.queue, "no reply is coming: the driver would wait forever"
        return self.queue.popleft()

    def sent(self, *cmds):
        """Reports sent with these command IDs."""
        return [r for r in self.reports if r[0] in cmds]


def load_driver(device, port=0):
    """The real driver module, with hidapi replaced by the fake device."""
    hid = ModuleType("hid")
    hid.device = lambda: device
    spec = importlib.util.spec_from_file_location("_test_rp2040_u2if_i2c", SOURCE)
    module = importlib.util.module_from_spec(spec)
    saved = sys.modules.get("hid")
    sys.modules["hid"] = hid
    try:
        spec.loader.exec_module(module)
    finally:
        if saved is None:
            del sys.modules["hid"]
        else:
            sys.modules["hid"] = saved
    driver = module.RP2040_u2if()
    driver._hid = device
    driver._opened = True
    driver.i2c_set_port(port)
    return driver


@pytest.fixture
def board():
    """A driver talking to firmware that has the write-then-read command."""
    device = FakeHid(has_write_then_read=True)
    return SimpleNamespace(driver=load_driver(device), hid=device)


@pytest.fixture
def old_board():
    """A driver talking to released firmware, without the command."""
    device = FakeHid(has_write_then_read=False)
    return SimpleNamespace(driver=load_driver(device), hid=device)


def test_register_read_is_one_report(board):
    buf = bytearray(2)
    board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xE7]), buf)
    (sent,) = board.hid.reports
    assert sent[:6] == bytes([I2C0_WRITE_THEN_READ, ADDR, 0x01, 1, 2, 0xE7])
    assert buf == read_data(2)


def test_out_start_sends_only_the_slice(board):
    # Blinka 10.5.0 sends the whole buffer, so the firmware writes 0xE5.
    buf = bytearray(1)
    board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xE5, 0xE7]), buf, out_start=1)
    (sent,) = board.hid.sent(I2C0_WRITE_THEN_READ)
    assert sent[3] == 1  # bytes to write
    assert sent[5] == 0xE7


def test_in_slice_fills_only_that_part(board):
    buf = bytearray(b"\xff" * 6)
    board.driver.i2c_writeto_then_readfrom(
        ADDR, bytes([0x01]), buf, in_start=2, in_end=5
    )
    (sent,) = board.hid.sent(I2C0_WRITE_THEN_READ)
    assert sent[4] == 3  # bytes to read
    assert buf == b"\xff\xff" + read_data(3) + b"\xff"


def test_i2c1_uses_its_own_command():
    device = FakeHid()
    driver = load_driver(device, port=1)
    driver.i2c_writeto_then_readfrom(ADDR, bytes([0x01]), bytearray(1))
    assert [r[0] for r in device.reports] == [I2C1_WRITE_THEN_READ]


def test_59_byte_write_and_62_byte_read_use_one_report(board):
    buf = bytearray(62)
    board.driver.i2c_writeto_then_readfrom(ADDR, bytes(range(59)), buf)
    (sent,) = board.hid.reports
    assert sent[0] == I2C0_WRITE_THEN_READ
    assert sent[5:64] == bytes(range(59))
    assert buf == read_data(62)


def test_60_byte_write_uses_separate_write_and_read(board):
    # Blinka 10.5.0 sends a 65-byte report. The firmware drops it, and
    # Blinka waits for a reply that never comes.
    buf = bytearray(2)
    board.driver.i2c_writeto_then_readfrom(ADDR, bytes(range(60)), buf)
    assert not board.hid.sent(I2C0_WRITE_THEN_READ)
    assert [r[0] for r in board.hid.reports] == [I2C0_WRITE, I2C0_WRITE, I2C0_READ]
    assert buf == read_data(2)


def test_300_byte_write_uses_separate_write_and_read(board):
    # Blinka 10.5.0 raises ValueError on any firmware: 300 doesn't fit in
    # the one-byte length field.
    payload = bytes(i & 0xFF for i in range(300))
    buf = bytearray(2)
    board.driver.i2c_writeto_then_readfrom(ADDR, payload, buf)
    assert not board.hid.sent(I2C0_WRITE_THEN_READ)
    writes = board.hid.sent(I2C0_WRITE)
    assert b"".join(r[7 : 7 + 57] for r in writes)[:300] == payload
    assert all(r[2] == 0x00 for r in writes)  # no STOP before the read
    assert buf == read_data(2)


def test_nack_raises_and_keeps_the_command(board):
    # Blinka 10.5.0 sends the write again and turns the command off.
    board.hid.statuses[I2C0_WRITE_THEN_READ] = deque([NOK])
    with pytest.raises(RuntimeError):
        board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xF3]), bytearray(2))
    assert [r[0] for r in board.hid.reports] == [I2C0_WRITE_THEN_READ]

    board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xE7]), bytearray(1))
    assert [r[0] for r in board.hid.reports] == [I2C0_WRITE_THEN_READ] * 2


def test_old_firmware_falls_back_once(old_board):
    buf = bytearray(2)
    old_board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xE7]), buf)
    assert [r[0] for r in old_board.hid.reports] == [
        I2C0_WRITE_THEN_READ,
        I2C0_WRITE,
        I2C0_READ,
    ]
    assert buf == read_data(2)

    old_board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xE7]), buf)
    assert [r[0] for r in old_board.hid.reports[3:]] == [I2C0_WRITE, I2C0_READ]


def test_62_byte_read_on_its_own(board):
    buf = bytearray(62)
    board.driver.i2c_readfrom_into(ADDR, buf)
    (sent,) = board.hid.reports
    assert sent[:4] == bytes([I2C0_READ, ADDR, 0x01, 62])
    assert buf == read_data(62)


@pytest.mark.parametrize(
    "call",
    [
        lambda d: d.i2c_writeto_then_readfrom(ADDR, bytes([0x00]), bytearray(63)),
        lambda d: d.i2c_readfrom_into(ADDR, bytearray(63)),
    ],
    ids=["writeto_then_readfrom", "readfrom_into"],
)
@pytest.mark.parametrize("fixture", ["board", "old_board"])
def test_63_byte_read_raises_before_sending(call, fixture, request):
    # Blinka 10.5.0 raises IndexError after the firmware has read 63 bytes into
    # its 64-byte reply, and after a write with no STOP.
    target = request.getfixturevalue(fixture)
    with pytest.raises(ValueError, match="62 bytes"):
        call(target.driver)
    assert not target.hid.reports


def test_explicit_out_end_zero_writes_nothing(board):
    # Blinka 10.5.0 treats end=0 as no end and writes the whole buffer.
    buf = bytearray(1)
    board.driver.i2c_writeto_then_readfrom(ADDR, bytes([0xE5, 0xE7]), buf, out_end=0)
    assert [r[0] for r in board.hid.reports] == [I2C0_READ]
    assert buf == read_data(1)
