"""IWR6843AOP USB1 packet parsing and complex range-bin I/Q logging logic."""

from __future__ import annotations

import csv
import struct
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from radar_ports import discover_radar_ports

# CP2105 interface 00 is control and interface 01 is binary data. Their paths
# are discovered by USB identity on each connection, independent of socket.
CLI_BAUD_RATE = 115_200
DATA_BAUD_RATE = 921_600
SERIAL_TIMEOUT_SECONDS = 0.25
CLI_REPLY_TIMEOUT_SECONDS = 2.0
# A radar that has just been powered needs a moment before its CLI answers.
CLI_READY_TIMEOUT_SECONDS = 5.0
# sensorStart runs the RF calibration before it replies.
SENSOR_START_TIMEOUT_SECONDS = 6.0
CLI_PROMPT = b"mmwDemo:/>"
FIRST_IQ_FRAME_TIMEOUT_SECONDS = 8.0
READ_SIZE = 65_536

# USB1 bytes are collected by their own thread, so a busy consumer cannot make
# the kernel's 4 KiB serial buffer overflow. This bounds what waits for a
# consumer that has stopped reading (about two minutes of the fixed profile).
RX_BUFFER_LIMIT = 2 * 1024 * 1024

# The radar board resets when its 5 V supply dips: the CP2105 leaves the USB bus
# and the sensor forgets its configuration. A running stream is then reopened
# and reconfigured, unless it keeps happening.
STALL_TIMEOUT_SECONDS = 1.5
RECOVERY_TIMEOUT_SECONDS = 12.0
MAX_RECOVERIES = 5
RECOVERY_WINDOW_SECONDS = 60.0
CSV_FLUSH_EVERY = 256
NUM_RANGE_BINS = 64

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
LOG_DIRECTORY = SCRIPT_DIRECTORY / "Logs"

# Every SDK output packet begins with this eight-byte synchronization marker.
# The remaining header fields are: version, total packet length, platform,
# frame number, CPU cycles, detected-object count, TLV count, and subframe.
MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
PACKET_HEADER = struct.Struct("<8s8I")

# A TLV header contains an unsigned type and payload length. The length does not
# include this eight-byte TLV header or the padding at the end of a packet.
TLV_HEADER = struct.Struct("<2I")
COMPLEX_INT16 = struct.Struct("<hh")  # TI cmplx16ImRe_t: imaginary, then real.
# The largest packet this demo can send is a few kilobytes. A tight bound keeps
# a corrupt length field from stalling the parser while it waits for the rest.
MAX_PACKET_LENGTH = 65_536

# Non-AOP demos normally use type 4. IWR6843AOP uses the 2D-AoA version, type 8,
# which contains all active azimuth/elevation virtual antenna symbols.
AZIMUTH_STATIC_HEAT_MAP_TLV = 4
AZIMUTH_ELEVATION_STATIC_HEAT_MAP_TLV = 8
COMPLEX_IQ_TLV_TYPES = {
    AZIMUTH_STATIC_HEAT_MAP_TLV,
    AZIMUTH_ELEVATION_STATIC_HEAT_MAP_TLV,
}


# Complete SDK 3.x out-of-box profile. guiMonitor enables the zero-Doppler
# complex range-FFT matrix. On IWR6843AOP the firmware emits TLV type 8.
RADAR_CONFIGURATION = (
    # Reset any previous sensor state before applying a complete profile.
    "sensorStop",
    "flushCfg",
    "dfeDataOutputMode 1",

    # Enable four receivers, three transmitters, and complex 16-bit ADC data.
    "channelCfg 15 7 0",
    "adcCfg 2 1",
    "adcbufCfg -1 0 1 1 1",

    # Use 64 ADC/range samples and one chirp for each enabled transmitter.
    "profileCfg 0 60 7 7 57.14 0 0 70 1 64 2000 0 0 158",
    "chirpCfg 0 0 0 0 0 0 0 1",
    "chirpCfg 1 1 0 0 0 0 0 2",
    "chirpCfg 2 2 0 0 0 0 0 4",

    # Repeat the three-chirp sequence 64 times every 120 milliseconds.
    "frameCfg 0 2 64 0 120 1 0",
    "lowPower 0 0",

    # Enable only the complex zero-Doppler antenna matrix on the data UART.
    "guiMonitor -1 0 0 0 1 0 0",

    # The firmware computes a new antenna matrix only in frames where its CFAR
    # detector reports at least one object; in any other frame it sends the
    # previous matrix again under a new frame number. A battery lying still
    # seldom trips a 15 dB detector, so these thresholds are 2 dB with peak
    # grouping off, over every range and speed (cfarFovCfg below): receiver
    # noise alone then gives hundreds of detections in every frame. They are
    # not transmitted (guiMonitor above) and the matrix does not depend on
    # them. Raising the thresholds or narrowing the view freezes the stream.
    "cfarCfg -1 0 2 8 4 3 0 2 0",
    "cfarCfg -1 1 0 4 2 3 1 2 0",

    # Required processing-chain settings for the SDK 3.x out-of-box firmware.
    "multiObjBeamForming -1 1 0.5",
    "clutterRemoval -1 0",
    "calibDcRangeSig -1 0 -5 8 256",
    "extendedMaxVelocity -1 0",
    "lvdsStreamCfg -1 0 0 0",
    (
        "compRangeBiasAndRxChanPhase 0.0 "
        "1 0 -1 0 1 0 -1 0 1 0 -1 0 1 0 -1 0 "
        "1 0 -1 0 1 0 -1 0"
    ),
    "measureRangeBiasAndRxChanPhase 0 1.5 0.2",
    "CQRxSatMonitor 0 3 5 63 0",
    "CQSigImgMonitor 0 63 4",
    "analogMonitor 0 0",
    "bpmCfg -1 0 0 1",
    "aoaFovCfg -1 -90 90 -90 90",
    "cfarFovCfg -1 0 0 4.2",
    "cfarFovCfg -1 1 -10 10",
    "calibData 0 0 0",

    # Starting last ensures USB1 is already open before binary output begins.
    "sensorStart",
)


class RadarLinkLost(OSError):
    """The radar's USB serial link failed, for example because the board reset."""


def log_path_for_name(log_name: str) -> Path:
    """Validate a user-facing log name and resolve it inside Logs."""
    name = log_name.strip()
    if not name:
        raise ValueError("Log name cannot be empty")
    if name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("Log name must be a filename, not a path")
    if any(ord(character) < 32 for character in name):
        raise ValueError("Log name cannot contain control characters")
    if Path(name).suffix.lower() != ".csv":
        name += ".csv"
    return LOG_DIRECTORY / name


@dataclass(frozen=True, slots=True)
class IQSample:
    """Minimum values needed to place one complex symbol in a heatmap matrix."""

    frame_number: int
    range_bin: int
    virtual_antenna: int
    i: int
    q: int


@dataclass(frozen=True, slots=True)
class IQFrame:
    """All complex antenna symbols decoded from one radar output frame."""

    frame_number: int
    virtual_antenna_count: int
    samples: tuple[IQSample, ...]


@dataclass(frozen=True, slots=True)
class CaptureInfo:
    """Startup details supplied to the terminal interface."""

    cli_port: str
    data_port: str
    log_path: Path


@dataclass(frozen=True, slots=True)
class CaptureResult:
    """Capture totals and parser health counters reported at shutdown."""

    frame_count: int
    sample_count: int
    log_path: Path
    interrupted: bool
    malformed_packets: int
    discarded_bytes: int
    recoveries: int = 0


class MMWavePacketParser:
    """Incrementally synchronize and decode SDK 3.x USB1 TLV packets."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.total_packets = 0
        self.targetless_packets = 0
        self.decoded_frames = 0
        self.malformed_packets = 0
        self.discarded_bytes = 0
        # Packets whose antenna matrix was byte-for-byte the one before it.
        self.repeated_packets = 0
        self.repeats_in_a_row = 0
        self._last_iq_payload = b""
        # Added to the sensor's frame number. The sensor counts from 1 again
        # after every sensorStart; the owner raises this after a restart so one
        # session never contains the same frame number twice.
        self.frame_number_offset = 0

    def reset(self) -> None:
        """Forget buffered bytes after a flush or reconnect; keep the counters."""
        self._buffer.clear()

    def feed(self, data: bytes) -> list[IQFrame]:
        """Accept any-sized serial chunk and return every complete I/Q frame."""
        self._buffer.extend(data)
        frames: list[IQFrame] = []

        while True:
            # Serial reads may begin midway through a packet. Search for the SDK
            # magic word and retain seven trailing bytes in case it is split
            # between this read and the next one.
            magic_offset = self._buffer.find(MAGIC_WORD)
            if magic_offset < 0:
                keep = min(len(self._buffer), len(MAGIC_WORD) - 1)
                discard = len(self._buffer) - keep
                if discard:
                    del self._buffer[:discard]
                    self.discarded_bytes += discard
                return frames

            if magic_offset:
                del self._buffer[:magic_offset]
                self.discarded_bytes += magic_offset

            if len(self._buffer) < PACKET_HEADER.size:
                return frames

            header = PACKET_HEADER.unpack_from(self._buffer)
            total_length = header[2]

            # A corrupt length could otherwise make the parser wait forever or
            # allocate unreasonable memory. Drop one byte and resynchronize.
            if not PACKET_HEADER.size <= total_length <= MAX_PACKET_LENGTH:
                del self._buffer[0]
                self.malformed_packets += 1
                self.discarded_bytes += 1
                continue
            if len(self._buffer) < total_length:
                # Keep a partial packet buffered until more USB1 bytes arrive.
                return frames

            # total_length includes the header, TLVs, and final 32-byte padding.
            packet = bytes(self._buffer[:total_length])

            # When bytes were lost in transit this packet is short, so its
            # stated length reaches into the next one. Decoding it would return
            # a frame with shifted samples. Drop it and resynchronize on the
            # header found inside it, which keeps the following frame.
            next_header = packet.find(MAGIC_WORD, len(MAGIC_WORD))
            if next_header > 0:
                del self._buffer[:next_header]
                self.malformed_packets += 1
                self.discarded_bytes += next_header
                continue

            del self._buffer[:total_length]
            self.total_packets += 1
            frame = self._parse_packet(packet, header)
            if frame is None:
                self.targetless_packets += 1
            else:
                self.decoded_frames += 1
                frames.append(frame)

    def _parse_packet(self, packet: bytes, header: tuple) -> IQFrame | None:
        """Walk a complete packet's TLVs and decode its complex matrix."""
        frame_number = header[4] + self.frame_number_offset
        tlv_count = header[7]
        offset = PACKET_HEADER.size

        for _ in range(tlv_count):
            if offset + TLV_HEADER.size > len(packet):
                self.malformed_packets += 1
                return None
            tlv_type, payload_length = TLV_HEADER.unpack_from(packet, offset)
            payload_start = offset + TLV_HEADER.size
            payload_end = payload_start + payload_length

            # Validate the advertised payload boundary before slicing it.
            if payload_end > len(packet):
                self.malformed_packets += 1
                return None

            if tlv_type in COMPLEX_IQ_TLV_TYPES:
                payload = packet[payload_start:payload_end]
                if payload == self._last_iq_payload:
                    # Not a measurement: the firmware sent its previous matrix
                    # again (see RADAR_CONFIGURATION). Receiver noise changes
                    # hundreds of values between any two real frames.
                    self.repeated_packets += 1
                    self.repeats_in_a_row += 1
                    return None
                frame = self._decode_complex_iq(payload, frame_number)
                if frame is not None:
                    self._last_iq_payload = payload
                    self.repeats_in_a_row = 0
                return frame
            offset = payload_end
        return None

    def _decode_complex_iq(self, payload: bytes, frame_number: int) -> IQFrame | None:
        """Decode TI's range-major [range][virtual antenna] complex matrix."""

        # One virtual antenna contributes one complex int16 value at every
        # range bin. Divisibility lets us derive the active antenna count from
        # the payload instead of assuming a particular firmware geometry.
        bytes_per_antenna = NUM_RANGE_BINS * COMPLEX_INT16.size
        if not payload or len(payload) % bytes_per_antenna:
            self.malformed_packets += 1
            return None

        antenna_count = len(payload) // bytes_per_antenna
        if not 1 <= antenna_count <= 32:
            self.malformed_packets += 1
            return None

        samples: list[IQSample] = []
        offset = 0
        for range_bin in range(NUM_RANGE_BINS):
            for virtual_antenna in range(antenna_count):
                # cmplx16ImRe_t puts imaginary first. Expose conventional I/Q
                # naming by assigning real to I and imaginary to Q.
                q_value, i_value = COMPLEX_INT16.unpack_from(payload, offset)
                offset += COMPLEX_INT16.size
                samples.append(
                    IQSample(
                        frame_number=frame_number,
                        range_bin=range_bin,
                        virtual_antenna=virtual_antenna,
                        i=i_value,
                        q=q_value,
                    )
                )

        return IQFrame(frame_number, antenna_count, tuple(samples))


class RadarUARTSource:
    """Configure on USB0 and read SDK binary packets from USB1."""

    def __init__(self) -> None:
        self._cli = None
        self._data = None
        self.cli_port = ""
        self.data_port = ""
        self.overflow_bytes = 0
        self._rx = bytearray()
        self._rx_ready = threading.Condition()
        self._rx_error: BaseException | None = None
        self._rx_stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._last_rx_at = time.monotonic()

    def __enter__(self) -> "RadarUARTSource":
        self.open()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close(stop_sensor=True)

    def open(self) -> None:
        """Open both UARTs and apply every embedded command in order."""
        try:
            import serial
        except ImportError as error:
            raise RuntimeError(
                "PySerial is required. Install the folder's requirements.txt."
            ) from error

        ports = discover_radar_ports()
        self.cli_port, self.data_port = ports.cli_port, ports.data_port
        try:
            # USB1 is opened before sensorStart so the first binary frame is kept.
            self._data = serial.Serial(
                self.data_port,
                DATA_BAUD_RATE,
                timeout=SERIAL_TIMEOUT_SECONDS,
            )
            self._cli = serial.Serial(
                self.cli_port,
                CLI_BAUD_RATE,
                timeout=0.1,
                write_timeout=1.0,
            )
            self._wait_for_cli()
            for command in RADAR_CONFIGURATION:
                if command == "sensorStart":
                    # A sensor left running by an earlier session keeps sending
                    # until sensorStop. Drop those bytes so the first frame
                    # read belongs to this start, then collect from here on.
                    self._data.reset_input_buffer()
                    self._start_reader()
                    self._send_command(command, timeout=SENSOR_START_TIMEOUT_SECONDS)
                    continue
                # sensorStop may legitimately report that an idle sensor is
                # already stopped; all other command errors are fatal.
                self._send_command(command, allow_error=(command == "sensorStop"))
        except BaseException:
            self.close(stop_sensor=False)  # Preserve the connection/configuration failure.
            raise

    def _wait_for_cli(self) -> None:
        """Get a fresh prompt before the first command.

        An empty line clears anything half-typed in the radar's line buffer,
        and repeating it waits out a board that has only just been powered.
        """
        if self._cli is None:
            raise RuntimeError("Radar CLI port is not open")
        deadline = time.monotonic() + CLI_READY_TIMEOUT_SECONDS
        while True:
            self._cli.reset_input_buffer()
            self._cli.write(b"\n")
            self._cli.flush()
            response = bytearray()
            attempt_deadline = time.monotonic() + 0.5
            while time.monotonic() < attempt_deadline:
                chunk = self._cli.read(self._cli.in_waiting or 1)
                if chunk:
                    response.extend(chunk)
                    if CLI_PROMPT in response:
                        return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"The radar did not answer on its control port {self.cli_port}. "
                    "Check that the IWR6843AOP is powered and running the SDK 3.x "
                    "out-of-box firmware (not left in flashing mode)."
                )

    def _send_command(
        self,
        command: str,
        allow_error: bool = False,
        timeout: float = CLI_REPLY_TIMEOUT_SECONDS,
    ) -> str:
        """Send one USB0 command and collect its reply through the next prompt."""
        if self._cli is None:
            raise RuntimeError("Radar CLI port is not open")
        self._cli.reset_input_buffer()
        self._cli.write((command + "\n").encode("ascii"))
        self._cli.flush()

        deadline = time.monotonic() + timeout
        response = bytearray()
        answered = False
        while time.monotonic() < deadline:
            chunk = self._cli.read(self._cli.in_waiting or 1)
            if chunk:
                response.extend(chunk)
                # The prompt marks the end of an SDK CLI command response.
                if CLI_PROMPT in response:
                    answered = True
                    break

        text = response.decode("utf-8", errors="replace").strip()
        if allow_error:
            return text
        if not answered:
            # Without this a silent radar looked like thirty accepted commands.
            raise RuntimeError(
                f"Radar did not answer '{command}' within {timeout:g} s"
                + (f": {text}" if text else "")
            )
        # Every accepted command ends with "Done"; a command the firmware does
        # not know is answered without it and without the word "error".
        if "error" in text.lower() or "done" not in text.lower():
            raise RuntimeError(f"Radar rejected '{command}': {text}")
        return text

    def _start_reader(self) -> None:
        """Collect USB1 bytes on their own thread from now until close."""
        with self._rx_ready:
            self._rx.clear()
            self._rx_error = None
            self._last_rx_at = time.monotonic()
        self._rx_stop = threading.Event()
        self._reader = threading.Thread(
            target=self._collect,
            args=(self._data, self._rx_stop),
            name="radar-usb1-reader",
            daemon=True,
        )
        self._reader.start()

    def _collect(self, port, stop: threading.Event) -> None:
        """Move bytes from the serial port to the receive buffer as they arrive."""
        try:
            while not stop.is_set():
                chunk = port.read(port.in_waiting or 1)
                if not chunk:
                    continue
                with self._rx_ready:
                    if stop.is_set():
                        return
                    self._rx.extend(chunk)
                    overflow = len(self._rx) - RX_BUFFER_LIMIT
                    if overflow > 0:
                        # Nobody is reading: keep the newest bytes.
                        del self._rx[:overflow]
                        self.overflow_bytes += overflow
                    self._last_rx_at = time.monotonic()
                    self._rx_ready.notify_all()
        except Exception as error:  # noqa: BLE001 - reported to the reading thread
            with self._rx_ready:
                if not stop.is_set():
                    self._rx_error = error
                self._rx_ready.notify_all()

    def _stop_reader(self) -> None:
        reader, self._reader = self._reader, None
        if reader is None:
            return
        self._rx_stop.set()
        if self._data is not None:
            try:
                self._data.cancel_read()
            except Exception:  # noqa: BLE001 - the port may already be gone
                pass
        if reader is not threading.current_thread():
            reader.join(timeout=2.0)

    @property
    def silent_seconds(self) -> float:
        """How long USB1 has delivered no bytes at all."""
        with self._rx_ready:
            return time.monotonic() - self._last_rx_at

    def read(self, size: int) -> bytes:
        """Return up to size received USB1 bytes, waiting briefly when there are none."""
        if self._data is None:
            raise RuntimeError("Radar USB1 data port is not open")
        with self._rx_ready:
            if not self._rx and self._rx_error is None:
                self._rx_ready.wait(SERIAL_TIMEOUT_SECONDS)
            if self._rx:
                chunk = bytes(self._rx[:size])
                del self._rx[:size]
                return chunk
            if self._rx_error is not None:
                raise RadarLinkLost(str(self._rx_error)) from self._rx_error
            return b""

    def reset_data_input_buffer(self) -> None:
        """Discard queued USB1 bytes without exposing the serial object."""
        if self._data is None or not self._data.is_open:
            raise RuntimeError("Radar USB1 data port is not open")
        # The reader thread empties the kernel's buffer as bytes arrive, so only
        # what it has collected needs to go. Flushing the port itself from here
        # would race with its read, which then fails as if the device had gone.
        with self._rx_ready:
            self._rx.clear()

    def close(self, stop_sensor: bool) -> None:
        """Stop RF operation when possible, then release both serial ports."""
        if stop_sensor and self._cli is not None and self._cli.is_open:
            try:
                self._send_command("sensorStop", allow_error=True)
            except Exception:  # noqa: BLE001 - the radar may already be gone
                pass
        self._stop_reader()
        cli, data = self._cli, self._data
        self._cli = self._data = None
        for port in (cli, data):
            if port is not None:
                try:
                    port.close()
                except Exception:  # noqa: BLE001 - nothing to do for a vanished port
                    pass


class RadarFrameStream:
    """Complete I/Q frames from the radar, kept running across resets of the board.

    The whole radar board resets when its USB supply dips: the CP2105 drops off
    the bus (reads fail), or only the sensor restarts (USB1 goes quiet). Either
    way the stream reopens both ports, applies the configuration again and
    carries on, so one dip costs a second or two of frames instead of the
    capture. Frame numbers keep increasing across such a restart.

    on_link_event(kind, detail) is called with kind "lost" when a recovery
    starts and "restored" when frames can flow again. should_stop() lets the
    owner abandon a recovery that is in progress.
    """

    def __init__(
        self,
        on_link_event: Callable[[str, str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self._uart = RadarUARTSource()
        self._parser = MMWavePacketParser()
        self._on_link_event = on_link_event
        self._should_stop = should_stop or (lambda: False)
        self._is_open = False
        self._ever_streamed = False
        self._last_frame_at = time.monotonic()
        self._last_frame_number = 0
        self._recovery_times: deque[float] = deque()
        self.recoveries = 0

    @property
    def cli_port(self) -> str:
        return self._uart.cli_port

    @property
    def data_port(self) -> str:
        return self._uart.data_port

    @property
    def malformed_packets(self) -> int:
        return self._parser.malformed_packets

    @property
    def discarded_bytes(self) -> int:
        return self._parser.discarded_bytes

    @property
    def total_packets(self) -> int:
        return self._parser.total_packets

    @property
    def repeated_packets(self) -> int:
        """Packets dropped because the radar re-sent its previous matrix."""
        return self._parser.repeated_packets

    @property
    def overflow_bytes(self) -> int:
        return self._uart.overflow_bytes

    def __enter__(self) -> "RadarFrameStream":
        # RadarUARTSource opens USB1 first, then configures/starts through USB0.
        self._uart.open()
        self._is_open = True
        self._last_frame_at = time.monotonic()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._is_open:
            self._is_open = False
            self._uart.close(stop_sensor=True)

    def read_frames(self) -> list[IQFrame]:
        """Return the frames received since the last call; empty while none arrive."""
        if not self._is_open:
            raise RuntimeError("Raw I/Q frame source is not open")
        try:
            chunk = self._uart.read(READ_SIZE)
        except RadarLinkLost as error:
            self._recover("it dropped off USB", detail=str(error))
            return []

        frames = self._parser.feed(chunk)
        now = time.monotonic()
        if frames:
            self._ever_streamed = True
            self._last_frame_at = now
            self._last_frame_number = frames[-1].frame_number
            return frames

        silent = self._uart.silent_seconds
        if not chunk and self._ever_streamed and silent > STALL_TIMEOUT_SECONDS:
            # Frames were flowing and USB1 went quiet: the sensor restarted.
            # (An empty read rules out a host that was merely busy for a while.)
            self._recover(f"it sent nothing for {silent:.1f} s")
        elif now - self._last_frame_at > FIRST_IQ_FRAME_TIMEOUT_SECONDS:
            raise RuntimeError(self._missing_frames_message())
        return frames

    def discard_pending_data(self) -> None:
        """Drop USB1 bytes and partial packets collected during a user pause."""
        if not self._is_open:
            raise RuntimeError("Raw I/Q frame source is not open")
        self._uart.reset_data_input_buffer()
        self._parser.reset()
        self._last_frame_at = time.monotonic()

    def _missing_frames_message(self) -> str:
        """Tell an inactive USB1 port from packets the parser cannot use."""
        if self._parser.total_packets and not self._parser.decoded_frames:
            return (
                f"USB1 delivered {self._parser.total_packets} packet(s), but none "
                "contained a complex range-I/Q TLV. Confirm the IWR6843AOP is "
                "running the SDK 3.x out-of-box firmware."
            )
        if self._parser.repeats_in_a_row:
            return (
                "The radar sent the same antenna matrix "
                f"{self._parser.repeats_in_a_row} times in a row instead of new "
                "measurements. Its firmware refreshes the matrix only in frames "
                "where its CFAR detector finds an object; check the cfarCfg and "
                "cfarFovCfg lines of RADAR_CONFIGURATION."
            )
        if not self._ever_streamed:
            return (
                "No USB1 binary frames arrived after sensorStart. Check radar "
                "power, firmware, USB cable, and serial permissions. "
                f"Control: {self.cli_port}; data: {self.data_port}."
            )
        return (
            "The radar kept sending USB1 data, but no valid I/Q frame was decoded "
            f"for {FIRST_IQ_FRAME_TIMEOUT_SECONDS:g} s "
            f"({self._parser.malformed_packets} malformed packet(s))."
        )

    def _notify(self, kind: str, detail: str) -> None:
        if self._on_link_event is not None:
            self._on_link_event(kind, detail)

    def _recover(self, reason: str, detail: str = "") -> None:
        """Reopen and reconfigure the radar after it reset; raise if it keeps resetting."""
        started = time.monotonic()
        while (
            self._recovery_times
            and started - self._recovery_times[0] > RECOVERY_WINDOW_SECONDS
        ):
            self._recovery_times.popleft()
        if len(self._recovery_times) >= MAX_RECOVERIES:
            raise RuntimeError(
                f"The radar reset {len(self._recovery_times) + 1} times within "
                f"{RECOVERY_WINDOW_SECONDS:g} s ({reason}). Its USB power is not "
                "stable: power the Raspberry Pi from a 5 V 5 A supply or connect "
                "the radar through a powered USB hub, and check its USB cable."
            )
        self._recovery_times.append(started)
        self._notify("lost", f"{reason}: {detail}" if detail else reason)

        # The old ports are useless, and holding them open makes the kernel
        # give the returning radar new device names.
        self._uart.close(stop_sensor=False)
        deadline = started + RECOVERY_TIMEOUT_SECONDS
        while True:
            if self._should_stop():
                return
            try:
                self._uart.open()
                break
            except (OSError, RuntimeError) as error:
                # Not back on the bus yet, or its CLI is not up yet.
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"The radar did not come back within "
                        f"{RECOVERY_TIMEOUT_SECONDS:g} s after it was lost "
                        f"({reason}): {error}"
                    ) from error
                time.sleep(0.2)

        self._parser.reset()
        self._parser.frame_number_offset = self._last_frame_number
        self._last_frame_at = time.monotonic()
        self.recoveries += 1
        self._notify("restored", f"{self._last_frame_at - started:.1f} s")


class CSVSampleLogger:
    """Write only the values required to construct a range-azimuth heatmap."""

    HEADER = (
        "frame_number",
        "range_bin",
        "virtual_antenna",
        "i",
        "q",
    )

    def __init__(self, path: Path) -> None:
        self.path = path
        self._stream = None
        self._writer = None
        self._unflushed_rows = 0

    def __enter__(self) -> "CSVSampleLogger":
        # Create Logs on first use while also supporting other explicit paths.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents an explicitly chosen log from being
        # silently overwritten. Timestamped default names are normally unique.
        self._stream = self.path.open("x", encoding="utf-8", newline="")
        self._writer = csv.writer(self._stream)
        self._writer.writerow(self.HEADER)
        self._stream.flush()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._stream is not None:
            self._stream.close()

    def write(self, sample: IQSample) -> None:
        if self._writer is None or self._stream is None:
            raise RuntimeError("CSV logger is not open")
        self._writer.writerow(
            (
                sample.frame_number,
                sample.range_bin,
                sample.virtual_antenna,
                sample.i,
                sample.q,
            )
        )
        self._unflushed_rows += 1
        if self._unflushed_rows >= CSV_FLUSH_EVERY:
            # Periodic flushing limits data loss if power is removed mid-run.
            self._stream.flush()
            self._unflushed_rows = 0


def _report_link_event(kind: str, detail: str) -> None:
    """Default notice for a terminal session when the radar resets mid-capture."""
    if kind == "lost":
        print(f"Radar link lost ({detail}); reconnecting...", file=sys.stderr)
    else:
        print(f"Radar reconnected after {detail}.", file=sys.stderr)


def capture(
    log_name: str,
    on_started: Callable[[CaptureInfo], None] | None = None,
    on_sample: Callable[[IQSample], None] | None = None,
    on_link_event: Callable[[str, str], None] | None = _report_link_event,
) -> CaptureResult:
    """Start the radar, decode USB1 complex I/Q frames, and log every sample."""
    log_path = log_path_for_name(log_name)
    stream = RadarFrameStream(on_link_event=on_link_event)
    frame_count = 0
    sample_count = 0
    interrupted = False

    try:
        with stream, CSVSampleLogger(log_path) as logger:
            # Report the actual ports chosen for this connection.
            if on_started is not None:
                on_started(CaptureInfo(stream.cli_port, stream.data_port, log_path))
            while True:
                # The stream itself fails with a useful distinction between an
                # inactive USB1 port and packets from incompatible firmware.
                for frame in stream.read_frames():
                    frame_count += 1
                    for sample in frame.samples:
                        logger.write(sample)
                        if on_sample is not None:
                            on_sample(sample)
                        sample_count += 1
    except KeyboardInterrupt:
        interrupted = True

    return CaptureResult(
        frame_count=frame_count,
        sample_count=sample_count,
        log_path=log_path,
        interrupted=interrupted,
        malformed_packets=stream.malformed_packets,
        discarded_bytes=stream.discarded_bytes,
        recoveries=stream.recoveries,
    )
