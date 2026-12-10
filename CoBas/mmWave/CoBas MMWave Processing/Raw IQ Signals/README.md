# IWR6843AOP USB1 complex I/Q logger

This no-argument program configures and starts the radar through USB0, decodes
complex range-bin symbols from the SDK binary stream on USB1, displays selected
samples in the terminal, and records every sample in a named CSV under the
`Logs` folder.

## USB connection and configuration

All values and the complete radar profile are embedded in `iq_logic.py`:

```text
CLI/control: CP2105 USB interface 00 at 115200 baud
Binary data: CP2105 USB interface 01 at 921600 baud
Range bins: 64
Frame period: 120 ms
Sample layout: signed int16 imaginary, then signed int16 real
```

Connect the radar to any USB socket. At each start, the app detects the
Silicon Labs CP2105 bridge (USB ID `10c4:ea70`) and pairs the control and data
interfaces from the same physical board. It prefers `/dev/serial/by-id/`
paths when available and also works with changing `ttyUSB` numbers. It never
guesses a port from its number or probes unrelated serial devices.

With multiple radar boards connected, set `COBAS_RADAR_SERIAL` to the USB
serial number of the board to use. For an explicit port assignment, set both
`COBAS_RADAR_CLI_PORT` and `COBAS_RADAR_DATA_PORT` to the control and data paths.
Clear both to restore automatic detection. Stop tracking before moving the
cable, reconnect it, then start tracking again.

A radar that resets during a recording (its USB link drops, or it stops
sending for 1.5 s) is reopened and configured again, and the recording
continues; a notice is printed and the summary counts the reconnections.
Frames from the gap are missing, and frame numbers keep increasing across it
although the sensor itself counts from 1 again. After six resets within a
minute the recording stops: that is a power problem, see the
[main README](../../../../README.md#power).

The radar firmware computes a new antenna matrix only in frames where its own
CFAR detector reports an object, and otherwise sends the previous matrix again
under a new frame number. The embedded profile therefore sets that detector to
2 dB over the whole range, so receiver noise alone triggers it in every frame;
the detections themselves are never transmitted. A matrix that still arrives
byte-for-byte unchanged is dropped, and a stream that only repeats stops with
an error after 8 s. Recordings up to and including the December 9, 2026
dataset used a 15 dB detector limited to 0.30-0.60 m and contain such
repeated frames.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 start_raw_iq_logger.py
```

At startup, enter the desired log name. The `.csv` extension is added
automatically when omitted:

```text
Enter log name: empty_room_test
```

USB1 is opened before the embedded profile is sent through USB0, so early
frames are not lost. Press `Ctrl+C` to stop; the script also sends `sensorStop`
and closes both UARTs.

The terminal shows antenna 0 at every eighth range bin to avoid falling behind
the serial stream. Every sample is written to the CSV using only the values
needed to construct a range-azimuth heatmap:

```text
frame_number,range_bin,virtual_antenna,i,q
```

Magnitude and phase are intentionally omitted because both can be derived from
I and Q. Timestamps and global sample indices are also unnecessary because the
frame, range-bin, and virtual-antenna fields fully locate each matrix value.

New captures are saved as:

```text
Logs/<entered_log_name>.csv
```

Path separators are rejected, and an existing log is never overwritten. The
program asks for another name instead.

## Signal meaning

For the IWR6843AOP SDK 3.x out-of-box firmware, enabling the range-azimuth
output produces TLV type 8: the zero-Doppler range-FFT matrix for all virtual
antennas. The parser also recognizes legacy azimuth TLV type 4. TI stores each
complex symbol as imaginary first and real second; the CSV maps real to `i` and
imaginary to `q`.

These values are complex range-FFT I/Q available through USB1. They are
processed radar-cube symbols, not raw time-domain ADC samples. Raw ADC capture
still requires LVDS/DCA1000 or different radar firmware.

## Code structure

- `start_raw_iq_logger.py`: terminal interface and application entry point.
- `iq_logic.py`: hard-coded radar profile, UART control, TLV parsing, and CSV.
- `radar_ports.py`: USB identity and interface pairing on each connection.
