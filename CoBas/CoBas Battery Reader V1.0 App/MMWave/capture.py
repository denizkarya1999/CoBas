"""Externally controlled mmWave capture used by the CoBas battery workflow.

CoBas owns chirp duration and the continuous capture sequence. This bridge opens
and validates the radar stream, captures while CoBas marks the session active,
and writes the Range-Angle application's logs, clean frames, and reference.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP_DIRECTORY = Path(__file__).resolve().parents[1]
COBAS_SOURCE_ROOT = APP_DIRECTORY.parent
RANGE_ANGLE_DIRECTORY = (
    COBAS_SOURCE_ROOT
    / "mmWave"
    / "CoBas MMWave Processing"
    / "Range-Angle Response Pattern"
)

if not RANGE_ANGLE_DIRECTORY.is_dir():
    raise RuntimeError(
        f"Range-Angle Response Pattern source was not found at {RANGE_ANGLE_DIRECTORY}"
    )

range_angle_path = str(RANGE_ANGLE_DIRECTORY)
if range_angle_path not in sys.path:
    sys.path.insert(0, range_angle_path)

from Logic.config import (  # noqa: E402
    DISPLAY_DYNAMIC_RANGE_DB,
    FRAME_WINDOW_MARKER_FILENAME,
    MAXIMUM_ANGLE_DEGREES,
    MAXIMUM_RANGE_METERS,
    MINIMUM_ANGLE_DEGREES,
    MINIMUM_RANGE_METERS,
)
from Logic.range_angle_processor import (  # noqa: E402
    RangeAngleFrame,
    RangeAngleProcessor,
)
from Logic.raw_iq_source import (  # noqa: E402
    RECOVERY_TIMEOUT_SECONDS,
    RawIQFrameSource,
)
from Logic.reference_frame_generator import (  # noqa: E402
    generate_random_reference,
)
from Logic.session_logger import RangeAngleSessionLogger  # noqa: E402
from Logic.video_frame_recorder import (  # noqa: E402
    TemporarySpectrogramVideoRecorder,
)

EventKind = Literal["status", "warning", "ready", "frame", "error", "stopped"]

PREVIEW_BACKGROUND = (2, 6, 23)
PREVIEW_FOREGROUND = (226, 232, 240)
PREVIEW_MUTED = (148, 163, 184)
PREVIEW_GRID = (65, 78, 98)
PREVIEW_WIDTH = 900
PREVIEW_HEIGHT = 440
HEATMAP_BOUNDS = (86, 52, 746, 344)
COLORBAR_BOUNDS = (790, 52, 814, 344)


@dataclass(frozen=True, slots=True)
class MMWaveCaptureEvent:
    """One thread-safe radar event consumed by the Tkinter application."""

    kind: EventKind
    payload: str | RangeAngleFrame


class _EventQueue:
    """Events for the Tkinter thread: every notice in order, and the newest frame.

    Frames arrive eight times a second and only the latest one is worth
    drawing, so an older frame still waiting is replaced. Notices (ready,
    error, stopped, ...) are never dropped, however far behind the UI is.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: deque[MMWaveCaptureEvent] = deque()

    def put(self, event: MMWaveCaptureEvent) -> None:
        with self._lock:
            if event.kind == "frame":
                self._events = deque(
                    waiting for waiting in self._events if waiting.kind != "frame"
                )
            self._events.append(event)

    def get_nowait(self) -> MMWaveCaptureEvent:
        with self._lock:
            if not self._events:
                raise queue.Empty
            return self._events.popleft()


class _CleanFrameWriter:
    """Save clean ML frames and render a calibrated live spectrogram."""

    _font_cache: ClassVar[dict] = {}

    def __init__(self, frames_directory: Path) -> None:
        self.frames_directory = frames_directory
        self.frame_count = 0
        self._cv2 = None

    def validate_preconditions(self) -> None:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is required to save mmWave spectrogram frames"
            ) from error

        self._cv2 = cv2
        if self.frames_directory.exists() and any(
            self.frames_directory.glob("frame_*.jpg")
        ):
            raise FileExistsError(
                f"mmWave frames already exist: {self.frames_directory}"
            )
        self.frames_directory.mkdir(parents=True, exist_ok=True)

    def write_chirp_frame(
        self,
        frame: RangeAngleFrame,
        chirp_number: int,
    ) -> Path:
        """Save exactly one sequential dataset image for a completed chirp."""
        if self._cv2 is None:
            raise RuntimeError("mmWave frame writer was not initialized")

        chirp_number = int(chirp_number)
        expected_number = self.frame_count + 1
        if chirp_number != expected_number:
            raise RuntimeError(
                "mmWave chirp frames must be saved in sequence: "
                f"expected {expected_number}, received {chirp_number}"
            )

        image = TemporarySpectrogramVideoRecorder._render_clean_spectrogram(
            self._cv2,
            frame,
        )
        output_path = self.frames_directory / f"frame_{chirp_number:06d}.jpg"
        if not self._cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"Could not save mmWave frame: {output_path}")

        self.frame_count = chirp_number
        return output_path

    def finish(self) -> None:
        if not self.frame_count:
            return
        marker = self.frames_directory / FRAME_WINDOW_MARKER_FILENAME
        marker.write_text(
            "Frames use range 0.05-0.50 m and angle -60 to +60 degrees.\n",
            encoding="utf-8",
        )

    @classmethod
    def _font(cls, size: int, bold: bool = False):
        key = (size, bold)
        if key in cls._font_cache:
            return cls._font_cache[key]
        font_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        try:
            font = ImageFont.truetype(font_name, size)
        except OSError:
            font = ImageFont.load_default()
        cls._font_cache[key] = font
        return font

    @classmethod
    def _draw_axes(cls, image: Image.Image, frame: RangeAngleFrame) -> None:
        draw = ImageDraw.Draw(image)
        left, top, right, bottom = HEATMAP_BOUNDS
        tick_font = cls._font(13)
        label_font = cls._font(15, bold=True)
        detail_font = cls._font(13)

        draw.text(
            (left, 15),
            "Live mmWave Range-Angle Spectrogram",
            fill=PREVIEW_FOREGROUND,
            font=cls._font(18, bold=True),
        )

        for angle in np.linspace(
            MINIMUM_ANGLE_DEGREES,
            MAXIMUM_ANGLE_DEGREES,
            7,
        ):
            fraction = (angle - MINIMUM_ANGLE_DEGREES) / (
                MAXIMUM_ANGLE_DEGREES - MINIMUM_ANGLE_DEGREES
            )
            x = round(left + fraction * (right - left))
            draw.line((x, top, x, bottom), fill=PREVIEW_GRID, width=1)
            label = f"{angle:.0f}°"
            box = draw.textbbox((0, 0), label, font=tick_font)
            draw.text(
                (x - (box[2] - box[0]) / 2, bottom + 7),
                label,
                fill=PREVIEW_MUTED,
                font=tick_font,
            )

        for distance in np.linspace(
            MINIMUM_RANGE_METERS,
            MAXIMUM_RANGE_METERS,
            7,
        ):
            fraction = (distance - MINIMUM_RANGE_METERS) / (
                MAXIMUM_RANGE_METERS - MINIMUM_RANGE_METERS
            )
            y = round(bottom - fraction * (bottom - top))
            draw.line((left, y, right, y), fill=PREVIEW_GRID, width=1)
            label = f"{distance:.2f}"
            box = draw.textbbox((0, 0), label, font=tick_font)
            draw.text(
                (left - (box[2] - box[0]) - 9, y - (box[3] - box[1]) / 2),
                label,
                fill=PREVIEW_MUTED,
                font=tick_font,
            )

        draw.rectangle(HEATMAP_BOUNDS, outline=PREVIEW_FOREGROUND, width=1)
        x_label = "Angle (degrees)"
        x_box = draw.textbbox((0, 0), x_label, font=label_font)
        draw.text(
            ((left + right - (x_box[2] - x_box[0])) / 2, bottom + 31),
            x_label,
            fill=PREVIEW_FOREGROUND,
            font=label_font,
        )

        y_label = Image.new("RGBA", (170, 25), (0, 0, 0, 0))
        y_draw = ImageDraw.Draw(y_label)
        y_draw.text(
            (0, 1),
            "Range (meters)",
            fill=(*PREVIEW_FOREGROUND, 255),
            font=label_font,
        )
        y_label = y_label.rotate(90, expand=True)
        image.paste(
            y_label,
            (11, round((top + bottom - y_label.height) / 2)),
            y_label,
        )

        draw.text(
            (left, PREVIEW_HEIGHT - 24),
            (
                f"Frame {frame.frame_number}  •  Peak "
                f"{frame.peak_range_meters:.2f} m, "
                f"{frame.peak_angle_degrees:+.1f}°  •  "
                f"Array {frame.beamforming_channel_count}/"
                f"{frame.input_antenna_count} ch"
            ),
            fill=PREVIEW_MUTED,
            font=detail_font,
        )

    @classmethod
    def _draw_colorbar(cls, image: Image.Image, cv2) -> None:
        left, top, right, bottom = COLORBAR_BOUNDS
        gradient = np.linspace(255, 0, bottom - top + 1, dtype=np.uint8)
        gradient = np.repeat(gradient[:, np.newaxis], right - left + 1, axis=1)
        colored = cv2.applyColorMap(gradient, cv2.COLORMAP_VIRIDIS)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        image.paste(Image.fromarray(colored), (left, top))

        draw = ImageDraw.Draw(image)
        tick_font = cls._font(12)
        draw.rectangle(COLORBAR_BOUNDS, outline=PREVIEW_FOREGROUND, width=1)
        for power_db in np.linspace(0.0, -DISPLAY_DYNAMIC_RANGE_DB, 6):
            fraction = -power_db / DISPLAY_DYNAMIC_RANGE_DB
            y = round(top + fraction * (bottom - top))
            draw.line((right, y, right + 6, y), fill=PREVIEW_FOREGROUND, width=1)
            draw.text(
                (right + 10, y - 7),
                f"{power_db:.0f}",
                fill=PREVIEW_MUTED,
                font=tick_font,
            )
        draw.text(
            (left - 14, bottom + 12),
            "Relative Power\n(dB)",
            fill=PREVIEW_FOREGROUND,
            font=cls._font(11, bold=True),
            spacing=1,
            align="center",
        )

    @classmethod
    def preview_image(cls, frame: RangeAngleFrame) -> Image.Image:
        """Return a fast live plot with physical axes and a dB reference."""
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is required to display mmWave spectrogram frames"
            ) from error

        bgr = TemporarySpectrogramVideoRecorder._render_clean_spectrogram(
            cv2,
            frame,
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        left, top, right, bottom = HEATMAP_BOUNDS
        heatmap = Image.fromarray(rgb).resize(
            (right - left + 1, bottom - top + 1),
            Image.Resampling.BILINEAR,
        )
        preview = Image.new(
            "RGB",
            (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            PREVIEW_BACKGROUND,
        )
        preview.paste(heatmap, (left, top))
        cls._draw_axes(preview, frame)
        cls._draw_colorbar(preview, cv2)
        return preview


class MMWaveCaptureService:
    """Capture one battery session under external chirp/position control."""

    def __init__(
        self,
        battery_level_percent: int,
        output_directory: str | Path,
        *,
        logs_directory: str | Path | None = None,
        frames_directory: str | Path | None = None,
        references_directory: str | Path | None = None,
    ) -> None:
        self.battery_level_percent = int(battery_level_percent)
        self.output_directory = Path(output_directory)
        self.logs_directory = (
            Path(logs_directory)
            if logs_directory is not None
            else self.output_directory / "Logs"
        )
        self.frames_directory = (
            Path(frames_directory)
            if frames_directory is not None
            else self.output_directory / "Frames"
        )
        self.references_directory = (
            Path(references_directory)
            if references_directory is not None
            else self.output_directory / "References"
        )
        self.events = _EventQueue()

        self._processor = RangeAngleProcessor()
        self._frame_writer = _CleanFrameWriter(self.frames_directory)
        self._stop_event = threading.Event()
        self._capture_enabled = threading.Event()
        self._discard_requested = threading.Event()
        self._ready_event = threading.Event()
        self._recovering = threading.Event()
        self._last_recovered_at: float | None = None
        self._recovery_count = 0
        self._thread: threading.Thread | None = None
        self._position_number: int | None = None
        self._frame_condition = threading.Condition()
        self._pending_chirp_frames: deque[int] = deque()
        self._last_requested_chirp = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_ready(self) -> bool:
        return self._ready_event.is_set() and self.is_running

    @property
    def is_recovering(self) -> bool:
        """True while the radar is being reconnected after it reset."""
        return self._recovering.is_set()

    @property
    def recovery_count(self) -> int:
        return self._recovery_count

    @property
    def position_number(self) -> int | None:
        return self._position_number

    @property
    def frame_count(self) -> int:
        with self._frame_condition:
            return self._frame_writer.frame_count

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._capture_enabled.clear()
        self._discard_requested.clear()
        self._ready_event.clear()
        self._recovering.clear()
        self._last_recovered_at = None
        self._recovery_count = 0
        self._position_number = None
        self._processor.reset()
        with self._frame_condition:
            self._pending_chirp_frames.clear()
            self._last_requested_chirp = 0
        self._thread = threading.Thread(
            target=self._run,
            name="cobas-mmwave-capture",
            daemon=True,
        )
        self._thread.start()

    def resume(self, position_number: int) -> None:
        if not self.is_ready:
            raise RuntimeError("mmWave radar is not ready")
        self._position_number = int(position_number)
        # The capture thread drops what was received so far and restarts the
        # temporal smoothing itself; doing that here would race with a frame
        # it may still be processing.
        self._discard_requested.set()
        self._capture_enabled.set()
        self._publish(
            MMWaveCaptureEvent(
                "status",
                "Capturing mmWave",
            )
        )

    def request_chirp_frame(self, chirp_number: int) -> None:
        """Queue one radar dataset image for a completed chirp."""
        chirp_number = int(chirp_number)
        if not self.is_ready or not self._capture_enabled.is_set():
            raise RuntimeError("mmWave capture is not active")

        with self._frame_condition:
            expected_number = self._last_requested_chirp + 1
            if chirp_number != expected_number:
                raise RuntimeError(
                    "mmWave chirp frame requests must be sequential: "
                    f"expected {expected_number}, received {chirp_number}"
                )
            self._pending_chirp_frames.append(chirp_number)
            self._last_requested_chirp = chirp_number
            self._frame_condition.notify_all()

    def wait_for_frame_count(
        self,
        expected_count: int,
        timeout: float = 3.0,
    ) -> bool:
        """Wait until all requested chirp images through ``expected_count`` exist.

        A radar that is reconnecting gets until it is back, plus ``timeout``,
        so a reset near the end of a position does not cost the position.
        """
        timeout = max(0.0, timeout)
        started = time.monotonic()
        latest = started + timeout + RECOVERY_TIMEOUT_SECONDS
        with self._frame_condition:
            while self._frame_writer.frame_count < expected_count:
                if not self.is_running:
                    return False
                now = time.monotonic()
                deadline = started + timeout
                if self._recovering.is_set():
                    deadline = latest
                elif self._last_recovered_at is not None:
                    deadline = max(deadline, self._last_recovered_at + timeout)
                deadline = min(deadline, latest)
                if now >= deadline:
                    return False
                self._frame_condition.wait(timeout=min(deadline - now, 0.25))
            return True

    def pause(self) -> None:
        self._capture_enabled.clear()
        self._discard_requested.set()
        self._position_number = None
        with self._frame_condition:
            self._pending_chirp_frames.clear()
            self._frame_condition.notify_all()
        if self.is_running:
            self._publish(MMWaveCaptureEvent("status", "mmWave capture paused"))

    def stop(self, wait: bool = False, timeout: float = 10.0) -> None:
        self._capture_enabled.clear()
        self._stop_event.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=timeout)

    def preview_image(self, frame: RangeAngleFrame) -> Image.Image:
        return self._frame_writer.preview_image(frame)

    def _publish(self, event: MMWaveCaptureEvent) -> None:
        self.events.put(event)

    def _handle_link_event(self, kind: str, detail: str) -> None:
        """Tell the operator when the radar resets and when it is back."""
        if kind == "lost":
            self._recovering.set()
            print(f"[WARNING] mmWave radar link lost ({detail}); reconnecting", flush=True)
            self._publish(
                MMWaveCaptureEvent(
                    "warning",
                    "mmWave radar reset; reconnecting. Check its USB power",
                )
            )
            return
        self._recovery_count += 1
        self._last_recovered_at = time.monotonic()
        self._recovering.clear()
        print(f"[INFO] mmWave radar reconnected after {detail}", flush=True)
        self._publish(
            MMWaveCaptureEvent(
                "status",
                f"reconnected ({self._recovery_count}x)",
            )
        )
        with self._frame_condition:
            self._frame_condition.notify_all()

    def _wait_until_streaming(self, source: RawIQFrameSource) -> bool:
        """Require a valid I/Q frame before reporting the radar as ready.

        The source raises by itself when no usable frame arrives in time.
        """
        while not self._stop_event.is_set():
            if source.read_frames():
                return True
        return False

    def _run(self) -> None:
        session_name = f"{self.battery_level_percent}_Percent_Battery"
        self._publish(
            MMWaveCaptureEvent(
                "status",
                "Connecting, configuring, and validating IWR6843AOP radar...",
            )
        )
        failure: str | None = None
        became_ready = False
        try:
            self._frame_writer.validate_preconditions()
            with RawIQFrameSource(
                on_link_event=self._handle_link_event,
                should_stop=self._stop_event.is_set,
            ) as source:
                if self._wait_until_streaming(source):
                    with RangeAngleSessionLogger(
                        self.battery_level_percent,
                        session_name=session_name,
                        log_directory=self.logs_directory,
                    ) as logger:
                        became_ready = True
                        self._ready_event.set()
                        self._publish(
                            MMWaveCaptureEvent(
                                "ready",
                                "IWR6843AOP radar ready; valid I/Q stream confirmed",
                            )
                        )
                        self._capture_frames(source, logger)
        except Exception as error:  # noqa: BLE001 - worker boundary
            failure = str(error)

        # Frames saved before a failure still belong to chirps the app keeps,
        # so they get their marker and reference image like any other session.
        try:
            self._frame_writer.finish()
            if self._frame_writer.frame_count:
                generate_random_reference(
                    self.battery_level_percent,
                    frames_directory=self.frames_directory,
                    references_directory=self.references_directory,
                )
        except Exception as error:  # noqa: BLE001 - worker boundary
            failure = failure or f"mmWave outputs could not be completed: {error}"

        if failure is not None:
            self._publish(MMWaveCaptureEvent("error", failure))
        elif became_ready:
            saved = f"Saved {self._frame_writer.frame_count} mmWave frame(s)"
            if self._recovery_count:
                saved += f"; the radar was reconnected {self._recovery_count} time(s)"
            self._publish(MMWaveCaptureEvent("stopped", saved))
        self._capture_enabled.clear()
        self._ready_event.clear()
        self._recovering.clear()
        with self._frame_condition:
            self._frame_condition.notify_all()

    def _capture_frames(
        self,
        source: RawIQFrameSource,
        logger: RangeAngleSessionLogger,
    ) -> None:
        """Read the radar until stopped; keep frames only while capture is on."""
        while not self._stop_event.is_set():
            # Reading goes on between positions too. That keeps the link
            # watched, so a radar that resets while the battery is being moved
            # is back before the next position starts.
            raw_frames = source.read_frames()
            if not self._capture_enabled.is_set():
                continue

            if self._discard_requested.is_set():
                # Frames from before this position must not open it.
                self._discard_requested.clear()
                source.discard_pending_data()
                self._processor.reset()
                continue

            for raw_frame in raw_frames:
                if self._stop_event.is_set() or not self._capture_enabled.is_set():
                    break
                processed = self._processor.process(raw_frame)
                logger.write_frame(raw_frame, processed)
                chirp_number = None
                with self._frame_condition:
                    if self._pending_chirp_frames:
                        chirp_number = self._pending_chirp_frames.popleft()
                if chirp_number is not None:
                    self._frame_writer.write_chirp_frame(processed, chirp_number)
                    with self._frame_condition:
                        self._frame_condition.notify_all()
                self._publish(MMWaveCaptureEvent("frame", processed))
