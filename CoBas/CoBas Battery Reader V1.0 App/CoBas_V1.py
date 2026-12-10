"""CoBas V1 battery capture with mmWave, thermal, and acoustic sensing."""

from __future__ import annotations

import CpuLimits  # noqa: F401, I001 - first: it must run before NumPy, OpenCV and PyTorch load

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tempfile
import tkinter as tk
import tkinter.font as tkfont
import wave
from datetime import datetime
from pathlib import Path
from tkinter import ttk
from TouchUI import NumberControl, ask_number, dialogs as messagebox

from AudioDevices import list_audio_choices
from About import show_about_window
from AutomatedInference import AutomatedInference
from Camera.thermal_camera import ThermalCamera
from Display import can_rotate, find_touch_display, load_rotation, prepare_touch_display, rotate_touch_display, save_rotation
from InferenceMode import (
    GROUND_TRUTH_LEVELS,
    MATCH_LOGS_FOLDER,
    MODE_COLLECT,
    MODE_INFER,
    NO_GROUND_TRUTH,
    ChirpJob,
    GroundTruthDialog,
    InferenceEngine,
    MatchLog,
    ModelPickerDialog,
    choose_app_mode,
    default_model,
    discover_models,
    format_battery_level,
    format_estimate,
    format_ground_truth,
)
from LocalFileInference import LocalFileInferencePanel
from MMWave import MMWaveCaptureService
from PIL import Image, ImageTk
from Settings import SettingsWindow
from Style import (BASE_WINDOW, COLORS, FONTS, PREVIEW, SPACING, WINDOW, apply_styles, configure_for_display,
                   is_compact, is_portrait, px)

APP_TITLE = "CoBas Battery Reader V1.0"
APP_WM_CLASS = "cobas_battery_reader_v1"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
DISPLAY_CHECK_INTERVAL_MS = 2000
PULSE_DURATION_SECONDS = 2.0
DATASET_FRAMES_PER_PULSE = 1
SENSOR_FRAME_CAPTURE_TIMEOUT_SECONDS = 3.0
# Carries the operator's capture settings across the relaunch for the next battery.
RESTART_SETTINGS_VARIABLE = "COBAS_RESTART_SETTINGS"


def parse_battery_percentage(value):
    """Return a validated whole-number battery percentage."""
    text = str(value).strip()
    if text.endswith("%"):
        text = text[:-1].strip()
    if not text.isdigit():
        raise ValueError("Enter a whole-number battery percentage from 0 to 100.")
    percentage = int(text)
    if not 0 <= percentage <= 100:
        raise ValueError("Enter a whole-number battery percentage from 0 to 100.")
    return percentage


def battery_output_folder_name(percentage):
    return f"{parse_battery_percentage(percentage)}_Percent_Battery"


def battery_output_directory(base_dir, percentage):
    return os.path.join(
        base_dir,
        "Captures",
        battery_output_folder_name(percentage),
    )


class AudioInputConfiguration:
    """Keep stable microphone and speaker selections for each chirp process."""

    def __init__(self):
        self.microphone_device_id = None
        self.microphone_device_name = "Automatic USB microphone"
        self.speaker_device_id = None
        self.speaker_device_name = "Automatic USB speaker"

    @staticmethod
    def _choices(kind):
        label = "Automatic USB microphone" if kind == "input" else "Automatic USB speaker"
        return [{"id": None, "name": label}] + [
            {"id": item["selector"], "name": item["label"]}
            for item in list_audio_choices(kind)
        ]

    @classmethod
    def get_input_microphones(cls):
        return cls._choices("input")

    @classmethod
    def get_output_speakers(cls):
        return cls._choices("output")

    def set_microphone_device(self, device_id, device_name):
        self.microphone_device_id = device_id
        self.microphone_device_name = device_name

    def set_speaker_device(self, device_id, device_name):
        self.speaker_device_id = device_id
        self.speaker_device_name = device_name


class CoBasV1App:
    """Coordinate one battery capture without duplicating mmWave timing logic."""

    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.iconname(APP_TITLE)
        self.root.withdraw()
        # A relaunch (for the next battery, or after turning the panel) hands its settings over in the environment.
        self.restart_state = self.read_restart_state()
        # Fill the touch panel (an SPI or DSI output) when one is attached, turned
        # the way the operator chose (portrait unless changed in Settings). The
        # layout was designed at 800 x 480; every size scales from the panel's size.
        self.touch_display = prepare_touch_display()
        self.display_rotation = load_rotation() if self.touch_display and can_rotate() else None
        if self.touch_display:
            configure_for_display(self.touch_display["width"], self.touch_display["height"],
                                  self.touch_display["x"], self.touch_display["y"])
        self.touch_mode = True
        self.apply_touch_geometry()
        self.root.overrideredirect(True)
        apply_styles(self.root)
        # The panel can move in the screen layout after the app has started: at
        # boot an HDMI monitor is often detected later and takes the origin.
        self.display_updates = queue.Queue()
        self.display_check_after_id = self.root.after(DISPLAY_CHECK_INTERVAL_MS, self.check_touch_display)

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.app_mode = self.request_app_mode()
        self.inference_mode = self.app_mode == MODE_INFER
        if self.inference_mode:
            # The battery level is what Inference Mode estimates, so there is no
            # label; the radar service still needs an integer for its log names.
            self.battery_percentage = 0
            self.battery_output_name = "Inference"
            self.thermal_frame_prefix = "Thermal_Image_Inference_"
            self.captures_dir = None
            self.thermal_frames_staging_directory = None
            self.remove_capture_directory()  # purge sessions a previous run left behind
        else:
            self.battery_percentage = self.request_battery_percentage()
            self.battery_output_name = battery_output_folder_name(self.battery_percentage)
            self.thermal_frame_prefix = f"Thermal_Image_{self.battery_percentage}_Percent_"
        self.prepare_capture_session()
        self.capture_attempted = False
        self.ui_callbacks = queue.Queue()
        self.export_in_progress = False

        self.audio = AudioInputConfiguration()
        self.thermal_camera = ThermalCamera(
            output_dir=self.thermal_references_dir,
        )
        self.mmwave_capture = self.new_mmwave_capture()
        self.inference = None
        self.automation = None  # Inference Mode: the Automated Real World Inference option
        self.selected_model = None
        self.model_choices = []
        # Inference Mode: the battery's real level when the operator entered one, and
        # the running session's record against it (None without a ground truth).
        self.ground_truth = None
        self.match_log = None
        if self.inference_mode:
            self.inference = InferenceEngine(
                self.post_ui,
                self.handle_inference_result,
                self.handle_inference_status,
                self.handle_inference_error,
            )
            self.automation = AutomatedInference(self)
            self.model_choices = discover_models()
            self.selected_model = default_model(self.model_choices)
            saved_model = (self.restart_state or {}).get("model")  # the model in use before the panel was turned
            if saved_model:
                self.selected_model = next((c for c in self.model_choices if str(c.path) == saved_model), self.selected_model)
            saved_level = (self.restart_state or {}).get("ground_truth")  # same battery: the panel was only turned
            if saved_level in GROUND_TRUTH_LEVELS:
                self.ground_truth = saved_level

        self.is_closing = False
        self.is_preparing_tracking = False
        self.awaiting_radar_ready = False
        self.pulse_sequence_active = False
        self.tracking_start_token = 0
        self.pulse_process = None
        self.pulse_process_lock = threading.Lock()

        self.pulse_count_text = tk.StringVar(master=self.root, value="20")
        self.position_mode_text = tk.StringVar(master=self.root, value="no-change")
        self.position_count_text = tk.StringVar(master=self.root, value="4")
        self.requested_pulse_count = 1
        self.requested_position_count = 1
        self.pulses_per_position = 1
        self.current_position_number = 1
        self.current_pulse_number = 0
        self.pulse_recordings = []
        self.voice_recording_count = 0
        self.position_segments = []
        self.thermal_frame_records = []
        self.thermal_frames_staging_directory = None
        self.pulse_sequence_started_at = None
        self.thermal_segment_started_at = None
        # The position whose thermal recording the camera's file paths belong to.
        self.thermal_recording_position = None
        self.current_recording_timestamp = None
        self.export_started = False
        self.inference_notice = None
        self.inference_result_shown = False

        self.mmwave_preview_photo = None
        self.thermal_preview_photo = None
        self.thermal_preview_after_id = None
        self.mmwave_poll_after_id = None

        self.restore_settings_after_restart()
        self.thermal_scale_mode = tk.StringVar(
            master=self.root,
            value=self.thermal_camera.display_mode,
        )
        thermal_min, thermal_max = self.thermal_camera.get_temperature_range()
        self.thermal_min_text = tk.StringVar(value=f"{thermal_min:g}")
        self.thermal_max_text = tk.StringVar(value=f"{thermal_max:g}")
        self.thermal_scale_buttons = []

        self.set_app_icon()
        self.root.resizable(True, True)
        self.root.minsize(px(BASE_WINDOW["width"] - 40), px(BASE_WINDOW["height"] - 40))
        self.build_gui()
        self.refresh_info_panel()
        self.mmwave_poll_after_id = self.root.after(50, self.poll_mmwave_events)
        self.root.deiconify()
        if self.inference_mode and self.selected_model is not None:
            self.inference.select_model(self.selected_model)
        elif self.inference_mode:
            self.update_status("Status: No models found. Tap Model to choose one once checkpoints are installed.", "● WARNING")

    def request_app_mode(self):
        saved = (self.restart_state or {}).get("app_mode")
        mode = saved if saved in (MODE_COLLECT, MODE_INFER) else choose_app_mode(self.root)
        if mode is None:
            self.root.destroy()
            raise SystemExit(0)
        return mode

    def start_button_text(self):
        return "Start Estimate" if self.inference_mode else "Start Tracking"

    @property
    def automation_running(self):
        """True while Automated Real World Inference is taking a battery through the models."""
        return self.automation is not None and self.automation.running

    def capture_settings(self):
        """The settings an operator chooses once and expects to keep for every battery."""
        return {
            "pulse_count": self.pulse_count_text.get(),
            "position_mode": self.position_mode_text.get(),
            "position_count": self.position_count_text.get(),
            "thermal_range": list(self.thermal_camera.get_temperature_range()),
            "thermal_display": self.thermal_camera.display_mode,
            "microphone": [self.audio.microphone_device_id, self.audio.microphone_device_name],
            "speaker": [self.audio.speaker_device_id, self.audio.speaker_device_name],
        }

    @staticmethod
    def read_restart_state():
        """The settings a relaunch was given (see restart_application), taken out of the environment."""
        raw = os.environ.pop(RESTART_SETTINGS_VARIABLE, None)
        if not raw:
            return None
        try:
            state = json.loads(raw)
        except ValueError as error:
            print(f"[WARNING] Earlier settings could not be read: {error}")
            return None
        return state if isinstance(state, dict) else None

    def restore_settings_after_restart(self):
        """Keep the settings when the app relaunches for the next battery or after turning the panel.

        Without this every relaunch fell back to 20 chirps, one position, the
        default thermal range and automatic audio, so two batteries of one
        dataset could be recorded differently without anyone noticing.
        """
        saved = self.restart_state
        if not saved:
            return
        try:
            self.thermal_camera.set_temperature_range(*saved["thermal_range"])
            self.thermal_camera.set_display_mode(saved["thermal_display"])
            self.audio.set_microphone_device(*saved["microphone"])
            self.audio.set_speaker_device(*saved["speaker"])
            self.pulse_count_text.set(str(int(saved["pulse_count"])))
            if self.inference_mode:
                return  # position handling belongs to Data Collection
            if saved["position_mode"] not in ("no-change", "position-based"):
                raise ValueError(f"unknown position mode {saved['position_mode']!r}")
            self.position_count_text.set(str(int(saved["position_count"])))
            self.position_mode_text.set(saved["position_mode"])
        except (KeyError, TypeError, ValueError) as error:
            print(f"[WARNING] Earlier capture settings could not be restored: {error}")

    def remove_empty_capture_session(self):
        """An attempt that saved nothing leaves only empty folders; do not keep them."""
        session = getattr(self, "captures_dir", None)
        if not session or not os.path.isdir(session):
            return
        if any(files for _, _, files in os.walk(session)):
            return
        try:
            for directory, _, _ in os.walk(session, topdown=False):
                os.rmdir(directory)
            # The battery folder and Captures go too, but only when nothing else is in them.
            battery_directory = os.path.dirname(session)
            os.rmdir(battery_directory)
            os.rmdir(os.path.dirname(battery_directory))
        except OSError:
            pass

    def prepare_capture_session(self):
        """Reserve a fresh output folder without modifying earlier captures."""
        self.remove_empty_capture_session()
        battery_directory = Path(os.path.join(self.base_dir, "Captures", self.battery_output_name))
        battery_directory.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().astimezone().strftime("Session_%Y%m%d_%H%M%S_")
        self.captures_dir = tempfile.mkdtemp(prefix=prefix, dir=battery_directory)
        self.mmwave_frames_dir = os.path.join(self.captures_dir, "mmWave Frames")
        self.thermal_frames_dir = os.path.join(self.captures_dir, "Thermal Frames")
        self.voices_dir = os.path.join(self.captures_dir, "Voices")
        self.references_dir = os.path.join(self.captures_dir, "References")
        self.mmwave_references_dir = os.path.join(self.references_dir, "mmWave References")
        self.thermal_references_dir = os.path.join(self.references_dir, "Thermal Data References")
        for path in (self.mmwave_frames_dir, self.thermal_frames_dir, self.voices_dir,
                     self.mmwave_references_dir, self.thermal_references_dir):
            os.makedirs(path, exist_ok=True)
        if hasattr(self, "thermal_camera"):
            self.thermal_camera.output_dir = self.thermal_references_dir

    def post_ui(self, callback, *args, token=None):
        """Workers enqueue updates; only the Tk thread may touch widgets or capture state."""
        if not self.is_closing:
            self.ui_callbacks.put((token, callback, args))

    def drain_ui_callbacks(self):
        for _ in range(100):
            try:
                token, callback, args = self.ui_callbacks.get_nowait()
            except queue.Empty:
                break
            if self.is_closing:
                break
            if token is not None and token != self.tracking_start_token:
                continue
            callback(*args)

    def new_mmwave_capture(self):
        return MMWaveCaptureService(
            self.battery_percentage,
            self.mmwave_references_dir,
            frames_directory=self.mmwave_frames_dir,
            references_directory=self.mmwave_references_dir,
        )

    def request_battery_percentage(self):
        saved = (self.restart_state or {}).get("battery_percentage")
        if saved is not None:
            try:
                return parse_battery_percentage(saved)  # the panel was turned mid-session: same battery
            except ValueError:
                pass
        value = ask_number(self.root, "Battery percentage (%)", minimum=0, maximum=100)
        if value is None:
            self.root.destroy()
            raise SystemExit(0)
        return value

    def set_app_icon(self):
        icon_path = os.path.join(self.base_dir, "Assets", "icon.png")
        if not os.path.exists(icon_path):
            return
        try:
            source = Image.open(icon_path).convert("RGBA")
            self.icon_images = [
                ImageTk.PhotoImage(source.resize((size, size))) for size in ICON_SIZES
            ]
            self.root.iconphoto(True, *self.icon_images)
        except (OSError, tk.TclError) as error:
            print(f"[WARNING] App icon could not be loaded: {error}")

    def build_gui(self):
        outer = ttk.Frame(self.root, style="Main.TFrame")
        outer.pack(fill="both", expand=True)
        self.build_toolbar(outer)
        self.build_footer(outer)

        self.notebook = ttk.Notebook(outer, style="Touch.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=px(8), pady=px(4 if is_compact() else 6))
        preview = ttk.Frame(self.notebook, style="Panel.TFrame")
        setup = ttk.Frame(self.notebook, style="Panel.TFrame")
        system = ttk.Frame(self.notebook, style="Panel.TFrame")
        names = self.tab_names(
            {"preview": "Live sensors", "setup": "Inference setup" if self.inference_mode else "Capture setup",
             "local": "Local File Inference", "system": "System"},
            {"preview": "Live", "setup": "Setup", "local": "Local file", "system": "System"},
        )
        self.notebook.add(preview, text=names["preview"])
        self.notebook.add(setup, text=names["setup"])
        if self.inference_mode:
            self.local_file_tab = ttk.Frame(self.notebook, style="Panel.TFrame")
            self.notebook.add(self.local_file_tab, text=names["local"])
            self.local_file_panel = LocalFileInferencePanel(self.local_file_tab, self)
            self.notebook.bind("<<NotebookTabChanged>>", self.handle_tab_changed)
        self.notebook.add(system, text=names["system"])
        self.build_preview_panel(preview)
        self.build_control_panel(setup)
        self.build_system_panel(system)
        self.notebook.select(setup)

    def tab_names(self, full, short):
        """The full tab names when the tab bar is wide enough for all of them, else the short ones.

        ttk hides the tabs that do not fit instead of wrapping them, and the
        four Inference Mode names do not fit a 320-pixel-wide portrait panel.
        """
        keys = [key for key in full if key != "local" or self.inference_mode]
        font = tkfont.Font(font=FONTS["button_bold"])
        needed = sum(font.measure(full[key]) + 2 * px(22) + 4 for key in keys)
        return full if needed <= WINDOW["width"] - 2 * px(8) - 4 else short

    def build_footer(self, parent):
        """Reserve the capture action and status before the tabs take the rest of the height."""
        portrait = is_portrait()
        footer = ttk.Frame(parent, style="Panel.TFrame", padding=(px(10), px(6)), height=px(100 if portrait else 84))
        footer.pack(side="bottom", fill="x")
        footer.pack_propagate(False)
        self.footer = footer
        # On a portrait panel the counter and the button share the top row and the status gets the full width below.
        top = footer
        if portrait:
            top = ttk.Frame(footer, style="Panel.TFrame")
            top.pack(fill="x")
        self.track_button = ttk.Button(top, text=self.start_button_text(), style="Start.TButton",
                                       command=self.toggle_tracking, width=15 if portrait else 17)
        self.track_button.pack(side="right", padx=(10, 0))
        self.record_timer_label = ttk.Label(
            top,
            text=format_battery_level("—") if self.inference_mode else "Pulses: 0/20",
            style="PanelTitle.TLabel",
        )
        self.record_timer_label.pack(anchor="w")
        self.status_label = ttk.Label(footer, text=f"Ready. Tap {self.start_button_text()} to begin.",
                                      style="Info.TLabel", wraplength=px(500))
        self.status_label.pack(fill="x", expand=True, anchor="w")
        self.status_label.bind("<Button-1>", lambda e: messagebox.showinfo("Capture status", self.status_label.cget("text"), parent=self.root))
        taken, least = (2 * px(10), px(160)) if portrait else (px(270), px(220))
        footer.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(least, e.width - taken)))

    def handle_tab_changed(self, event=None):
        """Local File Inference has its own read-out, so the live-capture footer
        makes way for the picture there unless a capture is running."""
        on_local_file = self.notebook.select() == str(self.local_file_tab)
        if on_local_file and not (self.pulse_sequence_active or self.export_in_progress or self.automation_running):
            self.footer.pack_forget()
        elif not self.footer.winfo_manager():
            self.footer.pack(side="bottom", fill="x", before=self.notebook)

    def build_toolbar(self, parent):
        toolbar = ttk.Frame(parent, style="Toolbar.TFrame", padding=(px(8), px(4)))
        toolbar.pack(fill="x")
        if is_portrait():
            # A 320-pixel row holds a short title, Settings and Close; About and Window are on the System tab.
            title = "Inference" if self.inference_mode else f"Battery {self.battery_percentage}%"
            ttk.Label(toolbar, text=title, style="ToolbarTitle.TLabel").pack(side="left", padx=(0, 10))
            ttk.Button(toolbar, text="Close", style="Danger.TButton", command=self.request_close).pack(side="right", padx=(6, 0))
            ttk.Button(toolbar, text="Settings", style="Settings.TButton", command=lambda: SettingsWindow(self.root, self)).pack(side="right", padx=3)
            return
        title = "CoBas  ·  Inference" if self.inference_mode else f"CoBas  ·  {self.battery_percentage}%"
        ttk.Label(toolbar, text=title, style="ToolbarTitle.TLabel").pack(side="left", padx=(0, 10))
        ttk.Button(toolbar, text="Close", width=5, style="Danger.TButton", command=self.request_close).pack(side="right", padx=(6,0))
        self.window_button = ttk.Button(toolbar, text="Window", width=7, style="Tool.TButton", command=self.toggle_touch_mode)
        self.window_button.pack(side="right", padx=3)
        ttk.Button(toolbar, text="About", width=5, style="Tool.TButton", command=lambda: show_about_window(self.root)).pack(side="right", padx=3)
        ttk.Button(toolbar, text="Settings", width=7, style="Settings.TButton", command=lambda: SettingsWindow(self.root, self)).pack(side="right", padx=3)

    def apply_touch_geometry(self):
        """Cover the touch display exactly; without one the window keeps its 800 x 480 design at the origin."""
        self.root.geometry(f"{WINDOW['width']}x{WINDOW['height']}+{WINDOW['x']}+{WINDOW['y']}")

    def check_touch_display(self):
        """Every few seconds look the touch display up, off the UI thread, and follow it if it moved."""
        try:
            while True:
                self.follow_touch_display(self.display_updates.get_nowait())
        except queue.Empty:
            pass
        threading.Thread(target=lambda: self.display_updates.put(find_touch_display()), daemon=True).start()
        self.display_check_after_id = self.root.after(DISPLAY_CHECK_INTERVAL_MS, self.check_touch_display)

    def follow_touch_display(self, display):
        """Move the window and its open dialogs with the touch display when the screen layout changes."""
        if not display or (display["width"], display["height"]) != (WINDOW["width"], WINDOW["height"]):
            return  # no panel, or not the one the layout was sized for
        dx, dy = display["x"] - WINDOW["x"], display["y"] - WINDOW["y"]
        if not (dx or dy):
            return
        WINDOW.update(x=display["x"], y=display["y"])
        if not self.touch_mode:
            return  # an ordinary window stays where the user put it
        self.apply_touch_geometry()

        def move_dialogs(widget):
            for child in widget.winfo_children():
                if isinstance(child, tk.Toplevel):
                    position = re.match(r"\d+x\d+\+(-?\d+)\+(-?\d+)$", child.geometry())
                    if position:
                        child.geometry(f"+{int(position[1]) + dx}+{int(position[2]) + dy}")
                move_dialogs(child)

        move_dialogs(self.root)

    def toggle_touch_mode(self):
        self.touch_mode = not self.touch_mode
        self.root.overrideredirect(self.touch_mode)
        if self.touch_mode:
            self.apply_touch_geometry()
        else:
            width = min(980, self.root.winfo_screenwidth())
            height = min(620, self.root.winfo_screenheight() - 40)
            x = 810 if self.root.winfo_screenwidth() >= width + 810 else 0
            self.root.geometry(f"{width}x{height}+{x}+30")
        self.window_button.configure(text="Window" if self.touch_mode else "Touch")

    def request_close(self):
        if self.export_in_progress:
            messagebox.showinfo("Saving capture", "Please wait for saving to finish before closing CoBas.", parent=self.root)
            return
        if self.pulse_sequence_active or self.automation_running:
            if not messagebox.askokcancel("Close CoBas?", "A capture or export may still be running. Close the app?", parent=self.root):
                return
        self.on_close()

    def build_preview_panel(self, parent):
        header = ttk.Frame(parent, style="Panel.TFrame")
        header.pack(fill="x", padx=10, pady=(5, 4))
        ttk.Label(header, text="Live sensors", style="PanelTitle.TLabel").pack(side="left")
        self.live_indicator_label = tk.Label(header, text="● READY", bg=COLORS["panel_bg"],
                                            fg=COLORS["accent"], font=FONTS["status"])
        self.live_indicator_label.pack(side="right")
        area = ttk.Frame(parent, style="Panel.TFrame")
        area.pack(fill="both", expand=True, padx=px(8), pady=(0, px(8)))
        self.mmwave_label = tk.Label(area, text=f"Radar ready.\n\nTap {self.start_button_text()} to connect.",
                                     bg=COLORS["preview_bg"], fg=COLORS["muted_text"],
                                     font=FONTS["preview_text"], width=1, height=1, wraplength=px(330), bd=0)
        self.thermal_video_label = tk.Label(area, text=f"Thermal camera ready.\n\nTap {self.start_button_text()} to begin.",
                                            bg=COLORS["preview_bg"], fg=COLORS["muted_text"],
                                            font=FONTS["preview_text"], width=1, height=1, wraplength=px(330), bd=0)
        # The two sensors sit side by side on a landscape panel and one above the other on a portrait one.
        portrait = is_portrait()
        for index, (title, label) in enumerate((("mmWave radar", self.mmwave_label), ("Thermal camera", self.thermal_video_label))):
            title_row, title_column = (2 * index, 0) if portrait else (0, index)
            if portrait:
                area.rowconfigure(title_row + 1, weight=1, uniform="sensor")
            else:
                area.columnconfigure(title_column, weight=1, uniform="sensor")
            ttk.Label(area, text=title, style="PanelText.TLabel").grid(row=title_row, column=title_column, sticky="w", padx=4, pady=(0, 4))
            label.grid(row=title_row + 1, column=title_column, sticky="nsew", padx=4, pady=(0, px(6)) if portrait else 0)
            label.bind("<Configure>", lambda e, widget=label: widget.configure(wraplength=max(100, e.width - 12)))
        if portrait:
            area.columnconfigure(0, weight=1)
        else:
            area.rowconfigure(1, weight=1)

    def build_control_panel(self, parent):
        padding = px(8 if is_compact() else 10)
        controls = ttk.Frame(parent, style="Panel.TFrame", padding=padding)
        thermal = ttk.Frame(parent, style="Panel.TFrame", padding=padding)
        if is_portrait():  # the thermal controls go below the capture controls
            parent.columnconfigure(0, weight=1)
            controls.grid(row=0, column=0, sticky="new")
            thermal.grid(row=1, column=0, sticky="new")
        else:
            # The capture controls need the wider column: two position-mode buttons share one row.
            parent.columnconfigure(0, weight=11, uniform="setup")
            parent.columnconfigure(1, weight=9, uniform="setup")
            controls.grid(row=0, column=0, sticky="nsew")
            thermal.grid(row=0, column=1, sticky="nsew")
        if self.inference_mode:
            self.build_inference_controls(controls)
            self.build_thermal_controls(thermal)
            return
        if not is_compact():  # the tab already says "Capture setup"; small panels need the height
            ttk.Label(controls, text="Capture", style="PanelTitle.TLabel").pack(anchor="w", pady=(0, px(5)))
        self.pulse_count_spinbox = self.build_spinbox_row(controls, "Chirp count", self.pulse_count_text, None)
        ttk.Label(controls, text="Position handling", style="PanelText.TLabel").pack(anchor="w", pady=(px(5), px(2)))
        mode_row = ttk.Frame(controls, style="Panel.TFrame")
        mode_row.pack(fill="x")
        self.position_mode_buttons = {}
        for mode, label in (("no-change", "No Position Change"),
                            ("position-based", "Position-based")):
            button = ttk.Button(
                mode_row,
                text=label,
                style="Primary.TButton" if mode == self.position_mode_text.get() else "Tool.TButton",
                command=lambda value=mode: self.set_position_mode(value),
            )
            button.pack(side="left", fill="x", expand=True, padx=2)
            self.position_mode_buttons[mode] = button
        self.position_count_spinbox = self.build_spinbox_row(
            controls, "Battery positions", self.position_count_text, 99
        )
        self.position_mode_hint = ttk.Label(controls, style="PanelText.TLabel", wraplength=px(350))
        self.position_mode_hint.pack(anchor="w", pady=(px(3), 0))
        controls.bind("<Configure>", lambda e: self.position_mode_hint.configure(wraplength=max(px(200), e.width - 2 * padding)))
        self.set_position_mode(self.position_mode_text.get())
        if not is_compact():  # no room for the tip on a small panel; the hint above stays
            ttk.Label(controls, text="Tap a number to open the keypad.", style="PanelText.TLabel").pack(anchor="w", pady=(px(5), 0))
        self.build_thermal_controls(thermal)

    def build_inference_controls(self, parent):
        """Left column of the Inference setup tab: model and chirps per estimate."""
        self.position_mode_buttons = {}
        self.position_count_spinbox = None
        if not self.restart_state:  # a relaunch after turning the panel keeps the chosen count
            self.pulse_count_text.set("1")
        if not is_compact():  # the tab already says "Inference setup"; small panels need the height
            ttk.Label(parent, text="Inference", style="PanelTitle.TLabel").pack(anchor="w", pady=(0, px(5)))
        ttk.Label(parent, text="Model", style="PanelText.TLabel").pack(anchor="w")
        self.model_button = ttk.Button(parent, style="Tool.TButton", command=self.choose_model)
        self.model_button.pack(fill="x", pady=(0, px(6)))
        ttk.Label(parent, text="Ground truth", style="PanelText.TLabel").pack(anchor="w")
        self.ground_truth_button = ttk.Button(parent, text=format_ground_truth(self.ground_truth),
                                              style="Tool.TButton", command=self.choose_ground_truth)
        self.ground_truth_button.pack(fill="x", pady=(0, px(6)))
        self.pulse_count_spinbox = self.build_spinbox_row(parent, "Chirps per estimate", self.pulse_count_text, 50)
        if is_portrait() or not is_compact():  # a small landscape panel needs the height for the button below
            ttk.Label(
                parent,
                text="More chirps are averaged for a steadier answer.",
                style="PanelText.TLabel", wraplength=px(350),
            ).pack(anchor="w", pady=(2, 0))
        # One battery through every model, logged: see AutomatedInference.
        self.automation.build_button(parent).pack(fill="x", pady=(px(6), 0))
        self.refresh_model_button()

    def refresh_model_button(self):
        if not self.inference_mode:
            return
        if self.selected_model is None:
            text = "Choose a model…"
        else:
            text = self.selected_model.short_label
        self.model_button.configure(text=text if len(text) <= 44 else text[:41] + "…")

    def choose_model(self):
        if self.pulse_sequence_active or self.export_in_progress or self.automation_running:
            messagebox.showwarning("Estimate running", "Wait for the current estimate to finish before changing the model.", parent=self.root)
            return
        self.model_choices = discover_models()
        choice = ModelPickerDialog(self.root, self.model_choices, self.selected_model).show()
        if choice is None:
            return
        self.selected_model = choice
        self.refresh_model_button()
        self.inference.select_model(choice)
        self.refresh_info_panel()

    def choose_ground_truth(self):
        """Set or clear the battery's real level; estimates are compared with it from the next session on."""
        choice = GroundTruthDialog(self.root, self.ground_truth).show()
        if choice is None:
            return
        self.ground_truth = None if choice == NO_GROUND_TRUTH else choice
        self.ground_truth_button.configure(text=format_ground_truth(self.ground_truth))
        self.refresh_info_panel()

    def new_match_log(self, chirp_count):
        """The record of the session that is starting; None when no ground truth is set."""
        if self.ground_truth is None or self.automation_running:
            return None  # an automated run keeps its own log of the battery
        return MatchLog(
            session_name=os.path.basename(self.captures_dir),
            ground_truth=self.ground_truth,
            model=self.selected_model.label,
            requested_chirps=chirp_count,
            started_at=datetime.now().astimezone(),
        )

    def save_match_log(self):
        """Worker: write how many chirps matched the ground truth. Returns (status text, saved) or None."""
        log = self.match_log
        if log is None:
            return None
        log.outcomes, combined = self.inference.session_outcomes()
        if not log.outcomes:
            return None  # no chirp ran, so there is nothing to compare
        if combined is not None:
            log.final_label, log.final_text = combined.label, combined.text
        try:
            log.write(os.path.join(self.base_dir, MATCH_LOGS_FOLDER))
        except OSError as error:
            print(f"[WARNING] Match log could not be saved: {error}")
            return f"{log.summary()}, but the log could not be saved ({error})", False
        return f"{log.summary()}. Log saved", True

    def handle_inference_status(self, message):
        self.update_status(f"Status: {message}", "● READY")
        self.refresh_info_panel()

    def handle_inference_error(self, message):
        print(f"[WARNING] Inference: {message}")
        self.inference_notice = f"Inference problem: {message}"
        self.update_status(f"Status: {self.inference_notice}", "● WARNING")

    def handle_inference_result(self, result):
        """Show only 'Battery Level: N%' in the footer; no confidence or breakdown."""
        self.inference_result_shown = True
        self.record_timer_label.configure(text=format_estimate(result))

    def remove_capture_directory(self, keep_current=False):
        """Inference Mode keeps nothing: delete this session's folder and any stale ones."""
        self.remove_thermal_frame_staging_directory()
        parent = os.path.join(self.base_dir, "Captures", self.battery_output_name)
        current = os.path.abspath(self.captures_dir) if getattr(self, "captures_dir", None) else None
        removed = True
        if os.path.isdir(parent):
            for name in os.listdir(parent):
                path = os.path.join(parent, name)
                if keep_current and current and os.path.abspath(path) == current:
                    continue
                shutil.rmtree(path, ignore_errors=True)
                if os.path.exists(path):
                    removed = False
            try:
                if not os.listdir(parent):
                    os.rmdir(parent)
                    # Leave no empty Captures folder behind either; rmdir refuses
                    # when Data Collection sessions are stored there.
                    os.rmdir(os.path.dirname(parent))
            except OSError:
                pass
        return removed

    def discard_inference_capture(self):
        """Worker: let the radar and the classifier finish, save the match log, then delete the inputs."""
        matches = None
        try:
            self.mmwave_capture.stop(wait=True, timeout=20.0)
            self.inference.wait_until_idle(20.0)
            matches = self.save_match_log()
        finally:
            removed = self.remove_capture_directory()
            self.post_ui(self.handle_inference_capture_discarded, removed, matches)

    def handle_inference_capture_discarded(self, removed, matches=None):
        self.export_in_progress = False
        self.track_button.configure(text="Estimate Again", style="Start.TButton", state="normal")
        for label, sensor in ((self.mmwave_label, "Radar"), (self.thermal_video_label, "Thermal")):
            label.config(image="", text=f"{sensor} input discarded.\n\nTap 'Estimate Again' for another chirp.")
            label.image = None
        if not self.inference_result_shown:
            self.record_timer_label.configure(text=format_battery_level("—"))
        if self.automation_running:
            self.automation.session_finished()  # on to the next model
            return
        if not removed:
            self.update_status(
                f"Status: Some inputs could not be deleted from {self.captures_dir}", "● WARNING"
            )
        elif self.inference_notice:
            # Say why there is no (or only a partial) estimate instead of a bare "Ready".
            counted = f" {matches[0]}." if matches else ""
            self.update_status(f"Status: {self.inference_notice}.{counted} Tap Estimate Again to retry.", "● WARNING")
        elif matches:
            # Kept to one line of the portrait panel; the button already says Estimate Again.
            self.update_status(f"Status: {matches[0]}.", "● IDLE" if matches[1] else "● WARNING")
        else:
            self.update_status("Status: Ready. Tap Estimate Again for another chirp.", "● IDLE")

    def set_position_mode(self, mode):
        """Update the capture mode and keep its options clear on the touch UI."""
        self.position_mode_text.set(mode)
        for name, button in self.position_mode_buttons.items():
            button.configure(style="Primary.TButton" if name == mode else "Tool.TButton")
        position_based = mode == "position-based"
        self.position_count_spinbox.configure(
            state="normal" if position_based else "disabled"
        )
        self.position_mode_hint.configure(
            text=(
                "Capture pauses after each equal chirp group so you can change the battery position."
                if position_based
                else "All chirps run continuously without position prompts."
            )
        )

    def set_capture_options_state(self, enabled):
        """Enable or lock capture settings while sensor collection is active."""
        enabled = enabled and not self.automation_running  # locked between an automated run's models too
        state = "normal" if enabled else "disabled"
        self.pulse_count_spinbox.configure(state=state)
        for button in self.position_mode_buttons.values():
            button.configure(state=state)
        if self.position_count_spinbox is not None:
            self.position_count_spinbox.configure(
                state=(
                    "normal"
                    if enabled and self.position_mode_text.get() == "position-based"
                    else "disabled"
                )
            )
        if self.inference_mode:
            self.model_button.configure(state=state)
            self.ground_truth_button.configure(state=state)

    def build_thermal_controls(self, parent):
        ttk.Label(parent, text="Thermal display (°C)", style="PanelTitle.TLabel").pack(anchor="w", pady=(0, px(5)))
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x")
        portrait = is_portrait()  # minimum and maximum share a row on a portrait panel, where height is short
        for column, (title, variable, attr) in enumerate((("Minimum", self.thermal_min_text, "thermal_min_entry"),
                                                          ("Maximum", self.thermal_max_text, "thermal_max_entry"))):
            cell = ttk.Frame(row, style="Panel.TFrame")
            if portrait:
                row.columnconfigure(column, weight=1, uniform="thermal")
                cell.grid(row=0, column=column, sticky="ew", padx=(0, px(6)) if column == 0 else (px(6), 0))
            else:
                cell.pack(fill="x")
            ttk.Label(cell, text=title, style="PanelText.TLabel").pack(anchor="w")
            control = NumberControl(cell, variable, title + " temperature", minimum=0, maximum=60, decimal=True)
            control.pack(fill="x", pady=(0, px(4)))
            setattr(self, attr, control)
        modes = ttk.Frame(parent, style="Panel.TFrame")
        modes.pack(fill="x", pady=(px(2), 0))
        self.thermal_range_button = ttk.Button(modes, text="Apply", style="Primary.TButton", width=5,
                                               command=self.configure_thermal_temperature_range)
        self.thermal_range_button.pack(side="left", padx=(0, px(6)))
        for label, value in (("Color", "rgb"), ("Grey", "grayscale")):
            button = ttk.Radiobutton(modes, text=label, value=value, variable=self.thermal_scale_mode,
                                      command=self.change_thermal_scale_mode, style="ThermalScale.TRadiobutton")
            button.pack(side="left")
            self.thermal_scale_buttons.append(button)

    def build_system_panel(self, parent):
        if is_portrait():  # the toolbar has no room for these two on a portrait panel
            actions = ttk.Frame(parent, style="Panel.TFrame", padding=(px(12), 0, px(12), px(12)))
            actions.pack(side="bottom", fill="x")
            ttk.Button(actions, text="About", style="Tool.TButton", command=lambda: show_about_window(self.root)).pack(side="left", fill="x", expand=True, padx=(0, px(6)))
            self.window_button = ttk.Button(actions, text="Window", style="Tool.TButton", command=self.toggle_touch_mode)
            self.window_button.pack(side="left", fill="x", expand=True, padx=(px(6), 0))
        info = ttk.Frame(parent, style="Panel.TFrame", padding=px(12))
        info.pack(fill="both", expand=True)
        labels = []
        for attr in ("radar_info_label", "thermal_info_label", "microphone_info_label", "speaker_info_label", "output_info_label", "rate_info_label"):
            label = ttk.Label(info, style="PanelText.TLabel", wraplength=WINDOW["width"] - 6 * px(12))
            label.pack(anchor="w", pady=(0, px(6)))
            setattr(self, attr, label)
            labels.append(label)
        info.bind("<Configure>", lambda e: [label.configure(wraplength=max(px(200), e.width - 2 * px(12))) for label in labels])

    @staticmethod
    def build_spinbox_row(parent, label, variable, maximum):
        ttk.Label(parent, text=label, style="PanelText.TLabel").pack(anchor="w")
        control = NumberControl(parent, variable, label, maximum=maximum)
        control.pack(fill="x", pady=(0, px(4)))
        return control

    def get_preview_dimensions(self, label):
        width = label.winfo_width()
        height = label.winfo_height()
        if width <= 1:
            width = max(1, PREVIEW["width"] // 2 - 8)
        if height <= 1:
            height = PREVIEW["height"]
        return width, height

    def update_status(self, message, indicator="● READY"):
        if self.automation_running:
            message = self.automation.status_text(message)
        self.status_label.config(text=message)
        self.live_indicator_label.config(
            text=indicator,
            fg=self.get_indicator_color(indicator),
        )

    @staticmethod
    def get_indicator_color(indicator):
        if "ERROR" in indicator:
            return COLORS["error"]
        if "REC" in indicator:
            return COLORS.get("recording", "#ef4444")
        if "WARNING" in indicator or "STARTING" in indicator:
            return COLORS.get("warning", "#f59e0b")
        if "LIVE" in indicator:
            return COLORS.get("success", "#22c55e")
        return COLORS["accent"]

    def refresh_info_panel(self):
        if self.mmwave_capture.is_ready:
            radar_status = "ready"
        elif self.mmwave_capture.is_running:
            radar_status = "connecting"
        else:
            radar_status = "idle"
        self.radar_info_label.config(text=f"mmWave: {radar_status}")
        self.thermal_info_label.config(text=f"Thermal: {self.thermal_camera.status}")
        self.microphone_info_label.config(
            text=f"Mic: {self.audio.microphone_device_name}"
        )
        self.speaker_info_label.config(text=f"Speaker: {self.audio.speaker_device_name}")
        if not self.inference_mode:
            output = f"{self.captures_dir}/"
        elif self.automation is not None and self.automation.enabled:
            output = (f"an automated run is logged in {MATCH_LOGS_FOLDER}; "
                      "inference inputs are deleted after each estimate")
        elif self.ground_truth is None:
            output = "none; inference inputs are deleted after each estimate"
        else:
            output = (f"chirps matching {self.ground_truth}% are logged in {MATCH_LOGS_FOLDER}; "
                      "inference inputs are deleted after each estimate")
        self.output_info_label.config(text=f"Output: {output}")
        rate_text = (
            "Dataset export: 1 mmWave + 1 thermal frame/chirp\n"
            f"Thermal video: {self.thermal_camera.record_fps:g} FPS"
        )
        if self.inference_mode:
            model_name = self.selected_model.label if self.selected_model else "none selected"
            model_state = "loading" if self.inference.is_loading else ("ready" if self.inference.is_ready else "not loaded")
            rate_text += f"\nModel: {model_name} ({model_state})"
        self.rate_info_label.config(text=rate_text)

    def apply_audio_sources_from_settings(self, microphone, speaker):
        if self.pulse_sequence_active:
            messagebox.showwarning(
                "Capture Active",
                "Stop tracking before changing audio devices.",
            )
            return False
        self.audio.set_microphone_device(microphone["id"], microphone["name"])
        self.audio.set_speaker_device(speaker["id"], speaker["name"])
        self.refresh_info_panel()
        self.update_status("Status: Microphone and speaker settings updated")
        return True

    def change_thermal_scale_mode(self):
        requested = self.thermal_scale_mode.get()
        if not self.thermal_camera.set_display_mode(requested):
            self.thermal_scale_mode.set(self.thermal_camera.display_mode)

    def configure_thermal_temperature_range(self):
        try:
            changed = self.thermal_camera.set_temperature_range(
                self.thermal_min_text.get(),
                self.thermal_max_text.get(),
            )
        except (TypeError, ValueError) as error:
            messagebox.showerror("Invalid Thermal Range", str(error))
            return
        if not changed:
            messagebox.showinfo(
                "Thermal Range",
                "The thermal range is locked while recording.",
            )

    def set_thermal_controls_state(self, state):
        for widget in (
            self.thermal_min_entry,
            self.thermal_max_entry,
            self.thermal_range_button,
            *self.thermal_scale_buttons,
        ):
            if widget is not None:
                widget.configure(state=state)

    def start_thermal_feed(self):
        self.thermal_camera.start_camera()
        if self.thermal_preview_after_id is None:
            self.update_thermal_feed()

    def update_thermal_feed(self):
        self.thermal_preview_after_id = None
        try:
            self.refresh_thermal_feed()
        finally:
            # Reschedule even if this refresh raised, or the preview (and the
            # thermal error check with it) would stop for the rest of the capture.
            if self.thermal_camera.is_tracking and self.thermal_preview_after_id is None:
                self.thermal_preview_after_id = self.root.after(
                    150,
                    self.update_thermal_feed,
                )

    def refresh_thermal_feed(self):
        capture_error = None
        for event in self.thermal_camera.poll_events():
            if event[0] == "error":
                capture_error = str(event[1])
                self.thermal_video_label.config(
                    image="",
                    text=f"Thermal sensor unavailable.\n\n{capture_error}",
                    fg=COLORS["warning"],
                )
                self.thermal_video_label.image = None
        if capture_error is None and self.thermal_camera.error is not None:
            # The camera can consume its own error event while it waits for a
            # frame; without this the capture would go on saving a frozen frame.
            capture_error = str(self.thermal_camera.error)

        if capture_error and self.pulse_sequence_active and not self.is_closing:
            self.abort_capture(capture_error)
            return

        width, height = self.get_preview_dimensions(self.thermal_video_label)
        image = self.thermal_camera.get_preview_image(width, height)
        if image is not None:
            self.thermal_preview_photo = ImageTk.PhotoImage(image=image)
            self.thermal_video_label.config(
                image=self.thermal_preview_photo,
                text="",
            )
            self.thermal_video_label.image = self.thermal_preview_photo
        self.refresh_info_panel()

    def cancel_thermal_preview_loop(self):
        if self.thermal_preview_after_id is not None:
            try:
                self.root.after_cancel(self.thermal_preview_after_id)
            except tk.TclError:
                pass
            self.thermal_preview_after_id = None

    def poll_mmwave_events(self):
        self.mmwave_poll_after_id = None
        try:
            self.drain_ui_callbacks()
            if not self.is_closing:
                self.handle_mmwave_events()
        finally:
            # Every worker result arrives through this loop. If one handler
            # raised and the loop stopped, a capture could never finish saving.
            if not self.is_closing:
                self.mmwave_poll_after_id = self.root.after(
                    50,
                    self.poll_mmwave_events,
                )

    def handle_mmwave_events(self):
        try:
            while True:
                event = self.mmwave_capture.events.get_nowait()
                if event.kind == "frame":
                    self.display_mmwave_frame(event.payload)
                elif event.kind == "ready":
                    self.refresh_info_panel()
                    self.update_status(
                        "Status: mmWave radar ready; valid I/Q stream confirmed",
                        "● LIVE",
                    )
                    if self.awaiting_radar_ready and self.pulse_sequence_active:
                        self.awaiting_radar_ready = False
                        token = self.tracking_start_token
                        self.root.after(
                            0,
                            lambda token=token: self.start_pulse_sequence(token),
                        )
                elif event.kind == "error":
                    self.update_status(
                        f"Status: mmWave error: {event.payload}",
                        "● ERROR",
                    )
                    if self.pulse_sequence_active:
                        self.abort_capture(f"mmWave capture failed: {event.payload}")
                elif event.kind == "warning":
                    # The radar reset mid-capture and is being reconnected.
                    self.radar_info_label.config(text="mmWave: reconnecting")
                    self.update_status(f"Status: {event.payload}", "● WARNING")
                elif event.kind == "status":
                    self.radar_info_label.config(text=f"mmWave: {event.payload}")
                elif event.kind == "stopped":
                    self.radar_info_label.config(text="mmWave: saved")
        except queue.Empty:
            pass

    def display_mmwave_frame(self, frame):
        try:
            image = self.mmwave_capture.preview_image(frame)
            width, height = self.get_preview_dimensions(self.mmwave_label)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (width, height), (2, 6, 23))
            left = (width - image.width) // 2
            top = (height - image.height) // 2
            canvas.paste(image, (left, top))
            self.mmwave_preview_photo = ImageTk.PhotoImage(canvas)
            self.mmwave_label.config(image=self.mmwave_preview_photo, text="")
            self.mmwave_label.image = self.mmwave_preview_photo
        except (RuntimeError, ValueError, tk.TclError) as error:
            self.update_status(
                f"Status: mmWave preview failed: {error}",
                "● WARNING",
            )

    def toggle_tracking(self):
        if self.export_in_progress or self.is_closing:
            return
        if self.automation_running:
            self.automation.request_stop()  # ends the battery's run, not just this model's estimate
        elif self.pulse_sequence_active:
            self.stop_tracking()
        elif not self.is_preparing_tracking:
            self.start_tracking()

    def start_tracking(self):
        if self.is_closing or self.export_in_progress or self.pulse_sequence_active:
            return
        if self.mmwave_capture.is_running:
            self.update_status("Status: Previous radar session is still stopping. Try again shortly.", "● WARNING")
            return
        try:
            pulse_count = int(self.pulse_count_text.get())
            if pulse_count < 1:
                raise ValueError
        except (TypeError, ValueError):
            messagebox.showwarning(
                "Invalid Capture Settings",
                "Chirp count must be a whole number above zero.",
            )
            return

        position_based = self.position_mode_text.get() == "position-based"
        position_count = 1
        if position_based:
            try:
                position_count = int(self.position_count_text.get())
                if position_count < 1:
                    raise ValueError
            except (TypeError, ValueError):
                messagebox.showwarning(
                    "Invalid Capture Settings",
                    "Battery positions must be a whole number above zero.",
                    parent=self.root,
                )
                return
            if position_count > pulse_count:
                messagebox.showwarning(
                    "Too Many Positions",
                    "The position count cannot be greater than the chirp count.",
                    parent=self.root,
                )
                return
            if pulse_count % position_count:
                messagebox.showwarning(
                    "Chirps Must Divide Evenly",
                    "The chirp count must divide evenly across positions. For example, 200 chirps and 4 positions records 50 chirps per position.",
                    parent=self.root,
                )
                return

        if self.inference_mode:
            if self.selected_model is None:
                messagebox.showwarning("No model", "Choose a model before starting an estimate.", parent=self.root)
                return
            if self.inference.is_loading:
                messagebox.showinfo("Model loading", "The model is still loading. Try again in a moment.", parent=self.root)
                return
            if not self.inference.is_ready:
                messagebox.showwarning("Model not loaded", "The selected model could not be loaded. Choose another model.", parent=self.root)
                return

        if self.capture_attempted:
            try:
                self.prepare_capture_session()
            except OSError as error:
                messagebox.showerror("Capture folder", f"Cannot create a new capture folder: {error}", parent=self.root)
                return
        self.capture_attempted = True
        if self.inference_mode:
            try:
                self.inference.start_session(self.captures_dir)
            except (OSError, RuntimeError) as error:
                messagebox.showerror("Inference", f"Could not start the estimate: {error}", parent=self.root)
                return
            self.match_log = self.new_match_log(pulse_count)
            self.record_timer_label.configure(text=format_battery_level("…"))
        self.refresh_info_panel()
        self.tracking_start_token += 1
        self.requested_pulse_count = pulse_count
        self.requested_position_count = position_count
        self.pulses_per_position = pulse_count // position_count
        self.current_position_number = 1
        self.current_pulse_number = 0
        self.pulse_recordings = []
        self.voice_recording_count = 0
        self.position_segments = []
        self.thermal_frame_records = []
        capture_identifier = datetime.now().astimezone().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        self.thermal_frames_staging_directory = (
            Path(self.captures_dir)
            / f".Thermal_Frames_{capture_identifier}"
        )
        self.pulse_sequence_started_at = None
        self.thermal_segment_started_at = None
        self.thermal_recording_position = None
        self.export_started = False
        self.inference_notice = None
        self.inference_result_shown = False
        self.pulse_sequence_active = True
        self.is_preparing_tracking = True
        self.awaiting_radar_ready = True

        self.mmwave_capture = self.new_mmwave_capture()
        try:
            self.start_thermal_feed()
            self.mmwave_capture.start()
        except (OSError, RuntimeError) as error:
            self.abort_capture(f"Sensors could not start: {error}")
            return
        self.set_capture_options_state(False)
        self.set_thermal_controls_state("disabled")
        self.track_button.configure(
            text="Stop Estimate" if self.inference_mode else "Stop Tracking",
            style="Stop.TButton",
            state="normal",
        )
        self.mmwave_label.config(
            image="",
            text="Connecting to IWR6843AOP radar...",
        )
        self.mmwave_label.image = None
        self.update_status(
            "Status: Connecting and configuring mmWave radar...",
            "● STARTING",
        )

    def get_pulse_command(self):
        pulse_folder = os.path.join(self.base_dir, "Pulse Generation")
        pulse_script = os.path.join(pulse_folder, "pulse_protocol_generator.py")
        if not os.path.exists(pulse_script):
            return None, None
        command = [
            sys.executable,
            pulse_script,
            "--mode",
            "generate-play-record",
            "--count",
            str(self.pulses_per_position),
            "--record-output-template",
            os.path.abspath(self.get_pulse_recording_template()),
            "--wait-for-start",
        ]
        if self.audio.microphone_device_id is not None:
            command.extend(["--input-device", str(self.audio.microphone_device_id)])
        if self.audio.speaker_device_id is not None:
            command.extend(["--output-device", str(self.audio.speaker_device_id)])
        return command, pulse_folder

    def get_pulse_recording_template(self):
        timestamp = (
            self.current_recording_timestamp
            or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        )
        return os.path.join(
            self.voices_dir,
            f"CoBas_V1_PulseVoice_{timestamp}_"
            f"Position_{self.current_position_number}_{{pulse:03d}}.wav",
        )

    def start_pulse_sequence(self, start_token):
        if start_token != self.tracking_start_token or not self.pulse_sequence_active:
            return
        position_number = self.current_position_number
        pulse_count = self.pulses_per_position
        global_offset = (position_number - 1) * pulse_count
        self.current_recording_timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        # Snapshot the command before a worker starts, so retries cannot change its paths.
        command, pulse_folder = self.get_pulse_command()
        if command is None:
            self.abort_capture("Pulse generator was not found")
            return

        def worker():
            process = None
            completed = set()
            ready_received = False
            audio_error = None
            start_result = {"started": False}
            start_result_event = threading.Event()

            def publish(callback, *args):
                self.post_ui(callback, *args, token=start_token)

            def start_recording():
                try:
                    start_result["started"] = self.handle_sequence_ready(start_token, position_number)
                finally:
                    start_result_event.set()

            try:
                process = subprocess.Popen(command, cwd=pulse_folder, stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                with self.pulse_process_lock:
                    if start_token != self.tracking_start_token or self.is_closing:
                        return
                    self.pulse_process = process
                for output_line in process.stdout:
                    if start_token != self.tracking_start_token or self.is_closing:
                        return
                    line = output_line.strip()
                    if line:
                        print(f"[CHIRP SEQUENCE] {line}")
                    if line.startswith("AUDIO_ERROR "):
                        audio_error = line[len("AUDIO_ERROR "):]
                    if line.startswith("SEQUENCE_READY"):
                        if ready_received:
                            raise RuntimeError("Pulse generator reported readiness twice")
                        ready_received = True
                        publish(start_recording)
                        while not start_result_event.wait(timeout=0.1):
                            if start_token != self.tracking_start_token or self.is_closing:
                                return
                        if not start_result["started"]:
                            return
                        process.stdin.write("START\n")
                        process.stdin.flush()
                    elif line.startswith("PLAYBACK_STARTED"):
                        parts = line.split(maxsplit=2)
                        if len(parts) != 3:
                            continue
                        position_pulse, started_at = int(parts[1]), float(parts[2])
                        publish(self.handle_pulse_started, start_token, position_number,
                                position_pulse, global_offset + position_pulse, started_at)
                    elif line.startswith("PULSE_FINISHED"):
                        parts = line.split(maxsplit=2)
                        if len(parts) != 3:
                            continue
                        position_pulse, path = int(parts[1]), parts[2]
                        if position_pulse in completed:
                            continue
                        if not 1 <= position_pulse <= pulse_count or not os.path.isfile(path):
                            raise RuntimeError("Pulse generator reported an invalid recording")
                        completed.add(position_pulse)
                        publish(self.register_pulse_recording, start_token, position_number,
                                position_pulse, global_offset + position_pulse, path)
                return_code = process.wait()
                if return_code or not ready_received or len(completed) != pulse_count:
                    publish(self.abort_capture, audio_error or "Chirp playback or microphone recording failed")
                else:
                    publish(self.handle_position_finished, start_token, position_number)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                publish(self.abort_capture, f"Pulse sequence failed: {error}")
            finally:
                if process is not None:
                    if process.poll() is None:
                        try:
                            process.terminate()
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        except ProcessLookupError:
                            pass
                    for pipe in (process.stdin, process.stdout):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass
                    with self.pulse_process_lock:
                        if self.pulse_process is process:
                            self.pulse_process = None

        threading.Thread(target=worker, daemon=True).start()

    def register_pulse_recording(self, start_token, position, position_pulse, global_pulse, path):
        if start_token != self.tracking_start_token or not self.pulse_sequence_active:
            return
        self.pulse_recordings.append({"path": path, "pulse_number": global_pulse,
                                      "position": position, "position_pulse_number": position_pulse})
        self.handle_pulse_completed(start_token, position, position_pulse, global_pulse)

    def handle_sequence_ready(self, start_token, position_number):
        if (
            start_token != self.tracking_start_token
            or position_number != self.current_position_number
            or not self.mmwave_capture.is_ready
        ):
            return False
        timestamp = self.current_recording_timestamp
        thermal_path = self.thermal_camera.start_recording(timestamp=timestamp)
        if not thermal_path:
            # Say why when the camera knows (for example "MLX90642_Init failed: -3").
            reason = self.thermal_camera.error
            self.abort_capture(
                f"Thermal recording could not start: {reason}" if reason else "Thermal recording could not start"
            )
            return False
        self.thermal_recording_position = position_number
        self.thermal_segment_started_at = self.thermal_camera.record_start_time
        try:
            self.mmwave_capture.resume(position_number)
        except RuntimeError as error:
            self.thermal_camera.stop_recording()
            self.abort_capture(f"mmWave capture could not resume: {error}")
            return False
        self.is_preparing_tracking = False
        target_duration = self.pulses_per_position * PULSE_DURATION_SECONDS
        self.update_status(
            f"Status: Position {position_number}/{self.requested_position_count}; "
            f"recording {target_duration:g} seconds",
            "● REC",
        )
        return True

    def handle_pulse_started(
        self,
        start_token,
        position_number,
        position_pulse_number,
        global_pulse_number,
        playback_started_at=None,
    ):
        if start_token != self.tracking_start_token:
            return
        if position_pulse_number == 1 and playback_started_at is not None:
            self.pulse_sequence_started_at = playback_started_at
        self.current_pulse_number = global_pulse_number
        self.update_status(
            f"Status: Position {position_number}/{self.requested_position_count}, "
            f"chirp {position_pulse_number}/{self.pulses_per_position}",
            "● REC",
        )

    def handle_pulse_completed(
        self,
        start_token,
        position_number,
        position_pulse_number,
        global_pulse_number,
    ):
        if start_token != self.tracking_start_token:
            return
        try:
            self.capture_chirp_sensor_frames(
                position_number,
                position_pulse_number,
                global_pulse_number,
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.abort_capture(
                f"Sensor frames could not be saved for chirp "
                f"{global_pulse_number}: {error}"
            )
            return
        if self.inference_mode:
            thermal_record = self.thermal_frame_records[-1]
            self.inference.enqueue(ChirpJob(
                token=start_token,
                position=position_number,
                index=position_pulse_number,
                global_index=global_pulse_number,
                thermal_path=str(thermal_record["path"]),
                thermal_fallback_path=os.path.join(self.thermal_frames_dir, os.path.basename(str(thermal_record["path"]))),
                voice_path=str(self.pulse_recordings[-1]["path"]),
                mmwave_path=os.path.join(self.mmwave_frames_dir, f"frame_{global_pulse_number:06d}.jpg"),
            ))
            self.record_timer_label.config(
                text=f"Chirp {global_pulse_number}/{self.requested_pulse_count} captured • estimating…"
            )
            return
        self.record_timer_label.config(
            text=(
                f"Position {position_number}/{self.requested_position_count} • "
                f"Chirps {global_pulse_number}/{self.requested_pulse_count}"
            )
        )

    def capture_chirp_sensor_frames(
        self,
        position_number,
        position_pulse_number,
        global_pulse_number,
    ):
        """Save one thermal image and request one mmWave image per chirp."""
        if self.thermal_frames_staging_directory is None:
            raise RuntimeError("Thermal chirp-frame output was not initialized")

        thermal_path = self.thermal_frames_staging_directory / (
            f"{self.thermal_frame_prefix}"
            f"Position_{position_number}_{position_pulse_number:03d}.png"
        )
        saved_path = self.thermal_camera.save_latest_frame(thermal_path)
        try:
            self.mmwave_capture.request_chirp_frame(global_pulse_number)
        except (RuntimeError, ValueError):
            Path(saved_path).unlink(missing_ok=True)
            raise

        self.thermal_frame_records.append(
            {
                "path": saved_path,
                "pulse_number": global_pulse_number,
                "position": position_number,
                "position_pulse_number": position_pulse_number,
            }
        )

    def finalize_position_segment(self, position_number):
        existing = next(
            (
                item
                for item in self.position_segments
                if item["position"] == position_number
            ),
            None,
        )
        if existing is not None:
            return existing

        position_recordings = [
            item
            for item in self.pulse_recordings
            if item.get("position") == position_number
        ]
        thermal_frame_records = sorted(
            (
                item
                for item in self.thermal_frame_records
                if item.get("position") == position_number
            ),
            key=lambda item: item["pulse_number"],
        )
        expected_pulse_numbers = [
            item["pulse_number"]
            for item in sorted(
                position_recordings,
                key=lambda item: item["pulse_number"],
            )
        ]
        thermal_pulse_numbers = [
            item["pulse_number"] for item in thermal_frame_records
        ]
        mmwave_frames_complete = not expected_pulse_numbers
        if expected_pulse_numbers:
            mmwave_frames_complete = self.mmwave_capture.wait_for_frame_count(
                expected_pulse_numbers[-1],
                timeout=SENSOR_FRAME_CAPTURE_TIMEOUT_SECONDS,
            )

        self.mmwave_capture.pause()
        target_duration = len(position_recordings) * PULSE_DURATION_SECONDS
        thermal_path = None
        if self.thermal_camera.is_recording:
            thermal_path = self.thermal_camera.stop_recording()
        # The camera keeps the paths of its last recording. They are this
        # position's only if this position started that recording; otherwise
        # they belong to a finished position or an earlier capture.
        owns_thermal_outputs = self.thermal_recording_position == position_number
        self.thermal_recording_position = None

        if (
            not position_recordings
            or not thermal_path
            or not mmwave_frames_complete
            or thermal_pulse_numbers != expected_pulse_numbers
        ):
            if owns_thermal_outputs:
                self.remove_thermal_temporary_outputs()
            if not self.inference_mode:
                self.forget_rejected_position(position_number)
            return None

        start_offset = 0.0
        if self.pulse_sequence_started_at and self.thermal_segment_started_at:
            start_offset = max(
                0.0,
                self.pulse_sequence_started_at - self.thermal_segment_started_at,
            )
        if not self.inference_mode:
            # Inference discards the video afterwards, so skip the ffmpeg alignment.
            thermal_path = self.sync_video_duration(
                thermal_path,
                target_duration,
                start_offset,
            )
        segment = {
            "position": position_number,
            "pulse_recordings": list(position_recordings),
            "expected_image_count": (
                len(position_recordings) * DATASET_FRAMES_PER_PULSE
            ),
            "thermal_frame_records": thermal_frame_records,
            "thermal_video_path": thermal_path,
            "scale_video_path": self.thermal_camera.scale_video_path,
            "temperature_log_path": self.thermal_camera.temperature_log_path,
            "temperature_average_path": (self.thermal_camera.temperature_average_path),
        }
        self.position_segments.append(segment)
        return segment

    def forget_rejected_position(self, position_number):
        """Drop a failed position's chirps so the finished positions can still be saved.

        Its staged thermal frames go now (the export insists the staging folder
        matches the kept chirps); its voice recordings and radar frames are
        removed by the export, which is the only place they would be unpaired.
        """
        self.pulse_recordings = [
            item for item in self.pulse_recordings if item.get("position") != position_number
        ]
        kept_records = []
        for item in self.thermal_frame_records:
            if item.get("position") == position_number:
                Path(item["path"]).unlink(missing_ok=True)
            else:
                kept_records.append(item)
        self.thermal_frame_records = kept_records

    def handle_position_finished(self, start_token, position_number):
        if start_token != self.tracking_start_token:
            return
        self.is_preparing_tracking = True
        self.update_status(
            f"Status: Finalizing Position {position_number}...",
            "● WARNING",
        )
        segment = self.finalize_position_segment(position_number)
        if segment is None:
            self.abort_capture(
                f"Position {position_number} did not produce complete data"
            )
            return
        if position_number >= self.requested_position_count:
            self.finish_capture(
                f"Completed {len(self.pulse_recordings)} chirps across "
                f"{len(self.position_segments)} positions"
            )
            return

        next_position = position_number + 1
        should_continue = messagebox.askokcancel(
            "Change Battery Position",
            f"Position {position_number} is complete.\n\n"
            f"Move the battery to Position {next_position}, then tap OK.\n\n"
            "Capture is paused and repositioning time is excluded.",
            parent=self.root,
        )
        if not should_continue:
            self.finish_capture(
                f"Stopped after Position {position_number}; captured "
                f"{len(self.pulse_recordings)} chirps"
            )
            return
        self.current_position_number = next_position
        self.pulse_sequence_started_at = None
        self.thermal_segment_started_at = None
        self.update_status(
            f"Status: Preparing Position {next_position}...",
            "● STARTING",
        )
        self.start_pulse_sequence(start_token)

    def abort_capture(self, message):
        if not self.pulse_sequence_active:
            return
        print(f"[WARNING] {message}")
        self.tracking_start_token += 1
        self.stop_pulse_process()
        self.finalize_position_segment(self.current_position_number)
        self.finish_capture(message, warning=True)

    def finish_capture(self, message, warning=False):
        self.tracking_start_token += 1
        self.is_preparing_tracking = False
        self.awaiting_radar_ready = False
        self.pulse_sequence_active = False
        self.mmwave_capture.pause()
        self.mmwave_capture.stop()
        self.cancel_thermal_preview_loop()
        self.thermal_camera.stop_camera()
        self.track_button.configure(
            text=self.start_button_text(),
            style="Start.TButton",
            state="normal",
        )
        self.set_capture_options_state(True)
        self.set_thermal_controls_state("normal")
        if self.inference_mode:
            if warning and self.inference_notice is None:
                self.inference_notice = message
            self.update_status(
                f"Status: {message}; finishing the estimate",
                "● WARNING" if warning else "● IDLE",
            )
            if not self.export_started:
                self.export_started = True
                self.export_in_progress = True
                self.track_button.configure(text="Finishing…", state="disabled")
                threading.Thread(target=self.discard_inference_capture, daemon=True).start()
            return
        self.update_status(
            f"Status: {message}; generating battery outputs"
            if self.position_segments else f"Status: {message}; nothing was saved",
            "● WARNING" if warning else "● IDLE",
        )
        if self.position_segments and not self.export_started:
            self.export_started = True
            self.export_in_progress = True
            self.track_button.configure(text="Saving…", state="disabled")
            threading.Thread(
                target=self.export_battery_capture,
                daemon=True,
            ).start()
        elif not self.position_segments:
            self.remove_thermal_frame_staging_directory()

    def stop_tracking(self):
        self.tracking_start_token += 1
        self.stop_pulse_process()
        self.finalize_position_segment(self.current_position_number)
        self.finish_capture(
            f"Stopped after {len(self.pulse_recordings)} completed chirps",
            warning=True,
        )

    def stop_pulse_process(self):
        with self.pulse_process_lock:
            process = self.pulse_process
        if process is None or process.poll() is not None:
            return
        try:
            process.terminate()
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"[WARNING] Could not stop chirp process: {error}")
        finally:
            with self.pulse_process_lock:
                if self.pulse_process is process:
                    self.pulse_process = None

    def sync_video_duration(self, video_path, duration_seconds, start_offset=0.0):
        if not video_path or not os.path.exists(video_path) or duration_seconds <= 0:
            return video_path
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            print("[WARNING] ffmpeg is unavailable; thermal duration was not aligned")
            return video_path
        base, extension = os.path.splitext(video_path)
        temporary_path = f"{base}_aligned{extension}"
        duration = f"{duration_seconds:.3f}"
        start = f"{max(0.0, start_offset):.6f}"
        command = [
            ffmpeg,
            "-y",
            "-i",
            video_path,
            "-vf",
            (
                f"trim=start={start},setpts=PTS-STARTPTS,"
                f"tpad=stop_mode=clone:stop_duration={duration},"
                f"trim=duration={duration},setpts=PTS-STARTPTS"
            ),
            "-t",
            duration,
            "-an",
            # The radar is still running here; see CpuLimits for why not all cores.
            "-threads",
            str(CpuLimits.MAX_NUMERIC_THREADS),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            temporary_path,
        ]
        try:
            subprocess.run(
                command,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.replace(temporary_path, video_path)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"[WARNING] Could not align thermal video: {error}")
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
        return video_path

    def export_battery_capture(self):
        try:
            self.mmwave_capture.stop(wait=True, timeout=20.0)
            if self.mmwave_capture.is_running:
                raise RuntimeError("Radar is still saving; capture files have been preserved")
            self.voice_recording_count = len(
                self.validate_chirp_voice_recordings()
            )
            if self.mmwave_capture.frame_count < self.voice_recording_count:
                raise RuntimeError(
                    f"Expected {self.voice_recording_count} mmWave frames, "
                    f"but saved {self.mmwave_capture.frame_count}"
                )
            self.remove_unpaired_chirp_files(self.voice_recording_count)
            self.finalize_thermal_frames(self.voice_recording_count)

            thermal_video = os.path.join(
                self.thermal_references_dir,
                "Thermal_Video.mp4",
            )
            self.concatenate_thermal_videos(self.position_segments, thermal_video)
            self.combine_thermal_text_outputs(
                "temperature_log_path",
                os.path.join(
                    self.thermal_references_dir,
                    "Thermal_Temperature_Log.txt",
                ),
            )
            self.combine_thermal_text_outputs(
                "temperature_average_path",
                os.path.join(
                    self.thermal_references_dir,
                    "Thermal_Temperature_Averages.txt",
                ),
            )
            self.clean_position_temporary_outputs()
            self.post_ui(self.handle_export_finished)
        except Exception as error:  # Worker boundary: always unlock and report failed exports.
            print(f"[ERROR] Battery output generation failed: {error}")
            self.post_ui(self.handle_export_failed, str(error))

    def remove_unpaired_chirp_files(self, kept_chirp_count):
        """Keep only files that belong to a saved chirp.

        A stopped chirp leaves a partial voice recording, and a position that
        failed leaves recordings and radar frames numbered after the last saved
        chirp. Neither has matching files in the other two folders.
        """
        kept_recordings = {os.path.abspath(item["path"]) for item in self.pulse_recordings}
        for path in Path(self.voices_dir).glob("*.wav"):
            if os.path.abspath(path) not in kept_recordings:
                path.unlink(missing_ok=True)
        for path in Path(self.mmwave_frames_dir).glob("frame_*.jpg"):
            number = path.stem.rpartition("_")[2]
            if number.isdigit() and int(number) > kept_chirp_count:
                path.unlink(missing_ok=True)

    def handle_export_failed(self, error):
        self.export_in_progress = False
        self.track_button.configure(text=self.start_button_text(), style="Start.TButton", state="normal")
        self.update_status(f"Status: Saving failed: {error}. Files retained in {self.captures_dir}", "● ERROR")

    def finalize_thermal_frames(self, expected_count):
        """Publish the chirp-aligned thermal images after validating the set."""
        records = sorted(
            self.thermal_frame_records,
            key=lambda item: item["pulse_number"],
        )
        pulse_numbers = [item["pulse_number"] for item in records]
        if pulse_numbers != list(range(1, expected_count + 1)):
            raise RuntimeError(
                "Thermal frames are not a complete chirp-by-chirp sequence: "
                f"expected chirps 1-{expected_count}, received {pulse_numbers}"
            )

        staging_directory = self.thermal_frames_staging_directory
        if staging_directory is None or not staging_directory.is_dir():
            raise RuntimeError("Thermal chirp-frame staging directory is missing")

        recorded_paths = [Path(item["path"]) for item in records]
        if len(set(recorded_paths)) != expected_count:
            raise RuntimeError("Each chirp must have one unique thermal frame")
        if any(not path.is_file() for path in recorded_paths):
            raise RuntimeError("One or more thermal chirp frames are missing")

        staged_paths = sorted(staging_directory.glob("*.png"))
        if len(staged_paths) != expected_count or set(staged_paths) != set(
            recorded_paths
        ):
            raise RuntimeError(
                f"Expected {expected_count} thermal frames, "
                f"but found {len(staged_paths)}"
            )

        output_directory = Path(self.thermal_frames_dir)
        if output_directory.is_dir():
            if any(output_directory.iterdir()):
                raise RuntimeError(f"Thermal frame output already contains data: {output_directory}")
            output_directory.rmdir()
        elif output_directory.exists():
            raise RuntimeError(
                f"Thermal frame output is not a directory: {output_directory}"
            )
        staging_directory.replace(output_directory)

    def remove_thermal_frame_staging_directory(self):
        staging_directory = self.thermal_frames_staging_directory
        if staging_directory is not None and staging_directory.is_dir():
            shutil.rmtree(staging_directory)

    @staticmethod
    def concatenate_thermal_videos(segments, output_path):
        inputs = [
            item["thermal_video_path"]
            for item in sorted(segments, key=lambda value: value["position"])
            if os.path.exists(item["thermal_video_path"])
        ]
        if not inputs or len(inputs) != len(segments):
            raise RuntimeError("One or more thermal video segments are missing")
        if len(inputs) == 1:
            os.replace(inputs[0], output_path)
            return
        command = ["ffmpeg", "-y"]
        for input_path in inputs:
            command.extend(["-i", input_path])
        streams = "".join(f"[{index}:v:0]" for index in range(len(inputs)))
        command.extend(
            [
                "-filter_complex",
                f"{streams}concat=n={len(inputs)}:v=1:a=0[thermal]",
                "-map",
                "[thermal]",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                output_path,
            ]
        )
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for input_path in inputs:
            os.remove(input_path)

    def validate_chirp_voice_recordings(self):
        """Require one complete, unique WAV file for every finished chirp."""
        recordings = sorted(
            self.pulse_recordings,
            key=lambda value: value["pulse_number"],
        )
        if not recordings:
            raise RuntimeError("No completed voice recordings were available")

        pulse_numbers = [item["pulse_number"] for item in recordings]
        expected_numbers = list(range(1, len(recordings) + 1))
        if pulse_numbers != expected_numbers:
            raise RuntimeError(
                "Voice recordings are not a complete chirp-by-chirp sequence: "
                f"expected chirps 1-{len(recordings)}, received {pulse_numbers}"
            )

        recording_paths = [
            os.path.abspath(item["path"])
            for item in recordings
        ]
        if len(set(recording_paths)) != len(recording_paths):
            raise RuntimeError(
                "Each chirp must have its own unique voice recording file"
            )

        expected_format = None
        for recording in recordings:
            recording_path = os.path.abspath(recording["path"])
            if not os.path.isfile(recording_path):
                raise RuntimeError(
                    f"Voice recording is missing for chirp "
                    f"{recording['pulse_number']}: {recording_path}"
                )
            with wave.open(recording_path, "rb") as input_wav:
                current_format = (
                    input_wav.getnchannels(),
                    input_wav.getsampwidth(),
                    input_wav.getframerate(),
                )
                expected_frames = round(48_000 * PULSE_DURATION_SECONDS)
                if current_format != (1, 2, 48_000) or input_wav.getnframes() != expected_frames:
                    raise RuntimeError(f"Chirp {recording['pulse_number']} must contain exactly two seconds of 48 kHz mono 16-bit audio: {recording_path}")
                if len(input_wav.readframes(expected_frames)) != expected_frames * 2:
                    raise RuntimeError(f"Chirp {recording['pulse_number']} audio data is truncated: {recording_path}")
                if expected_format is None:
                    expected_format = current_format
                elif current_format != expected_format:
                    raise RuntimeError(
                        f"Incompatible chirp recording: {recording_path}"
                    )

        return recording_paths

    def combine_thermal_text_outputs(self, key, output_path):
        sources = [
            (item["position"], item.get(key))
            for item in sorted(
                self.position_segments,
                key=lambda value: value["position"],
            )
            if item.get(key) and os.path.exists(item[key])
        ]
        if not sources:
            return
        temporary_path = f"{output_path}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as output_file:
            for index, (position, source_path) in enumerate(sources):
                if index:
                    output_file.write("\n")
                output_file.write(f"===== Position {position} =====\n")
                with open(source_path, encoding="utf-8") as source_file:
                    output_file.write(source_file.read().rstrip())
                output_file.write("\n")
        os.replace(temporary_path, output_path)
        for _, source_path in sources:
            os.remove(source_path)

    def remove_thermal_temporary_outputs(self):
        for path in (
            self.thermal_camera.temp_video_path,
            self.thermal_camera.final_video_path,
            self.thermal_camera.scale_video_path,
            self.thermal_camera.temperature_log_path,
            self.thermal_camera.temperature_average_path,
        ):
            if path and os.path.exists(path):
                os.remove(path)

    def clean_position_temporary_outputs(self):
        final_video = os.path.join(
            self.thermal_references_dir,
            "Thermal_Video.mp4",
        )
        protected = {os.path.abspath(final_video)}
        for segment in self.position_segments:
            for key in (
                "thermal_video_path",
                "scale_video_path",
                "temperature_log_path",
                "temperature_average_path",
            ):
                path = segment.get(key)
                if (
                    path
                    and os.path.abspath(path) not in protected
                    and os.path.exists(path)
                ):
                    os.remove(path)

    def handle_export_finished(self):
        self.export_in_progress = False
        self.track_button.configure(text="Start Tracking", style="Start.TButton", state="normal")
        self.mmwave_label.config(
            image="",
            text="Battery capture saved.\n\nTap 'Start Tracking' to record again.",
        )
        self.mmwave_label.image = None
        self.thermal_video_label.config(
            image="",
            text="Thermal capture saved.\n\nTap 'Start Tracking' to record again.",
        )
        self.thermal_video_label.image = None
        self.update_status(
            f"Status: Battery outputs saved in {self.captures_dir}",
            "● IDLE",
        )
        self.prompt_for_another_dataset()

    def prompt_for_another_dataset(self):
        """Relaunch for another battery or close after a completed export."""
        collect_another = messagebox.askyesno(
            "Battery Dataset Complete",
            "Would you like to collect another battery dataset?\n\n"
            f"The completed dataset was saved in:\n{self.captures_dir}",
            parent=self.root,
        )
        if collect_another:
            self.restart_application()
        else:
            self.on_close()

    def change_display_rotation(self, rotation):
        """Turn the touch panel, then relaunch so the layout fits the new shape (touch follows the output)."""
        if self.pulse_sequence_active or self.export_in_progress or self.is_closing or self.automation_running:
            messagebox.showwarning("Capture active", "Stop tracking before turning the screen.", parent=self.root)
            return
        save_rotation(rotation)
        self.display_rotation = rotation
        if not (self.touch_display and can_rotate()):
            return
        try:
            display = rotate_touch_display(self.touch_display, rotation)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            messagebox.showerror("Screen", f"The panel could not be turned: {error}", parent=self.root)
            return
        if (display["width"], display["height"]) == (WINDOW["width"], WINDOW["height"]):
            self.touch_display = display  # upside down keeps the layout; only the place may differ
            self.follow_touch_display(display)
            return
        self.restart_application(keep_mode=True)

    def restart_application(self, keep_mode=False):
        """Close all current resources and replace this process with a fresh app.

        With keep_mode the relaunch asks neither the mode nor the battery
        percentage again: the operator only turned the panel.
        """
        script_path = os.path.abspath(__file__)
        command_arguments = [
            sys.executable,
            script_path,
            *sys.argv[1:],
        ]
        state = self.capture_settings()
        if keep_mode:
            state.update(app_mode=self.app_mode, battery_percentage=self.battery_percentage,
                         ground_truth=self.ground_truth)
            if self.selected_model is not None:
                state["model"] = str(self.selected_model.path)
        os.environ[RESTART_SETTINGS_VARIABLE] = json.dumps(state)
        self.on_close()
        os.execv(sys.executable, command_arguments)

    def on_close(self):
        if self.is_closing or self.export_in_progress:
            return
        self.is_closing = True
        if self.automation is not None:
            self.automation.close()  # a running battery keeps what it has so far
        for after_id in (self.mmwave_poll_after_id, self.display_check_after_id):
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except tk.TclError:
                    pass
        self.cancel_thermal_preview_loop()
        self.tracking_start_token += 1
        self.stop_pulse_process()
        if self.inference is not None:
            self.inference.stop()
        if self.mmwave_capture.is_running:
            self.mmwave_capture.pause()
            self.mmwave_capture.stop(wait=True)
        if self.thermal_camera.is_recording:
            self.thermal_camera.stop_recording()
        self.thermal_camera.stop_camera()
        if self.inference_mode:
            self.remove_capture_directory()
        else:
            self.remove_empty_capture_session()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk(className=APP_WM_CLASS)
    app = CoBasV1App(root)
    root.protocol("WM_DELETE_WINDOW", app.request_close)
    root.mainloop()
