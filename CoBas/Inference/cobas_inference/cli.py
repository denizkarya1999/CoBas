"""Command line for the CoBas inference package.

    python -m cobas_inference inspect   MODEL.pth
    python -m cobas_inference predict   --model MODEL.pth --mmwave f.jpg --thermal f.png --voice f.wav
    python -m cobas_inference replay    --model MODEL.pth SESSION_OR_DATASET_DIR [--csv out.csv] [--as-files]
    python -m cobas_inference bench     --model MODEL.pth
    python -m cobas_inference build-latest-dataset SOURCE_DATASET_DIR OUT_DIR [--per-class 10]
    python -m cobas_inference check-latest-dataset LATEST_DATASET_DIR
    python -m cobas_inference thermal-reference FRAMES_DIR --model MODEL.pth [--session 4]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from . import preprocess, thermal
from .model import checkpoint_metadata, head_from_checkpoint, load_checkpoint, load_model, parameter_count
from .predictor import Predictor, level_number
from .session import discover_session, find_sessions, label_from_path
from .specs import BATTERY_CROP, MMWAVE, THERMAL, VOICE, resolve_spec


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="PyTorch checkpoint (.pth or .pt)")
    parser.add_argument(
        "--weights", type=float, nargs="+", default=None,
        help="override fusion weights, in the model's modality order (e.g. --weights 1 1 2)",
    )
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for inference")


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.model)
    checkpoint = load_checkpoint(path)
    metadata = checkpoint_metadata(checkpoint)
    state = checkpoint["model_state_dict"]
    print(f"checkpoint: {path}")
    print(f"tensors: {len(state)}; fc.weight: {tuple(state['fc.weight'].shape)}")
    head = head_from_checkpoint(checkpoint)
    print(f"task: {head.task}; levels: {', '.join(head.level_names)}")
    if head.is_regression:
        print(f"output x {head.percent_scale:g} = percent, clipped to {head.clip_range[0]:g}-{head.clip_range[1]:g}")
    print("metadata:")
    print(json.dumps(_json_safe(metadata), indent=2))
    print("resolved spec:")
    spec = resolve_spec(path, metadata, weights_override=args.weights)
    print(spec.describe())
    if spec.tensor_pipeline == BATTERY_CROP:
        reference = thermal.reference_path(path)
        own = thermal.reference_from_checkpoint(metadata, spec.thermal_crop)
        if own is not None:
            print(f"thermal reference: {own.describe()}")
        elif reference.is_file():
            print(f"session average: {thermal.SessionAverage.load(reference).describe()}, in {reference.name}")
        else:
            print(f"session average: {reference.name} is missing; the model cannot run without it")
    return 0


def cmd_thermal_reference(args: argparse.Namespace) -> int:
    """Average the battery crops of a session's thermal frames and store them beside a model."""
    model_path = Path(args.model)
    metadata = checkpoint_metadata(load_checkpoint(model_path))
    spec = resolve_spec(model_path, metadata)
    if spec.tensor_pipeline != BATTERY_CROP:
        print(f"{model_path.name} does not compare its input with a session average.", file=sys.stderr)
        return 2
    if thermal.reference_from_checkpoint(metadata, spec.thermal_crop) is not None:
        print(f"{model_path.name} carries its own reference; a file beside it would not be read.", file=sys.stderr)
        return 2
    frames = thermal.session_frames(args.frames, args.session)
    if not frames:
        print("No thermal PNG frame found there.", file=sys.stderr)
        return 2
    source = args.source or (Path(args.frames).name if args.session is None else f"session {args.session} of {Path(args.frames).name}")
    average = thermal.SessionAverage.from_frames(frames, spec.thermal_crop, source)
    target = average.save(args.out or thermal.reference_path(model_path), spec.thermal_crop)
    print(f"{average.describe()}: {average.celsius.min():+.3f} to {average.celsius.max():+.3f} °C above the surface")
    print(f"written to {target}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    predictor = Predictor.from_model(args.model, weights_override=args.weights, threads=args.threads)
    paths = {}
    if args.mmwave:
        paths[MMWAVE] = Path(args.mmwave)
    if args.thermal:
        paths[THERMAL] = Path(args.thermal)
    if args.voice:
        paths[VOICE] = Path(args.voice)
    missing = [m for m in predictor.requires() if m not in paths]
    if missing:
        print(f"error: model {predictor.spec.family} needs --{' --'.join(missing)}", file=sys.stderr)
        return 2
    if args.save_fused:
        Image.fromarray(predictor.fused_image(paths)).save(args.save_fused)
        print(f"fused image saved to {args.save_fused}")
    prediction = predictor.predict_paths(paths)
    if args.json:
        print(json.dumps(prediction.as_dict(), indent=2))
    else:
        print(f"model:      {predictor.spec.family}, {predictor.task} ({predictor.runner.name})")
        if predictor.is_regression:
            print(f"estimate:   {prediction.text}  (nearest level {prediction.label}, {prediction.elapsed_ms:.0f} ms)")
        else:
            print(f"estimate:   {prediction.label}  (confidence {prediction.confidence:.3f}, {prediction.elapsed_ms:.0f} ms)")
            print("top-3:      " + ", ".join(f"{name} {p:.3f}" for name, p in prediction.top(3)))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    predictor = Predictor.from_model(args.model, weights_override=args.weights, threads=args.threads)
    sessions = find_sessions(args.path)
    if not sessions:
        print(f"error: no capture sessions found under {args.path}", file=sys.stderr)
        return 2
    print(f"model: {predictor.spec.family}, {predictor.task} ({predictor.runner.name}); weights {predictor.spec.weights_source}")
    print(f"sessions: {len(sessions)}")
    scratch = tempfile.TemporaryDirectory(prefix="cobas-replay-") if args.as_files else None
    if scratch:
        classify = file_classifier(predictor, Path(scratch.name))
        print("input: one file per chirp, opened as Local File Inference opens it")
    else:
        classify = predictor.predict_triplet

    writer = None
    csv_file = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        # "predicted" is a level for both kinds of model; a regression model adds its number.
        columns = ["session", "true_label", "position", "index", "global_index", "predicted"]
        if predictor.is_regression:
            columns += ["estimate_percent", "elapsed_ms"]
        else:
            columns += ["confidence", "elapsed_ms"] + [f"p_{name}" for name in predictor.class_names]
        writer.writerow(columns)

    overall_total = 0
    overall_correct = 0
    overall_errors: list[float] = []  # regression: |estimate - true level| in percentage points
    confusion: dict[str, Counter] = defaultdict(Counter)
    for session in sessions:
        true_label = label_from_path(session)
        try:
            triplets = discover_session(session)
        except FileNotFoundError:
            # Aborted captures leave the folder skeleton behind with no chirp files.
            print(f"{session.parent.name}/{session.name}: skipped (no chirp files)")
            continue
        usable = select_chirps(
            [t for t in triplets if all(m in t.paths() for m in predictor.requires())],
            stride=args.stride,
            limit=args.limit,
        )
        aggregator = predictor.new_aggregator()
        true_level = level_number(true_label) if true_label is not None else None
        correct = 0
        errors = []
        elapsed = []
        for triplet in usable:
            prediction = classify(triplet)
            aggregator.add(prediction)
            elapsed.append(prediction.elapsed_ms)
            if true_label is not None and prediction.label == true_label:
                correct += 1
            if true_label is not None:
                confusion[true_label][prediction.label] += 1
            if predictor.is_regression and true_level is not None:
                errors.append(abs(prediction.percent - true_level))
            if writer:
                row = [session.name, true_label or "", triplet.position, triplet.index, triplet.global_index,
                       prediction.label]
                if predictor.is_regression:
                    row += [f"{prediction.percent:.4f}", f"{prediction.elapsed_ms:.1f}"]
                else:
                    row += [f"{prediction.confidence:.6f}", f"{prediction.elapsed_ms:.1f}"]
                    row += [f"{p:.6f}" for p in prediction.probabilities]
                writer.writerow(row)
        vote = aggregator.result()
        summary = f"{session.parent.name}/{session.name}: chirps={len(usable)}/{len(triplets)}"
        if vote is not None and predictor.is_regression:
            summary += f" mean={vote.text} (nearest {vote.label}, consistency {aggregator.consistency():.2f})"
        elif vote is not None:
            summary += f" vote={vote.label} ({vote.confidence:.3f}, consistency {aggregator.consistency():.2f})"
        if true_label is not None and usable:
            summary += f" true={true_label} acc={correct / len(usable):.3f}"
            if errors:
                summary += f" mae={np.mean(errors):.2f}"
                overall_errors += errors
            overall_total += len(usable)
            overall_correct += correct
        if elapsed:
            summary += f" {np.mean(elapsed):.0f} ms/chirp"
        print(summary)

    if scratch:
        scratch.cleanup()
    if csv_file:
        csv_file.close()
        print(f"per-chirp predictions written to {args.csv}")
    if overall_total:
        print(f"overall per-chirp accuracy: {overall_correct}/{overall_total} = {overall_correct / overall_total:.3f}")
        if overall_errors:
            print("accuracy counts a chirp whose nearest battery level is the true one, as the notebooks do")
            print(f"overall mean absolute error: {np.mean(overall_errors):.2f} percentage points")
        print("confusion (true -> predicted counts):")
        for true_label in sorted(confusion, key=_label_key):
            row = ", ".join(f"{p}:{n}" for p, n in sorted(confusion[true_label].items(), key=lambda kv: _label_key(kv[0])))
            print(f"  {true_label:>5}: {row}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    predictor = Predictor.from_model(args.model, threads=args.threads)
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    for _ in range(3):
        predictor.predict_input(x)
    times = []
    for _ in range(args.runs):
        started = time.perf_counter()
        predictor.predict_input(x)
        times.append((time.perf_counter() - started) * 1000.0)
    print(f"{predictor.runner.name}: median {np.median(times):.1f} ms, min {min(times):.1f} ms, max {max(times):.1f} ms over {args.runs} runs")
    model, _, _ = load_model(args.model)
    print(f"parameters: {parameter_count(model):,}")
    return 0


def file_classifier(predictor: Predictor, scratch: Path):
    """Classify a chirp the way Local File Inference does: from one file on disk.

    A standalone model opens the saved file itself: the thermal frame, the
    mmWave frame or the voice recording. A capture session holds no ready-made
    picture for a fusion model, so its fused image is written to a PNG first
    and that file is opened.
    """
    modalities = predictor.spec.modalities
    picture = scratch / "picture.png"

    def classify(triplet):
        paths = triplet.paths()
        if len(modalities) == 1:
            return predictor.predict_file(paths[modalities[0]])
        Image.fromarray(predictor.fused_image(paths)).save(picture)
        return predictor.predict_file(picture)

    return classify


def cmd_build_latest_dataset(args: argparse.Namespace) -> int:
    from . import latest_dataset

    try:
        rows = latest_dataset.build(args.source, args.models, args.out, per_class=args.per_class)
    except (FileExistsError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{len(rows)} files written to {args.out}")
    return 0


def cmd_check_latest_dataset(args: argparse.Namespace) -> int:
    from . import latest_dataset

    results = latest_dataset.check(args.path, args.models, lambda path: Predictor.from_model(path, threads=args.threads))
    if not results:
        print(f"error: no model folders found under {args.path}", file=sys.stderr)
        return 2
    files = sum(r["files"] for r in results)
    correct = sum(r["correct"] for r in results)
    print(f"overall: {correct}/{files} correct over {len(results)} models")
    return 0


def select_chirps(chirps: list, stride: int | None = 1, limit: int | None = None) -> list:
    """Every ``stride``-th chirp (so a short run still spans all positions), then at most ``limit``."""
    if stride and stride > 1:
        chirps = chirps[::stride]
    if limit:
        chirps = chirps[:limit]
    return chirps


def _label_key(label: str) -> int:
    try:
        return int(label.rstrip("%"))
    except ValueError:
        return 10**6


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cobas_inference", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="print checkpoint metadata and the resolved preprocessing spec")
    _add_model_args(p)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser(
        "thermal-reference",
        help="store the average battery crop of a session's thermal frames for a thermal battery-crop model",
    )
    p.add_argument("frames", help="folder with the session's thermal PNG frames, all battery levels (searched recursively)")
    p.add_argument("--model", required=True, help="the thermal checkpoint the average is for")
    p.add_argument("--session", type=int, default=None, help="only the files named 'Session_<n>_...'")
    p.add_argument("--source", default=None, help="what to call these frames in logs (default: the folder name)")
    p.add_argument("--out", default=None, help=f"where to write it (default: {thermal.REFERENCE_FILE_NAME} beside the model)")
    p.set_defaults(func=cmd_thermal_reference)

    p = sub.add_parser("predict", help="classify one chirp from explicit files")
    _add_model_args(p)
    p.add_argument("--mmwave", help="mmWave frame JPG")
    p.add_argument("--thermal", help="thermal frame PNG")
    p.add_argument("--voice", help="voice reflection WAV")
    p.add_argument("--save-fused", help="write the fused 256x256 image here")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("replay", help="run every chirp of a session or dataset folder")
    _add_model_args(p)
    p.add_argument("path", help="Session_... folder or a dataset root containing <N>_Percent_Battery/Session_...")
    p.add_argument("--stride", type=int, default=1, help="use every N-th chirp (spreads a limited run over all positions)")
    p.add_argument("--limit", type=int, default=None, help="max chirps per session (applied after --stride)")
    p.add_argument("--csv", help="write per-chirp predictions to this CSV")
    p.add_argument(
        "--as-files", action="store_true",
        help="classify one file per chirp as Local File Inference does (the saved frame or voice "
             "recording, or the fused image written to a PNG first)",
    )
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("bench", help="time the network forward pass")
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--runs", type=int, default=20)
    p.set_defaults(func=cmd_bench)

    default_models = str(Path(__file__).resolve().parents[1] / "models")
    p = sub.add_parser("build-latest-dataset", help="write a few ready-to-open files per battery level for every model")
    p.add_argument("source", help="dataset root containing <N>_Percent_Battery/Session_...")
    p.add_argument("out", help="folder to create, e.g. '.../CoBas Latest Dataset'")
    p.add_argument("--models", default=default_models, help="folder holding the checkpoints")
    p.add_argument("--per-class", type=int, default=10, help="files per battery level for each model")
    p.set_defaults(func=cmd_build_latest_dataset)

    p = sub.add_parser("check-latest-dataset", help="classify every file of the dataset with its own model")
    p.add_argument("path", help="folder written by build-latest-dataset")
    p.add_argument("--models", default=default_models, help="folder holding the checkpoints")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for inference")
    p.set_defaults(func=cmd_check_latest_dataset)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
