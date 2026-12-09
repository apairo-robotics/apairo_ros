from __future__ import annotations

import importlib.util
import inspect
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PreprocessConfig:
    cls: type
    output_key: str
    key_map: dict[str, str]  # preprocessor_input_key → extracted_channel_dir_name


def discover_preprocessors(folder: Path) -> dict[str, type]:
    """Scan a folder for FramePreprocessor / SequencePreprocessor subclasses.

    Returns a dict keyed by '<filename>.<ClassName>'.
    """
    from apairo import FramePreprocessor, SequencePreprocessor

    result: dict[str, type] = {}
    for py_file in sorted(folder.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        mod_name = f"_rosbag_preproc_{py_file.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, py_file)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            print(f"[warn] Could not import {py_file.name}: {exc}")
            continue

        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj in (FramePreprocessor, SequencePreprocessor):
                continue
            if issubclass(obj, (FramePreprocessor, SequencePreprocessor)):
                result[f"{py_file.stem}.{name}"] = obj

    return result


def run_preprocessors(
    seq_dir: Path,
    configs: list[PreprocessConfig],
    progress_cb=None,
) -> None:
    """Apply a list of preprocessors to an extracted sequence directory.

    A preprocessor's output directory is emptied of an earlier run's files
    first, and removed if the run fails. An output named like an extracted
    (raw) channel, or like another preprocessor's output of this call, is
    refused: it would overwrite that data.

    Raises:
        ValueError: An output key names an extracted channel or is used twice.
    """
    from apairo import FramePreprocessor, SequencePreprocessor
    from apairo.core.config import config_exists, read_config, register_channel

    channels_meta = read_config(seq_dir).get("channels", {}) if config_exists(seq_dir) else {}

    outputs: set[str] = set()
    for cfg in configs:
        check_output_key(cfg.output_key, channels_meta, outputs)
        outputs.add(cfg.output_key)

    for cfg in configs:
        out_dir = seq_dir / cfg.output_key
        existed = out_dir.is_dir()
        out_dir.mkdir(exist_ok=True)
        # an earlier, longer run must leave no frame: its files are set aside,
        # and come back if this run fails
        aside = seq_dir / f".{cfg.output_key}.earlier"
        shutil.rmtree(aside, ignore_errors=True)
        for old in list(out_dir.iterdir()):
            if old.is_file() and (
                old.suffix == ".npy" or old.name in ("timestamps.txt", "metadata.yaml")
            ):
                aside.mkdir(exist_ok=True)
                old.rename(aside / old.name)

        preprocessor = cfg.cls()
        timestamps_from = getattr(cfg.cls, "timestamps_from", None)
        sources = list(cfg.key_map.values())

        # Register the format written here, whatever the class declares: one
        # .npy per frame for a frame preprocessor, one stacked .npy otherwise.
        try:
            if issubclass(cfg.cls, FramePreprocessor):
                _run_frame(preprocessor, seq_dir, cfg, channels_meta, out_dir, progress_cb)
                out_loader = "npys"
            elif issubclass(cfg.cls, SequencePreprocessor):
                _run_sequence(preprocessor, seq_dir, cfg, channels_meta, out_dir)
                out_loader = "npy"
            else:
                raise TypeError(
                    f"{cfg.cls.__name__} is neither a FramePreprocessor "
                    "nor a SequencePreprocessor"
                )
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)  # no half-written channel
            if existed:
                out_dir.mkdir(exist_ok=True)
                for old in aside.glob("*") if aside.is_dir() else ():
                    old.rename(out_dir / old.name)
            shutil.rmtree(aside, ignore_errors=True)
            raise
        shutil.rmtree(aside, ignore_errors=True)

        register_channel(
            seq_dir,
            cfg.output_key,
            out_loader,
            timestamps_from=timestamps_from,
            sources=sources or None,
        )


def check_output_key(output_key: str, channels: dict, taken=()) -> None:
    """Refuse an output channel name that would overwrite other data.

    ``channels`` is the sequence's declared channels (or the names about to be
    extracted, as a collection), ``taken`` the outputs of the other
    preprocessors of the same run.

    Raises:
        ValueError: ``output_key`` names an extracted channel or another output.
    """
    entry = channels.get(output_key) if isinstance(channels, dict) else None
    extracted = (
        (entry or {}).get("kind") == "raw"
        if isinstance(channels, dict)
        else output_key in channels
    )
    if extracted:
        raise ValueError(
            f"Preprocessor output '{output_key}' is the name of an extracted "
            f"channel: it would overwrite the raw data. Choose another name "
            f"(output=<name>)."
        )
    if output_key in taken:
        raise ValueError(
            f"Two preprocessors write the channel '{output_key}'. Give one "
            f"another name (output=<name>)."
        )


# ── Internal helpers ───────────────────────────────────────────────────────────


def _ref_channel(cfg: PreprocessConfig) -> str:
    """Return the extracted channel name for the first input key."""
    first = cfg.cls.input_keys[0]
    return cfg.key_map.get(first, first)


def _load_frame(seq_dir: Path, channel: str, idx: int) -> np.ndarray:
    return np.load(seq_dir / channel / f"{idx:06d}.npy")


def _load_seq(seq_dir: Path, channel: str) -> np.ndarray:
    files = list((seq_dir / channel).glob("*.npy"))
    return np.load(files[0])


def _clock(ts_path) -> np.ndarray:
    """A channel's timestamps as a 1-D array (a one-line file included)."""
    return np.atleast_1d(np.loadtxt(ts_path)) if ts_path.exists() else np.array([])


def _require_one_clock(seq_dir, cfg, ref: str, ref_clock: np.ndarray) -> None:
    """A preprocessor with several inputs gets row ``i`` of each: that is the
    same instant only if the channels share one clock. Channels at different
    rates would be paired by position, each frame with an unrelated sample."""
    for channel in dict.fromkeys(cfg.key_map.values()):
        if channel == ref:
            continue
        clock = _clock(seq_dir / channel / "timestamps.txt")
        if len(clock) != len(ref_clock) or not np.allclose(
            clock, ref_clock, rtol=0.0, atol=1e-6
        ):
            raise ValueError(
                f"Preprocessor '{cfg.output_key}' reads '{ref}' and '{channel}', "
                f"which are not on the same clock ({len(ref_clock)} and "
                f"{len(clock)} timestamps): they cannot be paired frame by "
                f"frame. Synchronize them with apairo first "
                f"(RawDataset(seq).synchronize(...)), then run the preprocessor "
                f"on the synchronized view."
            )


def _run_frame(preprocessor, seq_dir, cfg, channels_meta, out_dir, progress_cb):
    from apairo.core.sample import Sample

    ref = _ref_channel(cfg)
    loader = channels_meta.get(ref, {}).get("loader", "npys")
    ts_path = seq_dir / ref / "timestamps.txt"
    timestamps = _clock(ts_path)
    _require_one_clock(seq_dir, cfg, ref, timestamps)

    if loader == "npys":
        n = len(list((seq_dir / ref).glob("*.npy")))
    else:
        n = len(timestamps)

    out_ts = []
    for idx in range(n):
        data = {}
        for preproc_key, channel in cfg.key_map.items():
            ch_loader = channels_meta.get(channel, {}).get("loader", "npys")
            data[preproc_key] = (
                _load_frame(seq_dir, channel, idx)
                if ch_loader == "npys"
                else _load_seq(seq_dir, channel)[idx]
            )
        ts = float(timestamps[idx]) if idx < len(timestamps) else 0.0
        result = np.asarray(preprocessor(Sample(data=data, timestamp=ts)))
        np.save(out_dir / f"{idx:06d}.npy", result)
        out_ts.append(ts)
        if progress_cb:
            progress_cb(cfg.output_key, idx + 1, n)

    np.savetxt(out_dir / "timestamps.txt", out_ts)


def _run_sequence(preprocessor, seq_dir, cfg, channels_meta, out_dir):
    from apairo.core.sample import Sample

    ref = _ref_channel(cfg)
    loader = channels_meta.get(ref, {}).get("loader", "npys")
    ts_path = seq_dir / ref / "timestamps.txt"
    timestamps = _clock(ts_path)
    _require_one_clock(seq_dir, cfg, ref, timestamps)

    n = (
        len(list((seq_dir / ref).glob("*.npy")))
        if loader == "npys"
        else len(timestamps)
    )

    def _iter():
        for idx in range(n):
            data = {}
            for preproc_key, channel in cfg.key_map.items():
                ch_loader = channels_meta.get(channel, {}).get("loader", "npys")
                data[preproc_key] = (
                    _load_frame(seq_dir, channel, idx)
                    if ch_loader == "npys"
                    else _load_seq(seq_dir, channel)[idx]
                )
            ts = float(timestamps[idx]) if idx < len(timestamps) else 0.0
            yield Sample(data=data, timestamp=ts)

    result = np.asarray(preprocessor(_iter()))
    np.save(out_dir / f"{cfg.output_key}.npy", result)
    np.savetxt(out_dir / "timestamps.txt", timestamps)
