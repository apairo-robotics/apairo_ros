"""Defects found by the review of 2026-12-23 (RR-01 to RR-22)."""
from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from apairo import FramePreprocessor, RawDataset, SequencePreprocessor
from apairo.core.config import read_config, register_channel
from rosbags.typesys import get_types_from_msg, get_typestore

import apairo_ros.extract as extract
import apairo_ros.runner as runner
from apairo_ros import BagDataset, MntExportConfig
from apairo_ros.bag import find_bags, read_bag_info
from apairo_ros.converters import convert_message, is_supported_msgtype
from apairo_ros.extract import extract_bag
from apairo_ros.preprocess import PreprocessConfig, run_preprocessors
from apairo_ros.runner import run_extraction

from conftest import (
    _FORMATS,
    _cloud_msg,
    _header,
    _imu_msg,
    _open_writer,
    _tf_message,
    IMU_COUNT,
    IMU_TOPIC,
    LIDAR_COUNT,
    LIDAR_TOPIC,
    write_tf_bag,
    write_tiny_bag,
)

S = 10**9
PC2 = "sensor_msgs/msg/PointCloud2"
IMG = "sensor_msgs/msg/Image"
IMU = "sensor_msgs/msg/Imu"
POSE = "geometry_msgs/msg/PoseStamped"
TF = "tf2_msgs/msg/TFMessage"


def _store(fmt):
    ts = get_typestore(_FORMATS[fmt][0])
    if TF not in ts.types:
        ts.register(get_types_from_msg("geometry_msgs/TransformStamped[] transforms", TF))
    return ts


def _write(path, events, fmt="ros2", ts=None):
    """events: (topic, msgtype, stamp_ns, message); a ``None`` message only
    advertises the topic, raw bytes are written as they are."""
    ts = ts or _store(fmt)
    serialize = getattr(ts, _FORMATS[fmt][1])
    path.parent.mkdir(parents=True, exist_ok=True)
    conns = {}
    with _open_writer(path, fmt) as writer:
        for topic, msgtype, stamp, msg in events:
            if topic not in conns:
                conns[topic] = writer.add_connection(topic, msgtype, typestore=ts)
            if msg is not None:
                raw = msg if isinstance(msg, bytes) else serialize(msg, msgtype)
                writer.write(conns[topic], stamp, raw)
    return path


def _image(ts, stamp, encoding="rgb8", channels=3, height=4, width=6, fmt="ros2"):
    return ts.types[IMG](
        header=_header(ts, fmt, stamp), height=height, width=width, encoding=encoding,
        is_bigendian=0, step=width * channels,
        data=np.full(height * width * channels, 7, np.uint8),
    )


def _pose(ts, stamp, fmt="ros2"):
    t = ts.types
    return t[POSE](
        header=_header(ts, fmt, stamp),
        pose=t["geometry_msgs/msg/Pose"](
            position=t["geometry_msgs/msg/Point"](x=0.0, y=0.0, z=0.0),
            orientation=t["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )


def _tree(root) -> dict[str, bytes]:
    """Every file under *root* with its content, hidden ones included, but for
    lock files and what a killed registration of the core leaves (a part file)."""
    root = Path(root)
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in (".lock", "lock") and p.suffix != ".tmp"
    }


def _tiny(tmp_path, name="run.bag"):
    return read_bag_info(write_tiny_bag(tmp_path / name, "ros1"))


# ── data loss ─────────────────────────────────────────────────────────────────


def test_a_neighbouring_ros2_bag_is_not_taken_for_the_sequence(tmp_path):
    """RR-01: data/run.bag extracted into data/ overwrote the metadata.yaml of
    the ROS 2 bag data/run, which could no longer be opened."""
    bag2 = write_tiny_bag(tmp_path / "data" / "run", "ros2")
    info = _tiny(tmp_path / "data")
    before = _tree(bag2)
    with pytest.raises(ValueError, match="ROS 2 bag"):
        extract_bag(info, [LIDAR_TOPIC], tmp_path / "data")
    assert _tree(bag2) == before


def _add_labels(seq):
    """A channel made outside the extraction, called like an absent topic."""
    d = seq / "labels"
    d.mkdir()
    np.save(d / "labels.npy", np.arange(LIDAR_COUNT))
    np.savetxt(d / "timestamps.txt", np.arange(LIDAR_COUNT))
    register_channel(seq, "labels", "npy", sources=["lidar"])


def test_an_absent_topic_does_not_delete_a_channel_of_another_origin(tmp_path):
    """RR-02: a requested topic absent from the bag erased the channel of the
    same name, a hand-made or preprocessed one included."""
    info = _tiny(tmp_path)
    seq, _ = extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    _add_labels(seq)
    before = {k: v for k, v in _tree(seq).items() if k.startswith("labels")}
    _, skipped = extract_bag(info, [LIDAR_TOPIC, "/labels"], tmp_path / "out")
    assert skipped == ["/labels"]
    assert {k: v for k, v in _tree(seq).items() if k.startswith("labels")} == before
    assert read_config(seq)["channels"]["labels"]["kind"] == "preprocess"


def test_an_unreadable_topic_does_not_delete_a_channel_of_another_origin(tmp_path):
    """RR-02, the other call: the topic is in the bag, of an unsupported type."""
    info = _tiny(tmp_path)
    seq, _ = extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    (seq / "chatter").mkdir()
    np.save(seq / "chatter" / "chatter.npy", np.arange(3))
    register_channel(seq, "chatter", "npy")
    extract_bag(info, [LIDAR_TOPIC, "/chatter"], tmp_path / "out")
    assert (seq / "chatter" / "chatter.npy").is_file()
    assert "chatter" in read_config(seq)["channels"]


def test_an_absent_topic_does_not_undeclare_the_channel_of_a_present_one(tmp_path):
    """RR-02: /ouster_points (absent) and /ouster/points (present) share a
    channel name; the channel just extracted ended undeclared."""
    ts = _store("ros1")
    bag = _write(tmp_path / "b.bag", [
        ("/ouster/points", PC2, S + i, _cloud_msg(ts, "ros1", S)) for i in range(3)
    ], "ros1")
    seq, _ = extract_bag(
        read_bag_info(bag), ["/ouster/points", "/ouster_points"], tmp_path / "out"
    )
    assert "ouster_points" in read_config(seq)["channels"]


def _earlier_sequence(tmp_path):
    """A sequence extracted before, recognisable (one more frame, other
    values), with files the extraction did not write."""
    info = _tiny(tmp_path)
    out = tmp_path / "out"
    seq, _ = extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    for i in range(LIDAR_COUNT + 1):
        np.save(seq / "lidar" / f"{i:06d}.npy", np.full((2, 3), -1.0, np.float32))
    np.savetxt(seq / "lidar" / "timestamps.txt", 1.0 + 0.1 * np.arange(LIDAR_COUNT + 1))
    (seq / "lidar" / "labels").mkdir()
    (seq / "lidar" / "labels" / "0.label").write_text("mine")
    (seq / "lidar" / "notes.json").write_text("{}")
    np.save(seq / "lidar" / "000000_intensity.npy", np.ones(2))
    _add_labels(seq)
    return info, out, seq


_USER = ("lidar/labels/0.label", "lidar/notes.json", "lidar/000000_intensity.npy",
         "labels/labels.npy")


def test_a_failed_reextraction_keeps_the_files_of_the_user(tmp_path, monkeypatch):
    """RR-04: the rollback removed the channel directory and put back only the
    files the extractor writes; the others were lost."""
    info, out, seq = _earlier_sequence(tmp_path)
    before = _tree(seq)
    real, n = np.save, [0]

    def full(path, arr):
        n[0] += 1
        if n[0] == 3:
            raise OSError("No space left on device")
        real(path, arr)

    monkeypatch.setattr(extract.np, "save", full)
    with pytest.raises(OSError, match="No space"):
        extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    assert _tree(seq) == before


def test_a_reextraction_keeps_the_files_of_the_user(tmp_path):
    """RR-04: also when it succeeds, and the stale frames do go."""
    info, out, seq = _earlier_sequence(tmp_path)
    before = _tree(seq)
    extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    after = _tree(seq)
    assert {k: after.get(k) for k in _USER} == {k: before[k] for k in _USER}
    assert f"lidar/{LIDAR_COUNT:06d}.npy" not in after
    assert not [k for k in after if k.startswith(".") and not k.startswith(".apairo")]


def _run_in_child(work, sig, at, under) -> int:
    """Run *work* in a forked process that sends itself *sig* at the *at*-th
    change it makes to the files under *under*. Returns the exit code: 0 when
    *work* ended first, 130 for Ctrl+C, -9 for SIGKILL."""
    pid = os.fork()
    if pid == 0:
        seen, under = [0], str(under)

        def hook(event, args):
            if event == "open":
                changes = isinstance(args[1], str) and set(args[1]) & set("wax+")
                changes = changes or (args[1] is None and args[2] & (os.O_WRONLY | os.O_RDWR))
            else:
                changes = event in (
                    "os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.truncate",
                )
            if changes and any(under in str(a) for a in args[:2]):
                seen[0] += 1
                if seen[0] == at:
                    os.kill(os.getpid(), sig)

        code = 1
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            sys.addaudithook(hook)
            work()
            code = 0
        except KeyboardInterrupt:
            code = 130
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stderr.flush()
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def _sweep(tmp_path, sig, prepare, work, check, stride=1):
    """Interrupt *work* at every change it makes (one in *stride*), each on a
    fresh copy."""
    import shutil

    root = tmp_path / "w"
    prepare(root)
    shutil.copytree(root, tmp_path / "saved")
    before, n = _tree(root), 1 - stride
    while True:
        n += stride
        code = _run_in_child(lambda: work(root), sig, n, root)
        assert code in (0, 130, -signal.SIGKILL), f"step {n}: exit {code}"
        if code == 0:
            break
        check(root, before, n)
        shutil.rmtree(root)
        shutil.copytree(tmp_path / "saved", root)
    done = _tree(root)
    assert n > 10
    return before, done


needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")


@needs_fork
def test_ctrl_c_at_any_step_of_a_reextraction_changes_nothing(tmp_path):
    """RR-03: Ctrl+C while the earlier files were being moved aside deleted
    those already moved."""
    outcomes = []

    def prepare(root):
        _earlier_sequence(root)

    def work(root):
        extract_bag(read_bag_info(root / "run.bag"), [LIDAR_TOPIC, IMU_TOPIC], root / "out")

    def check(root, before, n):
        outcomes.append((n, _tree(root)))

    before, done = _sweep(tmp_path, signal.SIGINT, prepare, work, check)
    # complete, when the signal came after the last registration
    wrong = [
        (n, sorted(k for k in {*tree, *before} if tree.get(k) != before.get(k)))
        for n, tree in outcomes if tree != before and tree != done
    ]
    assert wrong == []


@needs_fork
def test_a_kill_at_any_step_of_a_reextraction_is_recovered(tmp_path):
    """RR-05: SIGKILL skips the rollback; the next run neither restored nor
    removed what was set aside."""
    wrong = []

    def prepare(root):
        _earlier_sequence(root)

    def work(root):
        extract_bag(read_bag_info(root / "run.bag"), [LIDAR_TOPIC, IMU_TOPIC], root / "out")

    def check(root, before, n):
        seq = root / "out" / "run"
        kept = [seq / k for k in _USER]
        # a later run that extracts something else finds the earlier channel
        # (or the complete new one) and leaves nothing hidden behind
        lock = seq / ".apairo" / ".lock"
        lock.unlink(missing_ok=True)  # the core's own, it expires by itself
        extract_bag(read_bag_info(root / "run.bag"), [IMU_TOPIC], root / "out")
        clock = np.loadtxt(seq / "lidar" / "timestamps.txt")
        values = [np.load(seq / "lidar" / f"{i:06d}.npy")[0, 0] for i in range(len(clock))]
        old, new = [-1.0] * (LIDAR_COUNT + 1), [1.0] * LIDAR_COUNT
        hidden = [p.name for p in seq.iterdir() if p.name.startswith(".") and p.name != ".apairo"]
        if values not in (old, new) or hidden or not all(p.is_file() for p in kept):
            wrong.append((n, values, hidden, [p.name for p in kept if not p.is_file()]))
        elif len(RawDataset(seq, keys=["lidar", "imu"])) != len(clock) + IMU_COUNT:
            wrong.append((n, "does not load"))

    _sweep(tmp_path, signal.SIGKILL, prepare, work, check)
    assert wrong == []


@needs_fork
def test_a_kill_at_any_step_of_a_first_extraction_is_recovered(tmp_path):
    """RR-05, nothing extracted before: the next run gives the whole sequence."""
    wrong = []

    def prepare(root):
        _tiny(root)

    def work(root):
        extract_bag(read_bag_info(root / "run.bag"), [LIDAR_TOPIC, IMU_TOPIC], root / "out")

    def check(root, before, n):
        seq = root / "out" / "run"
        seen = {k: v for k, v in _tree(root).items() if "/lidar/" in k and ".extracting" not in k}
        (seq / ".apairo" / ".lock").unlink(missing_ok=True)
        work(root)
        wrong.append((n, seen, _tree(root)))

    _, done = _sweep(tmp_path, signal.SIGKILL, prepare, work, check, stride=2)
    lidar = {k: v for k, v in done.items() if "/lidar/" in k}
    # no half-written channel is left where a dataset would load it
    assert [n for n, seen, _ in wrong if seen not in ({}, lidar)] == []
    assert [n for n, _, tree in wrong if tree != done] == []


class _Twice(FramePreprocessor):
    input_keys = ["lidar"]
    output_key = "feat"

    def __call__(self, sample):
        return sample.data["lidar"] * 2


def test_a_preprocessor_that_cannot_be_built_keeps_the_earlier_output(tmp_path):
    """RR-06: a constructor that raises (missing weights) left the earlier
    output aside, and the next attempt deleted it."""

    class Broken(_Twice):
        def __init__(self):
            raise FileNotFoundError("weights.pt")

    seq, _ = extract_bag(_tiny(tmp_path), [LIDAR_TOPIC], tmp_path / "out")
    run_preprocessors(seq, [PreprocessConfig(_Twice, "feat", {"lidar": "lidar"})])
    (seq / "feat" / "notes.json").write_text("{}")
    before = _tree(seq)
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="weights"):
            run_preprocessors(seq, [PreprocessConfig(Broken, "feat", {"lidar": "lidar"})])
        assert _tree(seq) == before


@needs_fork
def test_a_kill_at_any_step_of_a_preprocessor_is_recovered(tmp_path):
    """RR-06, RR-05: the same guarantee for a preprocessor's output."""

    class Fails(_Twice):
        def __call__(self, sample):
            raise RuntimeError("bug")

    cfg = PreprocessConfig(_Twice, "feat", {"lidar": "lidar"})
    wrong = []

    def prepare(root):
        seq, _ = extract_bag(_tiny(root), [LIDAR_TOPIC], root / "out")
        run_preprocessors(seq, [cfg])
        (seq / "feat" / "notes.json").write_text("{}")

    def work(root):
        run_preprocessors(root / "out" / "run", [cfg])

    def check(root, before, n):
        # the next run fails in its turn: the output is still the earlier one
        (root / "out" / "run" / ".apairo" / ".lock").unlink(missing_ok=True)
        with pytest.raises(RuntimeError, match="bug"):
            run_preprocessors(
                root / "out" / "run", [PreprocessConfig(Fails, "feat", {"lidar": "lidar"})]
            )
        if _tree(root) != before:
            wrong.append(n)

    _sweep(tmp_path, signal.SIGKILL, prepare, work, check)
    assert wrong == []


def test_two_extractions_of_one_sequence_at_once_are_refused(tmp_path, monkeypatch):
    """The recovery must not take a running extraction for a dead one."""
    info = _tiny(tmp_path)
    real, inner = extract.convert_message, []

    def nested(msg, msgtype):
        if not inner:
            inner.append(True)
            with pytest.raises(ValueError, match="[Aa]nother process"):
                extract_bag(info, [IMU_TOPIC], tmp_path / "out")
        return real(msg, msgtype)

    monkeypatch.setattr(extract, "convert_message", nested)
    seq, _ = extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    assert inner and len(list((seq / "lidar").glob("*.npy"))) == LIDAR_COUNT


# ── wrong data ────────────────────────────────────────────────────────────────


def _mnt_bag(tmp_path, *kinds, name="b", n=5, **image):
    ts = _store("ros2")
    make = {
        "lidar": lambda t: ("/lidar", PC2, t, _cloud_msg(ts, "ros2", t)),
        "cam": lambda t: ("/cam", IMG, t, _image(ts, t, **image)),
        "pose": lambda t: ("/pose", POSE, t, _pose(ts, t)),
        "tf": lambda t: ("/tf", TF, t, _tf_message(ts, "ros2", t)),
    }
    events = [make[k](S + i * S // 10) for i in range(n) for k in kinds]
    return read_bag_info(_write(tmp_path / "bags" / name, events))


def _export(tmp_path, bag, topics, both=False, **roles):
    cfg = MntExportConfig(output_dir=tmp_path / "mnt", **roles)
    (_, skipped, err), = run_extraction(
        [bag], topics, tmp_path / "out" if both else None, mnt_config=cfg, workers=1
    )
    return tmp_path / "mnt" / bag.path.name, skipped, err


def _shape(mission, *parts):
    zarr = pytest.importorskip("zarr")
    return zarr.open(str(mission.joinpath(*parts)), mode="r").shape


def _png(array, mode=None):
    from PIL import Image

    buf = io.BytesIO()
    image = Image.fromarray(array)
    (image.convert(mode) if mode else image).save(buf, format="PNG")
    return buf.getvalue()


def _rgb16_png(value, width=2, height=2):
    """A 16-bit RGB PNG, which Pillow reads but does not write."""
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data)
        )

    row = b"\x00" + struct.pack(">H", value) * 3 * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def test_a_16_bit_colour_png_is_refused_not_reduced():
    """RR-10: Pillow reads it as 8 bits: 1000 became 3."""
    msg = SimpleNamespace(format="rgb16; png compressed", data=_rgb16_png(1000))
    with pytest.raises(ValueError, match="16-bit"):
        convert_message(msg, "sensor_msgs/msg/CompressedImage")
    depth = np.array([[1000, 2]], np.uint16)  # one channel stays exact
    msg = SimpleNamespace(format="16UC1; png compressed", data=_png(depth))
    np.testing.assert_array_equal(
        convert_message(msg, "sensor_msgs/msg/CompressedImage"), depth
    )


def test_a_palette_png_gives_its_colours():
    """RR-10: it gave the indices of the palette."""
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    msg = SimpleNamespace(format="png", data=_png(rgb, "P"))
    out = convert_message(msg, "sensor_msgs/msg/CompressedImage")
    np.testing.assert_array_equal(out, rgb)


def test_a_bag_recorded_again_at_the_same_path_is_another_bag(tmp_path):
    """RR-11: only the path was compared."""
    ts = _store("ros1")
    path = tmp_path / "last.bag"
    clouds = [("/lidar", PC2, S + i, _cloud_msg(ts, "ros1", S)) for i in range(3)]
    extract_bag(read_bag_info(_write(path, clouds, "ros1")), ["/lidar"], tmp_path / "out")
    path.unlink()
    t = 900 * S
    _write(path, [("/imu", IMU, t + i, _imu_msg(ts, "ros1", t)) for i in range(5)], "ros1")
    with pytest.raises(ValueError, match="recorded again"):
        extract_bag(read_bag_info(path), ["/imu"], tmp_path / "out")


# ── crashes ───────────────────────────────────────────────────────────────────


def test_types_are_matched_with_their_package():
    """RR-12: the ROS 1 and the ROS 2 forms, and no other package."""
    from apairo_ros.converters import SUPPORTED_MSGTYPES

    for name in SUPPORTED_MSGTYPES:
        package, _, short = name.partition("/")
        assert short, name
        assert is_supported_msgtype(f"{package}/{short}")
        assert is_supported_msgtype(f"{package}/msg/{short}")
        assert not is_supported_msgtype(f"vendor_msgs/msg/{short}")
        assert not is_supported_msgtype(f"vendor_msgs/{short}")
        assert convert_message(SimpleNamespace(), f"vendor_msgs/msg/{short}") is None


def test_compressed_images_without_pillow_do_not_fail_the_bag(tmp_path, monkeypatch):
    """RR-12: only ValueError was caught; without Pillow the ImportError lost
    the other topics too."""
    ts = _store("ros2")
    mt = "sensor_msgs/msg/CompressedImage"
    msg = ts.types[mt](header=_header(ts, "ros2", S), format="png", data=np.zeros(4, np.uint8))
    bag = _write(tmp_path / "b", [("/imu", IMU, S, _imu_msg(ts, "ros2", S)), ("/cam", mt, S, msg)])
    monkeypatch.setitem(sys.modules, "PIL", None)
    seq, skipped = extract_bag(read_bag_info(bag), ["/imu", "/cam"], tmp_path / "out")
    assert (seq / "imu" / "imu.npy").is_file()
    assert len(skipped) == 1 and "Pillow" in skipped[0]


# ── contracts ─────────────────────────────────────────────────────────────────


_DRIVER = """
import sys, time
import apairo_ros.extract as X
real = X.convert_message
def slow(msg, msgtype):
    time.sleep(0.25)
    return real(msg, msgtype)
X.convert_message = slow
from apairo_ros.cli import main
main(sys.argv[1:])
"""


@pytest.mark.parametrize("plugin", ["SQLITE3", "MCAP"])
def test_a_bag_compressed_as_a_file_is_found(tmp_path, plugin):
    """RR-19: *.db3.zstd was not listed, while BagDataset reads it."""
    from rosbags.rosbag2 import CompressionFormat, CompressionMode, StoragePlugin, Writer

    ts = _store("ros2")
    path = tmp_path / "in" / "z"
    path.parent.mkdir()
    writer = Writer(
        path, version=Writer.VERSION_LATEST, storage_plugin=getattr(StoragePlugin, plugin)
    )
    writer.set_compression(CompressionMode.FILE, CompressionFormat.ZSTD)
    with writer:
        conn = writer.add_connection("/imu", IMU, typestore=ts)
        writer.write(conn, S, ts.serialize_cdr(_imu_msg(ts, "ros2", S), IMU))
    assert list(path.glob("*.zstd"))
    assert find_bags(tmp_path / "in") == [path]
    seq, _ = extract_bag(read_bag_info(path), ["/imu"], tmp_path / "out")
    assert np.load(seq / "imu" / "imu.npy").shape == (1, 10)


def test_a_sequence_preprocessor_gives_one_row_per_timestamp(tmp_path):
    """RR-21: two rows for three timestamps were registered as valid."""

    class Short(SequencePreprocessor):
        input_keys = ["lidar"]
        output_key = "q"

        def __call__(self, samples):
            return np.array([s.data["lidar"].sum() for s in samples][1:])

    seq, _ = extract_bag(_tiny(tmp_path), [LIDAR_TOPIC], tmp_path / "out")
    with pytest.raises(ValueError, match=r"2 row\(s\) for 3"):
        run_preprocessors(seq, [PreprocessConfig(Short, "q", {"lidar": "lidar"})])
    assert not (seq / "q").exists()
    assert "q" not in read_config(seq)["channels"]


@pytest.mark.parametrize("payload", [None, b"\x00\x01\x00\x00"], ids=["empty", "unreadable"])
def test_a_silent_tf_is_not_called_unsupported(tmp_path, payload):
    """RR-22: "TFMessage: not a type apairo_ros converts"."""
    ts = _store("ros2")
    bag = _write(tmp_path / "b", [("/imu", IMU, S, _imu_msg(ts, "ros2", S)), ("/tf", TF, S, payload)])
    seq, skipped = extract_bag(read_bag_info(bag), ["/imu", "/tf"], tmp_path / "out")
    assert len(skipped) == 1 and "no message could be read" in skipped[0]
    meta = yaml.safe_load((seq / "metadata.yaml").read_text())
    assert "no message could be read" in meta["skipped_topics"]["/tf"]
