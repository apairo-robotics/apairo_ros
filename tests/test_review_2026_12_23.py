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


@needs_fork
def test_a_worker_killed_leaves_the_sequences_of_the_others_whole(tmp_path, monkeypatch):
    """RR-05: one worker killed (out of memory) ends its siblings, whose bags
    being extracted again were left half-written."""
    bags = [_tiny(tmp_path / "in", f"{n}.bag") for n in "ab"]
    out = tmp_path / "out"
    run_extraction(bags, [LIDAR_TOPIC, IMU_TOPIC], out, workers=1)
    before = _tree(out / "b")
    real, bag = extract.convert_message, [None]
    real_do = runner._do_bag

    def do_bag(info, *args):
        bag[0] = info.path.stem
        return real_do(info, *args)

    def slow(msg, msgtype):
        time.sleep(0.4)
        if bag[0] == "a":
            time.sleep(0.4)
            os.kill(os.getpid(), signal.SIGKILL)
        return real(msg, msgtype)

    monkeypatch.setattr(runner, "_do_bag", do_bag)
    monkeypatch.setattr(extract, "convert_message", slow)
    results = run_extraction(bags, [LIDAR_TOPIC, IMU_TOPIC], out, workers=2)
    assert all(err for _, _, err in results)
    assert _tree(out / "b") == before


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


def test_a_bag_read_in_place_gives_a_fresh_array_at_every_read(tiny_bag):
    """RR-07: a step editing its array in place was applied again at every
    read of the same message."""
    bag = BagDataset(tiny_bag, topics=[IMU_TOPIC])
    first = bag[0].data["imu"].copy()
    for _ in range(3):
        bag[0].data["imu"][:] += 100
    np.testing.assert_array_equal(bag[0].data["imu"], first)


def test_an_image_read_in_place_can_be_edited(tmp_path):
    """RR-07: an rgb8 image came as a read-only view of the message."""
    ts = _store("ros2")
    bag = _write(tmp_path / "b", [("/cam", IMG, S, _image(ts, S))])
    img = BagDataset(bag)[0].data["cam"]
    img += 1
    assert img.max() == 8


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


def test_the_mission_and_the_sequence_need_two_directories(tmp_path):
    """RR-08: with one directory for both, the mission's metadata.yaml replaced
    the sequence's, and another run.bag was then mixed into it."""
    info = _tiny(tmp_path)
    cfg = MntExportConfig(points_channel="lidar", output_dir=tmp_path / "x" / ".." / "out")
    with pytest.raises(ValueError, match="same directory"):
        run_extraction([info], [LIDAR_TOPIC], tmp_path / "out", mnt_config=cfg, workers=1)
    assert not (tmp_path / "out").exists()


def test_a_mission_is_not_written_over_a_sequence_nor_the_reverse(tmp_path):
    """RR-08, in two runs."""
    pytest.importorskip("zarr")
    info = _tiny(tmp_path)
    seq, _ = extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    before = _tree(seq)
    cfg = MntExportConfig(points_channel="lidar", output_dir=tmp_path / "out")
    (_, _, err), = run_extraction([info], [LIDAR_TOPIC], None, mnt_config=cfg, workers=1)
    assert err and "metadata.yaml" in err
    assert _tree(seq) == before

    cfg.output_dir = tmp_path / "mnt"
    run_extraction([info], [LIDAR_TOPIC], None, mnt_config=cfg, workers=1)
    before = _tree(tmp_path / "mnt")
    with pytest.raises(ValueError, match="metadata.yaml"):
        extract_bag(info, [LIDAR_TOPIC], tmp_path / "mnt")
    assert _tree(tmp_path / "mnt") == before


@pytest.mark.parametrize("both", [True, False], ids=["both", "mnt_only"])
def test_an_odometry_role_naming_tf_itself_is_refused(tmp_path, both):
    """RR-09: /tf gives one channel per edge, none called 'tf'; the mission had
    no trajectory and the run ended well."""
    bag = _mnt_bag(tmp_path, "lidar", "tf")
    mission, _, err = _export(
        tmp_path, bag, ["/lidar", "/tf"], both, points_channel="lidar", odometry_channel="tf"
    )
    assert err and "edge" in err
    assert not mission.exists()


def test_an_odometry_role_naming_an_edge_that_is_not_there_is_refused(tmp_path):
    """RR-09: a typing mistake in the edge's name."""
    bag = _mnt_bag(tmp_path, "lidar", "tf")
    mission, _, err = _export(
        tmp_path, bag, ["/lidar", "/tf"], True,
        points_channel="lidar", odometry_channel="tf__odom__typo",
    )
    assert err and "tf__odom__typo" in err
    assert not mission.exists()


@pytest.mark.parametrize("both", [True, False], ids=["both", "mnt_only"])
def test_a_role_the_bag_has_no_message_for_is_reported(tmp_path, both):
    """RR-09: the topic of a role is absent from one of the bags: its mission
    lacks that data, and nothing said so."""
    pytest.importorskip("zarr")
    bag = _mnt_bag(tmp_path, "cam")
    with pytest.warns(UserWarning, match="points"):
        mission, skipped, err = _export(
            tmp_path, bag, ["/lidar", "/cam"], both, points_channel="lidar", image_channel="cam"
        )
    assert err is None and (mission / "images.tar").is_file()
    assert any("/lidar" in s and "points" in s for s in skipped)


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


@pytest.mark.parametrize("definition, name", [
    ("uint8[] data\nuint32 point_stride", "foxglove_msgs/msg/PointCloud"),
    ("float32 gyro", "vendor_msgs/msg/Imu"),
])
def test_a_type_of_another_package_is_skipped_with_its_reason(tmp_path, definition, name):
    """RR-12: types were matched by their short name; a vendor's Imu failed
    the whole bag."""
    ts = _store("ros2")
    ts.register(get_types_from_msg(definition, name))
    cls = ts.types[name]
    msg = cls(data=np.zeros(4, np.uint8), point_stride=4) if "Point" in name else cls(gyro=1.0)
    bag = _write(tmp_path / "b", [("/imu", IMU, S, _imu_msg(ts, "ros2", S)),
                                  ("/other", name, S, msg)], ts=ts)
    seq, skipped = extract_bag(read_bag_info(bag), ["/imu", "/other"], tmp_path / "out")
    assert (seq / "imu" / "imu.npy").is_file()
    assert skipped == [f"/other ({name}: not a type apairo_ros converts)"]
    with pytest.warns(UserWarning, match="/other"):
        assert BagDataset(bag).keys == ["imu"]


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


def test_a_direct_mnt_export_of_a_bag_without_the_topics_says_so(tmp_path):
    """RR-13: the whole bag was read and ended in KeyError('/cam')."""
    bag = _mnt_bag(tmp_path, "cam")
    mission, _, err = _export(
        tmp_path, bag, ["/lidar", "/pose"], points_channel="lidar", odometry_channel="pose"
    )
    assert err.startswith("ValueError") and "/lidar" in err and "/pose" in err
    assert not mission.exists()


def test_roles_that_never_meet_are_refused_with_the_tolerance(tmp_path):
    """RR-14: each role matches some frames, never the same: IndexError."""
    ts = _store("ros2")
    events = [("/lidar", PC2, S + i * S, _cloud_msg(ts, "ros2", S)) for i in range(4)]
    events += [("/cam", IMG, S + i * S, _image(ts, S)) for i in (0, 1)]
    events += [("/pose", POSE, S + i * S, _pose(ts, S)) for i in (2, 3)]
    bag = read_bag_info(_write(tmp_path / "b", sorted(events, key=lambda e: e[2])))
    _, _, err = _export(
        tmp_path, bag, ["/lidar", "/cam", "/pose"],
        points_channel="lidar", image_channel="cam", odometry_channel="pose",
    )
    assert err.startswith("ValueError") and "sync_tolerance" in err


def test_images_with_alpha_are_exported_without_it(tmp_path):
    """RR-15: "cannot write mode RGBA as JPEG", after points.zarr."""
    pytest.importorskip("zarr")
    bag = _mnt_bag(tmp_path, "lidar", "cam", encoding="bgra8", channels=4)
    mission, _, err = _export(
        tmp_path, bag, ["/lidar", "/cam"], points_channel="lidar", image_channel="cam"
    )
    assert err is None
    assert sorted(p.name for p in mission.iterdir()) == [
        "images.tar", "metadata.yaml", "points.zarr"]


def test_images_jpeg_cannot_hold_are_refused_before_any_write(tmp_path):
    """RR-15: two channels, or a size that changes, failed after points.zarr."""
    pytest.importorskip("zarr")
    bag = _mnt_bag(tmp_path, "lidar", "cam", encoding="yuv422", channels=2)
    roles = {"points_channel": "lidar", "image_channel": "cam"}
    mission, _, err = _export(tmp_path, bag, ["/lidar", "/cam"], **roles)
    assert err.startswith("ValueError") and "2 channels" in err
    assert not mission.exists()

    ts = _store("ros2")
    events = [("/lidar", PC2, S + i, _cloud_msg(ts, "ros2", S)) for i in range(2)]
    events += [("/cam", IMG, S + i, _image(ts, S, height=4 + i)) for i in range(2)]
    bag = read_bag_info(_write(tmp_path / "sizes", events))
    mission, _, err = _export(tmp_path, bag, ["/lidar", "/cam"], **roles)
    assert err.startswith("ValueError") and "size" in err
    assert not mission.exists()


@pytest.mark.parametrize("both", [True, False], ids=["both", "mnt_only"])
def test_an_mnt_export_can_be_run_again(tmp_path, both):
    """RR-16: ContainsArrayError on points.zarr; and a role no longer asked
    for must not stay from the earlier mission."""
    pytest.importorskip("zarr")
    bag = _mnt_bag(tmp_path, "lidar", "cam", "pose")
    topics = ["/lidar", "/cam", "/pose"]
    roles = {"points_channel": "lidar", "image_channel": "cam", "odometry_channel": "pose"}
    mission, _, err = _export(tmp_path, bag, topics, both, **roles)
    assert err is None
    (mission / "notes.txt").write_text("mine")
    mission, _, err = _export(tmp_path, bag, topics, both, **roles)
    assert err is None and _shape(mission, "points.zarr")[0] == 5
    roles.pop("image_channel")
    mission, _, err = _export(tmp_path, bag, topics, both, **roles)
    assert err is None
    assert sorted(p.name for p in mission.iterdir()) == [
        "metadata.yaml", "notes.txt", "points.zarr", "trajectory.zarr"]


def test_the_mission_of_another_bag_is_not_replaced(tmp_path):
    """RR-16: running again replaces the mission of the same source only."""
    pytest.importorskip("zarr")
    a = _mnt_bag(tmp_path / "day1", "lidar")
    b = _mnt_bag(tmp_path / "day2", "lidar", n=2)
    mission, _, err = _export(tmp_path, a, ["/lidar"], points_channel="lidar")
    assert err is None
    before = _tree(mission)
    _, _, err = _export(tmp_path, b, ["/lidar"], points_channel="lidar")
    assert err and "day1" in err
    assert _tree(mission) == before


@needs_fork
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL], ids=["ctrl_c", "kill"])
def test_an_mnt_export_stopped_at_any_step_is_whole(tmp_path, sig):
    """RR-16, RR-15: a stopped export leaves the earlier mission, or is put
    right by the next one."""
    pytest.importorskip("zarr")
    from apairo_ros.export_mnt import extract_bag_to_mnt

    wrong = []

    def work(root, roles=("/lidar", None, "/pose")):
        info = read_bag_info(root / "bags" / "b")
        extract_bag_to_mnt(info, root / "mnt" / "b", *roles)

    def prepare(root):
        _mnt_bag(root, "lidar", "pose", n=2)
        work(root, ("/lidar", None, None))
        (root / "mnt" / "b" / "notes.txt").write_text("mine")

    def check(root, before, n):
        if sig == signal.SIGKILL:
            work(root)
        wrong.append((n, before, _tree(root)))

    _, done = _sweep(tmp_path, sig, prepare, work, check, stride=3)
    assert [n for n, before, tree in wrong
            if tree != done and (sig == signal.SIGKILL or tree != before)] == []


def test_topics_without_a_message_are_left_out_of_a_bag_read_whole(tmp_path, fmt):
    """RR-17: a topic advertised and silent failed BagDataset(bag), as if it
    had been requested."""
    ts = _store(fmt)
    bag = _write(tmp_path / ("b.bag" if fmt == "ros1" else "b"), [
        ("/imu", IMU, S, _imu_msg(ts, fmt, S)), ("/cloud", PC2, S, None),
    ], fmt)
    with pytest.warns(UserWarning, match="/cloud"):
        assert BagDataset(bag).keys == ["imu"]
    with pytest.raises(ValueError, match="/cloud"):
        BagDataset(bag, topics=["/imu", "/cloud"])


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


@needs_fork
def test_ctrl_c_stops_a_parallel_run(tmp_path):
    """RR-18: the workers survived the interrupt and took the pending bags."""
    for i in range(10):
        write_tiny_bag(tmp_path / "in" / f"b{i}.bag", "ros1")
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)
    out = tmp_path / "out"
    done = lambda: len(list(out.glob("*/metadata.yaml")))  # noqa: E731
    with open(tmp_path / "log", "w") as log:
        p = subprocess.Popen(
            [sys.executable, str(driver), "-i", str(tmp_path / "in"), "-o", str(out),
             "-t", LIDAR_TOPIC, IMU_TOPIC, "-w", "2"],
            stdout=log, stderr=log, start_new_session=True, cwd=Path(__file__).parents[1],
        )
    try:
        limit = time.monotonic() + 60
        while done() < 1 and time.monotonic() < limit:
            time.sleep(0.05)
        time.sleep(0.4)
        at_interrupt = done()
        os.killpg(p.pid, signal.SIGINT)
        assert p.wait(60) == 130, (tmp_path / "log").read_text()
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
    assert 1 <= at_interrupt < 10
    assert done() <= at_interrupt + 1  # one may have been at its last step
    assert not list(out.glob("*/.extracting"))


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


def test_an_unreadable_bag_gives_a_non_zero_exit_code(tmp_path, capsys):
    """RR-20: reported in red, then "Done!" and exit code 0."""
    from apairo_ros.cli import main

    write_tiny_bag(tmp_path / "in" / "good.bag", "ros1")
    whole = write_tiny_bag(tmp_path / "in" / "cut.bag", "ros1")
    whole.write_bytes(whole.read_bytes()[:200])
    argv = ["-i", str(tmp_path / "in"), "-o", str(tmp_path / "out"), "-t", LIDAR_TOPIC, "-w", "1"]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 1
    assert (tmp_path / "out" / "good" / "lidar").is_dir()
    assert "cut.bag" in capsys.readouterr().out.splitlines()[-1]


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


def test_an_edge_of_tf_absent_from_a_bag_is_reported(tmp_path):
    """RR-09: /tf itself absent from the bag is an absent topic, not a typing
    mistake."""
    pytest.importorskip("zarr")
    bag = _mnt_bag(tmp_path, "lidar")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mission, skipped, err = _export(
            tmp_path, bag, ["/lidar", "/tf"], True,
            points_channel="lidar", odometry_channel="tf__odom__base_link",
        )
    assert err is None and (mission / "points.zarr").is_dir()
    assert any("odometry" in s for s in skipped)


def test_an_edge_of_tf_stays_an_odometry_role(tmp_path):
    pytest.importorskip("zarr")
    info = read_bag_info(write_tf_bag(tmp_path / "run", "ros2"))
    mission, skipped, err = _export(
        tmp_path, info, ["/tf"], True, odometry_channel="tf__odom__base_link"
    )
    assert (skipped, err) == ([], None)
    assert _shape(mission, "trajectory.zarr", "timestamps.zarr") == (5,)


# ── a topic named like a channel no extraction wrote ──────────────────────────


def _hand_made(seq, name, declared):
    """A channel or folder *name* that holds work of the user."""
    from apairo.core.config import register_raw_channel

    d = seq / name
    d.mkdir()
    for i in range(LIDAR_COUNT):
        np.save(d / f"{i:06d}.npy", np.full(2, 42))
    np.savetxt(d / "timestamps.txt", np.arange(LIDAR_COUNT))
    if declared == "preprocess":
        register_channel(seq, name, "npys", sources=["imu"])
    elif declared == "raw":
        register_raw_channel(seq, name, "npys")


@pytest.mark.parametrize("declared", ["preprocess", "raw", None])
def test_a_topic_does_not_replace_a_channel_no_extraction_wrote(tmp_path, declared):
    """Follow-up of RR-02: extracting /lidar replaced a channel 'lidar' made by
    a preprocessor or by hand."""
    info = _tiny(tmp_path)
    seq, _ = extract_bag(info, [IMU_TOPIC], tmp_path / "out")
    _hand_made(seq, "lidar", declared)
    before = _tree(seq)
    with pytest.raises(ValueError, match="'lidar'.*no extraction wrote.*remove"):
        extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], tmp_path / "out")
    assert _tree(seq) == before
    extract_bag(info, [IMU_TOPIC], tmp_path / "out")  # the other topics can go on


def test_an_edge_of_tf_does_not_replace_a_channel_no_extraction_wrote(tmp_path):
    """Follow-up of RR-02: the channels of /tf are known once it is read."""
    info = read_bag_info(write_tf_bag(tmp_path / "run", "ros2"))
    seq = tmp_path / "out" / "run"
    seq.mkdir(parents=True)
    _hand_made(seq, "tf__odom__base_link", "preprocess")
    before = _tree(seq)
    with pytest.raises(ValueError, match="'tf__odom__base_link'"):
        extract_bag(info, ["/tf"], tmp_path / "out")
    assert _tree(seq) == before


@pytest.mark.parametrize("workers", [1, 2])
def test_the_command_line_keeps_a_channel_no_extraction_wrote(tmp_path, workers, capsys):
    """Follow-up of RR-02, through the command line, one bag of two concerned."""
    from apairo_ros.cli import main

    for name in "ab":
        write_tiny_bag(tmp_path / "in" / f"{name}.bag", "ros1")
    out = tmp_path / "out"
    seq, _ = extract_bag(read_bag_info(tmp_path / "in" / "a.bag"), [IMU_TOPIC], out)
    _hand_made(seq, "lidar", "preprocess")
    before = _tree(seq)
    with pytest.raises(SystemExit) as stop:
        main(["-i", str(tmp_path / "in"), "-o", str(out), "-t", LIDAR_TOPIC, "-w", str(workers)])
    assert stop.value.code == 1
    assert "no extraction wrote" in " ".join(capsys.readouterr().out.split())
    assert _tree(seq) == before
    assert (out / "b" / "lidar" / "timestamps.txt").is_file()


def test_a_channel_an_extraction_wrote_can_be_extracted_again(tmp_path):
    """Every released version names the topic in the channel's metadata.yaml,
    whether or not the channel is still declared."""
    info = _tiny(tmp_path)
    seq, _ = extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], tmp_path / "out")
    (seq / ".apairo" / "channels.yaml").unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], tmp_path / "out")
    (seq / "lidar").rename(tmp_path / "moved")  # removed by hand, still declared
    extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    assert len(list((seq / "lidar").glob("*.npy"))) == LIDAR_COUNT


def test_a_raw_channel_that_lost_its_metadata_is_replaced_and_said_so(tmp_path):
    """Nothing tells for sure who wrote it, but the sequence's extraction lists
    it: extracted again as before, with a warning."""
    info = _tiny(tmp_path)
    seq, _ = extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    (seq / "lidar" / "metadata.yaml").unlink()
    with pytest.warns(UserWarning, match="'lidar'.*metadata.yaml"):
        extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    assert (seq / "lidar" / "metadata.yaml").is_file()


@pytest.mark.parametrize("ids", [["cam_left", "cam_right", "cam_right"], ["", "cam", "cam"]])
def test_a_topic_whose_frame_id_changes_is_not_labelled_with_the_first(tmp_path, ids):
    ts = _store("ros2")
    msgs = []
    for i, fid in enumerate(ids):
        msg = _imu_msg(ts, "ros2", (i + 1) * S)
        msg.header.frame_id = fid
        msgs.append((IMU_TOPIC, IMU, (i + 1) * S, msg))
    bag = _write(tmp_path / "bag", msgs, ts=ts)
    with pytest.warns(UserWarning, match="frame_id.*cam"):
        seq, _ = extract_bag(read_bag_info(bag), [IMU_TOPIC], tmp_path / "out")
    (channel,) = read_config(seq)["channels"].values()
    assert "frame" not in channel


def test_a_leading_slash_is_not_another_frame_id(tmp_path):
    ts = _store("ros2")
    msgs = []
    for i, fid in enumerate(["/imu", "imu"]):
        msg = _imu_msg(ts, "ros2", (i + 1) * S)
        msg.header.frame_id = fid
        msgs.append((IMU_TOPIC, IMU, (i + 1) * S, msg))
    bag = _write(tmp_path / "bag", msgs, ts=ts)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*frame_id")
        seq, _ = extract_bag(read_bag_info(bag), [IMU_TOPIC], tmp_path / "out")
    (channel,) = read_config(seq)["channels"].values()
    assert channel["frame"] == "imu"


def test_a_header_stamp_is_the_float_of_its_nanoseconds(tmp_path):
    """``ns / 1e9``, as for the receive time and apairo's own clocks: one instant
    is one float, or an exact match takes the row before."""
    from apairo_ros.bag_dataset import _header_stamp
    from apairo_ros.live.node import _header_time

    stamps = [1_403_636_579_758_555_392 + 1_000_003 * i for i in range(200)]
    want = [ns / 1e9 for ns in stamps]
    msgs = [
        SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
            sec=ns // 10**9, nanosec=ns % 10**9)))
        for ns in stamps
    ]
    assert [_header_stamp(m) for m in msgs] == want
    assert [_header_time(m) for m in msgs] == want

    ts = _store("ros2")
    events = [("/tf", TF, ns, _tf_message(ts, "ros2", ns)) for ns in stamps]
    bag = _write(tmp_path / "bag", events, ts=ts)
    seq, _ = extract_bag(read_bag_info(bag), ["/tf"], tmp_path / "out")
    clocks = [np.loadtxt(f).tolist() for f in seq.glob("tf*/timestamps.txt")]
    assert clocks == [want, want]  # one per edge


@pytest.mark.parametrize("header_ns, far", [(35 * S, True), (0, True), (1_782_735_700 * S, False)])
def test_a_tf_clock_far_from_the_receive_time_warns(tmp_path, header_ns, far):
    """Simulated time in the headers, wall clock in the bag: the edges pair with
    no other channel, and nothing said so."""
    ts, wall = _store("ros2"), 1_782_735_705 * S
    events = [
        ("/tf", TF, wall + i * S, _tf_message(ts, "ros2", 0, header_ns=header_ns + i * S))
        for i in range(3)
    ]
    bag = _write(tmp_path / "bag", events, ts=ts)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        extract_bag(read_bag_info(bag), ["/tf"], tmp_path / "out")
    said = [str(w.message) for w in caught if "/tf" in str(w.message)]
    assert len(said) == (1 if far else 0), said
    assert not far or "header.stamp" in said[0]
