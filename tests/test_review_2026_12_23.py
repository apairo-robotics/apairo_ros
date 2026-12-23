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


def _add_labels(seq):
    """A channel made outside the extraction, called like an absent topic."""
    d = seq / "labels"
    d.mkdir()
    np.save(d / "labels.npy", np.arange(LIDAR_COUNT))
    np.savetxt(d / "timestamps.txt", np.arange(LIDAR_COUNT))
    register_channel(seq, "labels", "npy", sources=["lidar"])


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


class _Twice(FramePreprocessor):
    input_keys = ["lidar"]
    output_key = "feat"

    def __call__(self, sample):
        return sample.data["lidar"] * 2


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
