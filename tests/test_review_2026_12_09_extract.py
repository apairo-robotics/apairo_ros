"""Defects found by the Review 2026-12-09 in offline extraction."""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from apairo_ros.bag import read_bag_info
from apairo_ros.extract import extract_bag

from conftest import IMU_TOPIC, LIDAR_COUNT, LIDAR_TOPIC, write_tiny_bag


def _info(path, fmt="ros1"):
    return read_bag_info(write_tiny_bag(path, fmt))


def test_topics_absent_from_the_bag_touch_nothing(tmp_path):
    """Review 2026-12-09 (ROS-01): no requested topic in the bag -> the bag is
    not read and an earlier extraction of the sequence stays intact."""
    info = _info(tmp_path / "run.bag")
    seq, _ = extract_bag(info, [LIDAR_TOPIC], tmp_path / "out")
    before = sorted(p.name for p in (seq / "lidar").iterdir())
    seq2, skipped = extract_bag(info, ["/ouster/point"], tmp_path / "out")
    assert seq2 == seq and skipped == ["/ouster/point"]
    assert sorted(p.name for p in (seq / "lidar").iterdir()) == before
    assert not (seq / "imu").exists()


def test_absent_topics_create_no_sequence(tmp_path):
    """Review 2026-12-09 (ROS-01): nothing to extract, nothing created."""
    info = _info(tmp_path / "run.bag")
    extract_bag(info, ["/nope"], tmp_path / "out")
    assert not (tmp_path / "out" / "run").exists()


def test_a_second_bag_of_the_same_name_is_refused(tmp_path):
    """Review 2026-12-09 (ROS-08): another bag of the same name extracted
    later into the same output would mix two recordings in one sequence."""
    day1 = _info(tmp_path / "day1" / "run.bag")
    day2 = _info(tmp_path / "day2" / "run.bag")
    extract_bag(day1, [LIDAR_TOPIC, IMU_TOPIC], tmp_path / "out")
    with pytest.raises(ValueError, match="already holds an extraction of .*day1"):
        extract_bag(day2, [LIDAR_TOPIC], tmp_path / "out")
    meta = yaml.safe_load((tmp_path / "out" / "run" / "metadata.yaml").read_text())
    assert "day1" in meta["bag"]
    # the same bag again is the idempotent re-extraction, still allowed
    extract_bag(day1, [LIDAR_TOPIC], tmp_path / "out")


def _loadable(out):
    from apairo.dataset.raw import RawDataset

    return RawDataset(out)


def test_a_failed_reextraction_keeps_the_earlier_one(tmp_path, monkeypatch):
    """Review 2026-12-09 (ROS-04): a re-extraction that fails leaves the
    previous output and its declarations, not a dataset that cannot load."""
    import apairo_ros.extract as extract
    from apairo.dataset.raw import RawDataset

    info = _info(tmp_path / "run.bag")
    out = tmp_path / "out"
    seq, _ = extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    RawDataset.init(out, merge=True)

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(extract, "_write_tf_calibration", boom)
    with pytest.raises(KeyboardInterrupt):
        extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    assert len(list((seq / "lidar").glob("*.npy"))) == LIDAR_COUNT
    assert len(np.loadtxt(seq / "lidar" / "timestamps.txt")) == LIDAR_COUNT
    assert (seq / "imu" / "imu.npy").is_file()
    assert [p.name for p in seq.iterdir() if p.name.startswith(".extract")] == []
    assert len(RawDataset(out)) > 0


def test_a_failed_first_extraction_declares_nothing(tmp_path, monkeypatch):
    """Review 2026-12-09 (ROS-04): channels registered before the failure do
    not stay declared in a sequence that no longer has their folders."""
    import apairo_ros.extract as extract

    info = _info(tmp_path / "run.bag")
    monkeypatch.setattr(
        extract, "_write_tf_calibration", lambda *a: (_ for _ in ()).throw(RuntimeError("x"))
    )
    with pytest.raises(RuntimeError):
        extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], tmp_path / "out")
    assert not (tmp_path / "out" / "run").exists()


def test_a_topic_without_readable_frames_drops_its_old_channel(tmp_path, monkeypatch):
    """Review 2026-12-09 (ROS-14): re-extracting a topic whose messages are all
    unreadable must not serve the frames of the earlier extraction."""
    import apairo_ros.extract as extract
    from apairo.core.config import read_config

    info = _info(tmp_path / "run.bag")
    out = tmp_path / "out"
    seq, _ = extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    real = extract.convert_message

    def unreadable(msg, msgtype):
        if msgtype.endswith("PointCloud2"):
            raise ValueError("truncated cloud")
        return real(msg, msgtype)

    monkeypatch.setattr(extract, "convert_message", unreadable)
    extract_bag(info, [LIDAR_TOPIC, IMU_TOPIC], out)
    assert not (seq / "lidar").exists()
    assert "lidar" not in read_config(seq)["channels"]
    assert "imu" in read_config(seq)["channels"]


def test_compressed_depth_32fc1_is_returned_in_metres():
    """Review 2026-12-09 (ROS-10): a 32FC1 compressedDepth stores a quantised
    inverse depth; its header parameters turn it back into metres."""
    import io
    import struct
    from types import SimpleNamespace

    from PIL import Image

    from apairo_ros.converters import convert_message

    depth = np.array([[0.5, 1.0, 2.0], [4.0, 8.0, np.nan]], dtype=np.float32)
    quant_a = 100.0 * 101.0
    quant_b = 1.0 - quant_a / 10.0
    inv = np.zeros(depth.shape, np.uint16)
    ok = np.isfinite(depth)
    inv[ok] = (quant_a / depth[ok] + quant_b).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(inv).save(buf, format="PNG")
    data = struct.pack("<iff", 0, quant_a, quant_b) + buf.getvalue()
    msg = SimpleNamespace(format="32FC1; compressedDepth", data=data)
    out = convert_message(msg, "sensor_msgs/msg/CompressedImage")
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, depth, rtol=0.03)


# ── preprocessors ─────────────────────────────────────────────────────────────

apairo = pytest.importorskip("apairo")


class _Pair(apairo.FramePreprocessor):
    input_keys = ["points", "other"]
    output_key = "pair"

    def __call__(self, sample):
        return np.zeros(1)


class _One(apairo.FramePreprocessor):
    input_keys = ["points"]
    output_key = "one"

    def __call__(self, sample):
        return np.zeros(1)


def _sequence(root, offset=0.0, n=5, other_n=None):
    from apairo.core.config import register_raw_channel

    root.mkdir(parents=True)
    for name, shift, count in (("a", 0.0, n), ("b", offset, other_n or n)):
        d = root / name
        d.mkdir()
        for i in range(count):
            np.save(d / f"{i:06d}.npy", np.zeros((2, 3), np.float32))
        np.savetxt(d / "timestamps.txt", 1.7e9 + shift + 0.1 * np.arange(count))
        register_raw_channel(root, name, "npys")
    return root


def test_the_one_clock_check_compares_instants_at_epoch_times(tmp_path):
    """Review 2026-12-09 (ROS-11): at epoch times the relative tolerance hid
    shifts of hours; two channels 0.35 s apart are not on one clock."""
    from apairo_ros.preprocess import PreprocessConfig, run_preprocessors

    cfg = PreprocessConfig(_Pair, "pair", {"points": "a", "other": "b"})
    run_preprocessors(_sequence(tmp_path / "same"), [cfg])
    with pytest.raises(ValueError, match="not on the same clock"):
        run_preprocessors(_sequence(tmp_path / "shifted", offset=0.35), [cfg])


def test_a_preprocessor_cannot_overwrite_an_extracted_channel(tmp_path):
    """Review 2026-12-09 (ROS-02): output=<extracted channel> replaced the raw
    frames with the preprocessor's result."""
    from apairo_ros.preprocess import PreprocessConfig, run_preprocessors

    seq = _sequence(tmp_path / "seq")
    cfg = PreprocessConfig(_One, "a", {"points": "a"})
    with pytest.raises(ValueError, match="extracted channel"):
        run_preprocessors(seq, [cfg])
    assert np.load(seq / "a" / "000000.npy").shape == (2, 3)


def test_a_preprocessor_rerun_leaves_no_frame_of_the_longer_run(tmp_path):
    """Review 2026-12-09 (ROS-14): a shorter re-run left the extra frames of
    the earlier output, which no longer matched its timestamps."""
    from apairo_ros.preprocess import PreprocessConfig, run_preprocessors

    seq = _sequence(tmp_path / "seq", n=5)
    cfg = PreprocessConfig(_One, "one", {"points": "a"})
    run_preprocessors(seq, [cfg])
    for i in (2, 3, 4):
        (seq / "a" / f"{i:06d}.npy").unlink()
    np.savetxt(seq / "a" / "timestamps.txt", 1.7e9 + 0.1 * np.arange(2))
    run_preprocessors(seq, [cfg])
    assert len(list((seq / "one").glob("*.npy"))) == 2


def test_a_killed_worker_fails_its_bags_and_the_dataset_is_finalized(tmp_path, monkeypatch):
    """Review 2026-12-09 (ROS-17): a worker killed by the OOM killer raised
    BrokenProcessPool out of run_extraction and left the dataset unfinalized."""
    import os
    import time

    import apairo_ros.runner as runner

    bags = [_info(tmp_path / "in" / f"{n}.bag") for n in ("a", "b")]
    real = runner._do_bag

    def kill_b(bag, *args):
        if bag.path.stem == "b":
            time.sleep(1.5)  # let "a" finish first
            os._exit(137)
        return real(bag, *args)

    monkeypatch.setattr(runner, "_do_bag", kill_b)
    seen = []
    results = runner.run_extraction(
        bags, [LIDAR_TOPIC], tmp_path / "out", workers=2,
        on_bag_done=lambda name, sk, err: seen.append(name),
    )
    by_name = {name: err for name, _, err in results}
    assert sorted(by_name) == ["a.bag", "b.bag"] == sorted(seen)
    assert by_name["b.bag"] and "BrokenProcessPool" in by_name["b.bag"]
    assert (tmp_path / "out" / ".apairo" / "dataset.yaml").is_file()
