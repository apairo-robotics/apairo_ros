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
