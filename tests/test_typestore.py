"""A ROS 2 sqlite3 bag without message definitions."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from apairo_ros import BagDataset
from apairo_ros.bag import read_bag_info
from apairo_ros.extract import extract_bag


def _old_bag(tmp_path):
    from rosbags.typesys import Stores, get_typestore

    s = get_typestore(Stores.ROS2_HUMBLE)
    T = s.types
    bag = tmp_path / "old"
    bag.mkdir()
    db = sqlite3.connect(bag / "old_0.db3")
    db.executescript(
        "CREATE TABLE schema(schema_version INTEGER PRIMARY KEY,ros_distro TEXT NOT NULL);"
        "INSERT INTO schema VALUES (3, 'humble');"
        "CREATE TABLE metadata(id INTEGER PRIMARY KEY,metadata_version INTEGER NOT NULL,metadata TEXT NOT NULL);"
        "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,type TEXT NOT NULL,"
        "serialization_format TEXT NOT NULL,offered_qos_profiles TEXT NOT NULL);"
        "CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER NOT NULL,timestamp INTEGER NOT NULL, data BLOB NOT NULL);"
        "INSERT INTO topics VALUES (1, 'imu', 'sensor_msgs/msg/Imu', 'cdr', '');"
    )
    v = T["geometry_msgs/msg/Vector3"](x=0.0, y=0.0, z=9.81)
    for i in range(3):
        t = 1_700_000_000_000_000_000 + i * 10_000_000
        msg = T["sensor_msgs/msg/Imu"](
            header=T["std_msgs/msg/Header"](
                stamp=T["builtin_interfaces/msg/Time"](sec=t // 10**9, nanosec=t % 10**9),
                frame_id="imu"),
            orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
            orientation_covariance=np.zeros(9), angular_velocity=v,
            angular_velocity_covariance=np.zeros(9), linear_acceleration=v,
            linear_acceleration_covariance=np.zeros(9))
        db.execute("INSERT INTO messages VALUES (?, 1, ?, ?)",
                   (i + 1, t, bytes(s.serialize_cdr(msg, "sensor_msgs/msg/Imu"))))
    db.commit()
    db.close()
    (bag / "metadata.yaml").write_text(
        "rosbag2_bagfile_information:\n  version: 5\n  storage_identifier: sqlite3\n"
        "  duration: {nanoseconds: 20000000}\n"
        "  starting_time: {nanoseconds_since_epoch: 1700000000000000000}\n"
        "  message_count: 3\n  topics_with_message_count:\n"
        "    - topic_metadata: {name: imu, type: sensor_msgs/msg/Imu, serialization_format: cdr, offered_qos_profiles: \"\"}\n"
        "      message_count: 3\n  compression_format: \"\"\n  compression_mode: \"\"\n"
        "  relative_file_paths: [old_0.db3]\n  files:\n    - path: old_0.db3\n"
        "      starting_time: {nanoseconds_since_epoch: 1700000000000000000}\n"
        "      duration: {nanoseconds: 20000000}\n      message_count: 3\n")
    return bag


def test_bag_without_definitions_is_read(tmp_path):
    """Friction F-33, cas concrets 2026-12-09."""
    bag = _old_bag(tmp_path)
    assert read_bag_info(bag).message_count == 3
    assert "imu" in BagDataset(bag, topics=["imu"]).topics
    seq, skipped = extract_bag(read_bag_info(bag), ["imu"], tmp_path / "out")
    assert skipped == [] and (seq / "imu").is_dir()


def test_unknown_typestore_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown typestore"):
        BagDataset(_old_bag(tmp_path), topics=["imu"], typestore="nope")
