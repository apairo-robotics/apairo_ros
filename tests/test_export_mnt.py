"""MNT export: from the extracted sequence and straight from the bag, the
mission is written by the extractor alone (the MNT reader left apairo's core)."""
from __future__ import annotations

import numpy as np
import pytest

from apairo_ros import MntExportConfig
from apairo_ros.bag import read_bag_info
from apairo_ros.runner import run_extraction

from conftest import CLOUD_POINTS, IMU_TOPIC, LIDAR_COUNT, LIDAR_TOPIC, write_tiny_bag

zarr = pytest.importorskip("zarr")


@pytest.mark.parametrize("keep_channels", [True, False], ids=["from_sequence", "from_bag"])
def test_mnt_mission_written(tmp_path, fmt, keep_channels):
    bag = read_bag_info(
        write_tiny_bag(tmp_path / ("seq.bag" if fmt == "ros1" else "seq"), fmt)
    )
    config = MntExportConfig(points_channel="lidar", output_dir=tmp_path / "mnt")
    results = run_extraction(
        [bag],
        [LIDAR_TOPIC, IMU_TOPIC],
        tmp_path / "apairo" if keep_channels else None,
        mnt_config=config,
        workers=1,
    )
    assert [err for _, _, err in results] == [None]

    mission = tmp_path / "mnt" / bag.path.stem
    points = np.asarray(zarr.open(str(mission / "points.zarr"), mode="r"))
    assert points.shape == (LIDAR_COUNT, *CLOUD_POINTS.shape)
    np.testing.assert_array_equal(points[0], CLOUD_POINTS)
    assert (mission / "metadata.yaml").is_file()


# ------------------------------------------------------- Review 2026-12-09

import dataclasses  # noqa: E402
import tarfile  # noqa: E402
import warnings  # noqa: E402

import yaml  # noqa: E402

from apairo_ros.export_mnt import export_to_mnt, extract_bag_to_mnt  # noqa: E402
from conftest import _cloud_msg  # noqa: E402
from rosbags.typesys import Stores, get_typestore  # noqa: E402

_TS = get_typestore(Stores.ROS2_HUMBLE)


def _odom_msg(x, ns=0):
    t = _TS.types
    P, Q = t["geometry_msgs/msg/Point"], t["geometry_msgs/msg/Quaternion"]
    Pose, PWC = t["geometry_msgs/msg/Pose"], t["geometry_msgs/msg/PoseWithCovariance"]
    Tw, TWC = t["geometry_msgs/msg/Twist"], t["geometry_msgs/msg/TwistWithCovariance"]
    V = t["geometry_msgs/msg/Vector3"]
    Header, Time = t["std_msgs/msg/Header"], t["builtin_interfaces/msg/Time"]
    return t["nav_msgs/msg/Odometry"](
        header=Header(stamp=Time(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="odom"),
        child_frame_id="base",
        pose=PWC(
            pose=Pose(position=P(x=x, y=0.0, z=0.0), orientation=Q(x=0.0, y=0.0, z=0.0, w=1.0)),
            covariance=np.zeros(36),
        ),
        twist=TWC(
            twist=Tw(linear=V(x=0.0, y=0.0, z=0.0), angular=V(x=0.0, y=0.0, z=0.0)),
            covariance=np.zeros(36),
        ),
    )


def _write_ros2_bag(path, events):
    """events: (topic, stamp_ns, message or raw bytes)."""
    from rosbags.rosbag2 import Writer

    with Writer(path, version=Writer.VERSION_LATEST) as w:
        conns = {}
        for topic, ns, msg in events:
            if topic not in conns:
                mt = "nav_msgs/msg/Odometry" if topic == "/odom" else (
                    "sensor_msgs/msg/Imu" if topic == "/imu" else "sensor_msgs/msg/PointCloud2"
                )
                conns[topic] = w.add_connection(topic, mt, typestore=_TS)
            raw = msg if isinstance(msg, bytes) else _TS.serialize_cdr(msg, msg.__msgtype__)
            w.write(conns[topic], ns, raw)
    return path


T0 = 10**9


def _lidar_odom_bag(path, n_lidar=5, n_odom=25):
    events = [("/lidar", T0 + k * 10**8, _cloud_msg(_TS, "ros2", T0 + k * 10**8)) for k in range(n_lidar)]
    events += [("/odom", T0 + j * 2 * 10**7, _odom_msg(float(j))) for j in range(n_odom)]
    return _write_ros2_bag(path, sorted(events, key=lambda e: e[1]))


def _zarr(mission, *parts):
    return np.asarray(zarr.open(str(mission.joinpath(*parts)), mode="r"))


def test_the_mission_is_not_written_into_a_ros2_bag(tmp_path):
    """Review 2026-12-09 (ROS-03): the mission directory being the bag itself
    would overwrite its metadata.yaml."""
    bag = read_bag_info(_lidar_odom_bag(tmp_path / "run_42"))
    before = (bag.path / "metadata.yaml").read_bytes()
    with pytest.raises(ValueError, match="ROS 2 bag"):
        extract_bag_to_mnt(bag, bag.path, "/lidar", None, None)
    seq = tmp_path / "seq"
    (seq / "lidar").mkdir(parents=True)
    np.save(seq / "lidar" / "000000.npy", CLOUD_POINTS)
    with pytest.raises(ValueError, match="ROS 2 bag"):
        export_to_mnt(seq, bag.path, MntExportConfig(points_channel="lidar"))
    assert (bag.path / "metadata.yaml").read_bytes() == before
    assert not (bag.path / "points.zarr").exists()


def test_unreadable_messages_are_counted_not_lost_or_fatal(tmp_path):
    """Review 2026-12-09 (ROS-05): as extract_bag, the direct export keeps the
    readable messages, reports the others and records them in metadata.yaml."""
    good = lambda k: ("/lidar", T0 + k * 10**8, _cloud_msg(_TS, "ros2", T0 + k * 10**8))
    cut = _cloud_msg(_TS, "ros2", T0 + 2 * 10**8)
    cut = dataclasses.replace(cut, data=cut.data[:-1])
    events = [
        good(0),
        ("/lidar", T0 + 10**8, b"\x00\x01\x00\x00"),
        ("/lidar", T0 + 2 * 10**8, cut),
        good(3),
    ]
    bag = read_bag_info(_write_ros2_bag(tmp_path / "bag", events))
    with pytest.warns(UserWarning, match="could not be read"):
        skipped = extract_bag_to_mnt(bag, tmp_path / "m", "/lidar", None, None)
    assert len(skipped) == 1 and skipped[0].startswith("/lidar (2 message(s)")
    assert _zarr(tmp_path / "m", "points.zarr").shape[0] == 2
    meta = yaml.safe_load((tmp_path / "m" / "metadata.yaml").read_text())
    assert meta["dropped_messages"]["/lidar"]["count"] == 2


def test_roles_are_written_on_the_reference_clock_from_the_bag(tmp_path):
    """Review 2026-12-09 (ROS-09): 5 clouds at 10 Hz, 25 poses at 50 Hz."""
    bag = read_bag_info(_lidar_odom_bag(tmp_path / "bag"))
    extract_bag_to_mnt(bag, tmp_path / "m", "/lidar", None, "/odom")
    m = tmp_path / "m"
    assert _zarr(m, "points.zarr").shape[0] == 5
    ts = _zarr(m, "trajectory.zarr", "timestamps.zarr")
    np.testing.assert_allclose(ts, 1.0 + 0.1 * np.arange(5))
    pos = _zarr(m, "trajectory.zarr", "positions.zarr")
    np.testing.assert_array_equal(pos[:, 0], 5.0 * np.arange(5))  # the pose at the cloud's instant


def _sequence(root, n_lidar=5, n_odom=25, odom_cols=7, msgtype=None):
    (root / "lidar").mkdir(parents=True)
    for k in range(n_lidar):
        np.save(root / "lidar" / f"{k:06d}.npy", CLOUD_POINTS + k)
    np.savetxt(root / "lidar" / "timestamps.txt", 1.0 + 0.1 * np.arange(n_lidar))
    (root / "odom").mkdir()
    data = np.zeros((n_odom, odom_cols))
    data[:, 0] = np.arange(n_odom)
    if odom_cols >= 7:
        data[:, 6] = 1.0
    np.save(root / "odom" / "odom.npy", data)
    np.savetxt(root / "odom" / "timestamps.txt", 1.0 + 0.02 * np.arange(n_odom))
    if msgtype:
        (root / "odom" / "metadata.yaml").write_text(yaml.dump({"msgtype": msgtype}))
    return root


def test_roles_are_written_on_the_reference_clock_from_the_sequence(tmp_path):
    seq = _sequence(tmp_path / "seq")
    cfg = MntExportConfig(points_channel="lidar", odometry_channel="odom")
    export_to_mnt(seq, tmp_path / "m", cfg)
    m = tmp_path / "m"
    pos = _zarr(m, "trajectory.zarr", "positions.zarr")
    np.testing.assert_array_equal(pos[:, 0], 5.0 * np.arange(5))
    np.testing.assert_allclose(_zarr(m, "trajectory.zarr", "timestamps.zarr"), 1.0 + 0.1 * np.arange(5))


def test_a_reference_frame_with_no_sample_near_it_is_left_out(tmp_path):
    """Review 2026-12-09, relecture: poses stop at 1.18 s, clouds go to 1.4 s:
    the two last frames are left out, with a warning and a count."""
    seq = _sequence(tmp_path / "seq", n_odom=10)
    cfg = MntExportConfig(points_channel="lidar", odometry_channel="odom", sync_tolerance=0.1)
    with pytest.warns(UserWarning, match="2 points frame"):
        export_to_mnt(seq, tmp_path / "m", cfg)
    m = tmp_path / "m"
    assert _zarr(m, "points.zarr").shape[0] == 3
    np.testing.assert_allclose(_zarr(m, "trajectory.zarr", "timestamps.zarr"), 1.0 + 0.1 * np.arange(3))
    assert yaml.safe_load((m / "metadata.yaml").read_text())["unmatched_frames"] == 2


def test_a_role_with_no_sample_near_any_reference_frame_is_refused(tmp_path):
    seq = _sequence(tmp_path / "seq")
    np.savetxt(seq / "odom" / "timestamps.txt", 100.0 + 0.02 * np.arange(25))
    cfg = MntExportConfig(points_channel="lidar", odometry_channel="odom", sync_tolerance=0.1)
    with pytest.raises(ValueError, match="sync_tolerance"):
        export_to_mnt(seq, tmp_path / "m", cfg)


def test_mnt_only_run_uses_the_configured_tolerance_and_reports_unreadable(tmp_path):
    """Review 2026-12-09, relecture: run_extraction(output_dir=None) passes
    sync_tolerance on and returns the messages it could not read."""
    from apairo_ros.runner import run_extraction

    bag = read_bag_info(_lidar_odom_bag(tmp_path / "bag", n_lidar=10, n_odom=1))
    cfg = MntExportConfig(
        points_channel="lidar", odometry_channel="odom",
        sync_tolerance=2.0, output_dir=tmp_path / "m",
    )
    res = run_extraction([bag], ["/lidar", "/odom"], None, mnt_config=cfg, workers=1)
    assert res[0][2] is None
    assert _zarr(tmp_path / "m" / "bag", "points.zarr").shape[0] == 10


def test_mnt_only_run_reports_a_truncated_cloud(tmp_path):
    """Review 2026-12-09, relecture: the unreadable message of a MNT-only run
    comes back in the run's result, not only in a worker's stderr."""
    from apairo_ros.runner import run_extraction

    msgs = [_cloud_msg(_TS, "ros2", T0 + k * 10**8) for k in range(3)]
    msgs[1] = dataclasses.replace(msgs[1], data=msgs[1].data[:-1])
    events = [("/lidar", T0 + k * 10**8, m) for k, m in enumerate(msgs)]
    bag = read_bag_info(_write_ros2_bag(tmp_path / "bag", events))
    cfg = MntExportConfig(points_channel="lidar", output_dir=tmp_path / "m")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_extraction([bag], ["/lidar"], None, mnt_config=cfg, workers=1)
    assert "could not be read" in res[0][1][0]


def test_images_that_cannot_be_stored_as_jpeg_are_refused_before_any_write(tmp_path):
    """Review 2026-12-09 (ROS-12): a 16-bit image is refused, not clipped."""
    seq = tmp_path / "seq"
    (seq / "lidar").mkdir(parents=True)
    for k in range(2):
        np.save(seq / "lidar" / f"{k:06d}.npy", CLOUD_POINTS)
    (seq / "cam").mkdir()
    for k in range(2):
        np.save(seq / "cam" / f"{k:06d}.npy", np.full((4, 5, 3), 300 * (k + 1), np.uint16))
    cfg = MntExportConfig(points_channel="lidar", image_channel="cam")
    with pytest.raises(TypeError, match="uint8"):
        export_to_mnt(seq, tmp_path / "m", cfg)
    assert not (tmp_path / "m" / "points.zarr").exists()


@pytest.mark.parametrize("width", [4, 64])
def test_mono_images_are_exported(tmp_path, width):
    seq = tmp_path / "seq"
    (seq / "cam").mkdir(parents=True)
    for k in range(3):
        np.save(seq / "cam" / f"{k:06d}.npy", np.full((6, width), 10 * k, np.uint8))
    export_to_mnt(seq, tmp_path / "m", MntExportConfig(image_channel="cam"))
    with tarfile.open(tmp_path / "m" / "images.tar") as tf:
        assert len(tf.getmembers()) == 3


def test_positions_and_point_dtypes_keep_their_precision(tmp_path):
    """Review 2026-12-09 (ROS-13): UTM metres and epoch times survive."""
    seq = _sequence(tmp_path / "seq", n_lidar=3, n_odom=3)
    odom = np.load(seq / "odom" / "odom.npy")
    odom[:, 0] = 4_480_000.0 + 0.1 * np.arange(3)
    np.save(seq / "odom" / "odom.npy", odom)
    np.savetxt(seq / "odom" / "timestamps.txt", 1.0 + 0.1 * np.arange(3))
    for k in range(3):
        np.save(seq / "lidar" / f"{k:06d}.npy",
                np.array([[1.0, 2.0, 3.0, 1.7e9 + 0.1 * k]], np.float64))
    cfg = MntExportConfig(points_channel="lidar", odometry_channel="odom")
    export_to_mnt(seq, tmp_path / "m", cfg)
    pos = _zarr(tmp_path / "m", "trajectory.zarr", "positions.zarr")
    assert pos.dtype == np.float64
    np.testing.assert_array_equal(pos[:, 0], 4_480_000.0 + 0.1 * np.arange(3))
    pts = _zarr(tmp_path / "m", "points.zarr")
    assert pts.dtype == np.float64
    np.testing.assert_array_equal(pts[:, 0, 3], 1.7e9 + 0.1 * np.arange(3))


def test_an_odometry_role_must_be_a_pose(tmp_path):
    """Review 2026-12-09 (ROS-23): an Imu is not a trajectory."""
    seq = _sequence(tmp_path / "seq", msgtype="sensor_msgs/msg/Imu")
    cfg = MntExportConfig(odometry_channel="odom")
    with pytest.raises(ValueError, match="pose"):
        export_to_mnt(seq, tmp_path / "m", cfg)
    seq6 = _sequence(tmp_path / "seq6", odom_cols=6)
    with pytest.raises(ValueError, match="pose"):
        export_to_mnt(seq6, tmp_path / "m6", cfg)

    imu_bag = _write_ros2_bag(
        tmp_path / "bag",
        [("/imu", T0 + k * 10**8, __import__("conftest")._imu_msg(_TS, "ros2", T0)) for k in range(3)],
    )
    with pytest.raises(ValueError, match="pose"):
        extract_bag_to_mnt(read_bag_info(imu_bag), tmp_path / "m2", None, None, "/imu")
