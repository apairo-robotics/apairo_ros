"""LiveSource and ChainNode give, message by message, the frames the same
chain gives offline on a recording of the same messages."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from apairo import Compose, Sample
from apairo.dataset.stream import StreamDataset

pytest.importorskip("apairo.core.chain", reason="apairo_ros.live needs apairo >= 0.10")

from apairo_ros.live import ChainNode, LiveSource  # noqa: E402


class Scale:
    def __init__(self, k):
        self.k = k

    def __call__(self, x):
        return x * self.k


class Jitter:
    inference = False

    def __call__(self, x):
        return x + 1e6


class Stack:
    input_keys = ["lidar"]
    output_keys = ["lidar"]

    def __call__(self, samples):
        data = dict(samples[-1].data)
        data["lidar"] = np.concatenate([np.asarray(s.data["lidar"]) for s in samples])
        return Sample(data=data, timestamp=samples[-1].timestamp)


class Score:
    input_keys = ["lidar", "imu"]
    output_keys = ["score"]

    def __call__(self, s):
        s.data["score"] = float(
            np.asarray(s.data["lidar"]).sum() + np.asarray(s.data["imu"]).sum()
        )
        return s


def _messages(n=20, seed=0):
    """Interleaved lidar (10 Hz) and imu (~33 Hz, jittered) messages."""
    rng = np.random.default_rng(seed)
    msgs = [("lidar", 0.1 * i, rng.normal(size=(5, 3))) for i in range(n)]
    t_imu = np.cumsum(rng.uniform(0.02, 0.04, size=3 * n))
    msgs += [("imu", float(t), rng.normal(size=6)) for t in t_imu]
    msgs.sort(key=lambda m: m[1])
    return msgs


def _recording(msgs):
    streams = {}
    for c, t, v in msgs:
        streams.setdefault(c, ([], []))
        streams[c][0].append(t)
        streams[c][1].append(v)
    return StreamDataset({c: (np.asarray(ts), vs) for c, (ts, vs) in streams.items()})


def _deployed(msgs, method="previous", size=3):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ds = _recording(msgs).synchronize(reference="lidar", method={"imu": method})
        ds = ds.window(size=size, reduce=Stack())
        ds = ds.transform("lidar", Compose([Scale(2.0), Jitter()]), in_place=False)
        ds = ds.transform(Score(), in_place=False)
        return ds.inference("score")


def test_live_frames_equal_the_offline_frames():
    msgs = _messages()
    deployed = _deployed(msgs)
    offline = {
        deployed[i].timestamp: deployed[i].data["score"] for i in range(len(deployed))
    }

    live = LiveSource(deployed)
    seen = {}
    for c, t, v in msgs:
        frame = live.push(c, t, v)
        if frame is not None:
            assert c == "lidar" and frame.timestamp == t
            seen[t] = frame.data["score"]
    assert seen == offline
    assert len(seen) >= len(msgs) // 4 - 1


def test_buffers_stay_bounded():
    msgs = _messages(n=200)
    live = LiveSource(_deployed(msgs[:80]))
    for c, t, v in msgs:
        live.push(c, t, v)
    assert live.history == 2 + 2
    # One more than the frames kept: the message that asks for the next frame.
    assert len(live._t["lidar"]) == live.history + 1
    assert len(live._t["imu"]) <= 4 * live.history


def _score_by_time(frames):
    return {frames[i].timestamp: frames[i].data["score"] for i in range(len(frames))}


def test_a_window_reaches_across_frames_a_tolerance_left_unmatched():
    # imu silent for 1.2 s: twelve lidar frames have no match within the
    # tolerance. The first windows after the gap reach back across it, to the
    # frames before; counting unmatched messages as history cut them short.
    msgs = [m for m in _messages(n=40) if not (m[0] == "imu" and 1.0 < m[1] < 2.2)]
    ds = (
        _recording(msgs)
        .synchronize(reference="lidar", method={"imu": "previous"}, tolerance=0.05)
        .window(size=3, reduce=Stack())
    )
    deployed = ds.transform(Score(), in_place=False).inference("score")
    offline = _score_by_time(deployed)

    live = LiveSource(deployed)
    seen = {}
    for c, t, v in msgs:
        frame = live.push(c, t, v)
        if frame is not None:
            seen[t] = frame.data["score"]

    assert seen == offline
    assert live.overflowed == 0


def test_max_buffer_bounds_a_channel_that_stays_silent():
    msgs = [m for m in _messages(n=200) if not (m[0] == "imu" and m[1] > 2.0)]
    ds = (
        _recording(msgs)
        .synchronize(reference="lidar", method={"imu": "previous"}, tolerance=0.05)
        .window(size=3, reduce=Stack())
    )
    deployed = ds.transform(Score(), in_place=False).inference("score")
    live = LiveSource(deployed, max_buffer=16)
    with pytest.warns(RuntimeWarning, match="max_buffer=16"):
        for c, t, v in msgs:
            live.push(c, t, v)
    assert len(live._t["lidar"]) <= 16 + 1
    assert live.overflowed > 0


def test_a_history_shorter_than_the_windows_is_refused():
    with pytest.raises(ValueError, match="shorter than the chain's windows"):
        LiveSource(_deployed(_messages()), history=1)


def test_a_non_causal_chain_is_refused():
    with pytest.raises(ValueError, match="causal.*method='previous'"):
        LiveSource(_deployed(_messages(), method="nearest"))


def test_late_messages_are_dropped_and_counted():
    live = LiveSource(_deployed(_messages()))
    live.push("imu", 1.0, np.zeros(6))
    with pytest.warns(RuntimeWarning, match="older"):
        assert live.push("imu", 0.5, np.zeros(6)) is None
    assert live.late == 1


def test_nothing_before_every_channel_has_spoken():
    live = LiveSource(_deployed(_messages()))
    assert live.push("lidar", 0.0, np.zeros((5, 3))) is None


def test_a_chain_without_synchronize_answers_every_message():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        rec = StreamDataset({"lidar": (np.arange(4) * 0.1, [np.ones((2, 3))] * 4)})
        deployed = rec.transform("lidar", Scale(3.0), in_place=False).inference("lidar")
    live = LiveSource(deployed)
    assert live.reference is None
    frame = live.push("lidar", 0.0, np.ones((2, 3)))
    np.testing.assert_array_equal(frame.data["lidar"], np.full((2, 3), 3.0))


# ------------------------------------------------------------ ChainNode


class _Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        clock = self

        class _Now:
            nanoseconds = int(round(clock.t * 1e9))

        return _Now()


class FakeNode:
    """What ChainNode uses of an rclpy Node."""

    def __init__(self):
        self.clock = _Clock()
        self.subs = {}

    def create_subscription(self, msg_class, topic, callback, qos):
        self.subs[topic] = callback
        return (topic, msg_class)

    def get_clock(self):
        return self.clock


def test_chain_node_replays_a_bag_as_bag_dataset_reads_it(tmp_path):
    """The node fed a bag's messages at their recorded times gives the
    frames the deployed chain gives on the same bag read in place."""
    rosbags = pytest.importorskip("rosbags")  # noqa: F841
    from apairo_ros import BagDataset
    from rosbags.highlevel import AnyReader

    bag = _write_bag(tmp_path / "bag")
    deployed = _deployed_on_bag(bag)
    expected = deployed.on(BagDataset(bag))
    offline = {
        expected[i].timestamp: expected[i].data["score"] for i in range(len(expected))
    }

    node, frames = FakeNode(), {}
    ts = _typestore()
    ChainNode(
        node,
        deployed,
        topics={
            "lidar": ("/lidar", ts.types["sensor_msgs/msg/PointCloud2"]),
            "imu": ("/imu", ts.types["sensor_msgs/msg/Imu"]),
        },
        on_output=lambda f: frames.__setitem__(f.timestamp, f.data["score"]),
    )
    with AnyReader([bag]) as reader:
        for conn, t_ns, raw in reader.messages():
            node.clock.t = t_ns / 1e9
            node.subs[conn.topic](reader.deserialize(raw, conn.msgtype))
    assert frames == offline and frames


def test_chain_node_needs_a_topic_per_channel():
    with pytest.raises(ValueError, match=r"\['imu'\]"):
        ChainNode(
            FakeNode(),
            _deployed(_messages()),
            topics={"lidar": ("/l", object)},
            on_output=print,
        )


# ---------------------------------------------------------------- bag


def _typestore():
    from rosbags.typesys import Stores, get_typestore

    return get_typestore(Stores.ROS2_HUMBLE)


def _write_bag(path):
    from rosbags.rosbag2 import Writer

    ts = _typestore()
    PC2, PF = (
        ts.types["sensor_msgs/msg/PointCloud2"],
        ts.types["sensor_msgs/msg/PointField"],
    )
    Imu, V3, Q = (
        ts.types["sensor_msgs/msg/Imu"],
        ts.types["geometry_msgs/msg/Vector3"],
        ts.types["geometry_msgs/msg/Quaternion"],
    )
    Header, Time = (
        ts.types["std_msgs/msg/Header"],
        ts.types["builtin_interfaces/msg/Time"],
    )
    rng = np.random.default_rng(1)

    def header(ns):
        return Header(stamp=Time(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="base")

    with Writer(path, version=Writer.VERSION_LATEST) as w:
        cl = w.add_connection("/lidar", PC2.__msgtype__, typestore=ts)
        ci = w.add_connection("/imu", Imu.__msgtype__, typestore=ts)
        events = [(10**9 + i * 10**8, "l") for i in range(8)]
        events += [(10**9 + 5 * 10**6 + i * 3 * 10**7, "i") for i in range(27)]
        for ns, kind in sorted(events):
            if kind == "l":
                pts = rng.normal(size=(4, 3)).astype(np.float32)
                fields = [
                    PF(name=n, offset=4 * k, datatype=7, count=1)
                    for k, n in enumerate("xyz")
                ]
                msg = PC2(
                    header=header(ns),
                    height=1,
                    width=4,
                    fields=fields,
                    is_bigendian=False,
                    point_step=12,
                    row_step=48,
                    data=np.frombuffer(pts.tobytes(), np.uint8),
                    is_dense=True,
                )
                w.write(cl, ns, ts.serialize_cdr(msg, PC2.__msgtype__))
            else:
                a = rng.normal(size=3)
                msg = Imu(
                    header=header(ns),
                    orientation=Q(x=0.0, y=0.0, z=0.0, w=1.0),
                    orientation_covariance=np.zeros(9),
                    angular_velocity=V3(x=a[0], y=a[1], z=a[2]),
                    angular_velocity_covariance=np.zeros(9),
                    linear_acceleration=V3(x=1.0, y=2.0, z=3.0),
                    linear_acceleration_covariance=np.zeros(9),
                )
                w.write(ci, ns, ts.serialize_cdr(msg, Imu.__msgtype__))
    return path


def _deployed_on_bag(bag):
    from apairo_ros import BagDataset

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ds = BagDataset(bag).synchronize(reference="lidar")
        ds = ds.window(size=2, reduce=Stack())
        ds = ds.transform("lidar", Compose([Scale(2.0), Jitter()]), in_place=False)
        ds = ds.transform(Score(), in_place=False)
        return ds.inference("score")


# ------------------------------------------------------- Review 2026-12-09


class Double:
    """x2 written the cheap way: in the array it is given."""

    def __call__(self, pts):
        pts *= 2.0
        return pts


def _lidar_chain(tolerance=None, size=3, step=None, method="previous"):
    msgs = [("lidar", 0.1 * k, np.array([10.0**k])) for k in range(12)]
    msgs += [("imu", 0.05 + 0.03 * i, np.zeros(6)) for i in range(60)]
    msgs = [m for m in msgs if not (m[0] == "imu" and 0.5 < m[1] < 1.0)]
    msgs.sort(key=lambda m: m[1])
    ds = _recording(msgs).synchronize(
        reference="lidar", method=method, tolerance=tolerance
    )
    if step is not None:
        ds = ds.transform("lidar", step, in_place=False)
    ds = ds.window(size=size, reduce=Stack())
    return msgs, ds.transform("lidar", np.sum, output="score", in_place=False), ds


def test_an_in_place_step_is_applied_once_per_message():
    """Review 2026-12-09 (ROS-06): the kept messages are not re-run through a
    step that edits its input; each frame equals the recorded chain's."""
    msgs = [("lidar", 0.1 * k, np.array([10.0**k])) for k in range(12)]
    rec = _recording(msgs)
    train = rec.synchronize(reference="lidar").transform(
        "lidar", Double(), in_place=False
    )
    deployed = (
        train.window(size=3, reduce=Stack())
        .transform("lidar", np.sum, output="score", in_place=False)
        .inference("score")
    )
    expected = {
        t: float(np.sum(2.0 * np.array([10.0**k for k in range(max(0, i - 2), i + 1)])))
        for i, (_, t, _) in enumerate(msgs)
    }
    live = LiveSource(deployed)
    seen = {}
    for c, t, v in msgs:
        frame = live.push(c, t, v.copy())
        if frame is not None:
            seen[t] = frame.data["score"]
    assert seen == expected


def test_a_channel_the_outputs_do_not_read_gives_the_frames_of_on():
    """Review 2026-12-09 (ROS-07): the imu, not read by the outputs, is silent
    for 0.5 s. Chain.on() on the full recording ignores it, like LiveSource,
    so both give the same frames, which offline training did not all have."""
    msgs, _, ds = _lidar_chain(tolerance=0.05)
    deployed = ds.inference("lidar")
    assert deployed.chain.channels_needed() == ["lidar"]
    replayed = deployed.chain.on(_recording(msgs))
    offline = {
        replayed[i].timestamp: float(np.sum(replayed[i].data["lidar"]))
        for i in range(len(replayed))
    }
    live = LiveSource(deployed)
    seen = {}
    for c, t, v in msgs:
        frame = live.push(c, t, v)
        if frame is not None:
            seen[t] = float(np.sum(frame.data["lidar"]))
    assert seen == offline
    assert len(deployed) < len(seen)


def test_the_clock_going_back_restarts_the_source():
    """Review 2026-12-09 (ROS-18): a looped bag replays the same messages;
    every pass gives its frames, with a warning for the jump."""
    msgs = _messages(n=20)
    live = LiveSource(_deployed(msgs))
    counts = []
    with pytest.warns(RuntimeWarning, match="back"):
        for _ in range(3):
            counts.append(
                sum(live.push(c, t, v) is not None for c, t, v in msgs)
            )
    assert counts[1] == counts[0] > 0 and counts[2] == counts[0]
    assert live.resets == 2


def test_a_small_reordering_is_still_a_late_message():
    live = LiveSource(_deployed(_messages()))
    live.push("imu", 1.0, np.zeros(6))
    with pytest.warns(RuntimeWarning, match="older"):
        live.push("imu", 0.99, np.zeros(6))
    assert live.late == 1 and live.resets == 0


def test_a_silent_reference_does_not_grow_the_other_channels_without_bound():
    """Review 2026-12-09 (ROS-24): the lidar never speaks."""
    live = LiveSource(_deployed(_messages()), max_buffer=32)
    with pytest.warns(RuntimeWarning, match="max_buffer=32"):
        for i in range(500):
            live.push("imu", 0.01 * i, np.zeros(6))
    assert len(live._t["imu"]) <= 32
    assert live.overflowed > 0


def test_chain_node_counts_a_message_it_cannot_read():
    """Review 2026-12-09 (ROS-15): a truncated cloud is counted and skipped,
    as BagDataset does; the next message goes through."""
    from types import SimpleNamespace as NS

    node, frames = FakeNode(), []
    chain_msgs = [("lidar", 0.1 * i, np.ones((2, 3))) for i in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        deployed = (
            _recording(chain_msgs).synchronize(reference="lidar").inference("lidar")
        )

    class PointCloud2:
        __msgtype__ = "sensor_msgs/msg/PointCloud2"

    cn = ChainNode(
        node,
        deployed,
        topics={"lidar": ("/lidar", PointCloud2)},
        on_output=frames.append,
    )

    def cloud(n_bytes):
        field = [NS(name=n, offset=4 * k, datatype=7, count=1) for k, n in enumerate("xyz")]
        return NS(
            header=NS(stamp=NS(sec=0, nanosec=0)), height=1, width=2,
            fields=field, is_bigendian=False, point_step=12, row_step=24,
            data=np.zeros(n_bytes, np.uint8), is_dense=True,
        )

    node.clock.t = 1.0
    node.subs["/lidar"](cloud(24))
    node.clock.t = 1.1
    with pytest.warns(UserWarning, match="/lidar"):
        node.subs["/lidar"](cloud(20))
    node.clock.t = 1.2
    node.subs["/lidar"](cloud(24))
    assert len(frames) == 2
    assert cn.dropped["/lidar"][0] == 1


def test_a_fast_channel_under_a_long_window_matches_the_offline_frames():
    """Review 2026-12-09, relecture: a 400 Hz channel holds more than
    max_buffer messages while the reference speaks; none may be dropped."""
    rng = np.random.default_rng(0)
    n = 80
    msgs = [("lidar", 0.1 * i, rng.normal(size=(5, 3))) for i in range(n)]
    msgs += [
        ("imu", 0.0025 * k + 0.001, rng.normal(size=6)) for k in range(int(n * 0.1 / 0.0025))
    ]
    msgs.sort(key=lambda m: m[1])
    ds = (
        _recording(msgs)
        .synchronize(reference="lidar", method={"imu": "previous"})
        .window(size=30, reduce=Stack())
    )
    dep = ds.transform(Score(), in_place=False).inference("score")
    off = {dep[i].timestamp: dep[i].data["score"] for i in range(len(dep))}
    live, seen = LiveSource(dep), {}
    for c, t, v in msgs:
        f = live.push(c, t, v)
        if f is not None:
            seen[t] = f.data["score"]
    assert live.overflowed == 0
    assert seen.keys() == off.keys()
    assert all(np.isclose(seen[t], off[t]) for t in off)
