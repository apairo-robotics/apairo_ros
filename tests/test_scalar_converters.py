"""Scalar sensor and std_msgs messages (friction F-42): BagDataset, the
extraction and the live node turn them into the same arrays.

Columns are those of the README table. A vendor message that merely shares a
name with a standard one is not converted.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from apairo_ros import BagDataset, converters
from apairo_ros.bag import read_bag_info
from apairo_ros.extract import extract_bag
from apairo_ros.live import ChainNode
from conftest import _FORMATS, _header, _open_writer
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_types_from_msg, get_typestore

apairo = pytest.importorskip("apairo")


def _vector3(ts, x, y, z):
    return ts.types["geometry_msgs/msg/Vector3"](x=x, y=y, z=z)


# name -> (package, fields besides the header, expected values, dtype)
SENSOR = {
    "MagneticField": (
        lambda ts, i: {
            "magnetic_field": _vector3(ts, 1e-5 * i, 2e-5, -3e-5),
            "magnetic_field_covariance": np.zeros(9),
        },
        lambda i: [1e-5 * i, 2e-5, -3e-5],
    ),
    "Range": (
        lambda ts, i: {
            "radiation_type": 0,
            "field_of_view": 0.5,
            "min_range": 0.25,
            "max_range": 4.0,
            "range": 1.5 + i,
        },
        lambda i: [1.5 + i, 0.25, 4.0, 0.5],
    ),
    "FluidPressure": (
        lambda ts, i: {"fluid_pressure": 101325.0 + i, "variance": 2.0},
        lambda i: [101325.0 + i],
    ),
    "Temperature": (
        lambda ts, i: {"temperature": 21.5 + i, "variance": 0.1},
        lambda i: [21.5 + i],
    ),
    "RelativeHumidity": (
        lambda ts, i: {"relative_humidity": 0.25 + 0.25 * i, "variance": 0.0},
        lambda i: [0.25 + 0.25 * i],
    ),
    "Illuminance": (
        lambda ts, i: {"illuminance": 300.0 + i, "variance": 0.0},
        lambda i: [300.0 + i],
    ),
    "BatteryState": (
        lambda ts, i: {
            "voltage": 39.5,
            "temperature": 20.0,
            "current": -1.5,
            "charge": 4.0,
            "capacity": 8.0,
            "design_capacity": 10.0,
            "percentage": 0.5 + 0.25 * i,
            "power_supply_status": 0,
            "power_supply_health": 0,
            "power_supply_technology": 0,
            "present": True,
            "cell_voltage": np.zeros(2, np.float32),
            "cell_temperature": np.zeros(2, np.float32),
            "location": "",
            "serial_number": "",
        },
        lambda i: [39.5, 20.0, -1.5, 4.0, 8.0, 10.0, 0.5 + 0.25 * i],
    ),
}
# std_msgs: no header, one value, in the message's own type.
STD = {
    "Bool": (np.bool_, [True, False]),
    "Int8": (np.int8, [-128, 127]),
    "Int16": (np.int16, [-32768, 32767]),
    "Int32": (np.int32, [-(2**31), 7]),
    "Int64": (np.int64, [-(2**63), 2**53 + 1]),
    "UInt8": (np.uint8, [0, 255]),
    "UInt16": (np.uint16, [0, 65535]),
    "UInt32": (np.uint32, [0, 2**32 - 1]),
    "UInt64": (np.uint64, [2**64 - 1, 2**53 + 1]),
    "Float32": (np.float32, [1.5, -0.25]),
    "Float64": (np.float64, [0.1, -2.5]),
}
NAMES = [*SENSOR, *STD]
COUNT = 2
RECEIVE = [2_000_000_000, 2_100_000_000]
HEADER = [1_000_000_000, 1_100_000_000]


def _msgtype(name):
    return f"{'sensor_msgs' if name in SENSOR else 'std_msgs'}/msg/{name}"


def _expected(name, i):
    if name in STD:
        dtype, values = STD[name]
        return np.array([values[i]], dtype=dtype)
    values = np.array(SENSOR[name][1](i), dtype=np.float64)
    # float32 fields of a message keep their float32 value.
    if name in ("Range", "BatteryState"):
        values = values.astype(np.float32).astype(np.float64)
    return values


def _write_bag(path, fmt):
    store, serialize_name = _FORMATS[fmt]
    ts = get_typestore(store)
    serialize = getattr(ts, serialize_name)
    with _open_writer(path, fmt) as writer:
        for name in NAMES:
            msgtype = _msgtype(name)
            conn = writer.add_connection(f"/{name.lower()}", msgtype, typestore=ts)
            for i in range(COUNT):
                if name in SENSOR:
                    fields = SENSOR[name][0](ts, i)
                    if "variance" in ts.types[msgtype].__dataclass_fields__:
                        fields.setdefault("variance", 0.0)
                    msg = ts.types[msgtype](header=_header(ts, fmt, HEADER[i]), **fields)
                else:
                    msg = ts.types[msgtype](data=STD[name][1][i])
                writer.write(conn, RECEIVE[i], serialize(msg, msgtype))
    return path


@pytest.fixture
def bag(tmp_path, fmt):
    return _write_bag(tmp_path / ("s.bag" if fmt == "ros1" else "s"), fmt)


def _check(dataset):
    assert sorted(dataset.keys) == sorted(n.lower() for n in NAMES)
    for name in NAMES:
        channel = dataset.loaders[name.lower()]
        for i in range(COUNT):
            got = np.asarray(channel[i])
            want = _expected(name, i)
            assert got.dtype == want.dtype, name
            np.testing.assert_array_equal(got, want, err_msg=name)


def test_bag_dataset_reads_them(bag):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ds = BagDataset(bag)
    _check(ds)
    np.testing.assert_allclose(ds.timestamps["temperature"], [2.0, 2.1])


def test_header_stamp_or_receive_time_without_header(bag):
    ds = BagDataset(bag, stamp="header")
    np.testing.assert_allclose(ds.timestamps["magneticfield"], [1.0, 1.1])
    np.testing.assert_allclose(ds.timestamps["float32"], [2.0, 2.1])


def test_extraction_gives_the_same_samples(bag, tmp_path):
    topics = [f"/{n.lower()}" for n in NAMES]
    seq_dir, skipped = extract_bag(read_bag_info(bag), topics, tmp_path / "out")
    assert skipped == []
    extracted = apairo.RawDataset(seq_dir)
    _check(extracted)
    np.testing.assert_allclose(extracted.timestamps["float32"], [2.0, 2.1])


def test_the_live_node_gives_the_same_arrays(bag):
    offline = BagDataset(bag)
    pushed: dict[str, list] = {}

    class Source:
        channels = [n.lower() for n in NAMES]

        def push(self, channel, t, value):
            pushed.setdefault(channel, []).append(value)

    class Node:
        def __init__(self):
            self.subs = {}

        def create_subscription(self, msg_class, topic, callback, qos):
            self.subs[topic] = callback

        def get_clock(self):
            now = SimpleNamespace(nanoseconds=0)
            return SimpleNamespace(now=lambda: now)

    node = Node()
    with AnyReader([bag]) as reader:
        classes = {c.topic: reader.typestore.types[c.msgtype] for c in reader.connections}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("apairo_ros.live.node.LiveSource", lambda *a, **k: Source())
            ChainNode(
                node,
                None,
                {n.lower(): (f"/{n.lower()}", classes[f"/{n.lower()}"]) for n in NAMES},
                on_output=print,
            )
        for conn, _, raw in reader.messages():
            node.subs[conn.topic](reader.deserialize(raw, conn.msgtype))
    for key in offline.keys:
        for i, value in enumerate(pushed[key]):
            assert value.dtype == offline.loaders[key][i].dtype
            np.testing.assert_array_equal(value, offline.loaders[key][i])


@pytest.mark.parametrize("name", NAMES)
def test_a_vendor_message_of_the_same_name_is_not_converted(name):
    msgtype = f"vendor_msgs/msg/{name}"
    assert not converters.is_supported_msgtype(msgtype)
    assert converters.convert_message(SimpleNamespace(), msgtype) is None


def test_a_vendor_topic_is_skipped_by_the_extraction(tmp_path):
    store, serialize_name = _FORMATS["ros2"]
    ts = get_typestore(store)
    msgtype = "uwb_msgs/msg/Range"
    ts.register(get_types_from_msg("float64 distance", msgtype))
    path = tmp_path / "vendor"
    with _open_writer(path, "ros2") as writer:
        conn = writer.add_connection("/uwb", msgtype, typestore=ts)
        message = ts.types[msgtype](distance=3.0)
        writer.write(conn, 1_000_000_000, getattr(ts, serialize_name)(message, msgtype))
    _, skipped = extract_bag(read_bag_info(path), ["/uwb"], tmp_path / "out")
    assert skipped == ["/uwb (uwb_msgs/msg/Range: not a type apairo_ros converts)"]
