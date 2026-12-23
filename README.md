# apairo-ros

ROS for [apairo](https://github.com/apairo-robotics/apairo). ROS 1 and ROS 2
bags are read with [rosbags](https://gitlab.com/ternaris/rosbags), so no ROS
installation is needed:

- **Extract** a bag to an apairo dataset with `apairo-extractor` (below);
- **read it in place** with `BagDataset`, converted and stamped as an
  extraction would, to replay a deployed chain on it (see
  [Read a bag in place](#read-a-bag-in-place--bagdataset));
- **run a deployed chain in a live ROS 2 node** with `apairo_ros.live`
  (see [Live](#live--a-deployed-chain-in-a-ros-2-node)).

## Installation

```bash
pip install apairo-ros
pip install "apairo-ros[mnt]"           # the Zarr MNT export
```

Requires Python ≥ 3.11 and apairo ≥ 0.11.1.

## Extraction

Using [apairo](https://github.com/apairo-robotics/apairo), extract ROS bags into an apairo-native dataset
(one directory per channel, described by the `.apairo` sidecar; a Zarr MNT export is in progress) — ready to load with `apairo.RawDataset`.
It writes the `.apairo` sidecars as it goes (per-sequence `channels.yaml`,
root `dataset.yaml`), tags each channel with its `header.frame_id`, and handles
`/tf` / `/tf_static` (see [Transforms](#transforms)).

**Extracting again.** Channels, preprocessor outputs and MNT missions are
written aside, in a hidden `.extracting` folder of the sequence or mission, and
put in place at the end. A run that fails or is interrupted leaves the earlier
data as they were; one that is killed is undone by the next run on the same
sequence. The new and the earlier data are therefore on disk together for a
moment: a channel extracted again needs its size in free space. Files of yours
in a channel's folder (labels, notes) are kept, and a topic with the name of
a channel that no extraction wrote (a preprocessor's, your own) is refused. A sequence or a mission is only
replaced by the same bag: another one, or the same path recorded again, is
refused.


## Quickstart

Run `apairo-extractor` with no arguments for the interactive TUI (equivalently
`apairo extractor`, if apairo's CLI is installed — see *CLI* below):
```
╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│      _    ____   _    ___ ____   ___                                                                                                                                                 │
│     / \  |  _ \ / \  |_ _|  _ \ / _ \                                                                                                                                                │
│    / _ \ | |_) / _ \  | || |_) | | | |                                                                                                                                               │
│   / ___ \|  __/ ___ \ | ||  _ <| |_| |                                                                                                                                               │
│  /_/   \_\_| /_/   \_\___|_| \_\\___/                                                                                                                                                │
│                                                                                                                                                                                      │
│               E X T R A C T                                                                                                                                                          │
│                                                                                                                                                                                      │
│            → .apairo • MNT                                                                                                                                                           │
│                                                                                                                                                                                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

? Directory containing rosbags:

```

### Data Management

You indicate the root directory of your rosbags

```sh
/input/path/
├── rosbag_yvettes/    
│   ├── yvette-mountain-020606.bag
├── rosbag_tartan/  
└────── ...
``` 

It will extract it with the options indicated.

Here it is as an apairo dataset with `cmd`, `ouster` and `/tf`:
```
output/path/                          # dataset root — load with apairo.RawDataset(...)
├── .apairo/
│   └── dataset.yaml                  # dataset name + sequence order
├── <sequence_name>/                  # e.g. yvette-mountain-020606
│   ├── .apairo/
│   │   ├── channels.yaml             # channel -> loader / kind / frame / transform
│   │   └── calibration.yaml          # static extrinsics (from /tf_static)
│   ├── cmd/                          # seq topic -> one stacked .npy
│   │   ├── cmd.npy
│   │   └── timestamps.txt
│   ├── ouster/                       # frame topic -> one .npy per message
│   │   ├── 000000.npy  000000_intensity.npy  ...  001735.npy
│   │   ├── metadata.yaml
│   │   └── timestamps.txt
│   └── tf__odom__base_link/          # /tf edge -> pose channel
│       ├── tf__odom__base_link.npy
│       └── timestamps.txt
└── ...
```

Load the result directly:
```python
import apairo
ds = apairo.RawDataset("output/path")     # whole dataset (all sequences)
ds.calibration                            # static extrinsics from /tf_static
```

## Read a bag in place — `BagDataset`

No extraction step: the topics of a bag as an asynchronous apairo dataset,
converted and stamped exactly as an extraction would, so a bag read in place
and the same bag extracted give the same samples.

```python
from apairo_ros import BagDataset

bag = BagDataset("run_42", topics=["/ouster/points", "/odom"])   # channels: ouster_points, odom
bag = BagDataset("run_42", topics={"lidar": "/ouster/points"})  # or name them
frames = bag.synchronize(reference="ouster_points")
```

It is the source to replay a deployed chain on, to check a deployment
against a recording (`deployed.on(bag)`, see apairo's *Inference &
Deployment*). Messages are held in memory: choose the topics you need.

## Converted messages

The same arrays come out of an extraction, `BagDataset` and the live node.

| Message | One sample |
|---|---|
| `sensor_msgs/PointCloud2` | `(N, C)`, one column per field (`fields` in the channel's `metadata.yaml`) |
| `sensor_msgs/PointCloud` | `(N, 3 + channels)` float32: x, y, z, then the channels |
| `sensor_msgs/LaserScan` | `(N,)` float32 ranges |
| `sensor_msgs/Image`, `CompressedImage` | `(H, W)` or `(H, W, C)`, RGB order |
| `sensor_msgs/Imu` | `(10,)` float64: linear acceleration xyz, angular velocity xyz, orientation xyzw |
| `geometry_msgs/Twist`, `TwistStamped`, `TwistWithCovarianceStamped` | `(6,)` float64: linear xyz, angular xyz |
| `nav_msgs/Odometry`, `geometry_msgs/PoseStamped` | `(7,)` float64: x, y, z, qx, qy, qz, qw |
| `geometry_msgs/WrenchStamped` | `(6,)` float64: force xyz, torque xyz |
| `sensor_msgs/NavSatFix` | `(3,)` float64: latitude, longitude, altitude |
| `sensor_msgs/MagneticField` | `(3,)` float64: x, y, z (tesla) |
| `sensor_msgs/Range` | `(4,)` float64: range, min_range, max_range, field_of_view |
| `sensor_msgs/BatteryState` | `(7,)` float64: voltage, temperature, current, charge, capacity, design_capacity, percentage |
| `sensor_msgs/FluidPressure`, `Temperature`, `RelativeHumidity`, `Illuminance` | `(1,)` float64: the reading (no variance) |
| `std_msgs/Bool`, `Int8`–`Int64`, `UInt8`–`UInt64`, `Float32`, `Float64` | `(1,)`, in the message's type |

A message without a header (the `std_msgs` scalars) has the bag's receive
time, or the node clock, even with `stamp="header"`. Other types, custom
messages included, are not converted: the extraction and `BagDataset` name
them as skipped. A type is its package and its name (`vendor_msgs/Imu` is not
`sensor_msgs/Imu`). `/tf` is described under *Transforms*.

## Live — a deployed chain in a ROS 2 node

The preprocessing a model was trained on, unchanged, on the robot. Needs
apairo ≥ 0.11.1 (`inference()`, `load_chain()`).

```python
# training side
deployed = train.inference(["trav_pred"])     # no augmentations, only what the output needs
deployed.on(BagDataset("run_42.mcap"))        # parity check on a recording
deployed.save("trav_chain.json")              # beside the checkpoint
```

```python
# robot side
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
from apairo import load_chain
from apairo_ros.live import ChainNode

rclpy.init()
node = Node("traversability")
ChainNode(
    node,
    load_chain("trav_chain.json", trusted=["my_robot"]),
    topics={"ouster_points": ("/ouster/points", PointCloud2),
            "odom": ("/odom", Odometry)},
    on_output=lambda frame: publish(frame.data["trav_pred"]),
)
rclpy.spin(node)
```

- **`LiveSource`** is fed one message at a time. On each message of the
  chain's reference channel (the `synchronize(reference=...)` of the
  training chain), it runs the chain on the recent messages it keeps and
  returns the frame for that instant: the frame the chain gives offline on a
  recording of the same messages. It keeps the frames the chain's windows
  reach back to, and no more. It has no ROS dependency.
- **`ChainNode`** subscribes to one topic per channel, converts each message
  as an extraction does, and stamps it with the node clock on arrival, as a
  bag stamps it when recording. A live message and a recorded one therefore
  give the same array at the same time.

A live source only runs a **causal** chain: `synchronize` with
`method="previous"` (an interpolator or `"nearest"` needs the next event).
`LiveSource` refuses any other chain. A message on a channel arriving after
its reference frame was computed is not seen by that frame: expect what the
same recording gives, with the same message order.

**Equal stamps.** The same holds for a message with exactly the stamp of the
reference: offline the two are paired, live only if that message arrived
first. If the reference arrives first, its frame takes the message before (and
the very first frame is missing). Expect it with hardware-synchronised sensors
and `stamp="header"`, or with `use_sim_time` and a coarse clock. When it
matters, take as `reference` the channel that arrives last.

`rclpy` is not a dependency: it comes with a ROS 2 distribution
(`source /opt/ros/<distro>/setup.bash`), and `ChainNode` only uses the node
it is given.

**Status.** Tested without ROS (`LiveSource` against the offline chain,
`ChainNode` on a fake node fed a bag's messages) and in a running ROS 2
system: ROS 2 Jazzy, `ros2 bag play --clock 100` of 60 s of a robot's
`/imu/data` (25 Hz) and `/odometry/filtered/local`, into `ChainNode` with
`use_sim_time`, a `synchronize` + `window` + scoring chain loaded with
`load_chain`. With `stamp="receive"`, the node gave 1,492 of the 1,500 frames
`BagDataset` gives offline, each within 11 ms of its offline stamp (the 100 Hz
simulated clock), and 98.3% of them identical to the bit, 99.9% within 0.1%.

`stamp="header"` cannot match offline when a source arrives late after its
own stamp: there the odometry arrived 36 ms after its header, so for 1,141 of
the 1,500 IMU frames the odometry that precedes them by header had not
arrived yet; live and offline then pair different messages. Use
`stamp="receive"` for a parity check against a recording.

Calibration from `/tf_static` is not read yet. Each frame re-runs the chain over the kept history: fine for short
windows, an incremental evaluation is planned for high rates.

## CLI

Interactive TUI (no arguments) or fully headless with flags:

```sh
# headless: list, then extract selected topics
apairo-extractor -i /input/path -l                      # discover bags + topics
apairo-extractor -i /input/path -o /output/path -t /ouster /cmd /tf /tf_static
```

The same command has four names, all installed by the package:

| Name | Where |
|---|---|
| `apairo ros extract` | through apairo's CLI (plugin-discovered, no extra dependency) |
| `apairo-ros extract` | on its own |
| `apairo extractor`, `apairo-extractor` | the names it had before the package became `apairo-ros`; they stay |

`apairo ros` with no argument lists the package's commands.

## Transforms

`/tf` and `/tf_static` are understood:

- **`/tf`** (time-varying) is demultiplexed into one pose channel per edge,
  named `<source>__<parent>__<child>` (e.g. `tf__odom__base_link`), stored as
  `[tx,ty,tz, qx,qy,qz,qw]`. Edges from different sources are kept as distinct
  channels — nothing is merged or dropped. An edge is stamped with the
  transform's own `header.stamp`, not with the bag's receive time as the other
  channels are; each edge channel declares it with `stamp: header` in its
  `metadata.yaml`. When a transform is received late, its stamp therefore
  differs from the receive time of the same message. With simulated time in the
  headers and wall-clock time in the bag, the two never meet: the extraction
  warns when they are more than a minute apart.
- **`/tf_static`** (time-independent) goes to `calibration` — one 4x4 entry per
  edge in `.apairo/calibration.yaml`, not a channel — so a tree of fixed mounts
  stays one small file. Read it via `ds.calibration`.

Applying transforms (reframing point clouds, etc.) is a downstream concern, not
the extractor's job — it only stores the transforms faithfully.

## Process

Can directly take into account preprocess functions from apairo.

