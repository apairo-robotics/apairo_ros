"""Export ROS bags or extracted apairo sequences to MNT/zarr layout.

Two entry points:
  extract_bag_to_mnt() — bag → MNT directly (no intermediate channel files)
  export_to_mnt()      — apairo seq dir → MNT (for "both" mode)

MNT mission layout produced::

    <mission>/
    ├── images.tar             ← Image / CompressedImage topic
    ├── points.zarr/           ← PointCloud2 (n_frames, max_pts, n_fields), the clouds' dtype
    ├── trajectory.zarr/
    │   ├── positions.zarr/    ← Odometry/PoseStamped x,y  float64
    │   ├── yaws.zarr/         ← yaw from quaternion        float32
    │   └── timestamps.zarr/   ← timestamps in seconds      float64
    └── metadata.yaml

The reader takes the mission as synchronous: index i is one instant in every
file. The roles are therefore written on one clock, the reference: the points,
else the images, else the trajectory. For each reference frame the other roles
keep their message nearest in time (within ``sync_tolerance``), and
``timestamps.zarr`` is the reference clock. A reference frame with no such
message for some role is left out, with a warning and the count in
``metadata.yaml`` (``unmatched_frames``). Images are uint8 JPEG: any other
dtype is refused, not clipped. An alpha channel is dropped (JPEG has none);
images of two channels, or whose size changes, are refused.

A mission is written aside and put in place at the end: an export that fails
changes nothing, and running it again replaces the mission of the same source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from apairo import WRITERS

from apairo_ros._swap import Swap, recover, swapping
from apairo_ros.bag import refuse_bag_dir

# Where each channel lives in a mission, relative to the mission directory.
# The extractor owns this table: the MNT reader left apairo's core in 0.3.
_MNT_PATHS: dict[str, tuple[str, ...]] = {
    "points":    ("points.zarr",),
    "position":  ("trajectory.zarr", "positions.zarr"),
    "yaw":       ("trajectory.zarr", "yaws.zarr"),
    "timestamp": ("trajectory.zarr", "timestamps.zarr"),
}

# What the odometry role accepts: the converters give these [x, y, z, qx, qy,
# qz, qw].
_POSE_MSGTYPES = ("Odometry", "PoseStamped", "TFMessage")  # TFMessage: an edge of /tf

# What an export writes in a mission directory.
_MISSION_FILES = ("images.tar", "points.zarr", "trajectory.zarr", "metadata.yaml")
_ROLE_NAMES = {"points": "points", "image": "image", "odom": "odometry"}

if TYPE_CHECKING:
    from apairo_ros.bag import BagInfo


@dataclass
class MntExportConfig:
    points_channel:   str | None = None   # channel dir name → points.zarr
    image_channel:    str | None = None   # channel dir name → images.tar
    odometry_channel: str | None = None   # channel dir name → trajectory.zarr
    max_points:       int | None = None   # truncate/pad clouds (None = max across frames)
    sync_tolerance:   float = 0.5         # s: max gap between a reference frame and the
                                          # message of another role written with it
    output_dir: Path = field(default_factory=lambda: Path.home() / "mnt_exported")


# ── Public entry points ────────────────────────────────────────────────────────


def extract_bag_to_mnt(
    bag_info: BagInfo,
    mission_dir: Path,
    points_topic: str | None,
    image_topic: str | None,
    odometry_topic: str | None,
    max_points: int | None = None,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    sync_tolerance: float = 0.5,
) -> list[str]:
    """Read a ROS bag and write directly to MNT/zarr format.

    Bypasses the channel directories — no intermediate .npy files are written.

    Args:
        bag_info: Bag metadata.
        mission_dir: Target MNT mission directory (will be created).
        points_topic: ROS topic name for PointCloud2 data.
        image_topic: ROS topic name for Image / CompressedImage data.
        odometry_topic: ROS topic name for Odometry / PoseStamped data.
        max_points: Truncate/pad all point clouds to this size.
                    ``None`` → use the maximum across all frames.
        progress_cb: Optional callback(stage, done, total).
        sync_tolerance: Seconds; see :class:`MntExportConfig`.

    Returns:
        The topics some of whose messages could not be read, each with the
        count and the reason, as :func:`apairo_ros.extract.extract_bag` lists
        them. The messages are skipped, warned about, and recorded in the
        mission's ``metadata.yaml``. The topic of a role that no message could
        be read for is in the list too, with a warning: the mission is written
        without that role.

    Raises:
        ValueError: The mission directory is a ROS 2 bag or holds the mission
            of another source, no role has a message in this bag, the odometry
            topic is not a pose (``/tf`` is read edge by edge, which needs an
            extraction), a role has no message near a reference frame, or the
            images cannot be stored as JPEG.
        TypeError: An image topic is not 8-bit.
    """
    from apairo_ros.bag import open_reader
    from apairo_ros.converters import convert_message, is_tf_type

    refuse_bag_dir(mission_dir)
    recover(mission_dir)
    _refuse_other_mission(mission_dir, bag_info.path)

    wanted = {t for t in (points_topic, image_topic, odometry_topic) if t is not None}
    total  = sum(t.msgcount for t in bag_info.topics if t.name in wanted)
    done   = 0

    frames: dict[str, list[np.ndarray]] = {"points": [], "image": [], "odom": []}
    clocks: dict[str, list[float]] = {"points": [], "image": [], "odom": []}
    role_of = {points_topic: "points", image_topic: "image", odometry_topic: "odom"}
    dropped: dict[str, tuple[int, str]] = {}

    # AnyReader, as extract_bag: a ROS1 file or a ROS2 directory.
    with open_reader(bag_info.path, bag_info.typestore) as reader:
        conns = [c for c in reader.connections if c.topic in wanted]
        if not conns:  # with no connection selected, all would be read
            raise ValueError(
                f"{bag_info.path.name} has none of the topics of the MNT roles: "
                f"{', '.join(sorted(wanted)) or '(no role given)'}."
            )
        for conn in conns:
            if conn.topic == odometry_topic:
                if is_tf_type(conn.msgtype):
                    raise ValueError(
                        f"{conn.topic}: the odometry role needs one edge of /tf, "
                        f"which only an extraction gives as a channel "
                        f"(<topic>__<parent>__<child>). Extract to apairo and "
                        f"MNT together, and name that channel."
                    )
                _require_pose(conn.msgtype, conn.topic)
        for conn, ts_ns, rawdata in reader.messages(connections=conns):
            try:
                msg = reader.deserialize(rawdata, conn.msgtype)
                arr = convert_message(msg, conn.msgtype)
            except Exception as exc:  # counted and reported, never silent
                count, reason = dropped.get(conn.topic, (0, str(exc)))
                dropped[conn.topic] = (count + 1, reason)
                arr = None
            if arr is not None:
                role = role_of[conn.topic]
                frames[role].append(arr)
                clocks[role].append(ts_ns / 1e9)

            done += 1
            if progress_cb and done % 50 == 0:
                progress_cb("read", done, total)

    if progress_cb:
        progress_cb("read", total, total)

    skipped = [
        f"{topic} ({count} message(s) could not be read: {reason})"
        for topic, (count, reason) in sorted(dropped.items())
    ]
    skipped += [
        _missing_role(topic, role)
        for topic, role in role_of.items() if topic is not None and not frames[role]
    ]
    if not any(frames.values()):
        raise ValueError(f"No message for any MNT role: {'; '.join(skipped)}.")

    with swapping(mission_dir, channels=False) as swap:
        _refuse_other_mission(mission_dir, bag_info.path)
        unmatched = _write_mission(
            swap.staging, frames, {r: np.asarray(c) for r, c in clocks.items()},
            max_points, sync_tolerance, progress_cb,
        )
        _write_metadata(swap.staging, bag_info.path, dropped, unmatched)
        _put_mission(swap, mission_dir)
    for note in skipped:
        warnings.warn(f"{bag_info.path.name}: {note}", UserWarning, stacklevel=2)
    return skipped


def export_to_mnt(
    seq_dir: Path,
    mission_dir: Path,
    config: MntExportConfig,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> None:
    """Convert an extracted apairo sequence directory to MNT/zarr format.

    Use this for "both" mode where the channel directories are also kept.

    Args:
        seq_dir: Extracted sequence directory (output of extract_bag).
        mission_dir: Target MNT mission directory (will be created).
        config: Channel mapping (channel dir names).
        progress_cb: Optional callback(stage, done, total).

    Raises:
        ValueError: A role names no channel of the sequence, or one without a
            frame; the mission directory is the sequence, a ROS 2 bag, or holds
            the mission of another source; or as :func:`extract_bag_to_mnt`.
        TypeError: The image channel is not 8-bit.
    """
    from apairo.core.config import config_exists, read_config

    if mission_dir.resolve() == seq_dir.resolve():
        raise ValueError(
            f"The mission and the sequence would be the same directory "
            f"({seq_dir}), and each has a metadata.yaml. Choose another MNT "
            f"output directory."
        )
    refuse_bag_dir(mission_dir)
    recover(mission_dir)
    _refuse_other_mission(mission_dir, seq_dir)

    channels_cfg: dict = {}
    if config_exists(seq_dir):
        channels_cfg = read_config(seq_dir).get("channels", {})

    frames: dict[str, list[np.ndarray]] = {"points": [], "image": [], "odom": []}
    clocks: dict[str, np.ndarray | None] = {"points": None, "image": None, "odom": None}
    for role, name in (
        ("points", config.points_channel),
        ("image", config.image_channel),
    ):
        if name:
            frames[role] = _load_channel_npys(seq_dir / name)
            clocks[role] = _load_clock(seq_dir / name, len(frames[role]))
    if config.odometry_channel:
        odom_dir = seq_dir / config.odometry_channel
        _require_pose(_channel_msgtype(odom_dir), config.odometry_channel)
        data = _load_channel_odom(odom_dir, channels_cfg.get(config.odometry_channel, {}))
        frames["odom"] = list(data)
        clocks["odom"] = _load_clock(odom_dir, len(data))
    for role, name in (
        ("points", config.points_channel),
        ("image", config.image_channel),
        ("odom", config.odometry_channel),
    ):
        if name and not frames[role]:
            edge = " An edge of /tf is <topic>__<parent>__<child>." if role == "odom" else ""
            raise ValueError(
                f"The MNT {_ROLE_NAMES[role]} role names '{name}', which is not "
                f"a channel of {seq_dir} with frames. Channels: "
                f"{', '.join(sorted(channels_cfg)) or '(none declared)'}.{edge}"
            )

    with swapping(mission_dir, channels=False) as swap:
        _refuse_other_mission(mission_dir, seq_dir)
        unmatched = _write_mission(
            swap.staging, frames, clocks, config.max_points, config.sync_tolerance, progress_cb
        )
        _write_metadata(swap.staging, seq_dir, unmatched=unmatched)
        _put_mission(swap, mission_dir)


# ── Write helpers ──────────────────────────────────────────────────────────────


def _refuse_other_mission(mission_dir: Path, source: Path) -> None:
    """Refuse to write over a mission of another source, or over files of the
    same names that no export wrote."""
    import yaml

    present = [n for n in _MISSION_FILES if (mission_dir / n).exists()]
    if not present:
        return
    earlier = None
    try:
        meta = yaml.safe_load((mission_dir / "metadata.yaml").read_text(encoding="utf-8"))
        earlier = meta.get("source") if isinstance(meta, dict) else None
    except (OSError, ValueError, yaml.YAMLError):
        pass
    if earlier is None or Path(earlier).resolve() != source.resolve():
        raise ValueError(
            f"{mission_dir} already holds {', '.join(present)}, "
            + (f"exported from {earlier}" if earlier else "which no MNT export wrote")
            + f": exporting {source.resolve()} there would replace it. Choose "
            f"another MNT output directory, or remove {mission_dir}."
        )


def _put_mission(swap: Swap, mission_dir: Path) -> None:
    """Put the mission written in staging in place of the earlier one, whose
    roles that are not in the new one go."""
    swap.commit(retire=[n for n in _MISSION_FILES if (mission_dir / n).exists()])


def _missing_role(topic: str, role: str) -> str:
    return f"{topic} (no message for the MNT {_ROLE_NAMES[role]} role: the mission is without it)"


def _require_pose(msgtype: str | None, what: str) -> None:
    """The odometry role needs [x, y, z, qx, qy, qz, qw] rows."""
    if msgtype is not None and msgtype.split("/")[-1] not in _POSE_MSGTYPES:
        raise ValueError(
            f"{what}: the odometry role needs a pose (nav_msgs/Odometry, "
            f"geometry_msgs/PoseStamped or an edge of /tf), not {msgtype}."
        )


def _channel_msgtype(channel_dir: Path) -> str | None:
    import yaml

    meta = channel_dir / "metadata.yaml"
    if not meta.is_file():
        return None
    return (yaml.safe_load(meta.read_text()) or {}).get("msgtype")


def _load_clock(channel_dir: Path, n: int) -> np.ndarray | None:
    """The channel's timestamps in seconds, or None when it has none."""
    path = channel_dir / "timestamps.txt"
    if not path.exists():
        return None
    clock = np.atleast_1d(np.loadtxt(path))
    if len(clock) != n:
        raise ValueError(f"{channel_dir}: {len(clock)} timestamps for {n} frame(s).")
    return clock


def _frame_indices(
    clocks: dict[str, np.ndarray | None],
    counts: dict[str, int],
    tolerance: float,
) -> tuple[str, dict[str, np.ndarray | None]]:
    """For each role, which of its messages goes with each reference frame.

    Returns the reference role, ``{role: indices}`` (``None``: the role is
    already one message per reference frame) and the number of reference
    frames left out because a role has no message within *tolerance* of them.
    """
    present = [r for r in ("points", "image", "odom") if counts[r]]
    ref = present[0]
    picks: dict[str, np.ndarray | None] = {ref: None}
    unmatched = np.zeros(counts[ref], dtype=bool)  # no message of some role near
    for role in present[1:]:
        ref_clock, clock = clocks[ref], clocks[role]
        if ref_clock is None or clock is None:
            if counts[role] != counts[ref]:
                raise ValueError(
                    f"The {role} role has {counts[role]} message(s) and the {ref} "
                    f"role {counts[ref]}, and without timestamps they cannot be "
                    f"matched. Extract with timestamps, or give both the same count."
                )
            picks[role] = None
            continue
        nxt = np.clip(np.searchsorted(clock, ref_clock), 0, len(clock) - 1)
        prv = np.clip(nxt - 1, 0, len(clock) - 1)
        idx = np.where(
            np.abs(clock[prv] - ref_clock) <= np.abs(clock[nxt] - ref_clock), prv, nxt
        )
        gap = np.abs(clock[idx] - ref_clock)
        far = gap > tolerance
        if far.all():
            raise ValueError(
                f"The {role} role has no message within sync_tolerance="
                f"{tolerance} s of any {ref} frame (the first: {gap[0]:.3f} s "
                f"away). Raise sync_tolerance, or export without that role."
            )
        unmatched |= far
        picks[role] = idx
    if unmatched.all():
        raise ValueError(
            f"No {ref} frame has a message of every other role "
            f"({', '.join(present[1:])}) within sync_tolerance={tolerance} s. "
            f"Raise sync_tolerance, or export with fewer roles."
        )
    if unmatched.any():
        kept = np.flatnonzero(~unmatched)
        picks = {
            r: kept if i is None else i[kept] for r, i in picks.items()
        }
    return ref, picks, int(unmatched.sum())


def _write_mission(
    mission_dir: Path,
    frames: dict[str, list[np.ndarray]],
    clocks: dict[str, np.ndarray | None],
    max_points: int | None,
    tolerance: float,
    progress_cb,
) -> int:
    """Write the roles on the reference clock. Everything is checked before the
    first file is written. Returns the number of reference frames left out for
    want of a message of another role within the tolerance."""
    counts = {r: len(f) for r, f in frames.items()}
    if not any(counts.values()):  # no role asked for
        return 0
    ref, picks, unmatched = _frame_indices(clocks, counts, tolerance)
    if frames["image"]:
        frames = {**frames, "image": _jpeg_images(frames["image"])}
    columns = {f.shape[1:] for f in frames["points"]}
    if len(columns) > 1 or any(len(c) > 1 for c in columns):
        raise ValueError(
            f"The points role needs (N, C) clouds of the same C columns, got "
            f"columns {sorted(columns)}."
        )
    odom = None
    if frames["odom"]:
        odom = np.stack(frames["odom"])
        if odom.ndim != 2 or odom.shape[1] != 7:
            raise ValueError(
                f"The odometry role needs [x, y, z, qx, qy, qz, qw] rows, got "
                f"shape {odom.shape[1:]}: choose a pose channel."
            )

    def pick(role):
        idx = picks[role]
        return frames[role] if idx is None else [frames[role][i] for i in idx]

    if unmatched:
        warnings.warn(
            f"{unmatched} {ref} frame(s) left out: another role has no message "
            f"within sync_tolerance={tolerance} s of them.",
            UserWarning,
            stacklevel=3,
        )

    if frames["points"]:
        _write_points(mission_dir, pick("points"), max_points, progress_cb)
    if frames["image"]:
        _write_images(mission_dir, pick("image"), progress_cb)
    if odom is not None:
        idx = picks["odom"]
        clock = clocks[ref]
        if clock is None:
            clock = np.arange(counts[ref], dtype=np.float64)
        if picks[ref] is not None:
            clock = clock[picks[ref]]
        _write_trajectory(
            mission_dir, clock, odom if idx is None else odom[idx], progress_cb
        )
    return unmatched


def _write_points(
    mission_dir: Path,
    frames: list[np.ndarray],
    max_points: int | None,
    progress_cb,
) -> None:
    n = len(frames)
    n_fields = frames[0].shape[1] if frames[0].ndim == 2 else 1

    if max_points is None:
        max_points = max(len(f) for f in frames)

    # The clouds' own precision (a float64 time per point stays), float at least
    # for the NaN padding.
    dtype = np.result_type(np.float32, *(f.dtype for f in frames))
    out = np.full((n, max_points, n_fields), np.nan, dtype=dtype)
    for i, pts in enumerate(frames):
        if pts.ndim == 1:
            pts = pts[:, None]
        actual = min(len(pts), max_points)
        out[i, :actual] = pts[:actual]
        if progress_cb:
            progress_cb("points", i + 1, n)

    path = mission_dir / Path(*_MNT_PATHS["points"])
    WRITERS["zarr"]().write(out, path)


def _jpeg_images(frames: list[np.ndarray]) -> list[np.ndarray]:
    """The frames as JPEG can hold them, without their alpha channel."""
    bad = {str(f.dtype) for f in frames if f.dtype != np.uint8}
    if bad:
        raise TypeError(
            f"The image role is stored as uint8 JPEG; the frames are "
            f"{', '.join(sorted(bad))}. Casting would clip 16-bit images and "
            f"depth, so they are refused: export these channels another way "
            f"(npys, PNG), or convert them to uint8 first."
        )
    shapes = {f.shape for f in frames}
    if len(shapes) > 1:
        raise ValueError(
            f"The image role needs images of one size, got {sorted(shapes)}."
        )
    shape, = shapes
    channels = shape[2] if len(shape) == 3 else 1
    if len(shape) not in (2, 3) or channels not in (1, 3, 4):
        raise ValueError(
            f"The image role is stored as JPEG, grey or RGB; the frames have "
            f"{channels} channels (shape {shape}, a YUV image for example). "
            f"Convert them first, or export this channel another way."
        )
    return [f[..., :3] for f in frames] if channels == 4 else frames


def _write_images(
    mission_dir: Path,
    frames: list[np.ndarray],
    progress_cb,
) -> None:
    n = len(frames)
    if progress_cb:
        progress_cb("image", n, n)
    stacked = np.stack(frames)  # (N, H, W[, C])
    if stacked.ndim == 3:  # mono: say so, a (N, H, W) stack reads as one image
        stacked = stacked[..., None]
    WRITERS["img"]().write(stacked, mission_dir / "images.tar")


def _write_trajectory(
    mission_dir: Path,
    timestamps: np.ndarray,
    data: np.ndarray,
    progress_cb,
) -> None:
    """Write positions, yaws, timestamps from [x, y, z, qx, qy, qz, qw] rows."""
    w = WRITERS["zarr"]()

    # float64: UTM metres do not fit float32 (a 0.5 m grid).
    w.write(data[:, :2].astype(np.float64),
            mission_dir / Path(*_MNT_PATHS["position"]))

    qx, qy, qz, qw = data[:, 3], data[:, 4], data[:, 5], data[:, 6]
    yaws = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    w.write(yaws.astype(np.float32),
            mission_dir / Path(*_MNT_PATHS["yaw"]))

    w.write(np.asarray(timestamps, dtype=np.float64),
            mission_dir / Path(*_MNT_PATHS["timestamp"]))

    if progress_cb:
        progress_cb("trajectory", len(data), len(data))


# ── Channel loaders (for export_to_mnt only) ──────────────────────────────────


def _load_channel_npys(channel_dir: Path) -> list[np.ndarray]:
    return [np.load(f) for f in sorted(channel_dir.glob("*.npy"))]


def _load_channel_odom(channel_dir: Path, channel_cfg: dict) -> np.ndarray:
    """Load the channel's stacked poses: (N, D), empty when it has none."""
    loader = channel_cfg.get("loader", "npy")
    if loader == "npy":
        npy_files = list(channel_dir.glob("*.npy"))
        if not npy_files:
            return np.empty((0, 7))
        data = np.load(npy_files[0])
        if data.ndim == 1:
            data = data[None, :]
    else:
        files = sorted(channel_dir.glob("*.npy"))
        if not files:
            return np.empty((0, 7))
        data = np.stack([np.load(f) for f in files])
    return data


# ── Misc ───────────────────────────────────────────────────────────────────────


def _write_metadata(
    mission_dir: Path, source: Path, dropped: dict | None = None, unmatched: int = 0
) -> None:
    import yaml
    meta: dict = {"source": str(source.resolve())}
    if dropped:
        meta["dropped_messages"] = {
            topic: {"count": count, "reason": reason}
            for topic, (count, reason) in sorted(dropped.items())
        }
    if unmatched:
        meta["unmatched_frames"] = unmatched  # reference frames left out
    with open(mission_dir / "metadata.yaml", "w") as f:
        yaml.dump(meta, f, default_flow_style=False)
