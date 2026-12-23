from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from apairo.core.config import (
    config_exists,
    read_config,
    register_raw_channel,
    register_static_transform,
    remove_channel,
)

from apairo_ros._swap import Swap, swapping
from apairo_ros.bag import (
    BagInfo,
    colliding_channels,
    refuse_bag_dir,
    sequence_name,
    topic_to_dir,
    topics_in_bag,
)
from apairo_ros.converters import (
    convert_message,
    is_frame_type,
    is_supported_msgtype,
    is_tf_type,
    pointcloud2_field_names,
    msgtype_short,
)


def extract_bag(
    bag_info: BagInfo,
    topics: list[str],
    output_dir: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> tuple[Path, list[str]]:
    """Extract selected topics from one bag to apairo channel directories.

    The channels are written beside the sequence's own and put in place at the
    end: a run that fails or is interrupted changes nothing, and one that is
    killed is undone by the next run on the sequence. An earlier extraction is
    therefore on disk together with the new one until the end. Files of another
    origin in a channel's directory are kept.

    Args:
        bag_info: Bag metadata.
        topics: ROS topic names to extract.
        output_dir: Root output directory; sequence lands in output_dir/<bag_stem>/.
        progress_cb: Optional callback(messages_done, messages_total).

    Returns:
        (seq_dir, skipped_topics) where skipped_topics were missing or
        unsupported; an unsupported one reads ``/topic (Type: reason)`` and
        is in metadata.yaml under ``skipped_topics``. A topic some of whose messages could not be read is
        listed too, with the count and the reason: its channel holds the
        others.

    Raises:
        ValueError: The sequence directory would be the bag itself (a ROS 2
            bag extracted into its own parent directory) or another ROS 2 bag,
            the sequence already holds the extraction of another bag (or a
            ``metadata.yaml`` no extraction wrote), two selected topics map to
            the same channel name, a topic has the name of a channel or folder
            that no extraction wrote, or another process is writing the sequence.
    """
    seq_dir = output_dir / sequence_name(bag_info.path)
    bag_real = bag_info.path.resolve()
    if seq_dir.resolve() == bag_real or (
        bag_real.is_dir() and bag_real in seq_dir.resolve().parents
    ):
        raise ValueError(
            f"The output directory would put the sequence in the bag itself "
            f"({seq_dir}): extracting would overwrite the bag's metadata.yaml. "
            f"Choose an output directory other than the one holding the bag."
        )
    refuse_bag_dir(seq_dir)

    bag_topic_names = topics_in_bag(bag_info)
    available = [t for t in topics if t in bag_topic_names]
    missing = [t for t in topics if t not in bag_topic_names]
    clashes = colliding_channels(available)
    if clashes:
        detail = "; ".join(f"{', '.join(ts)} -> '{name}'" for name, ts in clashes.items())
        raise ValueError(
            f"Several topics would be written to the same channel directory "
            f"({detail}). Extract them in separate runs."
        )
    if not available:
        # Nothing to read: opening the bag with no connection selected would
        # read all of it, and a sequence extracted earlier must stay as it is.
        return seq_dir, list(missing)
    with swapping(seq_dir, channels=True) as swap:
        _refuse_other_bag(seq_dir, bag_info)
        msgtypes = {t.name: t.msgtype for t in bag_info.topics}
        _refuse_foreign_channels(
            seq_dir, [topic_to_dir(t) for t in available if is_supported_msgtype(msgtypes[t])]
        )
        return _extract(bag_info, seq_dir, swap, available, missing, progress_cb)


def _refuse_other_bag(seq_dir: Path, bag_info: BagInfo) -> None:
    """Refuse to extend a sequence that holds another bag's extraction.

    An earlier path that is relative (written by an older version) means
    nothing from another directory: the bag is then the same when its name,
    message count and duration are. The path of a bag recorded again under the
    same name is not enough either: its count and duration tell.
    """
    import yaml

    meta_path = seq_dir / "metadata.yaml"
    if not meta_path.is_file():
        return
    try:
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        earlier = Path(str(meta["bag"])) if meta else None
    except (ValueError, KeyError, TypeError, yaml.YAMLError):
        raise ValueError(
            f"{meta_path} was not written by an extraction, which would replace "
            f"it. Choose another output directory, or move that file."
        ) from None
    if earlier is None:  # an empty file
        return
    bag_real = bag_info.path.resolve()
    same_content = (
        meta.get("message_count", bag_info.message_count) == bag_info.message_count
        and abs(float(meta.get("duration_s", bag_info.duration_s)) - bag_info.duration_s) < 1e-3
    )
    if earlier.is_absolute() or earlier.exists():
        same = earlier.resolve() == bag_real
        if same and not same_content:
            raise ValueError(
                f"{bag_real} was recorded again since the sequence "
                f"'{seq_dir.name}' was extracted from it (it held "
                f"{meta.get('message_count')} messages over {meta.get('duration_s')} s, "
                f"it now holds {bag_info.message_count} over "
                f"{bag_info.duration_s:.3f} s): extracting it would mix two "
                f"recordings. Choose another output directory, or remove "
                f"{seq_dir} to replace it."
            )
    else:
        same = earlier.name == bag_info.path.name and same_content
    if not same:
        raise ValueError(
            f"The sequence '{seq_dir.name}' already holds an extraction of "
            f"{earlier}: extracting {bag_real} into it would mix two "
            f"recordings. Choose another output directory, or remove "
            f"{seq_dir} to replace it."
        )


def _declared(seq_dir: Path) -> dict:
    return read_config(seq_dir).get("channels", {}) if config_exists(seq_dir) else {}


def _read_metadata(directory: Path) -> dict:
    """The ``metadata.yaml`` of a channel or sequence, empty if it has none."""
    import yaml

    try:
        meta = yaml.safe_load((directory / "metadata.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _is_channel_of(seq_dir: Path, name: str, topic: str) -> bool:
    """Whether the channel *name* is an earlier extraction of *topic* itself,
    not a channel of another origin that happens to have its name."""
    return (
        _declared(seq_dir).get(name, {}).get("kind") == "raw"
        and _read_metadata(seq_dir / name).get("topic") == topic
    )


def _refuse_foreign_channels(seq_dir: Path, names: Iterable[str]) -> None:
    """Refuse to replace a channel, or a folder, that no extraction wrote.

    Every version names the topic in the ``metadata.yaml`` of the channels it
    extracts. A raw channel without one, in a sequence whose extraction lists
    it, may have lost that file: it is replaced, with a warning.
    """
    declared = _declared(seq_dir)
    for name in names:
        path = seq_dir / name
        if not path.exists() or (path.is_dir() and not any(path.iterdir())):
            continue
        kind = declared.get(name, {}).get("kind")
        if kind != "preprocess" and "topic" in _read_metadata(path):
            continue
        if kind == "raw" and name in (_read_metadata(seq_dir).get("channels") or ()):
            warnings.warn(
                f"The channel '{name}' of {seq_dir} has no readable metadata.yaml "
                f"to tell its origin: it is taken for an earlier extraction and "
                f"replaced.",
                UserWarning,
                stacklevel=4,
            )
            continue
        raise ValueError(
            f"{seq_dir} already has a channel or folder '{name}' that no extraction wrote "
            f"({f'kind: {kind}' if kind else 'not declared'}): extracting the topic "
            f"of that name would replace it. Leave the topic out, choose another "
            f"output directory, or rename or remove '{name}' first (apairo channel "
            f"remove {name} --path {seq_dir} --purge deletes its data)."
        )


def _extract(
    bag_info: BagInfo,
    seq_dir: Path,
    swap: Swap,
    available: list[str],
    missing: list[str],
    progress_cb,
) -> tuple[Path, list[str]]:
    from apairo_ros.bag import open_reader

    dropped: dict[str, list] = {}  # topic -> [count, first reason]

    def drop(topic: str, exc: Exception) -> None:
        entry = dropped.setdefault(topic, [0, f"{type(exc).__name__}: {exc}"])
        entry[0] += 1

    total = sum(t.msgcount for t in bag_info.topics if t.name in set(available))

    # Streaming state. Frame topics (point clouds, images, …) are the memory
    # hog, so each message is written to its own .npy as it arrives and only
    # lightweight bookkeeping (per-topic frame count + timestamps) is held in
    # RAM — keeping memory bounded regardless of bag size. Sequence topics
    # produce tiny fixed-length vectors, so they are buffered and stacked once
    # at the end (their footprint is ∝ message count, not data volume, and
    # np.stack needs the whole array anyway).
    frame_counts: dict[str, int] = {}
    frame_timestamps: dict[str, list[float]] = {}
    seq_data: dict[str, list[tuple[int, np.ndarray]]] = {}
    msgtypes: dict[str, str] = {}
    pc2_fields: dict[str, list[str]] = {}
    frame_ids: dict[str, dict[str, None]] = {}  # in order of appearance
    # TF: dynamic edges -> one pose channel per (source, parent, child);
    # static edges (/tf_static) -> calibration (time-independent, not channels).
    tf_edges: dict[tuple[str, str, str], list[tuple[float, np.ndarray]]] = {}
    tf_static: dict[tuple[str, str], np.ndarray] = {}
    tf_topics: set[str] = set()
    tf_produced: set[str] = set()
    tf_lags: dict[str, list[float]] = {}
    done = 0

    with open_reader(bag_info.path, bag_info.typestore) as reader:
        topic_conns: dict[str, list] = {}
        for conn in reader.connections:
            if conn.topic in available:
                topic_conns.setdefault(conn.topic, []).append(conn)
                if conn.topic not in msgtypes:
                    msgtypes[conn.topic] = conn.msgtype

        all_conns = [c for conns in topic_conns.values() for c in conns]

        for conn, timestamp_ns, rawdata in reader.messages(connections=all_conns):
            topic = conn.topic
            try:
                msg = reader.deserialize(rawdata, conn.msgtype)
            except Exception as exc:
                drop(topic, exc)  # counted and reported, never silent
                done += 1
                if progress_cb and done % 50 == 0:
                    progress_cb(done, total)
                continue

            # /tf and /tf_static carry many parent→child edges per message;
            # demultiplex them into per-edge pose streams instead of one channel.
            if is_tf_type(conn.msgtype):
                tf_topics.add(topic)
                _accumulate_tf(
                    msg, topic, timestamp_ns / 1e9, tf_edges, tf_static, tf_produced, tf_lags
                )
                done += 1
                if progress_cb and done % 50 == 0:
                    progress_cb(done, total)
                continue

            # Coordinate frames the headers name (ROS1 leading slash stripped).
            # Headerless messages leave it empty.
            hdr = getattr(msg, "header", None)
            fid = getattr(hdr, "frame_id", "") if hdr is not None else ""
            fid = fid.strip() if isinstance(fid, str) else ""
            frame_ids.setdefault(topic, {})[fid.removeprefix("/")] = None

            try:
                arr = convert_message(msg, conn.msgtype)
            except Exception as exc:  # a message that cannot be laid out
                drop(topic, exc)
                arr = None
            if arr is not None:
                if is_frame_type(conn.msgtype):
                    channel_dir = swap.staging / topic_to_dir(topic)
                    if topic not in frame_counts:
                        channel_dir.mkdir()
                    idx = frame_counts.get(topic, 0)
                    np.save(channel_dir / f"{idx:06d}.npy", arr)
                    frame_counts[topic] = idx + 1
                    frame_timestamps.setdefault(topic, []).append(timestamp_ns / 1e9)
                    if msgtype_short(conn.msgtype) == "PointCloud2" and topic not in pc2_fields:
                        pc2_fields[topic] = pointcloud2_field_names(msg)
                else:
                    seq_data.setdefault(topic, []).append((timestamp_ns, arr))

            done += 1
            if progress_cb and done % 50 == 0:
                progress_cb(done, total)

    if progress_cb:
        progress_cb(total, total)

    # ── Finalize the channels ────────────────────────────────────────────────
    # Frame .npy files are already written; here we only flush their sidecar
    # files (timestamps, metadata) and stack/write the buffered seq topics.
    skipped: list[str] = list(missing)
    skipped_why: dict[str, str] = {}  # topic -> type and reason, for metadata.yaml
    declare: dict[str, tuple[str, dict]] = {}  # channel -> loader, other fields

    # A channel has one frame: with several in its headers, labelling it with the
    # first would apply the wrong extrinsics to the others.
    frames_of: dict[str, str | None] = {t: None for t in available}
    for topic, ids in frame_ids.items():
        if len(ids) == 1:
            frames_of[topic] = next(iter(ids)) or None
            continue
        shown = ", ".join(repr(i) for i in list(ids)[:5]) + (", ..." if len(ids) > 5 else "")
        warnings.warn(
            f"{bag_info.path.name}: {topic} changes frame_id during the bag ({shown}); "
            f"its channel gets no frame.",
            UserWarning,
            stacklevel=3,
        )

    for topic in available:
        if topic in tf_topics:
            continue  # handled as per-edge channels below
        dir_name = topic_to_dir(topic)
        msgtype = msgtypes.get(topic, "unknown")
        channel_dir = swap.staging / dir_name

        if frame_counts.get(topic, 0) > 0:
            np.savetxt(channel_dir / "timestamps.txt", np.array(frame_timestamps[topic]))
            _write_channel_metadata(
                channel_dir, topic, msgtype,
                frame_counts[topic], pc2_fields.get(topic),
            )
            declare[dir_name] = ("npys", {"frame": frames_of[topic]})

        elif topic in seq_data and seq_data[topic]:
            frames = seq_data[topic]
            channel_dir.mkdir()
            np.save(channel_dir / f"{dir_name}.npy", np.stack([arr for _, arr in frames]))
            np.savetxt(channel_dir / "timestamps.txt", np.array([ts / 1e9 for ts, _ in frames]))
            _write_channel_metadata(channel_dir, topic, msgtype, len(frames))
            declare[dir_name] = ("npy", {"frame": frames_of[topic]})

        elif is_supported_msgtype(msgtype) or is_tf_type(msgtype):
            reason = f" ({dropped[topic][1]})" if topic in dropped else ""
            skipped_why[topic] = f"{msgtype_short(msgtype)}: no message could be read{reason}"
        else:
            skipped_why[topic] = f"{msgtype}: not a type apairo_ros converts"

    skipped.extend(f"{topic} ({why})" for topic, why in skipped_why.items())
    for topic, lags in tf_lags.items():
        lag = float(np.median(lags))
        if abs(lag) > _TF_CLOCK_GAP_S:
            warnings.warn(
                f"{bag_info.path.name}: {topic} is stamped with its header.stamp, "
                f"about {abs(lag):.4g} s {'before' if lag > 0 else 'after'} the bag's "
                f"receive time, which stamps the other channels (simulated time in the "
                f"headers?): synchronize() will not pair them.",
                UserWarning,
                stacklevel=3,
            )
    edges = _write_tf_edges(swap.staging, tf_edges)
    _refuse_foreign_channels(seq_dir, edges)  # their names were not known before
    declare.update(edges)
    skipped.extend(sorted(tf_topics - tf_produced))
    # A requested topic that gave nothing: its earlier channel is stale.
    retired = [
        name
        for topic in (*skipped_why, *missing)
        if (name := topic_to_dir(topic)) not in declare and _is_channel_of(seq_dir, name, topic)
    ]
    # Messages that could not be read, on topics that otherwise were: the
    # channel is short of them, so say how many and why.
    for topic, (count, reason) in sorted(dropped.items()):
        if topic in skipped_why or topic in skipped:
            continue
        note = f"{topic} ({count} message(s) could not be read: {reason})"
        skipped.append(note)
        warnings.warn(f"{bag_info.path.name}: {note}", UserWarning, stacklevel=3)

    _write_sequence_metadata(
        swap.staging, bag_info, (set(_declared(seq_dir)) - set(retired)) | set(declare),
        dropped, skipped_why,
    )

    def register() -> None:
        for name in retired:
            remove_channel(seq_dir, name)
        for name, (loader, fields) in declare.items():
            register_raw_channel(seq_dir, name, loader, **fields)
        _write_tf_calibration(seq_dir, tf_static)

    swap.commit(
        retire=retired,
        register=register,
        channels=[*retired, *declare],
        # the key register_static_transform gives an edge
        transforms=[f"{parent}_to_{child}" for parent, child in tf_static],
    )
    return seq_dir, skipped


def _strip_slash(name: str) -> str:
    name = (name or "").strip()
    return name[1:] if name.startswith("/") else name


def _is_static_tf_topic(topic: str) -> bool:
    """A ``/tf_static``-style topic (latched static transforms)."""
    return "static" in topic.rstrip("/").rsplit("/", 1)[-1]


# A transform received this long after its stamp is not late: the clocks differ.
_TF_CLOCK_GAP_S = 60.0


def _accumulate_tf(
    msg, topic: str, received: float, edges: dict, static: dict, produced: set, lags: dict
) -> None:
    """Split a TFMessage into transform samples.

    Dynamic edges (``/tf``) accumulate into ``edges`` keyed by *source topic*
    (preserved verbatim, never merged/dropped). Static edges (``/tf_static``)
    are time-independent, so they go to ``static`` (latest value per edge) and
    become *calibration* rather than channels. ``produced`` collects the topics
    that yielded at least one transform, ``lags`` how long after its stamp each
    dynamic transform was *received* (seconds, per topic).
    """
    is_static = _is_static_tf_topic(topic)
    for ts in getattr(msg, "transforms", []):
        parent = _strip_slash(ts.header.frame_id)
        child = _strip_slash(ts.child_frame_id)
        if not parent or not child:
            continue
        produced.add(topic)
        tr, q = ts.transform.translation, ts.transform.rotation
        pose = np.array([tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w], dtype=np.float64)
        if is_static:
            static[(parent, child)] = pose
        else:
            # An edge keeps its own header.stamp (declared as ``stamp: header``
            # in the channel's metadata.yaml), unlike the other channels,
            # which carry the bag's receive time.
            stamp = ts.header.stamp
            t = (int(stamp.sec) * 10**9 + int(stamp.nanosec)) / 1e9
            edges.setdefault((topic, parent, child), []).append((t, pose))
            lags.setdefault(topic, []).append(received - t)


def _write_tf_edges(staging: Path, edges: dict) -> dict[str, tuple[str, dict]]:
    """Write every dynamic transform edge as its own stacked pose channel
    (faithful). Returns their declarations: ``{channel: (loader, fields)}``."""
    names: dict[str, tuple] = {}
    declare: dict[str, tuple[str, dict]] = {}
    for (topic, parent, child), samples in edges.items():
        dir_name = f"{topic_to_dir(topic)}__{parent}__{child}".replace("/", "_")
        channel_dir = staging / dir_name
        if channel_dir.exists():
            raise ValueError(
                f"{names.get(dir_name, 'A topic')} and the transform edge "
                f"{(topic, parent, child)} would be written to the same channel "
                f"'{dir_name}'."
            )
        names[dir_name] = (topic, parent, child)
        channel_dir.mkdir()
        samples = sorted(samples, key=lambda s: s[0])
        np.save(channel_dir / f"{dir_name}.npy", np.stack([pose for _, pose in samples]))
        np.savetxt(channel_dir / "timestamps.txt", np.array([t for t, _ in samples]))
        _write_channel_metadata(channel_dir, f"{topic}:{parent}->{child}",
                                "tf2_msgs/msg/TFMessage", len(samples),
                                stamp="header")
        declare[dir_name] = ("npy", {"transform": {
            "parent": parent, "child": child, "source": topic, "format": "t_xyz_q_xyzw",
        }})
    return declare


def _pose7_to_matrix(pose) -> np.ndarray:
    """``[tx,ty,tz, qx,qy,qz,qw]`` -> 4x4 homogeneous transform."""
    tx, ty, tz, qx, qy, qz, qw = (float(v) for v in pose)
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 0.0 if n == 0.0 else 2.0 / n
    m = np.eye(4)
    m[0, 0] = 1 - s * (qy * qy + qz * qz)
    m[0, 1] = s * (qx * qy - qz * qw)
    m[0, 2] = s * (qx * qz + qy * qw)
    m[1, 0] = s * (qx * qy + qz * qw)
    m[1, 1] = 1 - s * (qx * qx + qz * qz)
    m[1, 2] = s * (qy * qz - qx * qw)
    m[2, 0] = s * (qx * qz - qy * qw)
    m[2, 1] = s * (qy * qz + qx * qw)
    m[2, 2] = 1 - s * (qx * qx + qy * qy)
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def _write_tf_calibration(seq_dir: Path, static: dict) -> None:
    """Write static transforms as extrinsics in ``.apairo/calibration.yaml``."""
    for (parent, child), pose in static.items():
        register_static_transform(seq_dir, parent, child, _pose7_to_matrix(pose))


def _write_channel_metadata(
    channel_dir: Path,
    topic: str,
    msgtype: str,
    count: int,
    pc2_fields: list[str] | None = None,
    stamp: str | None = None,
) -> None:
    import yaml
    meta: dict = {"topic": topic, "msgtype": msgtype, "count": count}
    if stamp:
        meta["stamp"] = stamp
    if pc2_fields:
        meta["fields"] = pc2_fields
    with open(channel_dir / "metadata.yaml", "w") as f:
        yaml.dump(meta, f, default_flow_style=False)


def _write_sequence_metadata(
    directory: Path, bag_info: BagInfo, channels: set[str],
    dropped: dict, skipped: dict,
) -> None:
    import yaml

    meta = {
        "bag": str(bag_info.path.resolve()),
        "duration_s": round(bag_info.duration_s, 3),
        "size_mb": round(bag_info.size_mb, 1),
        "message_count": bag_info.message_count,
        "channels": sorted(channels),
    }
    if dropped:
        meta["dropped_messages"] = {
            topic: {"count": count, "reason": reason}
            for topic, (count, reason) in sorted(dropped.items())
        }
    if skipped:
        meta["skipped_topics"] = dict(sorted(skipped.items()))
    with open(directory / "metadata.yaml", "w") as f:
        yaml.dump(meta, f, default_flow_style=False)
