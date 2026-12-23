"""Defects found by the Review 2026-12-09 in offline extraction."""
from __future__ import annotations

from pathlib import Path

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


# ── command line ──────────────────────────────────────────────────────────────


def _exit_code(argv) -> int:
    from apairo_ros.cli import main

    try:
        main(argv)
    except SystemExit as exc:
        return exc.code or 0
    return 0


def _bags_dir(tmp_path, fmt="ros1", names=("a", "b")):
    src = tmp_path / "bags"
    for n in names:
        write_tiny_bag(src / (f"{n}.bag" if fmt == "ros1" else n), fmt)
    return src


_PP_SRC = '''
import numpy as np
from apairo import FramePreprocessor

class Centroid(FramePreprocessor):
    input_keys = ["points"]
    output_key = "centroid"
    def __call__(self, sample):
        return np.mean(sample.data["points"], axis=0)
'''


def test_cli_refuses_a_preprocessor_output_named_like_an_extracted_channel(tmp_path):
    """Review 2026-12-09 (ROS-02): output=<extracted channel> replaced the raw
    frames and the command ended with code 0."""
    src = _bags_dir(tmp_path)
    pp = tmp_path / "pp"
    pp.mkdir()
    (pp / "mypp.py").write_text(_PP_SRC)
    code = _exit_code([
        "-i", str(src), "-t", LIDAR_TOPIC, "-o", str(tmp_path / "out"), "-w", "1",
        "--preprocess-dir", str(pp), "--preprocess", "mypp.Centroid:points=lidar,output=lidar",
    ])
    assert code == 2
    assert not (tmp_path / "out").exists()


def test_cli_refuses_an_unknown_preprocessor_input(tmp_path):
    """Review 2026-12-09 (ROS-02): a mapping key that is not an input is an error."""
    src = _bags_dir(tmp_path)
    pp = tmp_path / "pp"
    pp.mkdir()
    (pp / "mypp.py").write_text(_PP_SRC)
    assert _exit_code([
        "-i", str(src), "-t", LIDAR_TOPIC, "-o", str(tmp_path / "out"),
        "--preprocess-dir", str(pp), "--preprocess", "mypp.Centroid:point=lidar",
    ]) == 2


@pytest.mark.parametrize("flag", ["--points", "--image", "--odom"])
def test_cli_refuses_an_mnt_role_that_names_no_channel(tmp_path, flag):
    """Review 2026-12-09 (ROS-22, ROS-20): a role matching no extracted channel
    gave an empty mission, "Done!" and exit code 0."""
    src = _bags_dir(tmp_path)
    mnt = tmp_path / "mnt"
    argv = ["-i", str(src), "-t", LIDAR_TOPIC, "--mnt-output", str(mnt)]
    assert _exit_code(argv + [flag, "/lidar"]) == 2  # a topic, not a channel
    assert _exit_code(argv + [flag, "foo"]) == 2
    assert not mnt.exists()


def test_cli_bags_filter_names_only_what_exists(tmp_path):
    """Review 2026-12-09 (ROS-20): an unknown name next to a known one was
    ignored, and 'run_1' matched the ROS 2 bags 'run_1.0' and 'run_1.1'."""
    src = _bags_dir(tmp_path, "ros2", names=("run_1.0", "run_1.1", "other"))
    base = ["-i", str(src), "-t", LIDAR_TOPIC, "-w", "1"]
    assert _exit_code(base + ["-o", str(tmp_path / "o1"), "--bags", "other", "run_1.O"]) == 2
    assert _exit_code(base + ["-o", str(tmp_path / "o2"), "--bags", "run_1"]) == 2
    assert _exit_code(base + ["-o", str(tmp_path / "o3"), "--bags", "run_1.0"]) == 0
    assert sorted(p.name for p in (tmp_path / "o3").iterdir() if p.name != ".apairo") == ["run_1.0"]


def test_cli_options_without_input_are_a_usage_error(tmp_path):
    """Review 2026-12-09 (ROS-20): -o and -t without --input started the TUI
    and were lost."""
    assert _exit_code(["-o", str(tmp_path / "out"), "-t", LIDAR_TOPIC]) == 2


def test_cli_interrupt_exits_130(tmp_path, monkeypatch):
    """Review 2026-12-09 (ROS-19): Ctrl+C ended with code 0."""
    import apairo_ros.cli as cli

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_extraction", interrupted)
    src = _bags_dir(tmp_path)
    assert _exit_code(["-i", str(src), "-t", LIDAR_TOPIC, "-o", str(tmp_path / "out")]) == 130


# ── TUI state machine, driven by scripted answers ─────────────────────────────


def _drive_tui(monkeypatch, tmp_path, answers, run):
    """Run ``cli.interactive()`` answering each prompt from ``answers`` in
    order; ``run`` replaces the extraction itself."""
    import questionary

    import apairo_ros.cli as cli

    script = list(answers)

    def prompt(kind):
        def make(message, *args, **kwargs):
            choices = kwargs.get("choices", [])
            values = [
                c.value if isinstance(c, questionary.Choice) else c
                for c in choices if not isinstance(c, questionary.Separator)
            ]
            default = kwargs.get("default")
            if kind == "select" and default is not None and default not in values:
                raise ValueError(f"Invalid `default` value passed: {default!r}")

            class _Q:
                def ask(self_inner):
                    return script.pop(0)
            return _Q()
        return make

    for kind in ("select", "path", "text", "checkbox", "confirm"):
        monkeypatch.setattr(cli.questionary, kind, prompt(kind))
    monkeypatch.setattr(cli, "_run_extraction", run)
    result = cli.interactive()
    assert script == []  # every answer was used
    return result


def test_tui_mnt_only_chosen_late_writes_no_apairo_dataset(tmp_path, monkeypatch):
    """Review 2026-12-09 (ROS-16): 'MNT only' picked from the confirmation
    screen still passed the apairo output directory, so 8 .npy were written."""
    src = _bags_dir(tmp_path, names=("a",))
    calls = []
    from apairo_ros.bag import read_bag_info, find_bags

    bag = read_bag_info(find_bags(src)[0])
    answers = [
        str(src), [bag], [LIDAR_TOPIC],
        "skip", "apairo", str(tmp_path / "out"), "mnt",  # CONFIRM: change MNT
        "mnt", "lidar", "(none)", "(none)", str(tmp_path / "mnt"),
        "go",
    ]
    failed = _drive_tui(monkeypatch, tmp_path, answers, lambda *a, **k: calls.append(a) or 0)
    assert failed == 0
    (_, _, _, output_dir, mnt_config), = calls
    assert output_dir is None and mnt_config.points_channel == "lidar"


def test_tui_changing_the_output_of_a_mnt_only_run_writes_no_apairo_dataset(
    tmp_path, monkeypatch
):
    """Review 2026-12-09, relecture: 'Change output directory' on the
    confirmation screen of a MNT-only run asked for an apairo directory and
    turned the run into an apairo extraction."""
    from apairo_ros.bag import read_bag_info, find_bags

    src = _bags_dir(tmp_path, names=("a",))
    calls = []
    bag = read_bag_info(find_bags(src)[0])
    answers = [
        str(src), [bag], [LIDAR_TOPIC],
        "skip", "mnt", "lidar", "(none)", "(none)", str(tmp_path / "mnt"),
        "output",  # CONFIRM
        "lidar", "(none)", "(none)", str(tmp_path / "mnt2"),
        "go",
    ]
    _drive_tui(monkeypatch, tmp_path, answers, lambda *a, **k: calls.append(a) or 0)
    (_, _, _, output_dir, mnt_config), = calls
    assert output_dir is None and mnt_config.output_dir == tmp_path / "mnt2"


def test_tui_returning_to_the_topics_does_not_crash_and_failures_are_returned(
    tmp_path, monkeypatch
):
    """Review 2026-12-09 (ROS-16): a role whose channel left the topic list
    crashed the next MNT screen; a refused run (ValueError) ended the session;
    failed bags ended with code 0."""
    from apairo_ros.bag import read_bag_info, find_bags

    src = _bags_dir(tmp_path, names=("a",))
    bag = read_bag_info(find_bags(src)[0])
    runs = []

    def run(*a, **k):
        runs.append(a)
        if len(runs) == 1:
            raise ValueError("Several bags would be extracted to the same sequence")
        return 1

    answers = [
        str(src), [bag], [LIDAR_TOPIC],
        "skip", "mnt", "lidar", "(none)", "(none)", str(tmp_path / "mnt"),
        "go",                                    # refused: back on CONFIRM
        "topics", [IMU_TOPIC],
        "skip", "both", "(none)", "(none)", "(none)", str(tmp_path / "mnt"),
        str(tmp_path / "out"),
        "go",
    ]
    assert _drive_tui(monkeypatch, tmp_path, answers, run) == 1
    assert len(runs) == 2


def test_main_exits_1_when_a_tui_bag_failed(monkeypatch):
    import apairo_ros.cli as cli

    monkeypatch.setattr(cli, "interactive", lambda: 2)
    assert _exit_code([]) == 1


def test_an_edge_of_tf_is_an_odometry_role(tmp_path):
    """Review 2026-12-09, relecture: the channel of a /tf edge is a valid MNT
    odometry role, as it was before the role check."""
    from conftest import write_tf_bag
    from apairo_ros.export_mnt import MntExportConfig
    from apairo_ros.runner import run_extraction

    info = read_bag_info(write_tf_bag(tmp_path / "run.bag", "ros1"))
    cfg = MntExportConfig(
        odometry_channel="tf__odom__base_link", output_dir=tmp_path / "mnt"
    )
    res = run_extraction([info], ["/tf"], tmp_path / "out", mnt_config=cfg, workers=1)
    assert res[0][2] is None
    assert (tmp_path / "mnt" / "run" / "trajectory.zarr").exists()


def test_a_failed_preprocessor_keeps_the_output_of_the_earlier_run(tmp_path):
    """Review 2026-12-09, relecture: a second pass that fails leaves the valid
    output of the first, still declared and loadable."""
    import warnings

    from apairo import FramePreprocessor
    from apairo.core.config import read_config
    from apairo_ros.preprocess import PreprocessConfig, run_preprocessors

    class Good(FramePreprocessor):
        input_keys = ["lidar"]
        output_keys = ["n"]

        def __call__(self, s):
            return s.data["lidar"][:1]

    class Bad(Good):
        def __call__(self, s):
            raise RuntimeError("bug")

    warnings.simplefilter("ignore", FutureWarning)
    seq, _ = extract_bag(_info(tmp_path / "run.bag"), [LIDAR_TOPIC], tmp_path / "out")
    run_preprocessors(seq, [PreprocessConfig(Good, "n", {"lidar": "lidar"})])
    before = sorted(p.name for p in (seq / "n").iterdir())
    with pytest.raises(RuntimeError):
        run_preprocessors(seq, [PreprocessConfig(Bad, "n", {"lidar": "lidar"})])
    assert sorted(p.name for p in (seq / "n").iterdir()) == before
    assert not list(seq.glob(".*.earlier"))
    assert "n" in read_config(seq)["channels"]
    assert len(_loadable(tmp_path / "out")) == 2 * LIDAR_COUNT


def test_reextracting_from_another_directory_is_not_another_bag(tmp_path, monkeypatch):
    """Review 2026-12-09, relecture: a bag given by a relative path is the same
    bag from another working directory; metadata.yaml records it absolute."""
    write_tiny_bag(tmp_path / "data" / "run.bag", "ros1")
    monkeypatch.chdir(tmp_path)
    extract_bag(read_bag_info(Path("data/run.bag")), [LIDAR_TOPIC], tmp_path / "out")
    meta_path = tmp_path / "out" / "run" / "metadata.yaml"
    assert Path(yaml.safe_load(meta_path.read_text())["bag"]).is_absolute()
    monkeypatch.chdir(tmp_path / "data")
    extract_bag(read_bag_info(Path("run.bag")), [LIDAR_TOPIC], tmp_path / "out")
    # a metadata.yaml of an earlier version holds the relative path
    meta = yaml.safe_load(meta_path.read_text())
    meta["bag"] = "data/run.bag"
    meta_path.write_text(yaml.dump(meta))
    extract_bag(read_bag_info(Path("run.bag")), [LIDAR_TOPIC], tmp_path / "out")
