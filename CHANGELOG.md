# Changelog

## [0.1.2] - Unreleased

Found by the review of 2026-12-09, each with a test built from its
reproduction.

### Added

- `BagDataset`, the extraction and the live node convert the `sensor_msgs`
  readings `MagneticField`, `Range`, `FluidPressure`, `Temperature`,
  `RelativeHumidity`, `Illuminance` and `BatteryState`, and the `std_msgs`
  scalars (`Bool`, `Int8` to `UInt64`, `Float32`, `Float64`); columns and
  dtypes are in the README. `BagDataset(path)` without `topics=` therefore has
  more channels on a bag that carries such topics.

### Fixed

- `extract_bag` no longer reads a whole bag, nor strips the timestamps of an
  already extracted channel, when none of the requested topics is in it: it
  returns the topics as skipped before opening the bag or touching the
  sequence.
- `--preprocess` refuses (exit code 2) an output named like an extracted
  channel or like another preprocessor's output, and a mapping key that is not
  an input of the preprocessor; `run_preprocessors` raises `ValueError` for
  the same outputs and the TUI refuses them too.
- A failed or interrupted extraction restores the sequence: the files of an
  earlier extraction and its `channels.yaml`, calibration and metadata come
  back, and nothing stays declared without its folder, so the dataset keeps
  loading.
- Extracting a bag into a sequence whose `metadata.yaml` names another bag is
  refused with a `ValueError` proposing another output directory, instead of
  mixing the channels of two recordings.
- A topic whose `header.frame_id` changes during the bag is no longer labelled
  with the first one: its channel gets no `frame`, and a warning names them.
- Header stamps are converted as `ns / 1e9`, like the receive time and apairo's
  own clocks. They could differ in the last digit, so that two stamps of one
  instant did not pair exactly.
- The extraction warns when the header stamps of `/tf` are more than a minute away
  from the receive time that stamps the other channels (a bag of a simulation):
  `synchronize()` cannot pair them.
- `32FC1; compressedDepth` CompressedImage messages are decoded to float32
  metres (NaN where invalid) with the parameters of their header, instead of
  storing the quantised inverse depth.
- The same-clock check of multi-input preprocessors uses an absolute tolerance
  (1 microsecond): channels shifted by 0.1 s or hours at epoch times are
  refused instead of paired by position.
- Re-extracting no longer serves stale data: a requested topic that is absent
  from the bag or has no readable frame has its earlier channel removed and
  undeclared, and a preprocessor's output directory is emptied before it is
  rewritten (and removed if the run fails).
- TUI: 'MNT only' chosen late no longer writes the apairo dataset, deselecting
  a topic mapped to an MNT role no longer crashes the next MNT screen, a
  refused run (e.g. two bags of one name) returns to the confirmation screen,
  and the exit code is 1 when a bag failed.
- Parallel extraction: a worker killed (out of memory) fails its bag with the
  error reported, instead of raising `BrokenProcessPool` out of
  `run_extraction`; the dataset manifest is still written for the sequences
  that finished.
- Ctrl+C during an extraction ends with exit code 130 instead of 0; a half-
  written preprocessor output is removed.
- Headless: `--bags` matches bag and sequence names only (`run_1` no longer
  selects `run_1.0` and `run_1.1`) and an unknown name is a usage error;
  extraction options without `--input` are a usage error; MNT roles naming no
  channel of the run exit with code 2.
- A MNT role (`--points`, `--image`, `--odom`) naming no channel of the run (a
  topic name instead of a channel name, or a topic not selected with `-t`) is
  refused before any work, with the list of channels, instead of an empty
  mission, "Done!" and exit code 0.
- `extract_bag_to_mnt` and `export_to_mnt` refuse a mission directory that is
  a ROS 2 bag instead of overwriting its `metadata.yaml`.
- Direct MNT export counts, warns about and records in `metadata.yaml` the
  messages it cannot read (also a truncated cloud, which no longer fails the
  whole bag), as the extraction does; `extract_bag_to_mnt` returns the skipped
  topics.
- `LiveSource` hands the chain a copy of each kept message, so a step that
  edits its array in place is applied once per message, as on the recorded
  chain.
- MNT export writes points, images and trajectory on one reference clock
  (points, else images, else trajectory), matching the other roles to the
  nearest message within `sync_tolerance`; `timestamps.zarr` is that clock. A
  reference frame with no such message is left out, with a warning and its
  count in `metadata.yaml` (`unmatched_frames`); the export is refused only
  when no frame has one. A MNT-only run passes `sync_tolerance` on.
- MNT export no longer crashes on mono images (mono8) and refuses 16-bit or
  float images, before writing anything, instead of clipping them to 255.
- MNT export keeps float64 positions and the clouds' own dtype (UTM metres and
  epoch per-point times are no longer rounded to float32).
- `ChainNode` counts and skips a message it cannot convert (`dropped`, with a
  warning) instead of raising inside the subscription callback.
- `LiveSource` restarts its buffers, with a warning, when the clock goes back
  by more than `jump_back` seconds (a looped bag, a simulator reset) instead
  of staying mute; `resets` counts them.
- MNT export refuses an odometry role that is not a pose (an Imu or Twist
  channel gave a wrong trajectory without error).
- `LiveSource` bounds the buffers of the non-reference channels by
  `max_buffer` when the reference is silent; `ChainNode` accepts `max_buffer`.
- `/tf` edge channels declare `stamp: header` in their `metadata.yaml`: an
  edge keeps the transform's own `header.stamp`, while the other channels are
  stamped at reception (README, Transforms).
- `LiveSource` and `ChainNode` give the frames of `Chain.on(source)`, which
  now reads only the channels the chain needs (apairo 0.11.1). A channel the
  outputs do not read no longer changes which frames come out live.

### From the review of 2026-12-23

No data lost:

- Channels, preprocessor outputs and MNT missions are written aside
  (`.extracting`, in the sequence or the mission) and put in place at the end,
  declared last. A failure or Ctrl+C at any moment leaves the earlier data and
  the files of the user in a channel's folder as they were; what a killed run
  leaves is undone by the next one. An extraction done again needs the space of
  the earlier and the new channels together until it ends. Two processes
  writing one sequence at once: the second is refused.
- A re-extraction keeps the files it did not write in a channel's folder.
- A requested topic that is absent from the bag, or gives nothing, removes a
  channel only if that channel is an earlier extraction of this very topic; it
  deleted any channel of the same name.
- A topic with the name of a channel or folder that no extraction wrote (a
  preprocessor's output, hand-made labels) is refused, with what to do; its
  data were replaced.
- A preprocessor that cannot be built (missing weights) keeps its earlier
  output.
- Extracting `data/run.bag` into `data/` is refused when `data/run` is a ROS 2
  bag, whose `metadata.yaml` was overwritten. So is a sequence directory with
  a `metadata.yaml` that no extraction wrote, an MNT mission's included.

Wrong data:

- `BagDataset` gives a fresh, writable array at every read: a step editing its
  array in place was applied once per read.
- A 16-bit colour PNG in a CompressedImage is refused (it was reduced to 8
  bits), and a palette PNG gives its colours, not its indices.
- A bag recorded again at the same path is refused in the sequence of the
  earlier one.
- The same directory for the apairo and the MNT output is refused.
- An MNT odometry role that names `/tf` itself, or an edge that is not there,
  is refused. A role whose topic has no message in a bag is reported, in a
  warning and in the skipped topics; the export is refused if no role has any.

Errors:

- Message types are matched with their package: a `vendor_msgs/msg/Imu` is
  skipped with a reason instead of failing the bag. `SUPPORTED_MSGTYPES`,
  `FRAME_MSGTYPES` and `SEQ_MSGTYPES` hold `package/Type` names. Any message
  that fails to convert is counted and reported, for lack of Pillow too.
- An MNT export can be run again on the same source: the mission is replaced.
  The mission of another source is refused.
- MNT export checks the images before writing (one size, grey or RGB) and
  drops an alpha channel; frames that never have all their roles give the
  documented error instead of an `IndexError`, and a bag with none of the
  roles' topics is refused instead of a `KeyError`.
- `BagDataset(bag)` leaves out, with a warning, the topics without a message.
- Ctrl+C stops a parallel run: the bags waiting are not started.
- `find_bags` finds ROS 2 bags compressed as files (`*.db3.zstd`,
  `*.mcap.zstd`).
- The command line exits with status 1 when a bag could not be read.
- A `SequencePreprocessor` that does not give one row per timestamp is refused.
- A `/tf` without a readable message is no longer called an unsupported type.

Requires apairo 0.11.1: `Chain.on` reads only the channels the chain needs, and
the image writer takes the mono images of an MNT export.

### From running on public datasets (2026-12-09)

- `BagDataset`, `read_bag_info` (and so the extraction) now read a ROS 2
  sqlite3 bag that holds no message definitions (recorded before Iron):
  rosbags gets a default typestore, `ros2_humble` unless `typestore=` (or
  `--typestore`) names another.
- A topic skipped at extraction is listed with its type and the reason
  (`/battery (BatteryState: not a type apairo_ros converts)`) and recorded
  under `skipped_topics` in the sequence's `metadata.yaml`.

## [0.1.1] - 2026-11-10

A code review of 0.1.0 found messages converted to the wrong values without an
error, and extractions that could mix or destroy data. If you extracted clouds
with integer or float64 fields, depth images, or several bags of the same
name, extract them again.

### Wrong data, now fixed

- **PointCloud2 fields keep their values.** Every field was cast to float32: a
  uint32 `t` or `range` was rounded past 16,777,216, and a float64 per-point
  time lost its fraction. The cloud is now float32 only when every field fits,
  float64 otherwise.
- **A field with `count > 1`** (a `normal` of 3) gives one column per value; only
  the first was kept.
- **Row padding of an organized cloud** (`row_step > width * point_step`) is
  skipped; it was read as points.
- **Images keep the type their encoding names.** A `16UC1` depth came out as
  `(H, W, 2) uint8`, a `32FC1` as `(H, W, 4) uint8`. Row padding
  (`step > width * bytes per pixel`) is skipped, `is_bigendian` is read, and
  `bgr16` is stored as RGB like `bgr8`.
- **An empty cloud** has the width its fields give, not always 3 columns.
- **`sensor_msgs/PointCloud`** is converted; it was announced as supported and
  silently dropped.
- **A `compressedDepth` CompressedImage** is decoded past its 12-byte header.

### Refused instead of read by guessing

- A cloud or an image whose payload does not hold what its header declares, and
  an image encoding that is not known, raise an error for that message. The
  message is counted, the topic is reported with the count and the reason (in
  the skipped list, in a warning, and in the sequence's `metadata.yaml`), and
  the rest of the bag is extracted. A truncated cloud used to be read as a
  shorter one. `BagDataset` now does the same instead of failing on the bag.

### Extraction

- **Two bags that would be written to the same sequence** (`day1/run.bag` and
  `day2/run.bag`) are refused before anything is read; their frames were
  mixed. A ROS 2 bag directory keeps its whole name (`run_1.0` and `run_1.1`
  were both `run_1`).
- **Two topics that map to the same channel** (`/a/b` and `/a_b`) are refused;
  the second overwrote the first. `BagDataset` refuses them too and asks for
  explicit channel names. A topic that would name the parent directory
  (`/..`) is refused.
- **A ROS 2 bag is never extracted into itself.** With the output directory
  equal to the input directory, the bag's `metadata.yaml` was overwritten and
  the bag could no longer be opened.
- **Re-extracting clears the channel first.** Frames of an earlier, longer
  extraction stayed beside the new ones and were counted by the
  preprocessors and the MNT export.
- **A failed bag leaves nothing behind**, so it is no longer registered half
  written, and the command line exits with status 1 when a bag failed. It
  printed "Done" and exited 0.
- A topic with a single message no longer breaks the preprocessors and the MNT
  export.
- A preprocessor with several inputs is refused when they are not on one
  clock; rows were paired by position, each frame with an unrelated sample.
- `BagDataset(stamp="header")` uses the header's time whenever there is a
  header, a zero stamp included, as the live node does.
- One topic can be read under several channel names with `BagDataset`.

## [0.1.0] - 2026-11-09

First release on PyPI, as `apairo-ros` (the former `apairo_extractor`).
