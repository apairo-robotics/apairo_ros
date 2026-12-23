"""Replace entries of a directory as one step, whatever stops the program.

An extraction, a preprocessor's output and an MNT mission are all written the
same way: in ``<directory>/.extracting/new``, beside what is there (the same
filesystem), then put in place by renames, and declared last. What was there
goes to ``.extracting/old`` until the end. A plan written before the first
rename says how to go back: an exception or Ctrl+C undoes the step at once,
and after a kill the next run on the directory (or :func:`recover`) does.

Only files the package writes are ever deleted. The other files of a channel
directory (labels, notes) move to the new one, and come back if it is undone.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import yaml
from apairo.core.config import CALIBRATION_FILE, CHANNELS_FILE, CONFIG_DIR

WORK_DIR = ".extracting"
_PLAN = "plan.json"
_LOCK = "lock"
# The sidecar files a registration changes -> the section it changes there.
_SECTIONS = {CHANNELS_FILE: "channels", CALIBRATION_FILE: "transforms"}


class Swap:
    """What :func:`swapping` gives: write the new entries in ``staging``,
    then :meth:`commit`. Without a commit nothing changes."""

    def __init__(self, root: Path, channels: bool) -> None:
        self._root = root
        self._work = root / WORK_DIR
        self._channels = channels
        self.staging = self._work / "new"
        self.staging.mkdir()
        (self._work / "old").mkdir()

    def commit(
        self,
        retire: Iterable[str] = (),
        register: Callable[[], None] | None = None,
        channels: Iterable[str] = (),
        transforms: Iterable[str] = (),
    ) -> None:
        """Put every entry of ``staging`` in place, remove those of *retire*,
        then call *register*, which may change the declarations of *channels*
        and the calibration's *transforms*, and nothing else."""
        new = {p.name for p in self.staging.iterdir()}
        plan = {
            "channels": self._channels,
            "entries": {
                name: {"had": os.path.lexists(self._root / name), "new": name in new}
                for name in sorted(new | set(retire))
            },
            "declared": {
                file: {"before": _read(self._root / CONFIG_DIR / file), "keys": sorted(keys)}
                for file, keys in (
                    (CHANNELS_FILE, set(channels)), (CALIBRATION_FILE, set(transforms)),
                )
                if keys
            },
        }
        _write(self._work / _PLAN, json.dumps(plan))
        for name, entry in plan["entries"].items():
            current, old = self._root / name, self._work / "old" / name
            if entry["had"]:
                os.rename(current, old)
            if entry["new"]:
                os.rename(self.staging / name, current)
            if entry["had"] and self._channels:
                _move_foreign(old, current, name)
        if register is not None:
            register()
        (self._work / _PLAN).unlink()  # from here on the step is done


@contextlib.contextmanager
def swapping(root: Path, *, channels: bool) -> Iterator[Swap]:
    """Write entries of *root* as one step; see :class:`Swap`.

    What a killed run left in *root* is undone first. *channels*: the
    directories written are channels, whose files of another origin are kept.

    Raises:
        ValueError: Another process is writing in *root*.
    """
    created, leftover = not root.exists(), False
    root.mkdir(parents=True, exist_ok=True)
    work = root / WORK_DIR
    lock = None
    try:
        leftover = work.is_dir()
        lock = _take_lock(work)
        _settle(root, work)
        yield Swap(root, channels)
    finally:
        if lock is not None:
            try:
                _settle(root, work)
            except KeyboardInterrupt:  # Ctrl+C now: finish, then stop
                _settle(root, work)
                raise
            finally:
                _release_lock(work, lock)
        if created or leftover:
            with contextlib.suppress(OSError):  # holds something: it stays
                root.rmdir()


def recover(root: Path) -> None:
    """Undo what a killed run left unfinished in *root*, if anything."""
    if (root / WORK_DIR).is_dir():
        with swapping(root, channels=True):
            pass


# ── Undo ──────────────────────────────────────────────────────────────────────


def _settle(root: Path, work: Path) -> None:
    """Undo the step in *work* if it was under way, and empty *work*. Every
    part can be done twice: this may itself be interrupted."""
    plan_path = work / _PLAN
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        for name, entry in plan["entries"].items():
            if Path(name).name != name:  # the directory may come from elsewhere
                raise ValueError(f"{plan_path}: {name!r} is not a plain name.")
            _put_back(root, work, name, entry, plan["channels"])
        for file, section in _SECTIONS.items():
            if file in plan["declared"]:
                _undeclare(root / CONFIG_DIR / file, section, **plan["declared"][file])
        with contextlib.suppress(OSError):
            (root / CONFIG_DIR).rmdir()
        plan_path.unlink()
    # A writer's thread (zarr has some) may outlive the exception by a file or
    # two: try again for a second. What stays is hidden, and removed next time.
    for _ in range(20):
        left = [path for path in work.iterdir() if path.name != _LOCK]
        if not left:
            break
        try:
            for path in left:
                _remove(path)
        except OSError:
            time.sleep(0.05)


def _put_back(root: Path, work: Path, name: str, entry: dict, channels: bool) -> None:
    current, old = root / name, work / "old" / name
    if entry["had"]:
        if not os.path.lexists(old):
            return  # was not moved yet, or is back already
        if os.path.lexists(current):
            if channels:
                _move_foreign(current, old, name)
            _remove(current)
        os.rename(old, current)
    elif entry["new"] and not os.path.lexists(work / "new" / name):
        if channels and current.is_dir():
            for path in list(current.iterdir()):
                if _is_own(path, name):
                    path.unlink()
            with contextlib.suppress(OSError):  # files were added meanwhile
                current.rmdir()
        elif os.path.lexists(current):
            _remove(current)


def _undeclare(path: Path, section: str, before: str | None, keys: list[str]) -> None:
    """Give *keys* their earlier declaration; what others declared since stays."""
    earlier = yaml.safe_load(before or "") or {}
    try:
        now = yaml.safe_load(_read(path) or "")
    except yaml.YAMLError:  # cut short by the kill
        now = None
    if isinstance(now, dict):
        entries = now.get(section) or {}
        for key in keys:
            if key in (earlier.get(section) or {}):
                entries[key] = earlier[section][key]
            else:
                entries.pop(key, None)
        now[section] = entries
    if isinstance(now, dict) and now != earlier and (
        before is not None or any(v for k, v in now.items() if k != "version")
    ):
        _write(path, yaml.dump(now, default_flow_style=False, sort_keys=True))
    elif before is not None:
        if _read(path) != before:
            _write(path, before)
    else:
        path.unlink(missing_ok=True)


# ── Files ─────────────────────────────────────────────────────────────────────


def _is_own(path: Path, channel: str) -> bool:
    """A file the package writes in the directory of *channel*: its frames
    (``000000.npy``), its stacked array (``<channel>.npy``), its sidecars."""
    return path.is_file() and (
        path.name in ("timestamps.txt", "metadata.yaml")
        or path.suffix == ".npy" and (path.stem.isdigit() or path.stem == channel)
    )


def _move_foreign(source: Path, target: Path, channel: str) -> None:
    """Move the files of another origin from one channel directory to the other."""
    if source.is_symlink():
        warnings.warn(
            f"'{channel}' was a link to {os.path.realpath(source)}: the channel is "
            f"now a directory of its own, and what the link pointed to is left as "
            f"it was.",
            UserWarning,
            stacklevel=5,
        )
        return
    if not source.is_dir():
        return
    for path in list(source.iterdir()):
        if _is_own(path, channel):
            continue
        target.mkdir(exist_ok=True)
        free, n = target / path.name, 0
        while os.path.lexists(free):
            n += 1
            free = target / f"{path.name}.{n}"
        shutil.move(path, free)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _read(path: Path) -> str | None:
    if not path.is_file():
        return None
    return path.read_bytes().decode("utf-8", "surrogateescape")


def _write(path: Path, text: str) -> None:
    """Whole or not at all."""
    path.parent.mkdir(exist_ok=True)
    part = path.with_name(f".{path.name}.part")
    part.write_bytes(text.encode("utf-8", "surrogateescape"))
    os.replace(part, path)


# ── One process at a time ─────────────────────────────────────────────────────
# The system drops the lock with the process that holds it, so work left with a
# free lock is a killed run's, never one still going.


def _take_lock(work: Path) -> int:
    path = work / _LOCK
    while True:
        work.mkdir(exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR)
        except FileNotFoundError:
            continue  # the other process has just finished and removed it
        if not _lock(fd):
            os.close(fd)
            raise ValueError(
                f"Another process is writing in {work.parent}. Wait for it to end."
            )
        try:
            if os.path.samestat(os.fstat(fd), os.stat(path)):
                return fd
        except FileNotFoundError:
            pass
        os.close(fd)


def _lock(fd: int) -> bool:
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # A filesystem without locks: go on without one.
        return exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)
    return True


def _release_lock(work: Path, fd: int) -> None:
    if os.name == "nt":  # an open file cannot be removed there
        os.close(fd)
    with contextlib.suppress(OSError):
        (work / _LOCK).unlink()
        work.rmdir()
    if os.name != "nt":
        os.close(fd)
