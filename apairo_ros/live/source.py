"""Run a deployed chain on messages as they arrive.

:class:`LiveSource` takes a chain saved from training (``deployed.save()``
then :func:`apairo.load_chain`) and is fed one message at a time. When a
message arrives on the chain's reference channel, it runs the chain on the
recent messages it keeps and returns the frame for that instant: the same
frame the chain gives offline, on a recording of the same messages.

It holds no ROS dependency: :mod:`apairo_ros.live.node` wires it to ROS 2
subscriptions, and a test can push messages directly.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
from apairo.dataset.stream import StreamDataset

if TYPE_CHECKING:
    from apairo import Sample

__all__ = ["LiveSource"]


class _Fresh:
    """The kept messages of one channel, each handed out as a fresh copy.

    The chain runs again on the messages kept, at every reference message; a
    step that edits its array in place would otherwise be applied to the same
    message once per run, where the recorded chain applies it once. Copies are
    made when read, so a message the chain does not touch costs nothing.
    """

    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> Any:
        v = self._items[i]
        return v.copy() if isinstance(v, np.ndarray) else v


class LiveSource:
    """Feed a deployed chain one message at a time.

    Args:
        chain: A :class:`apairo.Chain` (``load_chain(path)``) or the
            ``InferenceView`` returned by ``ds.inference(...)``.
        history: How many of the chain's frames to keep behind the current
            one. Defaults to the chain's ``lookback`` (its windows' reach)
            plus two. It counts frames the chain *gives*: a reference message
            that a synchronization tolerance leaves without a match is kept
            for as long as a window may still reach across it, so a window is
            the one the recorded chain builds.
        max_buffer: Upper bound on buffered reference messages, whatever the
            chain gave. Reached only when a channel stays silent for longer
            than this many reference messages; the oldest are then dropped,
            with a warning, and a window reaching that far differs from the
            recorded one.
        sync_channels: An explicit option, empty by default. By default the
            source reads the channels the chain reads, which gives the frames
            of ``Chain.on(source)`` (restricted to the required channels).
            Name here the channels the chain was trained on and does not read
            (its outputs do not need them), but whose messages still decide
            which frames the recorded chain gives: ``synchronize`` drops a
            reference message that a channel has no match for within its
            tolerance, or that precedes the channel's first message. Name them
            to get the recorded chain's frames and windows; leave them out and
            the frames are those of a chain that never saw these channels.
            They need messages pushed like the others.
        jump_back: Seconds. A message older than the last one on its channel
            by more than this is taken for the clock going back (a bag played
            in a loop, a simulator reset), not for a late message: the buffers
            are emptied, with a warning, and counted in :attr:`resets`.
            ``None`` never resets.

    Raises:
        ValueError: If the chain needs future events (it is not causal), or
            its source channels are unknown.

    Example::

        chain = load_chain("trav_chain.json", trusted=["my_robot"])
        live = LiveSource(chain)
        for channel, t, value in messages:          # in arrival order
            frame = live.push(channel, t, value)
            if frame is not None:
                publish(frame.data["trav_pred"])
    """

    def __init__(
        self,
        chain: Any,
        *,
        history: int | None = None,
        max_buffer: int = 1024,
        sync_channels: Iterable[str] = (),
        jump_back: float | None = 1.0,
    ) -> None:
        chain = getattr(chain, "chain", chain)  # an InferenceView carries its chain
        if not chain.causal:
            non_causal = [
                e.item for e in chain.summary.flags if e.reason == "non-causal"
            ]
            raise ValueError(
                "A live source can only run a causal chain: "
                + "; ".join(non_causal)
                + ". Synchronize these channels with method='previous'."
            )
        channels = chain.channels_needed()
        if not channels:
            raise ValueError("The chain does not say which channels it reads.")
        self._chain = chain
        self.reference: str | None = chain.reference
        wanted = set(channels) | set(sync_channels)
        if self.reference is not None:
            wanted.add(self.reference)
        self.channels: list[str] = sorted(wanted)
        self.jump_back = jump_back
        self.history = history if history is not None else chain.lookback + 2
        if self.history < chain.lookback + 1:
            raise ValueError(
                f"history={self.history} is shorter than the chain's windows, "
                f"which reach {chain.lookback} frame(s) back."
            )
        self.max_buffer = max(int(max_buffer), self.history)
        self.overflowed = 0  # messages dropped by max_buffer
        self.resets = 0  # times the clock went back and the buffers were emptied
        self._t: dict[str, list[float]] = {c: [] for c in self.channels}
        self._v: dict[str, list[Any]] = {c: [] for c in self.channels}
        self.late = 0  # messages older than the last one on their channel
        self._spare = 0  # oldest reference messages the chain no longer needs

    @property
    def outputs(self) -> list[str]:
        return self._chain.outputs

    def push(self, channel: str, t: float, value: Any) -> Sample | None:
        """Add a message; return the chain's frame at *t* if one is due.

        A frame is due when *channel* is the chain's reference (or, for a
        chain without ``synchronize``, on every message), once every channel
        the chain reads has had a message. ``None`` otherwise, and when the
        chain gives no frame at *t* (no match within a tolerance, a window
        that ``boundary="drop"`` discards).

        A message older than the last one on its channel is dropped and
        counted in :attr:`late`, unless it is older by more than ``jump_back``
        seconds: the clock went back, the buffers restart (:attr:`resets`).
        Messages on channels the chain does not read are ignored.
        """
        if channel not in self._t:
            return None
        times = self._t[channel]
        if times and t < times[-1]:
            if self.jump_back is not None and times[-1] - t > self.jump_back:
                self._restart(channel, t, times[-1])
            else:
                self.late += 1
                if self.late & (self.late - 1) == 0:  # 1, 2, 4, 8, ...
                    warnings.warn(
                        f"LiveSource dropped {self.late} message(s) older than "
                        f"the previous one on their channel (the last: "
                        f"{channel!r}, {t} < {times[-1]}); see .late for the "
                        f"count.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return None
        times.append(float(t))
        self._v[channel].append(value)
        if self.reference is not None and channel != self.reference:
            self._bound(channel)
            return None
        self._trim(self._spare)
        if any(not self._t[c] for c in self.channels):
            return None
        source = StreamDataset(
            {
                c: (np.asarray(self._t[c]), _Fresh(list(self._v[c])))
                for c in self.channels
            }
        )
        frames = self._chain.on(source)
        # Each oldest reference message gives at most one frame: this many
        # can go before the next message and still leave ``history`` frames.
        self._spare = max(len(frames) - self.history, 0)
        if len(frames) == 0:
            return None
        frame = frames[len(frames) - 1]
        if frame.timestamp is not None and frame.timestamp != float(t):
            return None  # the chain gives no frame at this instant
        return frame

    def _restart(self, channel: str, t: float, last: float) -> None:
        """The clock went back: what is kept belongs to a time that will not
        come again."""
        self.resets += 1
        warnings.warn(
            f"LiveSource: the clock went back on {channel!r} ({t} after "
            f"{last}): the buffered messages are dropped and the chain starts "
            f"again. Frames resume once every channel has spoken.",
            RuntimeWarning,
            stacklevel=3,
        )
        for c in self.channels:
            self._t[c].clear()
            self._v[c].clear()
        self._spare = 0

    def _bound(self, channel: str) -> None:
        """Keep at most ``max_buffer`` messages of a channel that is not the
        reference: they are trimmed only when a reference message arrives."""
        over = len(self._t[channel]) - self.max_buffer
        if over <= 0:
            return
        del self._t[channel][:over], self._v[channel][:over]
        if not self.overflowed:
            warnings.warn(
                f"LiveSource holds more than max_buffer={self.max_buffer} "
                f"messages of {channel!r} while the reference "
                f"{self.reference!r} is silent: the oldest are dropped.",
                RuntimeWarning,
                stacklevel=4,
            )
        self.overflowed += over

    def _trim(self, spare: int) -> None:
        """Drop the *spare* oldest reference messages -- those the chain's
        last ``history`` frames do not need -- and on every other channel keep
        what the remaining ones can match: the messages since the oldest kept
        reference, plus the one just before it (``"previous"`` matching)."""
        if self.reference is None:
            for c in self.channels:
                del self._t[c][: -self.history], self._v[c][: -self.history]
            return
        ref = self._t[self.reference]
        cut = min(spare, len(ref) - 1)
        over = len(ref) - cut - self.max_buffer
        if over > 0:
            cut += over
            if not self.overflowed:
                warnings.warn(
                    f"LiveSource holds more than max_buffer={self.max_buffer} "
                    f"messages of {self.reference!r} without the chain giving "
                    f"{self.history} frames (a channel is silent, or outside "
                    f"the synchronization tolerance): the oldest are dropped.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            self.overflowed += over
        if cut > 0:
            del ref[:cut], self._v[self.reference][:cut]
        oldest = ref[0]
        for c in self.channels:
            if c == self.reference:
                continue
            ts = self._t[c]
            first = int(np.searchsorted(ts, oldest, side="left"))
            keep_from = max(first - 1, 0)
            del ts[:keep_from], self._v[c][:keep_from]

    def __repr__(self) -> str:
        sizes = {c: len(v) for c, v in self._t.items()}
        return (
            f"LiveSource(reference={self.reference!r}, outputs={self.outputs}, "
            f"buffered={sizes})"
        )
