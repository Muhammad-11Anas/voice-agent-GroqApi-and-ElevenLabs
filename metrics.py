"""Latency measurement.

Pipeline stages overlap, so stage durations no longer sum to anything
meaningful. Every measurement is a timestamp from one origin: the moment the
hotkey is released. The headline number is `speaking` - time to first sound.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

HEADLINE = "speaking"


@dataclass
class TurnMetrics:
    """Timestamps for one press-talk-release-respond cycle."""
    marks: dict[str, float] = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter)

    def mark(self, name: str) -> None:
        """Record ms since release. First write wins, so repeat calls are safe."""
        if name not in self.marks:
            self.marks[name] = (time.perf_counter() - self._t0) * 1000

    def line(self) -> str:
        return " ".join(f"{name}={ms:.0f}ms" for name, ms in self.marks.items())


@dataclass
class SessionMetrics:
    turns: list[TurnMetrics] = field(default_factory=list)

    def add(self, turn: TurnMetrics) -> None:
        self.turns.append(turn)

    def _values(self, name: str) -> list[float]:
        return [t.marks[name] for t in self.turns if name in t.marks]

    def report(self) -> str:
        if not self.turns:
            return "No completed turns this session."

        names = {name for turn in self.turns for name in turn.marks}
        # Order by mean so the table reads chronologically regardless of which
        # thread happened to record a mark first.
        ordered = sorted(names, key=lambda n: statistics.mean(self._values(n)))

        width = max(len(n) for n in ordered) + 2
        rows = [f"\nSession summary - {len(self.turns)} turn(s), ms since key release",
                f"{'mark':<{width}}{'mean':>9}{'median':>9}{'max':>9}"]
        for name in ordered:
            values = self._values(name)
            if name == HEADLINE:
                rows.append("-" * (width + 27))
            cells = (f"{statistics.mean(values):.0f}ms",
                     f"{statistics.median(values):.0f}ms",
                     f"{max(values):.0f}ms")
            rows.append(f"{name:<{width}}" + "".join(f"{c:>9}" for c in cells))
        return "\n".join(rows)