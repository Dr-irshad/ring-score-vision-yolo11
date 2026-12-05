"""Stage 2 — two-slot multi-subject association with normalized center-drift gating.

Centers are the bounding-box midpoint divided by frame width and height, so
both axes are in frame-normalized units. A detection replaces a slot only when
its Euclidean drift from that slot's last center is at most ``LOCK_MAX_DRIFT``
(0.28). An empty observation list leaves every slot vacant and does not move
the stored centers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A detection may replace a slot only when its box center stays inside this
# normalized distance of the slot's last center. 0.28 is the research gate.
LOCK_MAX_DRIFT = 0.28
MAX_SLOTS = 2
MIN_PAIR_SEPARATION = 0.05
MAX_PAIR_SEPARATION = 0.70


@dataclass
class SubjectObservation:
    """Normalized box center plus a ranking score from the pose detector.

    Attributes
    ----------
    cx_norm, cy_norm :
        Box center divided by frame width and height.
    score :
        Ranking score. Larger bodies with higher keypoint confidence rank first
        when a slot is still empty.
    """

    cx_norm: float
    cy_norm: float
    score: float


class SlotTracker:
    """Keep two subject identities across frames.

    Slots start empty. The first separable pair is stored left to right and
    then locked. A later arrival fills a still-empty slot without renaming the
    subject who is already tracked. After a slot has a center, a detection is
    accepted only when that center drifts by at most ``max_drift`` (default
    0.28, normalized by frame size). An empty frame leaves the slot vacant and
    keeps the last center, so a missed detection cannot jump to someone else.
    """

    def __init__(self, max_slots: int = MAX_SLOTS, max_drift: float = LOCK_MAX_DRIFT) -> None:
        if max_slots < 1:
            raise ValueError("max_slots must be at least 1")
        if max_drift <= 0.0:
            raise ValueError("max_drift must be positive")
        self.max_slots = int(max_slots)
        self.max_drift = float(max_drift)
        self.centers: list[tuple[float, float] | None] = [None] * self.max_slots
        self.locked = False

    def reset(self) -> None:
        self.centers = [None] * self.max_slots
        self.locked = False

    def update(self, observations: list[SubjectObservation]) -> list[int | None]:
        """Assign detections to slots under the drift gate.

        Parameters
        ----------
        observations :
            Frame-normalized box centers for this frame. An empty list leaves
            every slot vacant and keeps the last centers.

        Returns
        -------
        list[int | None]
            Length ``max_slots``. Each entry is an index into ``observations``,
            or ``None`` when that slot is empty. A stored center accepts a
            detection only when the Euclidean drift is at most ``max_drift``.
        """
        assigned: list[int | None] = [None] * self.max_slots
        if not observations:
            return assigned

        used: set[int] = set()
        self._match_existing(observations, assigned, used)
        if self.locked:
            return assigned

        self._fill_open_slots(observations, assigned, used)
        if all(center is not None for center in self.centers):
            self.locked = True
        return assigned

    def _match_existing(
        self,
        observations: list[SubjectObservation],
        assigned: list[int | None],
        used: set[int],
    ) -> None:
        """Assign each detection to its nearest slot inside the drift gate."""
        candidates: list[tuple[float, int, int]] = []
        for slot, center in enumerate(self.centers):
            if center is None:
                continue
            for index, observation in enumerate(observations):
                distance = float(
                    np.hypot(observation.cx_norm - center[0], observation.cy_norm - center[1])
                )
                if distance <= self.max_drift:
                    candidates.append((distance, slot, index))
        candidates.sort()
        claimed_slots: set[int] = set()
        for _distance, slot, index in candidates:
            if slot in claimed_slots or index in used:
                continue
            chosen = observations[index]
            assigned[slot] = index
            used.add(index)
            claimed_slots.add(slot)
            self.centers[slot] = (chosen.cx_norm, chosen.cy_norm)

    def _fill_open_slots(
        self,
        observations: list[SubjectObservation],
        assigned: list[int | None],
        used: set[int],
    ) -> None:
        if all(center is None for center in self.centers):
            for slot, index in enumerate(_choose_initial_pair(observations)[: self.max_slots]):
                observation = observations[index]
                assigned[slot] = index
                self.centers[slot] = (observation.cx_norm, observation.cy_norm)
            return

        unused = [index for index in range(len(observations)) if index not in used]
        unused.sort(key=lambda index: observations[index].score, reverse=True)
        for slot in range(self.max_slots):
            if self.centers[slot] is not None:
                continue
            for index in list(unused):
                observation = observations[index]
                if _conflicts_with_centers(observation, self.centers):
                    continue
                assigned[slot] = index
                self.centers[slot] = (observation.cx_norm, observation.cy_norm)
                unused.remove(index)
                break


def _choose_initial_pair(observations: list[SubjectObservation]) -> list[int]:
    """Pick up to two subjects, preferring a horizontally separated high-score pair."""
    if not observations:
        return []
    ranked = sorted(range(len(observations)), key=lambda index: observations[index].score, reverse=True)
    if len(ranked) == 1:
        return [ranked[0]]

    best_pair: tuple[int, int] | None = None
    best_key: tuple[int, float] | None = None
    for left in range(len(ranked)):
        for right in range(left + 1, len(ranked)):
            first = ranked[left]
            second = ranked[right]
            separation = abs(observations[first].cx_norm - observations[second].cx_norm)
            if separation < MIN_PAIR_SEPARATION:
                continue
            in_band = int(separation <= MAX_PAIR_SEPARATION)
            score = observations[first].score + observations[second].score
            key = (in_band, score)
            if best_key is None or key > best_key:
                best_key = key
                best_pair = (first, second)

    if best_pair is None:
        return [ranked[0]]
    return sorted(best_pair, key=lambda index: observations[index].cx_norm)


def _conflicts_with_centers(
    observation: SubjectObservation,
    centers: list[tuple[float, float] | None],
) -> bool:
    for center in centers:
        if center is None:
            continue
        if abs(observation.cx_norm - center[0]) < MIN_PAIR_SEPARATION:
            return True
    return False
