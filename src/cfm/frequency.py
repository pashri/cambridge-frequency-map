"""The classes of how often a route runs."""
from enum import StrEnum
from typing import Final


class Frequency(StrEnum):
    """How often a route runs, best first.

    Members compare as text. Sort them by ``RANK``.
    """

    FREQUENT = 'frequent'
    REGULAR = 'regular'
    HOURLY = 'hourly'
    FEW = 'few'
    RARE = 'rare'
    COACH = 'coach'


RANK: Final[dict[Frequency, int]] = {  # 0 is the best
    kind: place for place, kind in enumerate(Frequency)
}
