"""The times of every bus of a week."""
from collections.abc import Sequence
from datetime import date
from math import inf, isinf, isnan, nan
from typing import Final

import pandas as pd

from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.patterns import PATTERN_KEY, pattern_id, week_trips
from cfm.timetable import Timetable

BUS_KEY: Final[tuple[str, ...]] = ('pattern_id', 'departure', 'times')


def build_times(*, timetable: Timetable, monday: date) -> pd.DataFrame:
    """List the buses of one week with their time at each stop.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    monday : date
        First day of the week.

    Returns
    -------
    pd.DataFrame
        One row per bus: ``pattern_id``, ``departure``, ``times`` (seconds
        after midnight at each stop of the pattern, ``nan`` where the feed
        has none) and whether it runs on each day, ``monday`` to
        ``sunday``. Trips of a pattern that leave at the same time on a
        day are one bus, with the times that sort first. A blank sorts
        last. Buses with the same times on different days are one row.
    """
    key = list(BUS_KEY)
    trips = week_trips(timetable=timetable, monday=monday)
    trips = trips.assign(
        pattern_id=[
            pattern_id(**dict(zip(PATTERN_KEY, values)))
            for values in zip(*(trips[name] for name in PATTERN_KEY))
        ],
        times=trips['times'].map(lambda times: _sortable(times=times)),
    ).sort_values(key)
    buses = trips.drop_duplicates(['pattern_id', 'day', 'departure']).groupby(
        key, as_index=False,
    )[list(WEEKDAY_COLUMNS)].any()
    return buses.assign(
        times=buses['times'].map(
            lambda times: [nan if isinf(time) else time for time in times],
        ),
    )


def _sortable(*, times: Sequence[float]) -> tuple[float, ...]:
    """Replace blank times, as ``nan`` neither sorts nor equals itself.

    Parameters
    ----------
    times : Sequence[float]
        Seconds after midnight, ``nan`` where blank.

    Returns
    -------
    tuple[float, ...]
        The times, with infinity where blank.
    """
    return tuple(inf if isnan(time) else time for time in times)
