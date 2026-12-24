"""The lists of stops that routes serve, and how often."""
from collections.abc import Sequence
from datetime import date, timedelta
from hashlib import sha1
from typing import Final

import pandas as pd

from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.timetable import Timetable

PATTERN_KEY: Final[tuple[str, ...]] = (
    'operator', 'route', 'direction', 'stops',
)
PATTERN_COLUMNS: Final[tuple[str, ...]] = (
    'pattern_id', 'operator', 'route', 'coach', 'direction', 'stops',
    'shape_id', *WEEKDAY_COLUMNS,
)
ID_LENGTH: Final[int] = 10  # hex digits


def build_patterns(*, timetable: Timetable, monday: date) -> pd.DataFrame:
    """Group the trips of one week by route, direction and stops.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    monday : date
        First day of the week.

    Returns
    -------
    pd.DataFrame
        One row per pattern: ``pattern_id``, ``operator``, ``route``,
        ``coach``, ``direction``, ``stops``, ``shape_id`` (``''`` when no
        trip has one) and the trips on each day, ``monday`` to ``sunday``.
        Trips of a pattern that leave at the same time are one trip.
    """
    key = list(PATTERN_KEY)
    trips = _week_trips(timetable=timetable, monday=monday)
    shapes = trips.drop_duplicates('trip_id').groupby(
        key, as_index=False,
    ).agg(shape_id=('shape_id', _commonest_shape))
    counts = trips.drop_duplicates([*key, 'day', 'departure']).groupby(
        key, as_index=False,
    ).agg(
        coach=('coach', 'first'),
        **{name: (name, 'sum') for name in WEEKDAY_COLUMNS},
    )
    patterns = counts.merge(shapes, on=key, validate='one_to_one')
    return patterns.assign(
        pattern_id=[
            _pattern_id(
                operator=operator,
                route=route,
                direction=direction,
                stops=stops,
            )
            for operator, route, direction, stops in zip(
                *(patterns[name] for name in key),
            )
        ],
    ).sort_values(key, ignore_index=True)[list(PATTERN_COLUMNS)]


def _week_trips(*, timetable: Timetable, monday: date) -> pd.DataFrame:
    """List the trips of each day of a week.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    monday : date
        First day of the week.

    Returns
    -------
    pd.DataFrame
        One row per trip and day: the columns of ``trips``, ``day`` with
        its name, and a column per day that is true on that day.
    """
    trips = pd.concat(
        [
            timetable.running(day=monday + timedelta(days=count)).assign(
                day=name,
            )
            for count, name in enumerate(WEEKDAY_COLUMNS)
        ],
        ignore_index=True,
    )
    return trips.assign(
        **{name: trips['day'].eq(name) for name in WEEKDAY_COLUMNS},
    )


def _commonest_shape(shapes: pd.Series) -> str:
    """Choose the shape that most trips follow.

    Parameters
    ----------
    shapes : pd.Series
        Shape id of each trip, ``''`` where it has none.

    Returns
    -------
    str
        The commonest id, the lowest of those that tie, or ``''`` when no
        trip has one.
    """
    return next(iter(shapes[shapes.ne('')].mode()), '')


def _pattern_id(
    *, operator: str, route: str, direction: str, stops: Sequence[str],
) -> str:
    """Name a pattern by what it is, whatever ids the feed uses.

    Parameters
    ----------
    operator : str
        Operator code.
    route : str
        Route number.
    direction : str
        ``0`` or ``1``.
    stops : Sequence[str]
        Stop ids in order.

    Returns
    -------
    str
        Hex digits.
    """
    text = '|'.join((operator, route, direction, '>'.join(stops)))
    return sha1(text.encode()).hexdigest()[:ID_LENGTH]
