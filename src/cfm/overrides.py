"""Corrections to the streets that a route uses, kept by hand."""
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

import pandas as pd
from shapely import Point

from cfm.config import ConfigError, read_toml

TEXT_KEYS: Final[tuple[str, ...]] = (
    'operator', 'route', 'from', 'to', 'note',
)
VIA_KEYS: Final[frozenset[str]] = frozenset({*TEXT_KEYS, 'points'})


class OverrideError(ConfigError):
    """The overrides file has a key or a value that is wrong."""


@dataclass(frozen=True, kw_only=True)
class Via:
    """Points that a route passes between two stops.

    Attributes
    ----------
    operator : str
        Operator code.
    route : str
        Route number.
    start, end : str
        Ids of two stops that the route serves one after the other.
    points : tuple[Point, ...]
        Points to pass in order, in EPSG:27700.
    note : str
        What the points put right.
    """

    operator: str
    route: str
    start: str
    end: str
    points: tuple[Point, ...]
    note: str

    @property
    def name(self) -> str:
        """Return the route and the leg.

        Returns
        -------
        str
            Such as ``WHIP:U1 from 0500CCITY417 to 0500CCITY419``.
        """
        return f'{self.operator}:{self.route} from {self.start} to {self.end}'


def load_overrides(*, path: Path) -> list[Via]:
    """Read the overrides file.

    Parameters
    ----------
    path : Path
        A TOML file with one ``[[via]]`` table per override.

    Returns
    -------
    list[Via]
        The overrides, in the order of the file.

    Raises
    ------
    OverrideError
        If a key is missing or unknown, or a value is not of its kind.
    """
    tables = read_toml(path=path)
    entries = tables.get('via', [])
    if not _are_tables(value=entries):
        raise OverrideError(f'{path}: via is not a list of [[via]] tables')
    problems = [f'unknown {key}' for key in sorted(tables.keys() - {'via'})]
    for number, entry in enumerate(entries, start=1):
        problems += [
            *_key_problems(entry=entry, name=f'via {number}'),
            *_value_problems(entry=entry, name=f'via {number}'),
        ]
    if problems:
        raise OverrideError(f'{path}: {", ".join(problems)}')
    return [
        Via(
            operator=entry['operator'],
            route=entry['route'],
            start=entry['from'],
            end=entry['to'],
            points=tuple(Point(point) for point in entry['points']),
            note=entry['note'],
        )
        for entry in entries
    ]


def override_problems(
    *, overrides: Sequence[Via], patterns: pd.DataFrame,
) -> list[str]:
    """Find overrides that have no effect.

    Parameters
    ----------
    overrides : Sequence[Via]
        The overrides.
    patterns : pd.DataFrame
        ``operator``, ``route`` and ``stops`` of each stop pattern.

    Returns
    -------
    list[str]
        One problem per override whose stops are not one after the other in
        any pattern of its route, and one per leg with several overrides.
        Empty when fine.
    """
    legs = {
        (operator, route, start, end)
        for operator, route, stops in zip(
            patterns['operator'], patterns['route'], patterns['stops'],
        )
        for start, end in pairwise(stops)
    }
    names = Counter(via.name for via in overrides)
    return [
        *(
            f'{via.operator}:{via.route}: no trip goes from {via.start} '
            f'straight to {via.end}'
            for via in overrides
            if (via.operator, via.route, via.start, via.end) not in legs
        ),
        *(
            f'{name}: given {count} times, and only the last is used'
            for name, count in names.items()
            if count > 1
        ),
    ]


def _are_tables(*, value: Any) -> bool:
    """Decide if a value is a list of tables.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when each item is a table, and for an empty list.
    """
    return isinstance(value, list) and all(
        isinstance(item, dict) for item in value
    )


def _key_problems(*, entry: Mapping[str, Any], name: str) -> list[str]:
    """Find where the keys of an entry are not those of an override.

    Parameters
    ----------
    entry : Mapping[str, Any]
        The entry.
    name : str
        Name of the entry.

    Returns
    -------
    list[str]
        One problem for each unknown or missing key, empty when fine.
    """
    return [
        *(f'unknown {name} {key}' for key in sorted(set(entry) - VIA_KEYS)),
        *(f'missing {name} {key}' for key in sorted(VIA_KEYS - set(entry))),
    ]


def _value_problems(*, entry: Mapping[str, Any], name: str) -> list[str]:
    """Find values of an entry that are not of the right kind.

    Parameters
    ----------
    entry : Mapping[str, Any]
        The entry.
    name : str
        Name of the entry.

    Returns
    -------
    list[str]
        One problem for each wrong value, empty when fine.
    """
    problems = [
        f'{name} {key} is not text'
        for key in TEXT_KEYS
        if key in entry and not isinstance(entry[key], str)
    ]
    if 'points' in entry and not _are_points(value=entry['points']):
        problems.append(
            f'{name} points is not a list of [easting, northing]',
        )
    return problems


def _are_points(*, value: Any) -> bool:
    """Decide if a value is a list of one or more points.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when each item is a pair of numbers.
    """
    return isinstance(value, list) and bool(value) and all(
        isinstance(point, list)
        and len(point) == 2
        and all(
            type(number) in (int, float) and math.isfinite(number)
            for number in point
        )
        for point in value
    )
