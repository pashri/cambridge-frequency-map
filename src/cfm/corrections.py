"""Corrections to the layout of the lines, kept by hand."""
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

from shapely import Point

from cfm.config import ConfigError, read_toml
from cfm.overrides import are_points, are_tables

VIEWS: Final[tuple[str, ...]] = (
    'main', 'centre', 'station', 'hospital',
)
WANTED: Final[dict[str, str]] = {  # what each key holds
    'name': 'text',
    'label': 'a list of text',
    'routes': 'a list of text',
    'points': 'a list of [easting, northing]',
    'inside': '[easting, northing]',
    'centre': '[easting, northing]',
    'radius': 'a number above 0',
    'views': f'a list of any of {", ".join(VIEWS)}',
}


class CorrectionError(ConfigError):
    """The corrections file has a key or a value that is wrong."""


@dataclass(frozen=True, kw_only=True)
class Join:
    """Junctions to draw as one.

    Attributes
    ----------
    name : str
        Name of the place.
    points : tuple[Point, ...]
        A point at each junction, in EPSG:27700.
    """

    name: str
    points: tuple[Point, ...]


@dataclass(frozen=True, kw_only=True)
class Loop:
    """A loop of streets.

    Attributes
    ----------
    name : str
        Name of the place.
    inside : Point
        A point within the loop, in EPSG:27700.
    """

    name: str
    inside: Point


@dataclass(frozen=True, kw_only=True)
class BusBox:
    """A group of stops to draw as one box.

    Attributes
    ----------
    name : str
        Name of the place.
    label : tuple[str, ...]
        Lines of the text in the box.
    points : tuple[Point, ...]
        A point at each junction the box takes in, in EPSG:27700.
    views : tuple[str, ...]
        Views that have the box, each one of ``VIEWS``.
    """

    name: str
    label: tuple[str, ...]
    points: tuple[Point, ...]
    views: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Area:
    """A circle in which there is one line per class, not per route.

    Attributes
    ----------
    name : str
        Name of the place.
    centre : Point
        Middle of the circle, in EPSG:27700.
    radius : float
        Radius of the circle in metres.
    views : tuple[str, ...]
        Views that it applies to, each one of ``VIEWS``.
    """

    name: str
    centre: Point
    radius: float
    views: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class SharedRoute:
    """Routes of several operators to draw as one.

    Attributes
    ----------
    name : str
        What the routes are.
    routes : tuple[str, ...]
        Operator code and route number of each, such as ``STCB:114``.
    """

    name: str
    routes: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Corrections:
    """Every correction to the layout, each kind in the order of the file.

    Attributes
    ----------
    joins : tuple[Join, ...]
        Junctions to draw as one.
    collapses : tuple[Loop, ...]
        Loops to shrink to a point.
    keeps : tuple[Loop, ...]
        Loops to leave as they are.
    boxes : tuple[BusBox, ...]
        Groups of stops to draw as one box.
    areas : tuple[Area, ...]
        Where there is one line per class.
    shared : tuple[SharedRoute, ...]
        Routes to draw as one.
    """

    joins: tuple[Join, ...]
    collapses: tuple[Loop, ...]
    keeps: tuple[Loop, ...]
    boxes: tuple[BusBox, ...]
    areas: tuple[Area, ...]
    shared: tuple[SharedRoute, ...]


KINDS: Final[dict[str, type[Any]]] = {  # what each table becomes
    'join': Join,
    'collapse': Loop,
    'keep': Loop,
    'box': BusBox,
    'by_class': Area,
    'shared': SharedRoute,
}


def load_corrections(*, path: Path) -> Corrections:
    """Read the corrections file.

    Parameters
    ----------
    path : Path
        A TOML file with one list of tables per kind of correction. A kind
        can be left out.

    Returns
    -------
    Corrections
        The corrections.

    Raises
    ------
    CorrectionError
        If a table or key is unknown, a key is missing, or a value is not
        of its kind.
    """
    tables = read_toml(path=path)
    problems = [
        *(f'unknown {name}' for name in sorted(tables.keys() - KINDS.keys())),
        *(
            problem
            for name in KINDS
            for problem in _table_problems(
                name=name, entries=tables.get(name, []),
            )
        ),
    ]
    if problems:
        raise CorrectionError(f'{path}: {", ".join(problems)}')
    return Corrections(
        joins=_read(kind=Join, entries=tables.get('join', [])),
        collapses=_read(kind=Loop, entries=tables.get('collapse', [])),
        keeps=_read(kind=Loop, entries=tables.get('keep', [])),
        boxes=_read(kind=BusBox, entries=tables.get('box', [])),
        areas=_read(kind=Area, entries=tables.get('by_class', [])),
        shared=_read(kind=SharedRoute, entries=tables.get('shared', [])),
    )


def _table_problems(*, name: str, entries: Any) -> list[str]:
    """Find what is wrong with the entries of one kind.

    Parameters
    ----------
    name : str
        Name of their table, one of ``KINDS``.
    entries : Any
        What the file has under that name.

    Returns
    -------
    list[str]
        One problem for each mistake, empty when fine.
    """
    if not are_tables(value=entries):
        return [f'{name} is not a list of [[{name}]] tables']
    keys = {field.name for field in fields(KINDS[name])}
    return [
        problem
        for number, entry in enumerate(entries, start=1)
        for problem in _entry_problems(
            entry=entry,
            keys=keys,
            title=_title(table=name, number=number, entry=entry),
        )
    ]


def _title(*, table: str, number: int, entry: Mapping[str, Any]) -> str:
    """Return what to call an entry in a problem.

    Parameters
    ----------
    table : str
        Name of its table.
    number : int
        Its place among the entries of the table, from 1.
    entry : Mapping[str, Any]
        The entry.

    Returns
    -------
    str
        The table and the entry's name, or its number when it has none.
    """
    name = entry.get('name')
    if isinstance(name, str):
        return f'{table} "{name}"'
    return f'{table} {number}'


def _entry_problems(
    *, entry: Mapping[str, Any], keys: set[str], title: str,
) -> list[str]:
    """Find what is wrong with one entry.

    Parameters
    ----------
    entry : Mapping[str, Any]
        The entry.
    keys : set[str]
        The keys it needs.
    title : str
        What to call the entry.

    Returns
    -------
    list[str]
        One problem for each unknown key, missing key and wrong value.
        Empty when fine.
    """
    return [
        *(f'unknown {title} {key}' for key in sorted(entry.keys() - keys)),
        *(f'missing {title} {key}' for key in sorted(keys - entry.keys())),
        *(
            f'{title} {key} is not {WANTED[key]}'
            for key in sorted(keys & entry.keys())
            if not _fits(key=key, value=entry[key])
        ),
    ]


def _fits(*, key: str, value: Any) -> bool:
    """Decide if a value is of the kind that its key needs.

    Parameters
    ----------
    key : str
        The key, one of ``WANTED``.
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    match key:
        case 'name':
            return isinstance(value, str)
        case 'points':
            return are_points(value=value)
        case 'inside' | 'centre':
            return are_points(value=[value])
        case 'radius':
            return type(value) in (int, float) and 0 < value < math.inf
    return isinstance(value, list) and bool(value) and all(
        item in VIEWS if key == 'views' else isinstance(item, str)
        for item in value
    )


def _read[T](
    *, kind: type[T], entries: list[dict[str, Any]],
) -> tuple[T, ...]:
    """Build the corrections of one kind.

    Parameters
    ----------
    kind : type[T]
        Dataclass of the correction.
    entries : list[dict[str, Any]]
        Entries with no problems.

    Returns
    -------
    tuple[T, ...]
        One correction per entry, in order.
    """
    return tuple(
        kind(
            **{
                key: _value(key=key, value=value)
                for key, value in entry.items()
            },
        )
        for entry in entries
    )


def _value(*, key: str, value: Any) -> Any:
    """Turn a value of the file into the value of a correction.

    Parameters
    ----------
    key : str
        The key, one of ``WANTED``.
    value : Any
        The value.

    Returns
    -------
    Any
        Points for places, and a tuple for any other list.
    """
    match key:
        case 'points':
            return tuple(Point(point) for point in value)
        case 'inside' | 'centre':
            return Point(value)
    return tuple(value) if isinstance(value, list) else value
