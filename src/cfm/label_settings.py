"""Settings of the tags, the stops and the names."""
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from shapely import Point

from cfm.config import read_toml
from cfm.overrides import are_points, are_tables
from cfm.settings import (
    SettingsError,
    group_problems,
    key_problems,
    read_group,
)

SPACINGS: Final[frozenset[str]] = frozenset({'main', 'inset'})


@dataclass(frozen=True, kw_only=True)
class TagSettings:
    """Sizes and spacing of the route tags, in mm.

    Attributes
    ----------
    number, letters : float
        Sizes of the type.
    lift : float
        How far the letters are over the number's baseline.
    height : float
        Height of a tag.
    pad : float
        Space at each end.
    corner : float
        Radius of the corners.
    apart : float
        Space between the tags of a group.
    repeat : float
        Longest stretch of line without a tag.
    rounded : tuple[str, ...]
        Routes whose tags have round ends.
    part : Mapping[str, float]
        Least distance between the tags of a line, on the ``main`` map and
        in an ``inset``.
    """

    number: float
    letters: float
    lift: float
    height: float
    pad: float
    corner: float
    apart: float
    repeat: float
    rounded: tuple[str, ...]
    part: Mapping[str, float]


@dataclass(frozen=True, kw_only=True)
class StopMarkSettings:
    """How stops are put together and drawn.

    Attributes
    ----------
    place : float
        Distance in metres within which kerbs of one name are one stop.
    reach : float
        Farthest in metres that a stop can be from its line.
    side : float
        Distance in metres within which the two streets of a stop share
        their dots.
    dot : float
        Radius of a dot in mm.
    ringed : float
        Radius in mm of a dot on a thin line, which has a ring.
    ring : float
        Width of the ring in mm.
    thin : float
        Width in mm that a thin line is under.
    """

    place: float
    reach: float
    side: float
    dot: float
    ringed: float
    ring: float
    thin: float


@dataclass(frozen=True, kw_only=True)
class NameSettings:
    """Sizes of the type of the names, and of the icons, in mm.

    Attributes
    ----------
    place : float
        That of stations, Park & Rides, villages and districts.
    street : float
        That of streets.
    landmark : float
        That of landmarks.
    icon : float
        Side of an icon.
    """

    place: float
    street: float
    landmark: float
    icon: float


@dataclass(frozen=True, kw_only=True)
class District:
    """A part of the city that OpenStreetMap has no name for.

    Attributes
    ----------
    name : str
        Its name.
    point : Point
        Its middle, on the National Grid.
    """

    name: str
    point: Point


@dataclass(frozen=True, kw_only=True)
class LabelSettings:
    """Everything in ``labels.toml``.

    Attributes
    ----------
    tags : TagSettings
        The route tags.
    stops : StopMarkSettings
        The stops.
    names : NameSettings
        The names.
    districts : tuple[District, ...]
        The districts to name.
    """

    tags: TagSettings
    stops: StopMarkSettings
    names: NameSettings
    districts: tuple[District, ...]


GROUPS: Final[Mapping[str, type[Any]]] = {
    'tags': TagSettings, 'stops': StopMarkSettings, 'names': NameSettings,
}


def load_labels(*, path: Path) -> LabelSettings:
    """Read the settings of the labels.

    Parameters
    ----------
    path : Path
        A TOML file with a table per group, and a ``[[district]]`` for each
        district.

    Returns
    -------
    LabelSettings
        The settings.

    Raises
    ------
    SettingsError
        If a key is missing or unknown, or a value is wrong.
    """
    tables = read_toml(path=path)
    entries = tables.pop('district', [])
    problems = [
        *(f'unknown {name}' for name in sorted(tables.keys() - GROUPS.keys())),
        *(f'missing {name}' for name in sorted(GROUPS.keys() - tables.keys())),
        *(
            problem
            for name in sorted(GROUPS.keys() & tables.keys())
            for problem in _problems(name=name, value=tables[name])
        ),
        *_district_problems(entries=entries),
    ]
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    return LabelSettings(
        tags=read_group(kind=TagSettings, name='tags', tables=tables),
        stops=read_group(kind=StopMarkSettings, name='stops', tables=tables),
        names=read_group(kind=NameSettings, name='names', tables=tables),
        districts=tuple(
            District(name=entry['name'], point=Point(entry['point']))
            for entry in entries
        ),
    )


def _problems(*, name: str, value: Any) -> list[str]:
    """Find what is wrong with a group.

    Parameters
    ----------
    name : str
        Its name, one of ``GROUPS``.
    value : Any
        What the file has under that name.

    Returns
    -------
    list[str]
        One problem for each mistake, empty when fine.
    """
    return group_problems(kind=GROUPS[name], name=name, value=value) or [
        f'{name}.{key} is not {_wanted(key=key)}'
        for key, setting in cast(Mapping[str, Any], value).items()
        if not _fits(key=key, value=setting)
    ]


def _wanted(*, key: str) -> str:
    """Say what a setting has to be.

    Parameters
    ----------
    key : str
        Its key.

    Returns
    -------
    str
        What it has to be.
    """
    match key:
        case 'rounded':
            return 'a list of routes'
        case 'part':
            return 'a number for main and one for inset'
    return 'a number over 0'


def _fits(*, key: str, value: Any) -> bool:
    """Decide if a setting is what it has to be.

    Parameters
    ----------
    key : str
        Its key.
    value : Any
        Its value.

    Returns
    -------
    bool
        True when it is.
    """
    match key:
        case 'rounded':
            return isinstance(value, list) and all(
                isinstance(route, str) for route in value
            )
        case 'part':
            return (
                isinstance(value, dict)
                and value.keys() == SPACINGS
                and all(_is_size(value=size) for size in value.values())
            )
    return _is_size(value=value)


def _is_size(*, value: Any) -> bool:
    """Decide if a value is a number over 0.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    return type(value) in (int, float) and 0 < value < math.inf


def _district_problems(*, entries: Any) -> list[str]:
    """Find what is wrong with the districts.

    Parameters
    ----------
    entries : Any
        What the file has under ``district``.

    Returns
    -------
    list[str]
        One problem for each mistake, empty when fine.
    """
    if not are_tables(value=entries):
        return ['district is not a list of [[district]] tables']
    problems = []
    for number, entry in enumerate(
        cast(Sequence[Mapping[str, Any]], entries), start=1,
    ):
        name = entry.get('name')
        named = isinstance(name, str)
        title = f'district "{name}"' if named else f'district {number}'
        found = key_problems(kind=District, table=entry, prefix=f'{title} ')
        if not found and not (named and are_points(value=[entry['point']])):
            found = [f'{title} needs a name and a point']
        problems += found
    return problems
