"""Places to mark with an icon, kept by hand, and where they are."""
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import geopandas as gpd
from shapely import Point
from shapely.geometry.base import BaseGeometry

from cfm.config import ConfigError, read_toml
from cfm.osm import GRID
from cfm.overrides import are_tables

NEAR: Final[float] = 150  # metres; features of one name this near are one


class IconError(ConfigError):
    """The icons file has a key or a value that is wrong."""


class IconKind(StrEnum):
    """What an icon stands for."""

    HOSPITAL = 'hospital'
    MUSEUM = 'museum'
    STAGE = 'stage'
    POOL = 'pool'
    CHURCH = 'church'
    MOSQUE = 'mosque'
    SHOP = 'shop'
    LIBRARY = 'library'
    SCHOOL = 'school'


@dataclass(frozen=True, kw_only=True)
class IconRule:
    """Which features of OpenStreetMap have an icon.

    Attributes
    ----------
    kind : IconKind
        The icon.
    tags : tuple[str, ...]
        Tags as ``key=value``. A feature has one of them or more.
    osm : tuple[str, ...]
        Names of the features. Empty when a part of the name is enough.
    part : str
        What the name of each feature has in it, or ``''``.
    first : bool
        Whether the icons go before the route tags.
    """

    kind: IconKind
    tags: tuple[str, ...]
    osm: tuple[str, ...] = ()
    part: str = ''
    first: bool = False


WANTED: Final[Mapping[str, str]] = {  # what each key holds
    'kind': f'one of {", ".join(IconKind)}',
    'tags': 'a list of key=value',
    'osm': 'a list of names',
    'part': 'a text',
    'first': 'true or false',
}


def load_icons(*, path: Path) -> list[IconRule]:
    """Read the icons file.

    Parameters
    ----------
    path : Path
        A TOML file with ``[[icon]]`` tables.

    Returns
    -------
    list[IconRule]
        The rules, in the order of the file.

    Raises
    ------
    IconError
        If a key is missing or unknown, or a value is not of its kind.
    """
    tables = read_toml(path=path)
    entries = tables.get('icon', [])
    if not are_tables(value=entries):
        raise IconError(f'{path}: icon is not a list of [[icon]] tables')
    problems = [
        *(f'unknown {key}' for key in sorted(tables.keys() - {'icon'})),
        *(
            problem
            for number, entry in enumerate(entries, start=1)
            for problem in _entry_problems(entry=entry, number=number)
        ),
    ]
    if problems:
        raise IconError(f'{path}: {", ".join(problems)}')
    return [
        IconRule(
            kind=IconKind(entry['kind']),
            tags=tuple(entry['tags']),
            osm=tuple(entry.get('osm', ())),
            part=entry.get('part', ''),
            first=entry.get('first', False),
        )
        for entry in entries
    ]


def _entry_problems(*, entry: Mapping[str, Any], number: int) -> list[str]:
    """Find what is wrong with a table.

    Parameters
    ----------
    entry : Mapping[str, Any]
        The table.
    number : int
        Its place in the file, from 1.

    Returns
    -------
    list[str]
        One problem for each mistake, empty when fine.
    """
    wanted = {field.name for field in fields(IconRule)}
    problems = [
        *(
            f'unknown icon {number} {key}'
            for key in sorted(entry.keys() - wanted)
        ),
        *(
            f'icon {number} {key} is not {what}'
            for key, what in WANTED.items()
            if (key in entry or key in {'kind', 'tags'})
            and not _fits(key=key, value=entry.get(key))
        ),
    ]
    if not problems and len({'osm', 'part'} & entry.keys()) != 1:
        return [f'icon {number} needs either osm or part']
    return problems


def _fits(*, key: str, value: Any) -> bool:
    """Decide if a value is of the kind that its key holds.

    Parameters
    ----------
    key : str
        One of ``WANTED``.
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    match key:
        case 'kind':
            return value in list(IconKind)
        case 'first':
            return isinstance(value, bool)
        case 'part':
            return isinstance(value, str) and bool(value)
    return isinstance(value, list) and bool(value) and all(
        isinstance(text, str) and text and (key == 'osm' or '=' in text)
        for text in value
    )


def find_icons(
    *, rules: Sequence[IconRule], named: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Find where each icon is.

    Parameters
    ----------
    rules : Sequence[IconRule]
        Which features have one.
    named : gpd.GeoDataFrame
        ``tags`` and geometry of the features with a name.

    Returns
    -------
    tuple[gpd.GeoDataFrame, list[str]]
        ``kind``, ``name``, ``first`` and a point; and one problem for all
        the names that are not there.
    """
    rows, missing = [], []
    for rule in rules:
        own = _own(rule=rule, named=named)
        for text in rule.osm or (rule.part,):
            found = [
                (str(rule.kind), name, rule.first, point)
                for name, point in _places(own=own, rule=rule, text=text)
            ]
            rows += found
            if not found:
                missing.append(f'{rule.kind} "{text}"')
    return gpd.GeoDataFrame(
        rows, columns=['kind', 'name', 'first', 'geometry'],
        geometry='geometry', crs=GRID,
    ), [f'icons not in the extract: {", ".join(missing)}'] if missing else []


def _own(*, rule: IconRule, named: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Find the features with one of the tags of a rule.

    Parameters
    ----------
    rule : IconRule
        The rule.
    named : gpd.GeoDataFrame
        The features with a name.

    Returns
    -------
    gpd.GeoDataFrame
        ``name`` and geometry of each, the largest first.
    """
    wanted = {tuple(tag.split('=', 1)) for tag in rule.tags}
    own = named[named['tags'].map(
        lambda tags: not wanted.isdisjoint(tags.items()),
    ).astype(bool)]
    return own.assign(
        name=own['tags'].map(lambda tags: tags['name']), size=own.area,
    ).sort_values('size', ascending=False, kind='stable')


def _places(
    *, own: gpd.GeoDataFrame, rule: IconRule, text: str,
) -> Iterator[tuple[str, Point]]:
    """List the places that a name, or a part of one, stands for.

    Parameters
    ----------
    own : gpd.GeoDataFrame
        Features with one of the tags of the rule, the largest first.
    rule : IconRule
        The rule.
    text : str
        The name or the part.

    Yields
    ------
    tuple[str, Point]
        The name and the middle of each. Of the features of one name that
        are side by side, only the largest is there.
    """
    names = own['name']
    mine = own[names.eq(text) if rule.osm else names.str.contains(
        text, regex=False,
    )]
    for name, rows in mine.groupby('name'):
        kept: list[Point] = []
        for shape in rows.geometry:
            point = middle_of(shape=shape)
            if all(point.distance(other) > NEAR for other in kept):
                kept.append(point)
                yield str(name), point


def middle_of(*, shape: BaseGeometry) -> Point:
    """Find the middle of a shape.

    Parameters
    ----------
    shape : BaseGeometry
        The shape.

    Returns
    -------
    Point
        Its centroid, or another point of it if that is outside.
    """
    centre = shape.centroid
    return centre if shape.intersects(centre) else shape.representative_point()
