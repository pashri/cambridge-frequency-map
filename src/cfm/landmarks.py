"""Landmarks to draw and name, kept by hand, and their ground."""
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import geopandas as gpd
import shapely
from shapely.geometry.base import BaseGeometry

from cfm.basemap import Layer
from cfm.config import ConfigError, read_toml
from cfm.osm import GRID
from cfm.overrides import are_tables
from cfm.settings import Box

LEAST_SHARE: Final[float] = 0.1  # of its largest feature; smaller ones of the
# same name are signs, shelters and the like


class LandmarkError(ConfigError):
    """The landmarks file has a key or a value that is wrong."""


class ShapeOf(StrEnum):
    """What is drawn of a landmark."""

    OUTLINE = 'outline'
    FILLED = 'filled'
    BUILDINGS = 'buildings'
    NONE = 'none'


@dataclass(frozen=True, kw_only=True)
class Landmark:
    """A landmark, whose ground is some features or the buildings in a box.

    Attributes
    ----------
    name : str
        What the map calls it.
    shape : ShapeOf
        What is drawn: its own outline, that with its holes filled, the
        buildings in it, or nothing.
    osm : tuple[str, ...]
        Names of its features in OpenStreetMap. Empty for the buildings in
        its box.
    box : Box | None
        Ground in metres to look in, or None for the whole map.
    short : str
        Another name, for where the first has no room.
    least : float
        Size in square metres of the smallest building drawn.
    green : bool
        Whether it is a green or a garden.
    first : bool
        Whether its name goes before those of the villages, and can be
        further away.
    """

    name: str
    shape: ShapeOf
    osm: tuple[str, ...] = ()
    box: Box | None = None
    short: str = ''
    least: float = 150
    green: bool = False
    first: bool = False


WANTED: Final[Mapping[str, str]] = {  # what each key holds
    'name': 'a text',
    'shape': f'one of {", ".join(ShapeOf)}',
    'osm': 'a list of names',
    'box': '[west, south, east, north]',
    'short': 'a text',
    'least': 'a number over 0',
    'green': 'true or false',
    'first': 'true or false',
}


def load_landmarks(*, path: Path) -> list[Landmark]:
    """Read the landmarks file.

    Parameters
    ----------
    path : Path
        A TOML file with one ``[[landmark]]`` table per landmark.

    Returns
    -------
    list[Landmark]
        The landmarks, in the order of the file.

    Raises
    ------
    LandmarkError
        If a key is missing or unknown, or a value is not of its kind.
    """
    tables = read_toml(path=path)
    entries = tables.get('landmark', [])
    if not are_tables(value=entries):
        raise LandmarkError(
            f'{path}: landmark is not a list of [[landmark]] tables',
        )
    problems = [
        *(f'unknown {key}' for key in sorted(tables.keys() - {'landmark'})),
        *(
            problem
            for number, entry in enumerate(entries, start=1)
            for problem in _entry_problems(entry=entry, number=number)
        ),
    ]
    if problems:
        raise LandmarkError(f'{path}: {", ".join(problems)}')
    names = Counter(entry['name'] for entry in entries)
    twice = [name for name, count in names.items() if count > 1]
    if twice:
        raise LandmarkError(f'{path}: landmark "{twice[0]}" is there twice')
    return [_landmark(entry=entry) for entry in entries]


def _landmark(*, entry: Mapping[str, Any]) -> Landmark:
    """Build a landmark from its table.

    Parameters
    ----------
    entry : Mapping[str, Any]
        The table, with nothing wrong in it.

    Returns
    -------
    Landmark
        The landmark.
    """
    values: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in entry.items()
    }
    values['shape'] = ShapeOf(entry['shape'])
    return Landmark(**values)


def _entry_problems(*, entry: Mapping[str, Any], number: int) -> list[str]:
    """Find what is wrong with the table of a landmark.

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
    name = entry.get('name')
    title = (
        f'landmark "{name}"' if isinstance(name, str) else f'landmark {number}'
    )
    wanted = {field.name for field in fields(Landmark)}
    problems = [
        *(f'unknown {title} {key}' for key in sorted(entry.keys() - wanted)),
        *(
            f'{title} {key} is not {what}'
            for key, what in WANTED.items()
            if (key in entry or key in {'name', 'shape'})
            and not _fits(key=key, value=entry.get(key))
        ),
    ]
    if problems:
        return problems
    if not {'osm', 'box'} & entry.keys():
        return [f'{title} needs osm, a box or both']
    if 'osm' not in entry and entry['shape'] != ShapeOf.BUILDINGS:
        return [f'{title} has no osm, so its shape has to be buildings']
    return []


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
        case 'shape':
            return value in list(ShapeOf)
        case 'osm':
            return isinstance(value, list) and bool(value) and all(
                isinstance(name, str) and name for name in value
            )
        case 'box':
            return _is_box(value=value)
        case 'least':
            return _is_number(value=value) and value > 0
        case 'green' | 'first':
            return isinstance(value, bool)
    return isinstance(value, str) and bool(value)


def _is_box(*, value: Any) -> bool:
    """Decide if a value is a box of ground.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True for west, south, east and north in metres.
    """
    if not (
        isinstance(value, list)
        and len(value) == 4
        and all(_is_number(value=number) for number in value)
    ):
        return False
    west, south, east, north = value
    return bool(west < east and south < north)


def _is_number(*, value: Any) -> bool:
    """Decide if a value is a number.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is, and not infinite.
    """
    return type(value) in (int, float) and math.isfinite(value)


def find_landmarks(
    *,
    landmarks: Sequence[Landmark],
    named: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Find the ground of each landmark, and what to draw of it.

    Parameters
    ----------
    landmarks : Sequence[Landmark]
        The landmarks.
    named : gpd.GeoDataFrame
        ``tags`` and ground of the features with a name.
    buildings : gpd.GeoDataFrame
        Ground of the buildings.

    Returns
    -------
    tuple[gpd.GeoDataFrame, list[str]]
        ``name``, ``short``, ``green``, ``first``, ``shape``, which is
        None where nothing is drawn, and the ground; and one problem for
        all the names that are not there, and one for all the landmarks
        with no buildings.
    """
    rows, missing, bare = [], [], []
    for landmark in landmarks:
        missing += _missing(landmark=landmark, named=named)
        site = _site(landmark=landmark, named=named)
        shape = _shape(landmark=landmark, site=site, buildings=buildings)
        ground = site if landmark.osm else shape.convex_hull
        if ground.is_empty:
            continue
        if shape.is_empty and landmark.shape is not ShapeOf.NONE:
            bare.append(landmark.name)
        rows.append((
            landmark.name, landmark.short, landmark.green, landmark.first,
            None if shape.is_empty else shape, ground,
        ))
    table = gpd.GeoDataFrame(
        rows,
        columns=['name', 'short', 'green', 'first', 'shape', 'geometry'],
        geometry='geometry',
        crs=GRID,
    )
    table['shape'] = gpd.GeoSeries(table['shape'], crs=GRID)
    return table, [
        f'landmarks {what}: {", ".join(names)}'
        for what, names in (
            ('not in the extract', missing), ('with no buildings', bare),
        )
        if names
    ]


def _own(*, landmark: Landmark, named: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Find the features with a name of a landmark, in its box if it has one.

    Parameters
    ----------
    landmark : Landmark
        The landmark.
    named : gpd.GeoDataFrame
        ``tags`` and ground of the features with a name.

    Returns
    -------
    gpd.GeoDataFrame
        ``name`` and ground of each.
    """
    names = named['tags'].map(lambda tags: tags['name'])
    own = named.assign(name=names)[names.isin(landmark.osm)]
    if landmark.box is None:
        return own
    return own[own.representative_point().within(shapely.box(*landmark.box))]


def _missing(*, landmark: Landmark, named: gpd.GeoDataFrame) -> list[str]:
    """Find the names of a landmark that no feature has.

    Parameters
    ----------
    landmark : Landmark
        The landmark.
    named : gpd.GeoDataFrame
        The features with a name.

    Returns
    -------
    list[str]
        The landmark and the name, for each.
    """
    there = set(_own(landmark=landmark, named=named)['name'])
    return [
        f'{landmark.name} ({name})'
        for name in landmark.osm
        if name not in there
    ]


def _site(*, landmark: Landmark, named: gpd.GeoDataFrame) -> BaseGeometry:
    """Find the ground of a landmark, or that its buildings are in.

    Parameters
    ----------
    landmark : Landmark
        The landmark.
    named : gpd.GeoDataFrame
        The features with a name.

    Returns
    -------
    BaseGeometry
        The ground, which may be empty.
    """
    if landmark.box and not landmark.osm:
        return shapely.box(*landmark.box)
    own = _own(landmark=landmark, named=named)
    return own[own.area >= LEAST_SHARE * own.area.max()].union_all()


def _shape(
    *, landmark: Landmark, site: BaseGeometry, buildings: gpd.GeoDataFrame,
) -> BaseGeometry:
    """Find what to draw of a landmark.

    Parameters
    ----------
    landmark : Landmark
        The landmark.
    site : BaseGeometry
        Its ground in metres.
    buildings : gpd.GeoDataFrame
        Ground of every building.

    Returns
    -------
    BaseGeometry
        The shape, which may be empty.
    """
    match landmark.shape:
        case ShapeOf.OUTLINE:
            return site
        case ShapeOf.FILLED:
            return shapely.union_all([
                shapely.Polygon(part.exterior)
                for part in shapely.get_parts(site)
            ])
        case ShapeOf.BUILDINGS:
            return buildings[
                buildings.representative_point().within(site)
                & (buildings.area >= landmark.least)
            ].union_all()
    return shapely.Polygon()


def with_landmarks(
    *, base: gpd.GeoDataFrame, landmarks: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Add a layer with the shapes of the landmarks to the base map.

    Parameters
    ----------
    base : gpd.GeoDataFrame
        ``layer`` and geometry of each layer.
    landmarks : gpd.GeoDataFrame
        ``shape`` of each landmark, or None.

    Returns
    -------
    gpd.GeoDataFrame
        The layers.
    """
    shapes = landmarks['shape'].dropna()
    if shapes.empty:
        return base
    return gpd.GeoDataFrame(
        {'layer': [*base['layer'], Layer.LANDMARK]},
        geometry=[*base.geometry, shapes.union_all()],
        crs=base.crs,
    )
