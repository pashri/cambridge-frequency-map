"""Settings of the map, read from a TOML file."""
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from itertools import pairwise
from pathlib import Path
from typing import Any, Final, cast

from cfm.config import ConfigError, read_toml
from cfm.frequency import Frequency

type Box = tuple[float, float, float, float]  # west, south, east, north

COLOUR: Final[re.Pattern[str]] = re.compile('#[0-9A-Fa-f]{6}')


class SettingsError(ConfigError):
    """A settings file has a wrong key or a wrong value."""


@dataclass(frozen=True, kw_only=True)
class SheetSettings:
    """The paper and the ground it shows.

    Attributes
    ----------
    width, height : float
        Size of the paper in mm.
    extent : Box
        Ground shown, in metres on the National Grid (EPSG:27700).
    scale : int
        Ground distance over paper distance.
    origin : tuple[float, float]
        Top left of the map frame in mm.
    """

    width: float
    height: float
    extent: Box
    scale: int
    origin: tuple[float, float]


@dataclass(frozen=True, kw_only=True)
class BaseSettings:
    """How the base layers are cut and simplified.

    Attributes
    ----------
    tolerance : float
        Simplifying tolerance in mm on paper.
    speck : float
        Smallest area kept, in square mm on paper.
    closing : float
        Distance built areas are grown and then shrunk by to close the
        gaps between them, in metres.
    margin : float
        Ground kept beyond the extent, in metres.
    park_and_ride : dict[str, str]
        Label of each Park & Ride site by OSM way id. The ids are text.
    """

    tolerance: float
    speck: float
    closing: float
    margin: float
    park_and_ride: dict[str, str]


@dataclass(frozen=True, kw_only=True)
class StreetSettings:
    """What it costs to travel along streets.

    Attributes
    ----------
    margin : float
        Streets kept beyond the extent, in metres.
    private : float
        Cost factor on private roads.
    guideway_detour : float
        Factor multiplied in on the guideway, for routes that do not use it.
    u_turn : float
        Cost of a U-turn in metres.
    factors : dict[str, float]
        Cost factor by kind of street.
    coach_factors : dict[str, float]
        Factor multiplied in for coaches, by kind of street.
    """

    margin: float
    private: float
    guideway_detour: float
    u_turn: float
    factors: dict[str, float]
    coach_factors: dict[str, float]


@dataclass(frozen=True, kw_only=True)
class StopSettings:
    """How stops are matched to streets.

    Attributes
    ----------
    reach : float
        Furthest street from a stop, in metres.
    far_reach : float
        Furthest street when none is within reach, in metres.
    spots : int
        Most places tried for one stop.
    gap_cost : float
        Cost per metre from stop to street.
    kerb : float
        Distance from the street beyond which a stop is on one side of it,
        in metres.
    wrong_side : float
        Cost of a stop on the wrong side, in metres.
    wrong_bearing : float
        Cost of a stop facing the wrong way, in metres.
    bearing_limit : float
        Largest angle from the stop's bearing to the way of travel, in
        degrees, that is not the wrong way.
    guideway_reach : float
        Furthest guideway from a stop that is on it, in metres.
    """

    reach: float
    far_reach: float
    spots: int
    gap_cost: float
    kerb: float
    wrong_side: float
    wrong_bearing: float
    bearing_limit: float
    guideway_reach: float


@dataclass(frozen=True, kw_only=True)
class ShapeSettings:
    """How far a timetable shape is trusted.

    Attributes
    ----------
    corridor : float
        Distance from the shape that counts as on it, in metres.
    off_corridor : float
        Cost factor away from the shape.
    worst_gap : float
        Largest gap allowed, in metres.
    longest : float
        Largest shape length over stop-to-stop length.
    """

    corridor: float
    off_corridor: float
    worst_gap: float
    longest: float


@dataclass(frozen=True, kw_only=True)
class CheckSettings:
    """Limits for checking a fitted path.

    Attributes
    ----------
    off_shape : float
        Share of a path away from its shape.
    agreement : float
        Share of a path on the relation's ways.
    operators : dict[str, str]
        Word in OSM's operator tag, by operator code.
    """

    off_shape: float
    agreement: float
    operators: dict[str, str]


@dataclass(frozen=True, kw_only=True)
class NetworkSettings:
    """How streets are merged into one network.

    Attributes
    ----------
    margin : float
        Length of route kept beyond the extent, in metres.
    reach : float
        Half the width that streets are merged over, in metres.
    hole : float
        Half the width of a gap that is filled, in metres.
    opening : float
        Distance merged ground is shrunk and then grown by, in metres.
    cell : float
        Size of a grid cell in metres.
    smooth : float
        Distance the streets are smoothed over, in metres.
    """

    margin: float
    reach: float
    hole: float
    opening: float
    cell: float
    smooth: float


@dataclass(frozen=True, kw_only=True)
class LineSettings:
    """How lines are classed by frequency and drawn.

    Attributes
    ----------
    thresholds : tuple[float, ...]
        Fewest buses an hour of the frequent, regular and hourly classes.
    widths : dict[str, float]
        Width of a line in mm, by class.
    colours : dict[str, str]
        Colour of a line, by class.
    band : tuple[float, float]
        Hours of the day between which buses are counted.
    share : float
        Share of a route's best street that counts as the same class.
    gap : float
        Space between lines in mm.
    cap : float
        Widest bundle with a line per route, in mm.
    hard : float
        Width in mm above which a bundle never has a line per route.
    flip : float
        Cost of changing between a line per route and a line per class, in
        metres.
    """

    thresholds: tuple[float, ...]
    widths: dict[str, float]
    colours: dict[str, str]
    band: tuple[float, float]
    share: float
    gap: float
    cap: float
    hard: float
    flip: float


@dataclass(frozen=True, kw_only=True)
class InsetSettings:
    """The ground that the insets show.

    Attributes
    ----------
    scale : int
        Ground distance over paper distance.
    centre : Box
        Ground of the city centre inset, in metres (EPSG:27700).
    station : Box
        Ground of the inset of the station and Hills Road, in metres
        (EPSG:27700).
    hospital : Box
        Ground of the hospital inset, in metres (EPSG:27700).
    """

    scale: int
    centre: Box
    station: Box
    hospital: Box


@dataclass(frozen=True, kw_only=True)
class Settings:
    """Every setting of the map, one attribute per table.

    Attributes
    ----------
    sheet : SheetSettings
        The paper and the ground it shows.
    base : BaseSettings
        The base layers.
    streets : StreetSettings
        Street costs.
    stops : StopSettings
        Matching stops to streets.
    shapes : ShapeSettings
        Trust in timetable shapes.
    checks : CheckSettings
        Limits for checking paths.
    network : NetworkSettings
        Merging streets.
    lines : LineSettings
        Classes and widths of lines.
    insets : InsetSettings
        Ground of the insets.
    """

    sheet: SheetSettings
    base: BaseSettings
    streets: StreetSettings
    stops: StopSettings
    shapes: ShapeSettings
    checks: CheckSettings
    network: NetworkSettings
    lines: LineSettings
    insets: InsetSettings


def load_settings(*, path: Path) -> Settings:
    """Read the settings file.

    Parameters
    ----------
    path : Path
        A TOML file with one table per group of settings.

    Returns
    -------
    Settings
        The settings.

    Raises
    ------
    SettingsError
        If a key is missing or unknown, a group is not a table, or a value
        of the lines or the insets is wrong.
    """
    tables = read_toml(path=path)
    problems = key_problems(kind=Settings, table=tables, prefix='') or [
        problem
        for group in fields(Settings)
        for problem in group_problems(
            kind=cast(type[Any], group.type),
            name=group.name,
            value=tables[group.name],
        )
    ] or [
        *_line_problems(lines=tables['lines']),
        *_inset_problems(insets=tables['insets']),
    ]
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    return Settings(
        sheet=read_group(kind=SheetSettings, name='sheet', tables=tables),
        base=read_group(kind=BaseSettings, name='base', tables=tables),
        streets=read_group(
            kind=StreetSettings, name='streets', tables=tables,
        ),
        stops=read_group(kind=StopSettings, name='stops', tables=tables),
        shapes=read_group(kind=ShapeSettings, name='shapes', tables=tables),
        checks=read_group(kind=CheckSettings, name='checks', tables=tables),
        network=read_group(
            kind=NetworkSettings, name='network', tables=tables,
        ),
        lines=read_group(kind=LineSettings, name='lines', tables=tables),
        insets=read_group(kind=InsetSettings, name='insets', tables=tables),
    )


def read_group[T](*, kind: type[T], name: str, tables: Mapping[str, Any]) -> T:
    """Build one group of settings from its table.

    Parameters
    ----------
    kind : type[T]
        Dataclass of the group.
    name : str
        Name of the table.
    tables : Mapping[str, Any]
        Every table by name.

    Returns
    -------
    T
        The group, with arrays as tuples.
    """
    return kind(
        **{
            key: tuple(value) if isinstance(value, list) else value
            for key, value in tables[name].items()
        },
    )


def group_problems(
    *, kind: type[Any], name: str, value: Any,
) -> list[str]:
    """Find what stops a value from being one group of settings.

    Parameters
    ----------
    kind : type[Any]
        Dataclass of the group.
    name : str
        Name of the group.
    value : Any
        The value.

    Returns
    -------
    list[str]
        One problem when it is not a table, or one for each unknown or
        missing key. Empty when fine.
    """
    if not isinstance(value, dict):
        return [f'{name} is not a table']
    return key_problems(kind=kind, table=value, prefix=f'{name}.')


def key_problems(
    *, kind: type[Any], table: Mapping[str, Any], prefix: str,
) -> list[str]:
    """Find where a table's keys differ from the fields of a dataclass.

    Parameters
    ----------
    kind : type[Any]
        The dataclass.
    table : Mapping[str, Any]
        The table to check.
    prefix : str
        Put before each key in the problems.

    Returns
    -------
    list[str]
        One problem for each unknown or missing key, empty when fine.
    """
    wanted = {field.name for field in fields(kind)}
    return [
        *(f'unknown {prefix}{key}' for key in sorted(table.keys() - wanted)),
        *(f'missing {prefix}{key}' for key in sorted(wanted - table.keys())),
    ]


def _line_problems(*, lines: Mapping[str, Any]) -> list[str]:
    """Find wrong values in the table of the lines.

    Parameters
    ----------
    lines : Mapping[str, Any]
        The table, with every key.

    Returns
    -------
    list[str]
        One problem for each wrong value, empty when fine.
    """
    share, thresholds, band = (
        lines[key] for key in ('share', 'thresholds', 'band')
    )
    return [
        *_class_problems(name='widths', values=lines['widths']),
        *_class_problems(name='colours', values=lines['colours']),
        *(
            f'lines.{problem}'
            for problem, fine in (
                (
                    'thresholds is not three falling numbers above 0',
                    _are_numbers(value=thresholds, count=3)
                    and all(low < high for high, low in pairwise(thresholds))
                    and thresholds[-1] > 0,
                ),
                (
                    'share is not a number above 0 and up to 1',
                    _are_numbers(value=[share], count=1) and 0 < share <= 1,
                ),
                (
                    'band is not two rising hours from 0',
                    _are_numbers(value=band, count=2)
                    and 0 <= band[0] < band[1],
                ),
            )
            if not fine
        ),
        *_bundle_problems(lines=lines),
    ]


def _bundle_problems(*, lines: Mapping[str, Any]) -> list[str]:
    """Find wrong values among the limits of the bundles.

    Parameters
    ----------
    lines : Mapping[str, Any]
        The table of the lines, with every key.

    Returns
    -------
    list[str]
        One problem for each wrong value, empty when fine.
    """
    problems = [
        *(
            f'lines.{key} is not a number from 0'
            for key in ('gap', 'flip')
            if not _are_numbers(value=[lines[key]], count=1)
            or lines[key] < 0
        ),
        *(
            f'lines.{key} is not a number above 0'
            for key in ('cap', 'hard')
            if not _are_numbers(value=[lines[key]], count=1)
            or lines[key] <= 0
        ),
    ]
    if not problems and lines['hard'] < lines['cap']:
        return ['lines.hard is under lines.cap']
    return problems


def _class_problems(*, name: str, values: Any) -> list[str]:
    """Find what is wrong with a table that has one value per class.

    Parameters
    ----------
    name : str
        Its name, ``widths`` or ``colours``.
    values : Any
        What the lines have under that name.

    Returns
    -------
    list[str]
        One problem for each unknown or missing class and wrong value, or
        one when it is not a table. Empty when fine.
    """
    if not isinstance(values, dict):
        return [f'lines.{name} is not a table']
    wanted = 'a number above 0' if name == 'widths' else (
        'a colour like "#40106E"'
    )
    kinds = {kind.value for kind in Frequency}
    extra, absent = values.keys() - kinds, kinds - values.keys()
    return [
        *(f'unknown lines.{name}.{key}' for key in sorted(extra)),
        *(f'missing lines.{name}.{key}' for key in sorted(absent)),
        *(
            f'lines.{name}.{key} is not {wanted}'
            for key in sorted(kinds & values.keys())
            if not _fits_class(name=name, value=values[key])
        ),
    ]


def _fits_class(*, name: str, value: Any) -> bool:
    """Decide if a value can be the width or the colour of a class.

    Parameters
    ----------
    name : str
        ``widths`` or ``colours``.
    value : Any
        The value.

    Returns
    -------
    bool
        True when it can.
    """
    if name == 'widths':
        return _are_numbers(value=[value], count=1) and value > 0
    return isinstance(value, str) and bool(COLOUR.fullmatch(value))


def _inset_problems(*, insets: Mapping[str, Any]) -> list[str]:
    """Find wrong values in the table of the insets.

    Parameters
    ----------
    insets : Mapping[str, Any]
        The table, with every key.

    Returns
    -------
    list[str]
        One problem for each wrong value, empty when fine.
    """
    scale = insets['scale']
    problems = [
        f'insets.{name} is not [west, south, east, north]'
        for name in ('centre', 'station', 'hospital')
        if not _is_box(value=insets[name])
    ]
    whole = isinstance(scale, int) and not isinstance(scale, bool)
    if whole and scale > 0:
        return problems
    return ['insets.scale is not a whole number above 0', *problems]


def _is_box(*, value: Any) -> bool:
    """Decide if a value is the sides of a box.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True for west, south, east and north, in that order.
    """
    return (
        _are_numbers(value=value, count=4)
        and value[0] < value[2]
        and value[1] < value[3]
    )


def _are_numbers(*, value: Any, count: int) -> bool:
    """Decide if a value is a list of numbers.

    Parameters
    ----------
    value : Any
        The value.
    count : int
        How many there have to be.

    Returns
    -------
    bool
        True when it is. Infinity and ``nan`` are not numbers.
    """
    return isinstance(value, list) and len(value) == count and all(
        type(item) in (int, float) and math.isfinite(item) for item in value
    )
