"""Settings of the map, read from a TOML file."""
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

from cfm.config import ConfigError, read_toml

type Box = tuple[float, float, float, float]  # west, south, east, north


class SettingsError(ConfigError):
    """A settings file has a missing or unknown key."""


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
    """

    sheet: SheetSettings
    base: BaseSettings
    streets: StreetSettings
    stops: StopSettings
    shapes: ShapeSettings
    checks: CheckSettings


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
        If a key is missing or unknown.
    """
    tables = read_toml(path=path)
    problems = _key_problems(kind=Settings, table=tables, prefix='') or [
        problem
        for group in fields(Settings)
        for problem in _key_problems(
            kind=cast(type[Any], group.type),
            table=tables[group.name],
            prefix=f'{group.name}.',
        )
    ]
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    return Settings(
        sheet=_group(kind=SheetSettings, name='sheet', tables=tables),
        base=_group(kind=BaseSettings, name='base', tables=tables),
        streets=_group(kind=StreetSettings, name='streets', tables=tables),
        stops=_group(kind=StopSettings, name='stops', tables=tables),
        shapes=_group(kind=ShapeSettings, name='shapes', tables=tables),
        checks=_group(kind=CheckSettings, name='checks', tables=tables),
    )


def _group[T](*, kind: type[T], name: str, tables: Mapping[str, Any]) -> T:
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


def _key_problems(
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
