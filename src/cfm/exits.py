"""Where the lines leave the map, and the places that they go to."""
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, NamedTuple

import shapely
from shapely import Point

from cfm.config import read_toml
from cfm.counts import COACH_ROUTE
from cfm.frequency import Frequency
from cfm.overrides import are_points, are_tables
from cfm.ribbons import Cloth
from cfm.settings import SettingsError, key_problems
from cfm.sheet import Sheet

ON: Final[float] = 0.01  # mm from a side
SAME: Final[float] = 2  # mm between two exits of one line, at most
FAR: Final[float] = 500  # metres from an exit of the coaches to its entry


class Side(StrEnum):
    """A side of the map."""

    TOP = 'top'
    RIGHT = 'right'
    BOTTOM = 'bottom'
    LEFT = 'left'

    @property
    def axis(self) -> int:
        """Return the axis along the side.

        Returns
        -------
        int
            0 for across and 1 for down.
        """
        return int(self in (Side.LEFT, Side.RIGHT))

    @property
    def out(self) -> int:
        """Return the way out on the other axis.

        Returns
        -------
        int
            1 to the right and down, and -1 to the left and up.
        """
        return 1 if self in (Side.RIGHT, Side.BOTTOM) else -1


class Exit(NamedTuple):
    """A line at the edge of the map.

    Attributes
    ----------
    side : Side
        The side that it leaves by.
    along : float
        How far along the side it is, in mm on the sheet.
    routes : tuple[str, ...]
        The routes that it carries there.
    kind : Frequency
        Its class.
    width : float
        Its width in mm.
    spot : Point
        Where it leaves, in mm.
    """

    side: Side
    along: float
    routes: tuple[str, ...]
    kind: Frequency
    width: float
    spot: Point


@dataclass(frozen=True, kw_only=True)
class CoachPlace:
    """Where the coaches that leave near a point go.

    Attributes
    ----------
    near : Point
        The point, in metres on the National Grid.
    to : str
        The place.
    """

    near: Point
    to: str


class EdgePlaces(NamedTuple):
    """Everything in ``edge.toml``.

    Attributes
    ----------
    to : Mapping[str, str]
        The place that each route goes to.
    coaches : tuple[CoachPlace, ...]
        The places that the coaches go to.
    """

    to: Mapping[str, str]
    coaches: tuple[CoachPlace, ...]


def load_places(*, path: Path) -> EdgePlaces:
    """Read where the lines go.

    Parameters
    ----------
    path : Path
        A TOML file with a table ``to`` and a ``[[coach]]`` for each place
        where coaches leave.

    Returns
    -------
    EdgePlaces
        The places.

    Raises
    ------
    SettingsError
        If a key is missing or unknown, or a value is wrong.
    """
    tables = read_toml(path=path)
    places, coaches = tables.pop('to', None), tables.pop('coach', [])
    problems = [f'unknown {name}' for name in sorted(tables)]
    if not isinstance(places, dict) or not all(
        isinstance(place, str) and place for place in places.values()
    ):
        problems.append('to is not a table with a place for each route')
    problems += _coach_problems(entries=coaches)
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    return EdgePlaces(to=dict(places or {}), coaches=tuple(
        CoachPlace(near=Point(entry['near']), to=entry['to'])
        for entry in coaches
    ))


def _coach_problems(*, entries: Any) -> list[str]:
    """Find what is wrong with the places of the coaches.

    Parameters
    ----------
    entries : Any
        What the file has under ``coach``.

    Returns
    -------
    list[str]
        One problem for each mistake, empty when fine.
    """
    if not are_tables(value=entries):
        return ['coach is not a list of [[coach]] tables']
    problems = []
    for number, entry in enumerate(entries, start=1):
        found = key_problems(
            kind=CoachPlace, table=entry, prefix=f'coach {number} ',
        )
        if not found and not (
            isinstance(entry['to'], str) and are_points(value=[entry['near']])
        ):
            found = [f'coach {number} needs a point and a place']
        problems += found
    return problems


def find_exits(*, sheet: Sheet, cloth: Cloth) -> list[Exit]:
    """Find where the lines cross the edge of the map.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.

    Returns
    -------
    list[Exit]
        The exits by side, then from left to right or from top to bottom.
        A line that leaves twice at one place is there once.
    """
    exits: list[Exit] = []
    for leaving in sorted(
        _crossings(sheet=sheet, cloth=cloth), key=lambda item: item[:4],
    ):
        if not any(
            leaving.side is other.side
            and leaving.routes == other.routes
            and leaving.along - other.along < SAME
            for other in exits
        ):
            exits.append(leaving)
    return exits


def _crossings(*, sheet: Sheet, cloth: Cloth) -> Iterator[Exit]:
    """List every place where a line crosses the edge.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.

    Yields
    ------
    Exit
        Each crossing.
    """
    edge = shapely.box(*sheet.frame).exterior
    left, top, right, _ = sheet.frame
    for ribbon in cloth.ribbons:
        members = cloth.members.get(ribbon.tips[0][0][0], {})
        for part in shapely.get_parts(ribbon.line.intersection(edge)):
            if not isinstance(part, Point) or part.is_empty:
                continue
            if abs(part.x - left) < ON:
                side = Side.LEFT
            elif abs(part.x - right) < ON:
                side = Side.RIGHT
            else:
                side = Side.TOP if abs(part.y - top) < ON else Side.BOTTOM
            yield Exit(
                side=side,
                along=part.coords[0][side.axis],
                routes=tuple(
                    member
                    for route in ribbon.routes
                    for member in members.get(route, (route,))
                ),
                kind=ribbon.kind,
                width=ribbon.width,
                spot=part,
            )


def place_of(
    *, route: str, spot: Point, sheet: Sheet, places: EdgePlaces,
) -> str | None:
    """Look up where a route goes.

    Parameters
    ----------
    route : str
        The route.
    spot : Point
        Where it leaves, in mm.
    sheet : Sheet
        The sheet.
    places : EdgePlaces
        The places.

    Returns
    -------
    str | None
        The place, or None when the file has none.
    """
    if route != COACH_ROUTE:
        return places.to.get(route)
    ground = sheet.to_ground(geometry=spot)
    near = [
        coach
        for coach in places.coaches
        if coach.near.distance(ground) < FAR
    ]
    if not near:
        return None
    return min(near, key=lambda coach: coach.near.distance(ground)).to


def exit_problems(
    *, sheet: Sheet, exits: Sequence[Exit], places: EdgePlaces,
) -> list[str]:
    """Compare the exits with the places.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    exits : Sequence[Exit]
        The exits.
    places : EdgePlaces
        The places.

    Returns
    -------
    list[str]
        One problem for each route that leaves and has no place, one for
        all the routes that do not leave, and one for each entry without
        coaches. Empty when fine.
    """
    problems = []
    for leaving in exits:
        for route in leaving.routes:
            if place_of(
                route=route, spot=leaving.spot, sheet=sheet, places=places,
            ) is None:
                ground = sheet.to_ground(geometry=leaving.spot)
                problems.append(
                    f'edge.toml has no place for {route}, which leaves at '
                    f'{ground.x:.0f}, {ground.y:.0f}',
                )
    leaves = {route for leaving in exits for route in leaving.routes}
    coaches = [
        sheet.to_ground(geometry=leaving.spot)
        for leaving in exits
        if COACH_ROUTE in leaving.routes
    ]
    unused = [route for route in places.to if route not in leaves]
    return [
        *problems,
        *([
            'edge.toml has a place for routes that do not leave: '
            + ', '.join(unused),
        ] if unused else []),
        *(
            f'edge.toml has coaches to {coach.to} where none leave'
            for coach in places.coaches
            if all(coach.near.distance(spot) >= FAR for spot in coaches)
        ),
    ]
