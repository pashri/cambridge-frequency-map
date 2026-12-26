"""The ribbons as long lines to draw, each with a white edge."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby, pairwise
from operator import itemgetter
from typing import Final, NamedTuple, cast

import networkx as nx
import numpy as np
import shapely
from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from cfm.draft import Line, distances_along
from cfm.frequency import RANK, Frequency
from cfm.ribbons import Ribbon, Tip

EDGE: Final[float] = 0.2  # mm of white on each side of a line
ROUND: Final[int] = 8  # segments in a quarter of a circle
LAP: Final[float] = 0.1  # mm that a line covers of the one it follows
SPECK: Final[float] = 0.3  # square mm; a smaller hole in a class is filled
SMOOTH: Final[float] = 0.005  # mm that a line may be off to save points
CLOSED: Final[float] = 0.05  # mm between the ends of a run that is a ring
TINY: Final[float] = 1e-9  # mm; a shorter move has no direction
AWAY: Final[float] = 3  # mm that a dashed line stays clear once it starts
FINE: Final[float] = 0.05  # mm between the places where a fork is measured
DASHED: Final[frozenset[Frequency]] = frozenset({
    Frequency.RARE, Frequency.COACH,
})

type Side = tuple[int, int]  # ribbon, and 0 for its start or 1 for its end
type Stretch = tuple[float, float, tuple[str, ...]]  # start and stop in mm
# along a ribbon, and the routes that share it
type Span = tuple[int, float]  # street, and where it starts in mm


class Part(NamedTuple):
    """A piece of a run that carries the same routes all along.

    Attributes
    ----------
    routes : tuple[str, ...]
        The routes, sorted.
    line : LineString
        Its middle in mm.
    offset : float
        Length in mm of the run before it.
    streets : tuple[Span, ...]
        Its streets in order, and how far along it each starts, in mm. The
        first half of a bend is part of the street before it.
    ends : tuple[bool, bool]
        Whether its routes really end at its start and at its end.
    """

    routes: tuple[str, ...]
    line: LineString
    offset: float
    streets: tuple[Span, ...] = ()
    ends: tuple[bool, bool] = (False, False)


@dataclass(frozen=True, kw_only=True)
class Run:
    """Ribbons of one class that follow on from each other.

    Attributes
    ----------
    kind : Frequency
        Their class.
    width : float
        Their width in mm.
    parts : tuple[Part, ...]
        The run in order, cut where its routes change.
    edge : BaseGeometry
        The white along both sides, in mm. It is left out where it would
        cut a line that the run joins at a junction.
    specks : BaseGeometry
        Tiny holes between the run and the lines that it joins, in mm.
    """

    kind: Frequency
    width: float
    parts: tuple[Part, ...]
    edge: BaseGeometry
    specks: BaseGeometry


def make_runs(*, ribbons: Sequence[Ribbon]) -> list[Run]:
    """Put ribbons that follow on from each other in one run.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.

    Returns
    -------
    list[Run]
        The runs in the order to draw them: coaches first, then the rest
        with the best class last.
    """
    nexts, forks = _joints(ribbons=ribbons)
    walks = _walks(count=len(ribbons), nexts=nexts)
    joined = joined_ribbons(ribbons=ribbons)
    cut = {
        side: others
        for side, others in forks.items()
        if ribbons[side[0]].kind in DASHED
    }
    lines = _ended(ribbons=ribbons, nexts=nexts, cut=cut)
    shared = _shared(ribbons=ribbons, cut=cut, lines=lines)
    areas = [
        LineString(line).buffer(
            ribbon.width / 2, quad_segs=ROUND, cap_style='flat',
        )
        for line, ribbon in zip(lines, ribbons, strict=True)
    ]
    runs = [
        _run(
            ribbons=ribbons,
            walk=walk,
            lines=lines,
            stops=_stops(
                ribbons=ribbons, walk=walk, lines=lines, shared=shared,
            ),
            joined=[
                areas[place]
                for place in sorted(
                    {other for place, _ in walk for other in joined[place]}
                    - {place for place, _ in walk},
                )
            ],
        )
        for walk in walks
    ]
    return sorted(runs, key=lambda run: -RANK[run.kind])


def _joints(
    *, ribbons: Sequence[Ribbon],
) -> tuple[dict[Side, Side], dict[Side, list[int]]]:
    """Choose which ribbon follows on at each place where some meet.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.

    Returns
    -------
    tuple[dict[Side, Side], dict[Side, list[int]]]
        The end that each end goes on into, both ways, and for each end
        that turns off there the ribbons of its class that it leaves.
    """
    meeting: defaultdict[tuple[Tip, Frequency], list[Side]]
    meeting = defaultdict(list)
    for place, ribbon in enumerate(ribbons):
        for side, tip in enumerate(ribbon.tips):
            meeting[tip, ribbon.kind].append((place, side))
    nexts: dict[Side, Side] = {}
    forks: dict[Side, list[int]] = {}
    for (tip, _), sides in sorted(meeting.items()):
        strands = [
            side for side in sides if _is_strand(ribbon=ribbons[side[0]])
        ]
        bends = sorted(
            (side for side in sides if side not in strands),
            key=lambda side: _turning(line=ribbons[side[0]].line),
        )
        if not bends:
            continue
        for strand in strands:
            nexts |= {strand: bends[0], bends[0]: strand}
        forks |= {
            side: [place for place, _ in bends[:rank]]
            for rank, side in enumerate(bends)
            if rank
        }
    return nexts, forks


def _is_strand(*, ribbon: Ribbon) -> bool:
    """Decide if a ribbon is along a street.

    Parameters
    ----------
    ribbon : Ribbon
        The ribbon.

    Returns
    -------
    bool
        False for a bend.
    """
    (one, _), (two, _) = ribbon.tips
    return one == two


def _turning(*, line: LineString) -> float:
    """Measure how much a line turns from its first to its last step.

    Parameters
    ----------
    line : LineString
        The line.

    Returns
    -------
    float
        From -1 for a straight line to 1 for one that turns back.
    """
    points = shapely.get_coordinates(line)
    first, last = points[1] - points[0], points[-1] - points[-2]
    return round(-float(first @ last / np.hypot(*first) / np.hypot(*last)), 9)


def _walks(*, count: int, nexts: Mapping[Side, Side]) -> list[list[Side]]:
    """Follow the ribbons from end to end.

    Parameters
    ----------
    count : int
        How many ribbons there are.
    nexts : Mapping[Side, Side]
        The end that each end goes on into, both ways.

    Returns
    -------
    list[list[Side]]
        For each run, its ribbons with the end that each starts from.
        Every ribbon is in one run.
    """
    walks: list[list[Side]] = []
    seen: set[int] = set()
    for place in range(count):
        if place in seen:
            continue
        back = _walk(start=(place, 1), nexts=nexts)
        last, side = back[-1]
        walk = _walk(start=(last, 1 - side), nexts=nexts)
        seen.update(place for place, _ in walk)
        walks.append(walk)
    return walks


def _walk(*, start: Side, nexts: Mapping[Side, Side]) -> list[Side]:
    """Follow ribbons one way until nothing goes on.

    Parameters
    ----------
    start : Side
        The end of the first ribbon to start from.
    nexts : Mapping[Side, Side]
        The end that each end goes on into.

    Returns
    -------
    list[Side]
        The ribbons with the end that each starts from. A ring stops
        before its first ribbon.
    """
    walk = [start]
    while following := nexts.get((walk[-1][0], 1 - walk[-1][1])):
        if following[0] == start[0]:
            break
        walk.append(following)
    return walk


def joined_ribbons(*, ribbons: Sequence[Ribbon]) -> list[set[int]]:
    """Find the ribbons that each one joins at a junction.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.

    Returns
    -------
    list[set[int]]
        For each ribbon, those of its class that a chain of bends at one
        junction ties it to.
    """
    graph: nx.Graph = nx.Graph(
        ribbon.tips for ribbon in ribbons if not _is_strand(ribbon=ribbon)
    )
    joined: list[set[int]] = [set() for _ in ribbons]
    at: defaultdict[Tip, list[int]] = defaultdict(list)
    for place, ribbon in enumerate(ribbons):
        for tip in ribbon.tips:
            at[tip].append(place)
    for tips in nx.connected_components(graph):
        met = {place for tip in tips for place in at[tip]}
        for place in met:
            joined[place] |= {
                other
                for other in met
                if ribbons[other].kind == ribbons[place].kind
            }
    return joined


def _ended(
    *,
    ribbons: Sequence[Ribbon],
    nexts: Mapping[Side, Side],
    cut: Mapping[Side, Sequence[int]],
) -> list[Line]:
    """Set where the line of each ribbon starts and ends.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.
    nexts : Mapping[Side, Side]
        The end that each end goes on into.
    cut : Mapping[Side, Sequence[int]]
        The ribbons that each dashed end that turns off leaves.

    Returns
    -------
    list[Line]
        Points of each in mm. A bend that nothing goes on from laps over
        the line it joins, but a dashed one at a fork starts clear of it.
    """
    lines = [shapely.get_coordinates(ribbon.line) for ribbon in ribbons]
    done = nexts.keys() | cut.keys()
    for place, ribbon in enumerate(ribbons):
        for side, way in ((0, 1), (1, -1)):
            if _is_strand(ribbon=ribbon) or (place, side) in done:
                continue
            lines[place] = _lapped(line=lines[place][::way])[::way]
    for (place, side), others in cut.items():
        way = -1 if side else 1
        lines[place] = _apart(
            line=lines[place][::way],
            others=[lines[other] for other in others],
            gap=ribbons[place].width,
        )[::way]
    return lines


def _shared(
    *,
    ribbons: Sequence[Ribbon],
    cut: Mapping[Side, Sequence[int]],
    lines: Sequence[Line],
) -> dict[int, list[Stretch]]:
    """Find the dashes that a line shares before it turns off.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.
    cut : Mapping[Side, Sequence[int]]
        The ribbons that each dashed end that turns off leaves.
    lines : Sequence[Line]
        Points of each in mm, cut where they turn off.

    Returns
    -------
    dict[int, list[Stretch]]
        By ribbon, the stretches that carry the routes of others too.
    """
    shared: defaultdict[int, list[Stretch]] = defaultdict(list)
    for (place, side), others in cut.items():
        here, left = (place, side), others
        while left:
            start = Point(lines[here[0]][-here[1]])
            host = left[int(np.argmin([
                start.distance(LineString(lines[other])) for other in left
            ]))]
            line = LineString(lines[host])
            end = ribbons[host].tips.index(ribbons[place].tips[side])
            along = line.project(start)
            shared[host].append((
                along if end else 0,
                line.length if end else along,
                ribbons[place].routes,
            ))
            here = host, end
            left = cut.get(here, ())
    return shared


def _stops(
    *,
    ribbons: Sequence[Ribbon],
    walk: Sequence[Side],
    lines: Sequence[Line],
    shared: Mapping[int, Sequence[Stretch]],
) -> list[tuple[tuple[str, ...], float]]:
    """List where the routes of a run may change.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        Every ribbon.
    walk : Sequence[Side]
        Those of the run, with the end that each starts from.
    lines : Sequence[Line]
        Points of every ribbon in mm.
    shared : Mapping[int, Sequence[Stretch]]
        The stretches of each ribbon that carry the routes of others.

    Returns
    -------
    list[tuple[tuple[str, ...], float]]
        Routes of each piece, and how far along the run it ends in mm.
    """
    stops, done = [], 0.0
    for place, side in walk:
        size = float(distances_along(line=lines[place])[-1])
        marks = sorted({0.0, size, *(
            mark for *ends, _ in shared.get(place, ()) for mark in ends
        )})
        pieces = [
            (_routes_at(
                ribbon=ribbons[place],
                stretches=shared.get(place, ()),
                along=(one + two) / 2,
            ), size - one if side else two)
            for one, two in pairwise(marks)
        ][::-1 if side else 1]
        stops += [(routes, done + stop) for routes, stop in pieces]
        done += size
    return stops


def _routes_at(
    *, ribbon: Ribbon, stretches: Sequence[Stretch], along: float,
) -> tuple[str, ...]:
    """List the routes that a ribbon stands for at one place.

    Parameters
    ----------
    ribbon : Ribbon
        The ribbon.
    stretches : Sequence[Stretch]
        Its stretches that carry the routes of others.
    along : float
        How far along it the place is, in mm.

    Returns
    -------
    tuple[str, ...]
        The routes, sorted.
    """
    return tuple(sorted({*ribbon.routes}.union(*(
        routes for start, stop, routes in stretches if start < along < stop
    ))))


def _lapped(*, line: Line) -> Line:
    """Start a line a little earlier.

    Parameters
    ----------
    line : Line
        Its points in mm.

    Returns
    -------
    Line
        The points with one more in front.
    """
    way = line[0] - line[1]
    start = line[0] + LAP * way / max(np.hypot(*way), TINY)
    return np.vstack([start, line])


def _apart(*, line: Line, others: Sequence[Line], gap: float) -> Line:
    """Cut off the start of a line that lies on others.

    Parameters
    ----------
    line : Line
        Its points in mm.
    others : Sequence[Line]
        Points of the others.
    gap : float
        How far apart in mm they are from where the line starts, for
        ``AWAY`` at least.

    Returns
    -------
    Line
        The points left, or one point twice when it never gets away.
    """
    points = shapely.get_coordinates(LineString(line).segmentize(FINE))
    near = shapely.distance(
        shapely.points(points), shapely.MultiLineString(others),
    ) < gap
    along = distances_along(line=points)
    last = np.searchsorted(along, along + AWAY)
    count = np.r_[0, np.cumsum(near)]
    clear = count[last] == count[:-1]
    left = points[int(np.argmax(clear)):] if clear.any() else points[-1:]
    return left if len(left) > 1 else np.repeat(left, 2, axis=0)


def _run(
    *,
    ribbons: Sequence[Ribbon],
    walk: Sequence[Side],
    lines: Sequence[Line],
    stops: Sequence[tuple[tuple[str, ...], float]],
    joined: Sequence[Polygon],
) -> Run:
    """Make one line of the ribbons of a run.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        Every ribbon.
    walk : Sequence[Side]
        Those of the run, with the end that each starts from.
    lines : Sequence[Line]
        Points of every ribbon in mm.
    stops : Sequence[tuple[tuple[str, ...], float]]
        Routes of each piece, and how far along the run it ends in mm.
    joined : Sequence[Polygon]
        Shapes of the ribbons that it joins, in mm.

    Returns
    -------
    Run
        The run.
    """
    first = ribbons[walk[0][0]]
    spans = _spans(ribbons=ribbons, walk=walk, lines=lines)
    whole = np.vstack([
        lines[place][::-1] if side else lines[place] for place, side in walk
    ])
    if len(walk) > 1 and np.hypot(*(whole[0] - whole[-1])) < CLOSED:
        start = substring(LineString(whole), 0, LAP)
        whole = np.vstack([whole, shapely.get_coordinates(start)])
        stops = [*stops[:-1], (stops[-1][0], stops[-1][1] + LAP)]
    line = LineString(whole)
    others = shapely.union_all(joined)
    inked = line.buffer(first.width / 2, quad_segs=ROUND, cap_style='flat')
    return Run(
        kind=first.kind,
        width=first.width,
        parts=_parts(line=line, stops=stops, spans=spans, ends=(
            _is_end(ribbons=ribbons, side=walk[0]),
            _is_end(ribbons=ribbons, side=(walk[-1][0], 1 - walk[-1][1])),
        )),
        edge=line.buffer(
            first.width / 2 + EDGE, quad_segs=ROUND, cap_style='flat',
        ).difference(others).simplify(SMOOTH),
        specks=_specks(
            shape=None if first.kind in DASHED else inked.union(others),
        ),
    )


def _specks(*, shape: BaseGeometry | None) -> BaseGeometry:
    """Find the tiny holes in a shape.

    Parameters
    ----------
    shape : BaseGeometry | None
        The shape in mm, or None for no holes.

    Returns
    -------
    BaseGeometry
        The holes, a little larger so that they leave no seam.
    """
    holes = [
        Polygon(ring)
        for part in shapely.get_parts(shape)
        if isinstance(part, Polygon)
        for ring in part.interiors
    ]
    return shapely.union_all([
        hole.buffer(LAP / 2) for hole in holes if hole.area < SPECK
    ])


def _spans(
    *, ribbons: Sequence[Ribbon], walk: Sequence[Side], lines: Sequence[Line],
) -> list[Span]:
    """List the streets of a run.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        Every ribbon.
    walk : Sequence[Side]
        Those of the run, with the end that each starts from.
    lines : Sequence[Line]
        Points of every ribbon in mm.

    Returns
    -------
    list[Span]
        The streets in order, each once for each time that the run is on it.
    """
    spans: list[Span] = []
    done = 0.0
    for place, side in walk:
        size = float(distances_along(line=lines[place])[-1])
        tips = ribbons[place].tips
        for (end, _), start in (
            (tips[side], done), (tips[1 - side], done + size / 2),
        ):
            if not spans or spans[-1][0] != end[0]:
                spans.append((end[0], start))
        done += size
    return spans


def _is_end(*, ribbons: Sequence[Ribbon], side: Side) -> bool:
    """Decide if every route of a ribbon ends at one of its ends.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        Every ribbon.
    side : Side
        The end.

    Returns
    -------
    bool
        False when another ribbon goes on from there with one of the routes.
    """
    place, end = side
    tip, routes = ribbons[place].tips[end], set(ribbons[place].routes)
    return not any(
        tip in other.tips and routes & set(other.routes)
        for number, other in enumerate(ribbons)
        if number != place
    )


def _parts(
    *,
    line: LineString,
    stops: Sequence[tuple[tuple[str, ...], float]],
    spans: Sequence[Span],
    ends: tuple[bool, bool],
) -> tuple[Part, ...]:
    """Cut a run where its routes change.

    Parameters
    ----------
    line : LineString
        The run.
    stops : Sequence[tuple[tuple[str, ...], float]]
        Routes of each piece, and how far along the run it ends.
    spans : Sequence[Span]
        The streets of the run.
    ends : tuple[bool, bool]
        Whether the run really ends at its start and at its end.

    Returns
    -------
    tuple[Part, ...]
        The parts. Each but the first covers the end of the one before it.
    """
    parts: list[Part] = []
    start = 0.0
    for routes, group in groupby(stops, key=itemgetter(0)):
        *_, (_, stop) = group
        begin = max(start - LAP, 0)
        if stop > start:
            parts.append(Part(
                routes=routes,
                line=cast(LineString, substring(line, begin, stop).simplify(
                    SMOOTH, preserve_topology=False,
                )),
                offset=begin,
                streets=_within(spans=spans, begin=begin, stop=stop),
            ))
        start = stop
    if parts:
        parts[0] = parts[0]._replace(ends=(ends[0], False))
        parts[-1] = parts[-1]._replace(ends=(parts[-1].ends[0], ends[1]))
    return tuple(parts)


def _within(
    *, spans: Sequence[Span], begin: float, stop: float,
) -> tuple[Span, ...]:
    """List the streets of a stretch of a run.

    Parameters
    ----------
    spans : Sequence[Span]
        The streets of the run.
    begin, stop : float
        The stretch, in mm along the run.

    Returns
    -------
    tuple[Span, ...]
        Its streets, and how far along the stretch each starts.
    """
    before = [street for street, start in spans if start <= begin + LAP]
    return (
        (before[-1], 0.0),
        *(
            (street, start - begin)
            for street, start in spans
            if begin + LAP < start < stop
        ),
    )
