"""Junctions merged, folded away and moved apart, to make room for lines."""
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import Final, NamedTuple

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import LineString, Point

from cfm.corrections import BusBox
from cfm.draft import Line, moved_ends, smoothed
from cfm.network import Network, Street, StreetChain

BOX_REACH: Final[float] = 60  # metres from a point of a box to its node
BOX_STREET: Final[float] = 300  # metres; a longer street in a box cannot go
BOX_FADE: Final[float] = 140  # metres over which a street follows its box

TWO_WAY_LINK: Final[float] = 3.2  # mm; a shorter one at a two-way node folds
STUB: Final[float] = 2.4  # mm; a shorter dead end or thin link folds
THIN: Final[float] = 2.6  # mm; width of a thin bundle

CLEAR: Final[float] = 1.2  # mm of street between the junctions at its ends
HOPELESS: Final[float] = 0.45  # of the room a street wants; it shrinks below
HEADING_REACH: Final[float] = 60  # metres from a node, to find the heading
FARTHEST: Final[float] = 3  # mm on paper that a node moves, at most
ROUNDS: Final[int] = 300
PUSH: Final[float] = 0.25  # of the missing room, at each end in each round
PULL: Final[float] = 0.05  # of the way home, in each round

LINK_FADE: Final[float] = 80  # metres, where a link became a node
MOVE_FADE: Final[float] = 250  # metres, where a node moved
WHOLE: Final[float] = 400  # metres; a shorter street moves all along
NEAR: Final[float] = 1e-6  # metres; a shorter move has no direction

type Numbers = NDArray[np.int64]


@dataclass(frozen=True, kw_only=True)
class Ground:
    """What the lines of one view are laid on.

    Attributes
    ----------
    network : Network
        The junctions and streets.
    chains : tuple[StreetChain, ...]
        The streets that each piece of a run follows.
    boxes : Mapping[int, tuple[str, ...]]
        Lines of the label of each box, by its node.
    """

    network: Network
    chains: tuple[StreetChain, ...]
    boxes: Mapping[int, tuple[str, ...]]


class Room(NamedTuple):
    """The room of a street on paper.

    Attributes
    ----------
    have : float
        Its length in mm.
    want : float
        The length in mm that it wants.
    """

    have: float
    want: float


def merge_box(
    *, ground: Ground, box: BusBox, smooth: float,
) -> tuple[Ground, list[str]]:
    """Make the nodes of a box one, at their mean.

    Parameters
    ----------
    ground : Ground
        The ground.
    box : BusBox
        The box. Each of its points stands for the nearest node.
    smooth : float
        Distance that a street is smoothed over when it moves, in metres.

    Returns
    -------
    tuple[Ground, list[str]]
        The ground with the box, and one problem for each point that adds
        no node to it. When the box cannot be made, the ground stays
        as it was and the last problem says why.
    """
    nodes, problems = _box_nodes(ground=ground, box=box)
    inner = [
        number
        for number, street in ground.network.streets.items()
        if street.start in nodes and street.end in nodes
    ]
    fault = _box_fault(network=ground.network, nodes=nodes, inner=inner)
    if fault:
        return ground, [*problems, f'box "{box.name}": {fault}']
    merged = _merged(
        ground=ground,
        nodes=nodes,
        gone=inner,
        place=np.mean(
            [ground.network.nodes[node].coords[0] for node in nodes], axis=0,
        ),
        fade=BOX_FADE,
        smooth=smooth,
    )
    boxes = {**ground.boxes, min(nodes): box.label}
    return replace(merged, boxes=boxes), problems


def _box_nodes(
    *, ground: Ground, box: BusBox,
) -> tuple[list[int], list[str]]:
    """Find the nodes that a box takes in.

    Parameters
    ----------
    ground : Ground
        The ground.
    box : BusBox
        The box.

    Returns
    -------
    tuple[list[int], list[str]]
        The nodes, sorted, and one problem for each point that is far from
        any, at another box, or at the node of an earlier point.
    """
    nodes: set[int] = set()
    problems = []
    for point in box.points:
        place = f'{point.x:.0f}, {point.y:.0f}'
        gap, node = min(
            (
                (spot.distance(point), node)
                for node, spot in ground.network.nodes.items()
            ),
            default=(np.inf, 0),
        )
        if gap > BOX_REACH:
            problem = f'no junction within {BOX_REACH:g} m of {place}'
        elif node in ground.boxes:
            problem = f'the junction at {place} is in another box'
        elif node in nodes:
            problem = (
                f'the point {place} is at the same junction as another of '
                'its points'
            )
        else:
            nodes.add(node)
            continue
        problems.append(f'box "{box.name}": {problem}')
    return sorted(nodes), problems


def _box_fault(
    *, network: Network, nodes: Collection[int], inner: Collection[int],
) -> str | None:
    """Find out why some nodes cannot be one box.

    Parameters
    ----------
    network : Network
        The network.
    nodes : Collection[int]
        The nodes.
    inner : Collection[int]
        The streets between them.

    Returns
    -------
    str | None
        The reason, or None when they can.
    """
    if len(nodes) < 2:
        return 'not made, its points are at fewer than two junctions'
    for number in inner:
        line = network.streets[number].line
        if line.length >= BOX_STREET:
            middle = line.interpolate(0.5, normalized=True)
            return (
                f'not made, the street inside it at {middle.x:.0f}, '
                f'{middle.y:.0f} is {line.length:.0f} m long'
            )
    return None


def fold_stubs(
    *,
    ground: Ground,
    widths: Mapping[int, float],
    scale: int,
    smooth: float,
) -> Ground:
    """Fold away the links and dead ends that are too short to draw.

    Parameters
    ----------
    ground : Ground
        The ground.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.
    scale : int
        Ground distance over paper distance.
    smooth : float
        Distance that a street is smoothed over when it moves, in metres.

    Returns
    -------
    Ground
        The ground without them. What was at the end with fewer streets is
        now at the other end.
    """
    while (
        stub := _shortest_stub(ground=ground, widths=widths, scale=scale)
    ) is not None:
        street = ground.network.streets[stub]
        degrees = _degrees(network=ground.network)
        kept = max(street.start, street.end, key=degrees.__getitem__)
        ground = _merged(
            ground=ground,
            nodes=(street.start, street.end),
            gone=[stub],
            place=np.array(ground.network.nodes[kept].coords[0]),
            fade=LINK_FADE,
            smooth=smooth,
        )
    return ground


def _shortest_stub(
    *, ground: Ground, widths: Mapping[int, float], scale: int,
) -> int | None:
    """Find the next street to fold away.

    Parameters
    ----------
    ground : Ground
        The ground.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    int | None
        The shortest street that is too short, or None.
    """
    degrees = _degrees(network=ground.network)
    found = []
    for number in _links(ground=ground):
        street = ground.network.streets[number]
        fewest, most = sorted((degrees[street.start], degrees[street.end]))
        thin = fewest == 1 or widths.get(number, 0) < THIN
        limit = max(
            TWO_WAY_LINK if fewest == 2 else 0, STUB if thin else 0,
        )
        length = street.line.length * 1000 / scale
        if most > 1 and length < limit:
            found.append((length, number))
    return min(found)[1] if found else None


def make_room(
    *,
    ground: Ground,
    widths: Mapping[int, float],
    scale: int,
    smooth: float,
) -> Ground:
    """Move junctions apart where wide bundles meet.

    Parameters
    ----------
    ground : Ground
        The ground.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm. One without a width has
        no lines and needs no room.
    scale : int
        Ground distance over paper distance.
    smooth : float
        Distance that a street is smoothed over when it moves, in metres.

    Returns
    -------
    Ground
        The ground, where a street with far too little room is a node at
        its middle. Boxes are where they were.
    """
    while (
        link := _tightest_link(ground=ground, widths=widths, scale=scale)
    ) is not None:
        street = ground.network.streets[link]
        middle = street.line.interpolate(0.5, normalized=True)
        ground = _merged(
            ground=ground,
            nodes=(street.start, street.end),
            gone=[link],
            place=np.array(middle.coords[0]),
            fade=LINK_FADE,
            smooth=smooth,
        )
    nodes = _pushed(ground=ground, widths=widths, scale=scale)
    streets = {
        number: _brought(
            street=street,
            nodes=nodes,
            fade=np.inf if street.line.length < WHOLE else MOVE_FADE,
            smooth=smooth,
        )
        for number, street in ground.network.streets.items()
    }
    return replace(ground, network=Network(nodes=nodes, streets=streets))


def _tightest_link(
    *, ground: Ground, widths: Mapping[int, float], scale: int,
) -> int | None:
    """Find the next street to shrink to a node.

    Parameters
    ----------
    ground : Ground
        The ground.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    int | None
        The street with the smallest part of the room it wants, or None
        when each has enough to stay. A dead end stays.
    """
    degrees = _degrees(network=ground.network)
    rooms = _rooms(network=ground.network, widths=widths, scale=scale)
    shares = [
        (rooms[number].have / rooms[number].want, number)
        for number in _links(ground=ground)
        if number in rooms and min(
            degrees[ground.network.streets[number].start],
            degrees[ground.network.streets[number].end],
        ) > 1
    ]
    share, link = min(shares, default=(np.inf, 0))
    return link if share < HOPELESS else None


def _degrees(*, network: Network) -> Counter[int]:
    """Count the streets at each node.

    Parameters
    ----------
    network : Network
        The network.

    Returns
    -------
    Counter[int]
        The counts by node.
    """
    return Counter(
        node
        for street in network.streets.values()
        for node in (street.start, street.end)
    )


def _links(*, ground: Ground) -> list[int]:
    """List the streets that can become a node.

    Parameters
    ----------
    ground : Ground
        The ground.

    Returns
    -------
    list[int]
        The streets that are the only one between their nodes and have no
        box at either end.
    """
    pairs = {
        number: frozenset((street.start, street.end))
        for number, street in ground.network.streets.items()
    }
    counts = Counter(pairs.values())
    return [
        number
        for number, pair in pairs.items()
        if counts[pair] == 1 and pair.isdisjoint(ground.boxes)
    ]


def _rooms(
    *, network: Network, widths: Mapping[int, float], scale: int,
) -> dict[int, Room]:
    """Measure the room that each street has and wants.

    Parameters
    ----------
    network : Network
        The network.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    dict[int, Room]
        The room of each street that has a width.
    """
    headings = street_headings(network=network, reach=HEADING_REACH)
    return {
        number: Room(
            have=street.line.length * 1000 / scale,
            want=CLEAR + sum(
                _cut(headings=headings[node], street=number, widths=widths)
                for node in (street.start, street.end)
            ),
        )
        for number, street in network.streets.items()
        if widths.get(number, 0) > 0
    }


def street_headings(
    *, network: Network, reach: float,
) -> dict[int, dict[int, Line]]:
    """Find which way each street leaves its nodes.

    Parameters
    ----------
    network : Network
        The network.
    reach : float
        Metres from the node to the point that gives the way, or half the
        street when that is less.

    Returns
    -------
    dict[int, dict[int, Line]]
        A move of length 1 by node and street.
    """
    headings: defaultdict[int, dict[int, Line]] = defaultdict(dict)
    for number, street in network.streets.items():
        length = street.line.length
        near = min(reach, length / 2)
        for node, along in (
            (street.start, near), (street.end, length - near),
        ):
            spot = street.line.interpolate(along)
            place = network.nodes[node]
            move = np.array([spot.x - place.x, spot.y - place.y])
            headings[node][number] = move / max(np.hypot(*move), NEAR)
    return headings


def _cut(
    *,
    headings: Mapping[int, Line],
    street: int,
    widths: Mapping[int, float],
) -> float:
    """Measure how much of a street the other bundles at a node cover.

    Parameters
    ----------
    headings : Mapping[int, Line]
        Which way each street leaves the node.
    street : int
        The street.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.

    Returns
    -------
    float
        The most that one of them covers, in mm.
    """
    ahead = headings[street]
    return max(
        (
            widths.get(number, 0) / 2 * (
                1.0
                if ahead @ heading > 0
                else abs(ahead[0] * heading[1] - ahead[1] * heading[0])
            )
            for number, heading in headings.items()
            if number != street
        ),
        default=0,
    )


def _pushed(
    *, ground: Ground, widths: Mapping[int, float], scale: int,
) -> dict[int, Point]:
    """Push nodes apart until their streets have room.

    Parameters
    ----------
    ground : Ground
        The ground.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    dict[int, Point]
        Position of each node.
    """
    network = ground.network
    rooms = _rooms(network=network, widths=widths, scale=scale)
    rows = {node: row for row, node in enumerate(network.nodes)}
    ends = np.array(
        [
            (rows[street.start], rows[street.end])
            for street in map(network.streets.__getitem__, rooms)
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    places = _sprung(
        home=shapely.get_coordinates(list(network.nodes.values())),
        ends=ends,
        apart=np.array([
            network.nodes[network.streets[number].start].distance(
                network.nodes[network.streets[number].end],
            ) + (room.want - room.have) * scale / 1000
            for number, room in rooms.items()
        ]),
        fixed=[rows[node] for node in ground.boxes],
        farthest=FARTHEST * scale / 1000,
    )
    return dict(zip(network.nodes, map(Point, places), strict=True))


def _sprung(
    *,
    home: Line,
    ends: Numbers,
    apart: NDArray[np.float64],
    fixed: Collection[int],
    farthest: float,
) -> Line:
    """Let short streets push their ends apart, and each end pull home.

    Parameters
    ----------
    home : Line
        Where each node belongs.
    ends : Numbers
        Rows of the two nodes of each street.
    apart : NDArray[np.float64]
        Metres between the two nodes of each street that give it room.
    fixed : Collection[int]
        Rows of the nodes that do not move.
    farthest : float
        Metres that a node moves at most.

    Returns
    -------
    Line
        Where each node ends up.
    """
    start, end = ends.T
    places = home.copy()
    for _ in range(ROUNDS):
        moves = places[end] - places[start]
        now = np.hypot(*moves.T)
        shares = PUSH * (apart - now).clip(min=0) / np.maximum(now, NEAR)
        pushes = moves * shares[:, None]
        np.add.at(places, end, pushes)
        np.subtract.at(places, start, pushes)
        places[list(fixed)] = home[list(fixed)]
        away = places - home
        far = np.hypot(*away.T)
        shares = np.where(
            far > farthest, farthest / np.maximum(far, NEAR), 1 - PULL,
        )
        places = home + away * shares[:, None]
    return places


def _merged(
    *,
    ground: Ground,
    nodes: Collection[int],
    gone: Collection[int],
    place: Line,
    fade: float,
    smooth: float,
) -> Ground:
    """Make several nodes one, and bring their streets to it.

    Parameters
    ----------
    ground : Ground
        The ground.
    nodes : Collection[int]
        The nodes. The smallest stays.
    gone : Collection[int]
        Every street between them. A chain left with no street goes too.
    place : Line
        Where the one node goes.
    fade : float
        Metres over which a street follows its end.
    smooth : float
        Distance that a street is smoothed over when it moves, in metres.

    Returns
    -------
    Ground
        The ground with one node.
    """
    kept = min(nodes)
    places = {
        node: point
        for node, point in ground.network.nodes.items()
        if node not in nodes
    } | {kept: Point(place)}
    streets = {
        number: _brought(
            street=replace(
                street,
                start=kept if street.start in nodes else street.start,
                end=kept if street.end in nodes else street.end,
            ),
            nodes=places,
            fade=fade,
            smooth=smooth,
        )
        for number, street in ground.network.streets.items()
        if number not in gone
    }
    return replace(
        ground,
        network=Network(nodes=places, streets=streets),
        chains=_without(chains=ground.chains, gone=gone),
    )


def _brought(
    *,
    street: Street,
    nodes: Mapping[int, Point],
    fade: float,
    smooth: float,
) -> Street:
    """Bring the ends of a street to its nodes.

    Parameters
    ----------
    street : Street
        The street.
    nodes : Mapping[int, Point]
        Position of each node.
    fade : float
        Metres over which the street follows its ends.
    smooth : float
        Distance that it is smoothed over, in metres.

    Returns
    -------
    Street
        The street, the same one when its ends are there already.
    """
    line = shapely.get_coordinates(street.line)
    start, end = (
        np.array(nodes[node].coords[0]) for node in (street.start, street.end)
    )
    if np.array_equal(line[[0, -1]], [start, end]):
        return street
    moved = moved_ends(line=line, start=start, end=end, fade=fade)
    return replace(
        street, line=LineString(smoothed(line=moved, smooth=smooth)),
    )


def _without(
    *, chains: Collection[StreetChain], gone: Collection[int],
) -> tuple[StreetChain, ...]:
    """Take streets out of chains.

    Parameters
    ----------
    chains : Collection[StreetChain]
        The chains.
    gone : Collection[int]
        The streets.

    Returns
    -------
    tuple[StreetChain, ...]
        The chains that still have a visit.
    """
    left = (
        replace(chain, visits=tuple(
            visit for visit in chain.visits if visit.street not in gone
        ))
        for chain in chains
    )
    return tuple(chain for chain in left if chain.visits)
