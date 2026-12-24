"""Paths of buses, matched to the streets of the network."""
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final, NamedTuple

import networkx as nx
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import Point, STRtree

from cfm.network import Network, Piece, StreetChain, Visit

STEP: Final[float] = 15  # metres between samples of a path
FARTHEST: Final[float] = 100  # metres from a path to its nearest street
REACH: Final[float] = 45  # metres from a sample to its streets
EXTRA_REACH: Final[float] = 30  # metres beyond the nearest street
HOP: Final[float] = 700  # metres between two streets of a path, at most
PART: Final[float] = 0.5  # of a street; less than this is no visit

SPREAD: Final[float] = 12  # metres; standard deviation from the street
HEADING_COST: Final[float] = 2.5  # at a right angle to the street
HEADING_REACH: Final[float] = 8  # metres each way, to find the heading
SLACK: Final[float] = 25  # metres that a path may slip back on a street
MOVE_SCALE: Final[float] = 10  # metres of difference that cost 1
TURN_SCALE: Final[float] = 40  # metres of difference that cost 1, in a turn
TURN_COST: Final[float] = 8
NODE_COST: Final[float] = 0.3
HOP_COST: Final[float] = 1
REPEAT_COST: Final[float] = 3

type Metres = NDArray[np.float64]
type Numbers = NDArray[np.int64]


@dataclass(frozen=True, kw_only=True)
class Ways:
    """Every street, in both directions.

    The way ``2 * n`` goes forward along the street in place ``n``, and
    ``2 * n + 1`` goes back. Nodes are numbered by their place too.

    Attributes
    ----------
    streets : Numbers
        Number of the street in each place.
    starts : Numbers
        Node where each way starts.
    ends : Numbers
        Node where each way ends.
    lengths : Metres
        Length of each way.
    tree : STRtree
        Lines of the streets.
    graph : nx.Graph
        The nodes, joined by the shortest street between each two. An edge
        has the ``place`` of the street and its ``length``.
    hops : Metres
        Shortest way from each node to each other. Infinite when it is
        longer than ``HOP``.
    """

    streets: Numbers
    starts: Numbers
    ends: Numbers
    lengths: Metres
    tree: STRtree
    graph: nx.Graph
    hops: Metres


class Layer(NamedTuple):
    """The ways that one sample of a path may be on.

    Attributes
    ----------
    ways : Numbers
        The ways.
    along : Metres
        Metres from the start of each way to the sample.
    cost : Metres
        How badly the sample fits each way.
    """

    ways: Numbers
    along: Metres
    cost: Metres


class Pass(NamedTuple):
    """One stretch of a path along a way.

    Attributes
    ----------
    way : int
        The way.
    near : float
        Metres along the way where the stretch starts.
    far : float
        Metres along the way that the stretch reaches.
    first : float
        Metres along the path of its first sample.
    last : float
        Metres along the path of its last sample.
    """

    way: int
    near: float
    far: float
    first: float
    last: float


def match_pieces(
    *, network: Network, pieces: Sequence[Piece],
) -> tuple[list[StreetChain], list[str]]:
    """Find the streets that each piece of a run follows.

    Parameters
    ----------
    network : Network
        The network.
    pieces : Sequence[Piece]
        The pieces.

    Returns
    -------
    tuple[list[StreetChain], list[str]]
        The chains, in the order of the pieces, and one problem for each
        piece that has none. Each visit of a chain starts at the node where
        the one before it ended.
    """
    ways = _ways(network=network)
    chains, problems = [], []
    for piece in pieces:
        passes = _match(ways=ways, piece=piece)
        if isinstance(passes, str):
            problems.append(
                f'pattern {piece.pattern_id}, run {piece.run}, '
                f'piece {piece.piece}: {passes}',
            )
        else:
            chains.append(StreetChain(
                pattern_id=piece.pattern_id,
                run=piece.run,
                piece=piece.piece,
                visits=_visits(ways=ways, passes=passes, begin=piece.begin),
            ))
    return chains, problems


def turn_backs(
    *, network: Network, chains: Sequence[StreetChain],
) -> list[tuple[str, Point]]:
    """Find where chains turn back along the street they came by.

    Parameters
    ----------
    network : Network
        The network.
    chains : Sequence[StreetChain]
        The chains.

    Returns
    -------
    list[tuple[str, Point]]
        Pattern id and place of each turn, in order of travel.
    """
    found = []
    for chain in chains:
        for before, after in pairwise(chain.visits):
            if before.street == after.street:
                street = network.streets[before.street]
                node = street.end if before.forward else street.start
                found.append((chain.pattern_id, network.nodes[node]))
    return found


def _ways(*, network: Network) -> Ways:
    """Prepare a network for matching.

    Parameters
    ----------
    network : Network
        The network.

    Returns
    -------
    Ways
        Its streets in both directions.
    """
    places = {node: place for place, node in enumerate(sorted(network.nodes))}
    numbers = sorted(network.streets)
    streets = [network.streets[number] for number in numbers]
    ends = np.array(
        [(places[street.start], places[street.end]) for street in streets],
        dtype=np.int64,
    ).reshape(-1, 2)
    lengths = np.array([street.line.length for street in streets])
    graph = _shortest_streets(count=len(places), ends=ends, lengths=lengths)
    hops = np.full((len(places), len(places)), np.inf)
    for start, reached in nx.all_pairs_dijkstra_path_length(
        graph, cutoff=HOP, weight='length',
    ):
        hops[start, list(reached)] = list(reached.values())
    return Ways(
        streets=np.array(numbers, dtype=np.int64),
        starts=ends.ravel(),
        ends=ends[:, ::-1].ravel(),
        lengths=np.repeat(lengths, 2),
        tree=STRtree([street.line for street in streets]),
        graph=graph,
        hops=hops,
    )


def _shortest_streets(
    *, count: int, ends: Numbers, lengths: Metres,
) -> nx.Graph:
    """Join nodes by the shortest street between each two.

    Parameters
    ----------
    count : int
        How many nodes there are.
    ends : Numbers
        One row per street, with the nodes at its start and end.
    lengths : Metres
        Length of each street.

    Returns
    -------
    nx.Graph
        The graph.
    """
    graph: nx.Graph = nx.Graph()
    graph.add_nodes_from(range(count))
    for place in np.argsort(-lengths, kind='stable').tolist():
        graph.add_edge(
            *ends[place].tolist(), place=place, length=float(lengths[place]),
        )
    return graph


def _match(*, ways: Ways, piece: Piece) -> list[Pass] | str:
    """Find the ways that a piece follows.

    Parameters
    ----------
    ways : Ways
        The streets.
    piece : Piece
        The piece.

    Returns
    -------
    list[Pass] | str
        The stretches in order of travel, or what is wrong.
    """
    count = max(int(piece.line.length / STEP), 1)
    metres = np.linspace(0, piece.line.length, count + 1)
    samples = shapely.line_interpolate_point(piece.line, metres)
    _, gaps = ways.tree.query_nearest(
        samples, return_distance=True, all_matches=False,
    )
    if not (gaps <= FARTHEST).any():
        return f'no street within {FARTHEST:.0f} m'
    layers = _layers(ways=ways, samples=samples, gaps=gaps)
    best = _best(ways=ways, layers=layers, step=piece.line.length / count)
    if best is None:
        return f'its streets are not joined within {HOP:.0f} m'
    passes = _passes(layers=layers, best=best, metres=metres)
    joined = _joined(ways=ways, passes=passes)
    return _trimmed(ways=ways, passes=_unbrushed(ways=ways, passes=joined))


def _layers(
    *, ways: Ways, samples: NDArray[np.object_], gaps: Metres,
) -> list[Layer]:
    """List the ways that each sample of a path may be on.

    Parameters
    ----------
    ways : Ways
        The streets.
    samples : NDArray[np.object_]
        Points of the path, evenly spaced.
    gaps : Metres
        From each sample to the nearest street.

    Returns
    -------
    list[Layer]
        One layer per sample.
    """
    rows, places = ways.tree.query(
        samples,
        predicate='dwithin',
        distance=np.maximum(REACH, gaps + EXTRA_REACH),
    )
    order = np.lexsort((places, rows))
    rows, places = rows[order], places[order]
    lines, points = ways.tree.geometries[places], samples[rows]
    along = shapely.line_locate_point(lines, points)
    headings = np.gradient(shapely.get_coordinates(samples), axis=0)
    cosines = _cosines(
        first=_moves_along(lines=lines, along=along), second=headings[rows],
    )
    off = (shapely.distance(lines, points) / SPREAD) ** 2 / 2
    columns = (
        np.c_[2 * places, 2 * places + 1],
        np.c_[along, ways.lengths[2 * places] - along],
        off[:, None] + HEADING_COST * (1 - np.c_[cosines, -cosines]),
    )
    cuts = np.flatnonzero(np.diff(rows)) + 1
    return [
        Layer(*(part.ravel() for part in parts))
        for parts in zip(
            *(np.split(column, cuts) for column in columns), strict=True,
        )
    ]


def _moves_along(
    *, lines: NDArray[np.object_], along: Metres,
) -> Metres:
    """Find which way lines run at a place.

    Parameters
    ----------
    lines : NDArray[np.object_]
        The lines.
    along : Metres
        Metres from the start of each line to the place.

    Returns
    -------
    Metres
        One row per line, from just before the place to just after it.
    """
    behind = shapely.line_interpolate_point(
        lines, (along - HEADING_REACH).clip(min=0),
    )
    ahead = shapely.line_interpolate_point(lines, along + HEADING_REACH)
    return shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)


def _cosines(*, first: Metres, second: Metres) -> Metres:
    """Compare the headings of moves.

    Parameters
    ----------
    first : Metres
        One row per move.
    second : Metres
        As many moves, to compare with.

    Returns
    -------
    Metres
        Cosine of the angle between the two. 0 when one has no length.
    """
    lengths = np.hypot(*first.T) * np.hypot(*second.T)
    products = (first * second).sum(axis=1)
    return products / np.where(lengths > 0, lengths, 1)


def _best(
    *, ways: Ways, layers: Sequence[Layer], step: float,
) -> list[int] | None:
    """Choose the way of every sample, for the lowest cost in all.

    Parameters
    ----------
    ways : Ways
        The streets.
    layers : Sequence[Layer]
        The ways to choose from.
    step : float
        Metres between samples.

    Returns
    -------
    list[int] | None
        Place of the choice in each layer. None when no streets join up
        all the way.
    """
    total = layers[0].cost
    origins = []
    for before, after in pairwise(layers):
        totals = total[:, None] + _move_costs(
            ways=ways, before=before, after=after, step=step,
        )
        origins.append(totals.argmin(axis=0))
        total = totals.min(axis=0) + after.cost
    if not np.isfinite(total).any():
        return None
    chosen = [int(total.argmin())]
    for origin in reversed(origins):
        chosen.append(int(origin[chosen[-1]]))
    return chosen[::-1]


def _move_costs(
    *, ways: Ways, before: Layer, after: Layer, step: float,
) -> Metres:
    """Price each move from one sample to the next.

    Parameters
    ----------
    ways : Ways
        The streets.
    before : Layer
        The ways of one sample.
    after : Layer
        The ways of the next.
    step : float
        Metres between the two.

    Returns
    -------
    Metres
        One row per way before and one column per way after. Infinite when
        the two are not joined.
    """
    start, end = before.ways[:, None], after.ways
    left = (ways.lengths[before.ways] - before.along)[:, None]
    moved = after.along - before.along[:, None]
    hops = ways.hops[ways.ends[start], ways.starts[end]]
    through = (
        np.abs(left + hops + after.along - step) / MOVE_SCALE
        + np.where(hops == 0, NODE_COST, HOP_COST)
        + np.where(start == end, REPEAT_COST, 0)
    )
    onward = np.abs(moved - step) / MOVE_SCALE
    turned = TURN_COST + np.abs(left - after.along) / TURN_SCALE
    costs = np.where(
        (start == end) & (moved >= -SLACK), onward, through,
    )
    return np.where(start ^ 1 == end, turned, costs)


def _passes(
    *, layers: Sequence[Layer], best: Sequence[int], metres: Metres,
) -> list[Pass]:
    """Group the samples that follow one way.

    Parameters
    ----------
    layers : Sequence[Layer]
        The ways of each sample.
    best : Sequence[int]
        Place of the choice in each layer.
    metres : Metres
        Metres along the path of each sample.

    Returns
    -------
    list[Pass]
        The stretches in order of travel.
    """
    chosen = list(zip(layers, best, strict=True))
    ways = np.array([layer.ways[place] for layer, place in chosen])
    along = np.array([layer.along[place] for layer, place in chosen])
    leaves = (np.diff(ways) != 0) | (np.diff(along) < -SLACK)
    return [
        Pass(
            way=int(ways[part[0]]),
            near=float(along[part[0]]),
            far=float(along[part].max()),
            first=float(metres[part[0]]),
            last=float(metres[part[-1]]),
        )
        for part in np.split(
            np.arange(ways.size), np.flatnonzero(leaves) + 1,
        )
    ]


def _joined(*, ways: Ways, passes: Sequence[Pass]) -> list[Pass]:
    """Fill in the ways between stretches that do not meet.

    Parameters
    ----------
    ways : Ways
        The streets.
    passes : Sequence[Pass]
        The stretches.

    Returns
    -------
    list[Pass]
        The stretches, each starting at the node where the last one ended.
        One that turns back inside a street keeps its own reach.
    """
    joined = [passes[0]]
    for after in passes[1:]:
        before = joined[-1]
        if after.way == before.way ^ 1:
            joined.append(after)
            continue
        between = _shortest_way(
            ways=ways,
            start=int(ways.ends[before.way]),
            end=int(ways.starts[after.way]),
        )
        spots = np.linspace(before.last, after.first, len(between) + 2)
        if before.way ^ 1 not in between[:1]:
            joined[-1] = before._replace(far=float(ways.lengths[before.way]))
        joined += [
            Pass(
                way=way,
                near=0,
                far=float(ways.lengths[way]),
                first=spot,
                last=spot,
            )
            for way, spot in zip(between, spots[1:-1].tolist(), strict=True)
        ]
        joined.append(after._replace(near=0))
    return joined


def _shortest_way(*, ways: Ways, start: int, end: int) -> list[int]:
    """Find the shortest way between two nodes.

    Parameters
    ----------
    ways : Ways
        The streets.
    start : int
        Node to leave from.
    end : int
        Node to reach.

    Returns
    -------
    list[int]
        The ways to follow. Empty when the nodes are the same.
    """
    nodes = nx.dijkstra_path(ways.graph, start, end, weight='length')
    forward = [
        (2 * ways.graph.edges[link]['place'], link[0])
        for link in pairwise(nodes)
    ]
    return [
        way if ways.starts[way] == node else way + 1 for way, node in forward
    ]


def _is_slight(*, ways: Ways, stretch: Pass) -> bool:
    """Decide if a stretch covers too little of its street.

    Parameters
    ----------
    ways : Ways
        The streets.
    stretch : Pass
        The stretch.

    Returns
    -------
    bool
        True when it does.
    """
    covered = stretch.far - stretch.near
    return bool(covered < PART * ways.lengths[stretch.way])


def _unbrushed(*, ways: Ways, passes: Sequence[Pass]) -> list[Pass]:
    """Leave out short trips into a street and back.

    Parameters
    ----------
    ways : Ways
        The streets.
    passes : Sequence[Pass]
        The stretches, joined up.

    Returns
    -------
    list[Pass]
        The stretches that stay. A path that slips back and goes on again
        is one stretch. A trip that the path starts or ends with stays.
    """
    kept = list(passes)
    while brushes := [
        place
        for place in range(1, len(kept) - 1)
        if kept[place].way ^ 1 == kept[place + 1].way
        and _is_slight(ways=ways, stretch=kept[place])
        and (
            place + 2 < len(kept)
            or kept[place - 1].way == kept[place + 1].way
        )
    ]:
        place = brushes[0]
        before, into, out, *after = kept[place - 1:place + 3]
        if before.way == out.way:
            before = before._replace(
                far=max(before.far, out.far), last=out.last,
            )
        elif into.way == after[0].way:
            after = [after[0]._replace(near=into.near, first=into.first)]
        kept[place - 1:place + 3] = before, *after
    return kept


def _trimmed(*, ways: Ways, passes: Sequence[Pass]) -> list[Pass]:
    """Leave out streets at the ends that are hardly covered.

    Parameters
    ----------
    ways : Ways
        The streets.
    passes : Sequence[Pass]
        The stretches, joined up.

    Returns
    -------
    list[Pass]
        The stretches that stay, at least one. When all of them are of no
        length along the path, the longest stretch stays instead. One that
        stays alone reaches from the first sample of the path to its last.
    """
    kept = list(passes)
    for end in (0, -1):
        while len(kept) > 1 and _is_slight(ways=ways, stretch=kept[end]):
            del kept[end]
    longest = max(passes, key=_covered)
    if _covered(longest) and not any(map(_covered, kept)):
        kept = [longest]
    if len(kept) > 1:
        return kept
    return [kept[0]._replace(first=passes[0].first, last=passes[-1].last)]


def _covered(stretch: Pass) -> float:
    """Return how much of the path a stretch covers.

    Parameters
    ----------
    stretch : Pass
        The stretch.

    Returns
    -------
    float
        Metres from its first sample to its last, 0 for a way that was
        filled in.
    """
    return stretch.last - stretch.first


def _visits(
    *, ways: Ways, passes: Sequence[Pass], begin: float,
) -> tuple[Visit, ...]:
    """Turn stretches into visits that follow on from each other.

    Parameters
    ----------
    ways : Ways
        The streets.
    passes : Sequence[Pass]
        The stretches.
    begin : float
        Metres along the run where the path starts.

    Returns
    -------
    tuple[Visit, ...]
        The visits. Two in a row meet halfway between their samples.
    """
    metres = [
        begin + passes[0].first,
        *(
            begin + (before.last + after.first) / 2
            for before, after in pairwise(passes)
        ),
        begin + passes[-1].last,
    ]
    return tuple(
        Visit(
            street=int(ways.streets[stretch.way // 2]),
            forward=stretch.way % 2 == 0,
            begin=start,
            end=end,
        )
        for stretch, (start, end) in zip(
            passes, pairwise(metres), strict=True,
        )
    )
