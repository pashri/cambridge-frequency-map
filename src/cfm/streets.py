"""The streets that buses can use, as a graph."""
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import geopandas as gpd
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import Point, STRtree

from cfm.osm import GRID
from cfm.settings import Box, StreetSettings

type Step = tuple[int, bool]  # row of the edge, along its own direction

MAIN_KINDS: Final[frozenset[str]] = frozenset(
    {'motorway', 'trunk', 'primary', 'secondary', 'tertiary'},
)
BUS_KINDS: Final[frozenset[str]] = frozenset({'busway', 'bus_guideway'})
KINDS: Final[frozenset[str]] = MAIN_KINDS | BUS_KINDS | {
    'unclassified', 'residential', 'road', 'living_street', 'service',
    'pedestrian',
}
OPEN_VALUES: Final[frozenset[str]] = frozenset(
    {'yes', 'designated', 'permissive', 'destination', 'official'},
)
PRIVATE_VALUES: Final[frozenset[str]] = frozenset({
    'private', 'permit', 'customers', 'delivery', 'emergency',
    'agricultural', 'unknown',
})
CIRCLES: Final[frozenset[str]] = frozenset({'roundabout', 'circular'})
STREET_COLUMNS: Final[list[str]] = [
    'edge_id', 'way_id', 'start', 'end', 'kind', 'name', 'forward',
    'backward', 'factor', 'geometry',
]


@dataclass(frozen=True, kw_only=True, eq=False)
class Graph:
    """Street edges and how they join.

    Attributes
    ----------
    edges : gpd.GeoDataFrame
        The table of `build_streets`. A row number names an edge.
    lengths : NDArray[np.float64]
        Length of each edge in metres.
    ends : NDArray[np.int64]
        Start and end node of each edge, one row per edge.
    tree : STRtree
        Finds edges by place. It gives row numbers.
    outgoing : dict[int, list[Step]]
        Steps a bus can take from each node.
    gateways : dict[int, Point]
        Nodes outside the area that are on a main road.
    area : Box
        Ground that routes are fitted in, in metres.
    """

    edges: gpd.GeoDataFrame
    lengths: NDArray[np.float64]
    ends: NDArray[np.int64]
    tree: STRtree
    outgoing: dict[int, list[Step]]
    gateways: dict[int, Point]
    area: Box

    def head(self, *, step: Step) -> int:
        """Return the node that a step arrives at.

        Parameters
        ----------
        step : Step
            The step.

        Returns
        -------
        int
            Id of the node.
        """
        row, forward = step
        return int(self.ends[row, int(forward)])

    def costs(
        self, *, settings: StreetSettings, coach: bool, guideway: bool,
    ) -> NDArray[np.float64]:
        """Return what each edge costs to travel along.

        Parameters
        ----------
        settings : StreetSettings
            Cost factors.
        coach : bool
            Whether the route is a coach.
        guideway : bool
            Whether the route uses the guideway.

        Returns
        -------
        NDArray[np.float64]
            Cost per metre, by row of the edge.
        """
        kinds = self.edges['kind'].map(_parent)
        costs = self.edges['factor'] * kinds.map(settings.factors)
        if coach:
            costs *= kinds.map(settings.coach_factors).fillna(1)
        if not guideway:
            costs[kinds == 'bus_guideway'] *= settings.guideway_detour
        return costs.to_numpy(dtype=np.float64)


def bus_access(*, tags: Mapping[str, str], private: float) -> float | None:
    """Decide if a bus can use a way.

    Parameters
    ----------
    tags : Mapping[str, str]
        OpenStreetMap tags of the way.
    private : float
        Cost factor on private roads.

    Returns
    -------
    float | None
        Cost factor of the way, or None when it is closed to buses.
    """
    kind = _parent(tags.get('highway', ''))
    if kind not in KINDS:
        return None
    permit = _first(tags=tags, keys=('bus', 'psv'))
    if permit is not None:
        return 1.0 if permit in OPEN_VALUES else None
    if kind in BUS_KINDS:
        return 1.0
    access = _first(tags=tags, keys=('motor_vehicle', 'vehicle', 'access'))
    if kind == 'pedestrian' or access == 'no':
        return None
    return private if access in PRIVATE_VALUES else 1.0


def directions(*, tags: Mapping[str, str]) -> tuple[bool, bool]:
    """Decide which ways a bus can travel along a street.

    Parameters
    ----------
    tags : Mapping[str, str]
        OpenStreetMap tags of the way.

    Returns
    -------
    tuple[bool, bool]
        Whether it can go along the way, and against it.
    """
    match _first(tags=tags, keys=('oneway:bus', 'oneway:psv', 'oneway')):
        case 'yes':
            return True, False
        case '-1':
            return False, True
        case None:
            one_way = (
                tags.get('junction') in CIRCLES
                or tags.get('highway') == 'motorway'
            )
            return True, not one_way
        case _:
            return True, True


def build_streets(
    *, lines: gpd.GeoDataFrame, settings: StreetSettings,
) -> gpd.GeoDataFrame:
    """Cut the ways that buses can use into edges between junctions.

    Parameters
    ----------
    lines : gpd.GeoDataFrame
        Lines of an extract, with their tags and nodes. The outlines of
        areas are left out.
    settings : StreetSettings
        Holds the cost factor of private roads.

    Returns
    -------
    gpd.GeoDataFrame
        One row per edge with the columns of `STREET_COLUMNS`, by way and
        then along it. ``kind`` is the ``highway`` tag, ``forward`` and
        ``backward`` say which ways a bus can travel, and ``factor`` is the
        cost factor of `bus_access`.
    """
    outlines = np.array(
        [tags.get('area') == 'yes' for tags in lines['tags']], dtype=bool,
    )
    streets = lines[~outlines]
    factors = [
        bus_access(tags=tags, private=settings.private)
        for tags in streets['tags']
    ]
    ways = streets.assign(
        factor=np.array(factors, dtype=np.float64),
        nodes=streets['nodes'].map(np.array),
    ).dropna(subset='factor').sort_values('osm_id')
    uses = Counter(
        node
        for nodes in ways['nodes']
        for node in nodes[_moves(nodes=nodes)].tolist()
    )
    edges = [
        edge
        for way in ways.itertuples()
        for edge in _edges(way=way, uses=uses)
    ]
    return gpd.GeoDataFrame(edges, columns=STREET_COLUMNS, crs=GRID)


def load_graph(*, path: Path, area: Box) -> Graph:
    """Read the street edges and join them up.

    Parameters
    ----------
    path : Path
        The table of `build_streets`.
    area : Box
        Ground that routes are fitted in, in metres.

    Returns
    -------
    Graph
        The graph.
    """
    edges = gpd.read_parquet(path)
    return Graph(
        edges=edges,
        lengths=edges.length.to_numpy(),
        ends=edges[['start', 'end']].to_numpy(dtype=np.int64),
        tree=STRtree(edges.geometry.to_numpy()),
        outgoing=_outgoing(edges=edges),
        gateways=_gateways(edges=edges, area=area),
        area=area,
    )


def _parent(kind: str) -> str:
    """Return the kind of street that a link road belongs to.

    Parameters
    ----------
    kind : str
        Value of the ``highway`` tag.

    Returns
    -------
    str
        The kind without ``_link``.
    """
    return kind.removesuffix('_link')


def _first(*, tags: Mapping[str, str], keys: tuple[str, ...]) -> str | None:
    """Return the value of the first key that is present.

    Parameters
    ----------
    tags : Mapping[str, str]
        OpenStreetMap tags.
    keys : tuple[str, ...]
        Keys, the one that decides first.

    Returns
    -------
    str | None
        The value, or None when no key is present.
    """
    return next((tags[key] for key in keys if key in tags), None)


def _moves(*, nodes: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Mark the nodes of a way that are not a repeat of the one before.

    Parameters
    ----------
    nodes : NDArray[np.int64]
        Node ids along the way.

    Returns
    -------
    NDArray[np.bool_]
        True for each node to keep.
    """
    return np.append(True, nodes[1:] != nodes[:-1])


def _edges(*, way: Any, uses: Mapping[int, int]) -> Iterator[dict[str, Any]]:
    """Cut one way into edges.

    Parameters
    ----------
    way : Any
        Row of the ways, with ``osm_id``, ``tags``, ``nodes``, ``factor``
        and ``geometry``.
    uses : Mapping[int, int]
        How many times each node occurs in the ways that are kept.

    Yields
    ------
    dict[str, Any]
        A row of the edges.
    """
    moves = _moves(nodes=way.nodes)
    nodes = way.nodes[moves].tolist()
    points = shapely.get_coordinates(way.geometry)[moves]
    last = len(nodes) - 1
    cuts = [
        place
        for place, node in enumerate(nodes)
        if place in (0, last) or uses[node] > 1
    ]
    forward, backward = directions(tags=way.tags)
    pairs: Counter[tuple[int, int]] = Counter()
    for first, final in zip(cuts, cuts[1:]):
        pair = nodes[first], nodes[final]
        pairs[pair] += 1
        suffix = f'.{pairs[pair]}' if pairs[pair] > 1 else ''
        yield {
            'edge_id': f'{way.osm_id}:{pair[0]}-{pair[1]}{suffix}',
            'way_id': way.osm_id,
            'start': pair[0],
            'end': pair[1],
            'kind': way.tags['highway'],
            'name': way.tags.get('name', ''),
            'forward': forward,
            'backward': backward,
            'factor': way.factor,
            'geometry': shapely.LineString(points[first:final + 1]),
        }


def _outgoing(*, edges: gpd.GeoDataFrame) -> dict[int, list[Step]]:
    """List the steps a bus can take from each node.

    Parameters
    ----------
    edges : gpd.GeoDataFrame
        The street edges.

    Returns
    -------
    dict[int, list[Step]]
        Steps by node. A node with no way on has an empty list.
    """
    outgoing: dict[int, list[Step]] = {}
    ends = zip(
        edges['start'].tolist(),
        edges['end'].tolist(),
        edges['forward'].tolist(),
        edges['backward'].tolist(),
        strict=True,
    )
    for row, (start, end, forward, backward) in enumerate(ends):
        leaving = outgoing.setdefault(start, [])
        arriving = outgoing.setdefault(end, [])
        if forward:
            leaving.append((row, True))
        if backward:
            arriving.append((row, False))
    return outgoing


def _gateways(*, edges: gpd.GeoDataFrame, area: Box) -> dict[int, Point]:
    """Find the ends of main roads that lie outside an area.

    Parameters
    ----------
    edges : gpd.GeoDataFrame
        The street edges.
    area : Box
        The area, in metres.

    Returns
    -------
    dict[int, Point]
        Position of each node.
    """
    main = edges[edges['kind'].map(_parent).isin(MAIN_KINDS)]
    inside = shapely.box(*area)
    ends = {
        node: Point(place)
        for nodes, line in zip(
            main[['start', 'end']].to_numpy().tolist(),
            main.geometry,
            strict=True,
        )
        for node, place in zip(
            nodes, (line.coords[0], line.coords[-1]), strict=True,
        )
    }
    return {
        node: point
        for node, point in ends.items()
        if not inside.covers(point)
    }
