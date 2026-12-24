"""How far paths agree with OpenStreetMap's bus routes."""
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import geopandas as gpd
import osmium
import pandas as pd
import shapely

from cfm.settings import Box, CheckSettings

BRAND: Final[str] = 'Citi '
STOP_ROLES: Final[tuple[str, ...]] = ('platform', 'stop')


@dataclass(frozen=True, kw_only=True)
class Relation:
    """A bus route in OpenStreetMap.

    Attributes
    ----------
    osm_id : int
        Its id.
    ref : str
        Its route number, or ``''``.
    operator : str
        Its operator, or ``''``.
    ways : frozenset[int]
        Ids of the ways it runs along, with any that the file lacks.
    complete : bool
        Whether the file has every way and they form one piece.
    """

    osm_id: int
    ref: str
    operator: str
    ways: frozenset[int]
    complete: bool


class Verdict(StrEnum):
    """What the check of a path found."""

    AGREES = 'agrees'
    DISAGREES = 'disagrees'
    UNCHECKED = 'unchecked'


@dataclass(frozen=True, kw_only=True)
class Check:
    """How a path compares with the closest relation of its route.

    Attributes
    ----------
    verdict : Verdict
        What was found.
    relation_id : int | None
        The relation, or None when there is none to compare with.
    agreement : float | None
        Share of the path's length on the relation, or None without one.
    strays : tuple[str, ...]
        Ids of the edges off the relation, in order of travel.
    """

    verdict: Verdict
    relation_id: int | None
    agreement: float | None
    strays: tuple[str, ...]


def read_relations(*, path: Path) -> list[Relation]:
    """Read the bus routes of a file.

    Parameters
    ----------
    path : Path
        An OpenStreetMap file.

    Returns
    -------
    list[Relation]
        Every relation tagged ``route=bus``, in the order of the file.
    """
    routes = [
        (
            item.id,
            dict(item.tags).get('ref', ''),
            dict(item.tags).get('operator', ''),
            frozenset(
                member.ref
                for member in item.members
                if member.type == 'w'
                and not member.role.startswith(STOP_ROLES)
            ),
        )
        for item in osmium.FileProcessor(
            str(path), osmium.osm.RELATION,
        ).with_filter(osmium.filter.TagFilter(('route', 'bus')))
        if isinstance(item, osmium.osm.Relation)
    ]
    nodes = _way_nodes(
        path=path, ways=frozenset().union(*(ways for *_, ways in routes)),
    )
    return [
        Relation(
            osm_id=osm_id,
            ref=ref,
            operator=operator,
            ways=ways,
            complete=ways <= nodes.keys()
            and _in_one_piece(ways=[nodes[way] for way in ways]),
        )
        for osm_id, ref, operator, ways in routes
    ]


def run_edges(
    *, steps: pd.DataFrame, streets: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """List the edges of every path, each once per run.

    Parameters
    ----------
    steps : pd.DataFrame
        Steps of the paths. A leg starts on the edge the last one ended on.
    streets : gpd.GeoDataFrame
        The street edges.

    Returns
    -------
    gpd.GeoDataFrame
        ``pattern_id``, ``edge_id``, ``way_id``, ``length`` in metres and
        geometry, in order of travel.
    """
    once = steps.drop_duplicates(['pattern_id', 'run', 'edge_id'])
    edges = streets.set_index('edge_id').loc[once['edge_id']].reset_index()
    return edges[['edge_id', 'way_id', 'geometry']].assign(
        pattern_id=once['pattern_id'].to_numpy(), length=edges.length,
    )


def check_path(
    *,
    edges: gpd.GeoDataFrame,
    operator: str,
    route: str,
    relations: Sequence[Relation],
    extent: Box,
    settings: CheckSettings,
) -> Check:
    """Compare a path with the relations of its route.

    Parameters
    ----------
    edges : gpd.GeoDataFrame
        ``edge_id``, ``way_id``, ``length`` and geometry of the path, each
        edge once per run.
    operator : str
        Operator code.
    route : str
        Route number.
    relations : Sequence[Relation]
        Relations of any route.
    extent : Box
        Ground the map shows. Edges that do not touch it are left out.
    settings : CheckSettings
        Limits, and the operators to check.

    Returns
    -------
    Check
        The result for the complete relation that holds most of the path,
        or the one with the lowest id among equals.
    """
    shown = edges[edges.intersects(shapely.box(*extent))]
    word = settings.operators.get(operator)
    ways = {
        relation.osm_id: relation.ways
        for relation in relations
        if word is not None
        and relation.complete
        and relation.ref.removeprefix(BRAND) == route
        and word.casefold() in relation.operator.casefold()
    }
    if shown.empty or not ways:
        return Check(
            verdict=Verdict.UNCHECKED,
            relation_id=None,
            agreement=None,
            strays=(),
        )
    shares = {
        osm_id: _share(edges=shown, ways=members)
        for osm_id, members in ways.items()
    }
    best = min(shares, key=lambda osm_id: (-shares[osm_id], osm_id))
    strays = shown.loc[~shown['way_id'].isin(ways[best]), 'edge_id']
    agrees = shares[best] >= settings.agreement
    return Check(
        verdict=Verdict.AGREES if agrees else Verdict.DISAGREES,
        relation_id=best,
        agreement=shares[best],
        strays=tuple(dict.fromkeys(strays)),
    )


def _way_nodes(
    *, path: Path, ways: Collection[int],
) -> dict[int, frozenset[int]]:
    """Look up the nodes of some ways.

    Parameters
    ----------
    path : Path
        An OpenStreetMap file.
    ways : Collection[int]
        Ids of the ways.

    Returns
    -------
    dict[int, frozenset[int]]
        Node ids of each way that the file has.
    """
    return {
        item.id: frozenset(node.ref for node in item.nodes)
        for item in osmium.FileProcessor(
            str(path), osmium.osm.WAY,
        ).with_filter(osmium.filter.IdFilter(ways))
        if isinstance(item, osmium.osm.Way)
    }


def _in_one_piece(*, ways: Sequence[frozenset[int]]) -> bool:
    """Decide if ways all join through shared nodes.

    Parameters
    ----------
    ways : Sequence[frozenset[int]]
        Node ids of each way.

    Returns
    -------
    bool
        True for one piece. False when there are no ways.
    """
    pieces: list[frozenset[int]] = []
    for nodes in ways:
        joined = [piece for piece in pieces if not piece.isdisjoint(nodes)]
        pieces = [piece for piece in pieces if piece.isdisjoint(nodes)]
        pieces.append(nodes.union(*joined))
    return len(pieces) == 1


def _share(*, edges: gpd.GeoDataFrame, ways: Collection[int]) -> float:
    """Measure how much of a path is on some ways.

    Parameters
    ----------
    edges : gpd.GeoDataFrame
        ``way_id`` and ``length`` of its edges.
    ways : Collection[int]
        Ids of the ways.

    Returns
    -------
    float
        Share of the length.
    """
    on_ways = edges.loc[edges['way_id'].isin(ways), 'length']
    return float(on_ways.sum() / edges['length'].sum())
