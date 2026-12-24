"""The network of junctions and streets that routes are drawn along."""
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray
from shapely import LineString, Point
from shapely.ops import substring

from cfm.drawing import step_spans
from cfm.osm import GRID
from cfm.settings import Box

NODES_FILE: Final[str] = 'nodes.parquet'
STREETS_FILE: Final[str] = 'network.parquet'
CHAIN_TYPES: Final[dict[str, str]] = {  # columns of the chain table
    'pattern_id': 'str',
    'run': 'int64',
    'piece': 'int64',
    'seq': 'int64',
    'street': 'int64',
    'forward': 'bool',
    'begin': 'float64',
    'end': 'float64',
}
PIECE_KEY: Final[list[str]] = ['pattern_id', 'run', 'piece']
SHORTEST_PIECE: Final[float] = 30  # metres
STILL: Final[float] = 1e-9  # metres; a smaller move counts as none


@dataclass(frozen=True, kw_only=True)
class Street:
    """A street between two nodes.

    Attributes
    ----------
    start : int
        Node where its line starts.
    end : int
        Node where its line ends.
    line : LineString
        Its centre line in metres, from start to end.
    """

    start: int
    end: int
    line: LineString


@dataclass(frozen=True, kw_only=True)
class Network:
    """Junctions, and the streets between them.

    Attributes
    ----------
    nodes : Mapping[int, Point]
        Position of each node, in EPSG:27700.
    streets : Mapping[int, Street]
        The streets by number.
    """

    nodes: Mapping[int, Point]
    streets: Mapping[int, Street]

    def at(self, *, node: int) -> list[int]:
        """List the streets that start or end at a node.

        Parameters
        ----------
        node : int
            The node.

        Returns
        -------
        list[int]
            Their numbers, sorted. A street that does both is there once.
        """
        return sorted(
            number
            for number, street in self.streets.items()
            if node in (street.start, street.end)
        )

    def other(self, *, street: int, node: int) -> int:
        """Return the node at the other end of a street.

        Parameters
        ----------
        street : int
            The street.
        node : int
            The node at one of its ends.

        Returns
        -------
        int
            The node at its other end.
        """
        ends = self.streets[street]
        return ends.end if node == ends.start else ends.start


class Visit(NamedTuple):
    """One pass of a run along a street.

    Attributes
    ----------
    street : int
        The street.
    forward : bool
        True when the run goes from the start of the street to its end.
    begin : float
        Metres along the run where the visit starts.
    end : float
        Metres along the run where the visit ends.
    """

    street: int
    forward: bool
    begin: float
    end: float


@dataclass(frozen=True, kw_only=True)
class StreetChain:
    """The streets that a piece of a run follows.

    Attributes
    ----------
    pattern_id : str
        The stop pattern.
    run : int
        Number of the run in its pattern.
    piece : int
        Number of the piece in its run.
    visits : tuple[Visit, ...]
        The streets in order of travel.
    """

    pattern_id: str
    run: int
    piece: int
    visits: tuple[Visit, ...]


@dataclass(frozen=True, kw_only=True)
class Piece:
    """A part of a run that stays inside an area.

    Attributes
    ----------
    pattern_id : str
        The stop pattern.
    run : int
        Number of the run in its pattern.
    piece : int
        Number of the piece in its run, from 0.
    begin : float
        Metres along the run where the piece starts.
    line : LineString
        Its path in metres, in order of travel.
    """

    pattern_id: str
    run: int
    piece: int
    begin: float
    line: LineString


def save_network(*, network: Network, folder: Path) -> None:
    """Write a network as two tables.

    Parameters
    ----------
    network : Network
        The network.
    folder : Path
        Where the tables go.
    """
    gpd.GeoDataFrame(
        {'node': list(network.nodes)},
        geometry=list(network.nodes.values()),
        crs=GRID,
    ).to_parquet(folder / NODES_FILE)
    streets = network.streets.values()
    gpd.GeoDataFrame(
        {
            'street': list(network.streets),
            'start': [street.start for street in streets],
            'end': [street.end for street in streets],
        },
        geometry=[street.line for street in streets],
        crs=GRID,
    ).to_parquet(folder / STREETS_FILE)


def load_network(*, folder: Path) -> Network:
    """Read the tables of `save_network`.

    Parameters
    ----------
    folder : Path
        Where the tables are.

    Returns
    -------
    Network
        The network.
    """
    nodes = gpd.read_parquet(folder / NODES_FILE)
    streets = gpd.read_parquet(folder / STREETS_FILE)
    return Network(
        nodes=dict(zip(nodes['node'].tolist(), nodes.geometry, strict=True)),
        streets={
            number: Street(start=start, end=end, line=line)
            for number, start, end, line in zip(
                streets['street'].tolist(),
                streets['start'].tolist(),
                streets['end'].tolist(),
                streets.geometry,
                strict=True,
            )
        },
    )


def chain_table(*, chains: Sequence[StreetChain]) -> pd.DataFrame:
    """List the visits of every chain.

    Parameters
    ----------
    chains : Sequence[StreetChain]
        The chains. One with no visits has no rows.

    Returns
    -------
    pd.DataFrame
        One row per visit, with the columns of ``CHAIN_TYPES``.
    """
    return pd.DataFrame(
        [
            (chain.pattern_id, chain.run, chain.piece, seq, *visit)
            for chain in chains
            for seq, visit in enumerate(chain.visits)
        ],
        columns=list(CHAIN_TYPES),
    ).astype(CHAIN_TYPES)


def chains_from(*, table: pd.DataFrame) -> list[StreetChain]:
    """Read the chains back from their table.

    Parameters
    ----------
    table : pd.DataFrame
        The table of `chain_table`.

    Returns
    -------
    list[StreetChain]
        The chains, in the order in which each first comes in the table.
    """
    return [
        StreetChain(
            pattern_id=rows['pattern_id'].iloc[0],
            run=int(rows['run'].iloc[0]),
            piece=int(rows['piece'].iloc[0]),
            visits=tuple(
                Visit(*row)
                for row in zip(
                    *(
                        rows[field].tolist()
                        for field in Visit._fields
                    ),
                    strict=True,
                )
            ),
        )
        for _, rows in table.groupby(
            PIECE_KEY, sort=False,
        )
    ]


def route_pieces(
    *,
    steps: pd.DataFrame,
    calls: pd.DataFrame,
    streets: gpd.GeoDataFrame,
    area: Box,
) -> list[Piece]:
    """Cut every run to an area.

    Parameters
    ----------
    steps : pd.DataFrame
        Edges of every path.
    calls : pd.DataFrame
        Stops of every path.
    streets : gpd.GeoDataFrame
        The street edges.
    area : Box
        The area in metres.

    Returns
    -------
    list[Piece]
        Pieces in the order of pattern, run and travel. A stretch that a
        run covers twice is in its piece twice. Short pieces are left out.
    """
    lines = streets.set_index('edge_id').geometry
    spans = step_spans(steps=steps, calls=calls, lengths=lines.length)
    shapes = lines[lines.index.isin(spans['edge_id'])].to_dict()
    return [
        piece
        for _, group in spans.groupby(['pattern_id', 'run'])
        for piece in _run_pieces(spans=group, shapes=shapes, area=area)
    ]


def _run_pieces(
    *, spans: pd.DataFrame, shapes: Mapping[str, LineString], area: Box,
) -> Iterator[Piece]:
    """Cut one run to an area.

    Parameters
    ----------
    spans : pd.DataFrame
        The rows of `step_spans` for the run.
    shapes : Mapping[str, LineString]
        Lines of the edges by id.
    area : Box
        The area in metres.

    Yields
    ------
    Piece
        The pieces that are long enough, in order of travel.
    """
    path = _run_path(spans=spans, shapes=shapes)
    parts = (
        (begin, line)
        for begin, line in _inside(path=path, area=area)
        if line.length >= SHORTEST_PIECE
    )
    for number, (begin, line) in enumerate(parts):
        yield Piece(
            pattern_id=spans['pattern_id'].iloc[0],
            run=int(spans['run'].iloc[0]),
            piece=number,
            begin=begin,
            line=line,
        )


def _run_path(
    *, spans: pd.DataFrame, shapes: Mapping[str, LineString],
) -> NDArray[np.float64]:
    """Join the spans of a run into one path.

    Parameters
    ----------
    spans : pd.DataFrame
        The rows of `step_spans` for the run.
    shapes : Mapping[str, LineString]
        Lines of the edges by id.

    Returns
    -------
    NDArray[np.float64]
        One row per point, in order of travel. No point comes twice in a
        row.
    """
    parts = [
        shapely.get_coordinates(
            substring(geom=shapes[edge], start_dist=start, end_dist=stop),
        )[::1 if forward else -1]
        for edge, forward, start, stop in zip(
            spans['edge_id'],
            spans['forward'],
            spans['start'],
            spans['stop'],
            strict=True,
        )
    ]
    path = np.vstack(parts)
    moves = np.hypot(*np.diff(path, axis=0).T) > STILL
    return path[np.r_[True, moves]]


def _inside(
    *, path: NDArray[np.float64], area: Box,
) -> Iterator[tuple[float, LineString]]:
    """Cut a path where it leaves an area.

    Parameters
    ----------
    path : NDArray[np.float64]
        One row per point.
    area : Box
        The area.

    Yields
    ------
    tuple[float, LineString]
        Metres along the path where a part inside starts, and the part.
    """
    starts, moves = path[:-1], np.diff(path, axis=0)
    lengths = np.hypot(*moves.T)
    along = np.r_[0, np.cumsum(lengths)]
    enters, leaves = _shares(starts=starts, moves=moves, area=area)
    kept = np.flatnonzero(enters < leaves)
    follows = (np.diff(kept) == 1) & (leaves[kept[:-1]] == 1)
    for part in np.split(kept, np.flatnonzero(~follows) + 1):
        if not part.size:
            continue
        first = part[0]
        yield (
            float(along[first] + enters[first] * lengths[first]),
            LineString([
                starts[first] + enters[first] * moves[first],
                *(starts[part] + leaves[part, None] * moves[part]),
            ]),
        )


def _shares(
    *,
    starts: NDArray[np.float64],
    moves: NDArray[np.float64],
    area: Box,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find which share of each segment is inside an area.

    Parameters
    ----------
    starts : NDArray[np.float64]
        Where each segment starts.
    moves : NDArray[np.float64]
        From the start of each segment to its end.
    area : Box
        The area.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Where each segment enters and leaves the area, from 0 at its start
        to 1 at its end. A segment outside leaves before it enters.
    """
    steps = np.where(np.abs(moves) < STILL, STILL, moves)
    low = (np.array(area[:2]) - starts) / steps
    high = (np.array(area[2:]) - starts) / steps
    return (
        np.minimum(low, high).max(axis=1).clip(min=0),
        np.maximum(low, high).min(axis=1).clip(max=1),
    )
