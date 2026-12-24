"""Tests for checking paths against OpenStreetMap's bus routes."""
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString

from cfm.osm import GRID
from cfm.relations import (
    Check,
    Relation,
    Verdict,
    check_path,
    read_relations,
    run_edges,
)
from cfm.settings import Box, CheckSettings

EXTENT: Final[Box] = (0, 0, 1000, 1000)
SETTINGS: Final[CheckSettings] = CheckSettings(
    off_shape=0.1,
    agreement=0.9,
    operators={'SCCM': 'stagecoach', 'WHIP': 'whippet'},
)
# Ways 1, 2 and 3 meet end to end; way 4 is apart from them.
NODES: Final[str] = ''.join(
    f'<node id="{number}" version="1" lat="52.2" lon="0.{number}"/>'
    for number in range(1, 7)
)
WAYS: Final[str] = ''.join(
    f'<way id="{way}" version="1"><nd ref="{start}"/><nd ref="{end}"/>'
    '<tag k="highway" v="primary"/></way>'
    for way, start, end in ((1, 1, 2), (2, 3, 2), (3, 3, 4), (4, 5, 6))
)
UNCHECKED: Final[Check] = Check(
    verdict=Verdict.UNCHECKED, relation_id=None, agreement=None, strays=(),
)


@pytest.fixture
def relation_file(tmp_path: Path) -> Callable[..., Path]:
    """Give a function that writes a file with one relation.

    Parameters
    ----------
    tmp_path : Path
        Where the file goes.

    Returns
    -------
    Callable[..., Path]
        Takes the members as pairs of way id and role, and the tags. It
        returns the path of the file.
    """
    def build(
        *, members: Sequence[tuple[int, str]], **tags: str,
    ) -> Path:
        """Write the file.

        Parameters
        ----------
        members : Sequence[tuple[int, str]]
            Way id and role of each member.
        **tags : str
            Tags of the relation besides its type.

        Returns
        -------
        Path
            The file.
        """
        inside = ''.join(
            f'<member type="way" ref="{way}" role="{role}"/>'
            for way, role in members
        ) + ''.join(
            f'<tag k="{key}" v="{value}"/>'
            for key, value in {'type': 'route', **tags}.items()
        )
        path = tmp_path / 'relation.osm'
        path.write_text(
            f'<osm version="0.6">{NODES}{WAYS}'
            f'<relation id="7" version="1">{inside}</relation></osm>',
            encoding='utf-8',
        )
        return path

    return build


def relation(
    *,
    ways: Sequence[int],
    osm_id: int = 7,
    ref: str = '1',
    operator: str = 'Stagecoach in Cambridge',
    complete: bool = True,
) -> Relation:
    """Make a relation.

    Parameters
    ----------
    ways : Sequence[int]
        Its ways.
    osm_id : int
        Its id.
    ref : str
        Its route number.
    operator : str
        Its operator.
    complete : bool
        Whether it is complete.

    Returns
    -------
    Relation
        The relation.
    """
    return Relation(
        osm_id=osm_id,
        ref=ref,
        operator=operator,
        ways=frozenset(ways),
        complete=complete,
    )


def path_edges(
    *, lengths: Sequence[float], north: Sequence[float] | None = None,
) -> gpd.GeoDataFrame:
    """Make the edges of a path, on ways 1, 2, 3 and so on.

    Parameters
    ----------
    lengths : Sequence[float]
        Length of each edge in metres.
    north : Sequence[float] | None
        Northing of each edge, or None for all inside the extent.

    Returns
    -------
    gpd.GeoDataFrame
        The edges, named ``e1``, ``e2`` and so on.
    """
    numbers = range(1, len(lengths) + 1)
    return gpd.GeoDataFrame(
        {
            'edge_id': [f'e{number}' for number in numbers],
            'way_id': list(numbers),
            'length': lengths,
        },
        geometry=[
            LineString([(100, place), (100 + length, place)])
            for length, place in zip(
                lengths, north or [500] * len(lengths), strict=True,
            )
        ],
        crs=GRID,
    )


def check(
    *,
    edges: gpd.GeoDataFrame,
    relations: Sequence[Relation],
    operator: str = 'SCCM',
    route: str = '1',
) -> Check:
    """Check a path of one route.

    Parameters
    ----------
    edges : gpd.GeoDataFrame
        Edges of the path.
    relations : Sequence[Relation]
        The relations.
    operator : str
        Operator code.
    route : str
        Route number.

    Returns
    -------
    Check
        The result.
    """
    return check_path(
        edges=edges,
        operator=operator,
        route=route,
        relations=relations,
        extent=EXTENT,
        settings=SETTINGS,
    )


def test_read_relations_complete(relation_file: Callable[..., Path]) -> None:
    """Ways that join end to end in any direction are complete."""
    path = relation_file(
        members=[(1, ''), (3, 'forward'), (2, 'backward')],
        route='bus', ref='Citi 1', operator='Stagecoach',
    )
    assert read_relations(path=path) == [
        relation(ways=[1, 2, 3], ref='Citi 1', operator='Stagecoach'),
    ]


def test_read_relations_missing_way_is_incomplete(
    relation_file: Callable[..., Path],
) -> None:
    """A way that the file lacks makes a relation incomplete."""
    path = relation_file(members=[(1, ''), (2, ''), (99, '')], route='bus')
    assert read_relations(path=path) == [
        relation(ways=[1, 2, 99], ref='', operator='', complete=False),
    ]


def test_read_relations_two_pieces_is_incomplete(
    relation_file: Callable[..., Path],
) -> None:
    """Ways that do not all join are incomplete."""
    path = relation_file(members=[(1, ''), (2, ''), (4, '')], route='bus')
    assert [each.complete for each in read_relations(path=path)] == [False]


def test_read_relations_ignores_platform_members(
    relation_file: Callable[..., Path],
) -> None:
    """Platforms and stops are not ways of the route."""
    path = relation_file(
        members=[
            (1, ''), (2, ''), (4, 'platform'), (98, 'platform_exit_only'),
            (99, 'stop'),
        ],
        route='bus',
    )
    [found] = read_relations(path=path)
    assert found.ways == {1, 2}
    assert found.complete


def test_read_relations_no_ways_is_incomplete(
    relation_file: Callable[..., Path],
) -> None:
    """A relation with nothing but stops is incomplete."""
    path = relation_file(members=[(1, 'platform')], route='bus')
    assert [each.complete for each in read_relations(path=path)] == [False]


def test_read_relations_only_buses(
    relation_file: Callable[..., Path],
) -> None:
    """Other kinds of route are left out."""
    path = relation_file(members=[(1, '')], route='bicycle')
    assert not read_relations(path=path)


def test_check_path_citi_prefix() -> None:
    """The brand before a number does not matter."""
    found = check(
        edges=path_edges(lengths=[100]),
        relations=[relation(ways=[1], ref='Citi 1')],
    )
    assert found == Check(
        verdict=Verdict.AGREES, relation_id=7, agreement=1.0, strays=(),
    )


def test_check_path_other_route() -> None:
    """A longer number that ends the same is another route."""
    assert check(
        edges=path_edges(lengths=[100]),
        relations=[relation(ways=[1], ref='11')],
    ) == UNCHECKED


@pytest.mark.parametrize('operator', ['WHIP', 'NATX'])
def test_check_path_other_operator(operator: str) -> None:
    """The same number of another operator is not used."""
    assert check(
        edges=path_edges(lengths=[100]),
        relations=[relation(ways=[1])],
        operator=operator,
    ) == UNCHECKED


def test_check_path_incomplete_relation() -> None:
    """A relation with gaps is not used."""
    assert check(
        edges=path_edges(lengths=[100]),
        relations=[relation(ways=[1], complete=False)],
    ) == UNCHECKED


def test_check_path_best_of_several() -> None:
    """The closest relation counts, and the lowest id among equals."""
    found = check(
        edges=path_edges(lengths=[60, 40]),
        relations=[
            relation(ways=[1], osm_id=1),
            relation(ways=[1, 2, 3], osm_id=9),
            relation(ways=[1, 2], osm_id=5),
        ],
    )
    assert (found.relation_id, found.agreement) == (5, 1.0)


@pytest.mark.parametrize(
    ('on_relation', 'verdict'),
    [
        (95, Verdict.AGREES),
        (90, Verdict.AGREES),
        (85, Verdict.DISAGREES),
    ],
)
def test_check_path_agreement_by_length(
    on_relation: float, verdict: Verdict,
) -> None:
    """Agreement is a share of the length, not of the edges."""
    found = check(
        edges=path_edges(lengths=[on_relation, 100 - on_relation]),
        relations=[relation(ways=[1])],
    )
    assert found.verdict is verdict
    assert found.agreement == pytest.approx(on_relation / 100)
    assert found.strays == ('e2',)


def test_check_path_ignores_edges_outside_the_extent() -> None:
    """What the map does not show has no say."""
    found = check(
        edges=path_edges(lengths=[50, 500], north=[500, 1500]),
        relations=[relation(ways=[1])],
    )
    assert found.verdict is Verdict.AGREES
    assert found.agreement == 1
    assert not found.strays


def test_check_path_all_outside_the_extent() -> None:
    """A path that the map does not show is unchecked."""
    assert check(
        edges=path_edges(lengths=[50], north=[1500]),
        relations=[relation(ways=[1])],
    ) == UNCHECKED


def test_run_edges() -> None:
    """An edge counts once per run, though two legs share it."""
    steps = pd.DataFrame(
        [
            ('p2', 0, 0, 0, 'e2'),
            ('p2', 0, 0, 1, 'e1'),
            ('p2', 0, 1, 0, 'e1'),
            ('p2', 1, 0, 0, 'e1'),
            ('p1', 0, 0, 0, 'e1'),
        ],
        columns=['pattern_id', 'run', 'leg', 'seq', 'edge_id'],
    )
    streets = path_edges(lengths=[60, 20]).drop(columns='length')
    edges = run_edges(steps=steps, streets=streets)
    columns = ['pattern_id', 'edge_id', 'way_id', 'length']
    assert edges[columns].to_numpy().tolist() == [
        ['p2', 'e2', 2, 20],
        ['p2', 'e1', 1, 60],
        ['p2', 'e1', 1, 60],
        ['p1', 'e1', 1, 60],
    ]
    assert edges.geometry.length.tolist() == edges['length'].tolist()


def test_check_path_names_a_stray_once() -> None:
    """An edge of two runs counts twice and is named once."""
    edges = path_edges(lengths=[60, 20])
    found = check(
        edges=edges.iloc[[0, 1, 1]], relations=[relation(ways=[1])],
    )
    assert found.agreement == pytest.approx(0.6)
    assert found.strays == ('e2',)
