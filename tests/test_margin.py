"""Tests for the arrows and labels in the margin."""
from itertools import pairwise
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import pytest
from shapely import LineString, Point

from cfm.counts import COACH_ROUTE
from cfm.exits import CoachPlace, EdgePlaces, Side
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings, load_labels
from cfm.margin import Edge, depth, draw_edge, edge_of
from cfm.ribbons import Cloth, Ribbon
from cfm.settings import Settings
from cfm.sheet import Sheet
from cfm.signs import Sign

SHEET: Final[Sheet] = Sheet(
    width=240, height=240, extent=(0, 0, 2000, 2000), scale=10000,
    origin=(20, 20),
)  # 1 mm is 10 m, and the frame is from 20 to 220
TAGS: Final[TagSettings] = load_labels(
    path=Path(__file__).parents[1] / 'config' / 'labels.toml',
).tags
SIGNS: Final[dict[str, Sign]] = {
    f'A:{number}': Sign(str(number), '', False, 3) for number in range(1, 10)
}
PLACES: Final[EdgePlaces] = EdgePlaces(
    to={'A:1': 'Ely', 'A:2': 'Ely', 'A:3': 'Newmarket'},
    coaches=(
        CoachPlace(near=Point(2000, 1200), place='Rugby', arrives=True),
    ),
)


def edge(*lines: tuple[str, Side, float]) -> Edge:
    """Lay out the margin of straight lines.

    Parameters
    ----------
    *lines : tuple[str, Side, float]
        Route, the side that it leaves by, and where, in mm.

    Returns
    -------
    Edge
        The margin.
    """
    ribbons = []
    for street, (route, side, along) in enumerate(lines):
        ends = [(along, 120.), (along, 120. + 120 * side.out)]
        ribbons.append(Ribbon(
            tips=(((street, route), 0), ((street, route), 1)),
            kind=Frequency.REGULAR, routes=(route,), width=1,
            line=LineString([
                end[::-1] if side.axis else end for end in ends
            ]),
        ))
    return edge_of(
        sheet=SHEET,
        cloth=Cloth(
            ribbons=tuple(ribbons), outlines={}, labels={}, tight=(),
        ),
        places=PLACES, signs=SIGNS, settings=TAGS,
    )


def says(margin: Edge) -> list[list[tuple[list[str], str]]]:
    """Read the labels.

    Parameters
    ----------
    margin : Edge
        The margin.

    Returns
    -------
    list[list[tuple[list[str], str]]]
        Routes and place of each row of each label.
    """
    return [
        [([route for route, _ in row.routes], row.text) for row in label.rows]
        for label in margin.labels
    ]


def test_edge_of_side_by_side() -> None:
    """Lines side by side share a label, with a row for each place."""
    assert says(edge(
        ('A:1', Side.TOP, 100), ('A:2', Side.TOP, 101),
        ('A:3', Side.TOP, 102),
    )) == [[(['A:1', 'A:2'], 'to Ely'), (['A:3'], 'to Newmarket')]]


def test_edge_of_line_that_leaves_again() -> None:
    """A line that comes back and leaves again nearby is named once."""
    margin = edge(
        ('A:1', Side.LEFT, 100), ('A:1', Side.LEFT, 110),
        ('A:1', Side.LEFT, 160),
    )
    assert len(margin.exits) == 3
    assert says(margin) == [[(['A:1'], 'to Ely')]] * 2


def test_edge_of_no_place() -> None:
    """A route that the file does not have is still tagged."""
    assert says(edge(('A:9', Side.RIGHT, 100))) == [[(['A:9'], '')]]


@pytest.mark.parametrize('side', list(Side))
def test_edge_of_labels_are_clear(side: Side) -> None:
    """Labels are off the map, on the paper and clear of each other."""
    margin = edge(*(
        (f'A:{number}', side, along)
        for number, along in enumerate((21, 26, 31, 219), start=1)
    ))
    assert len(margin.labels) == 4
    spans = [label.box[side.axis::2] for label in margin.labels]
    assert all(two[0] > one[1] + 1 for one, two in pairwise(spans))
    assert spans[0][0] >= 2 and spans[-1][1] <= 238
    for label in margin.labels:
        across = label.box[1 - side.axis::2]
        assert across[0] > 220 or across[1] < 20


def test_edge_of_nothing() -> None:
    """A map that no line leaves has no labels."""
    assert edge() == Edge((), ())


def test_depth() -> None:
    """Only the labels under the map count."""
    assert depth(sheet=SHEET, edge=edge(('A:1', Side.TOP, 100))) == 0
    assert depth(sheet=SHEET, edge=edge(
        ('A:1', Side.BOTTOM, 100), ('A:3', Side.BOTTOM, 101),
    )) == pytest.approx(3.6 + 2 * 3.5)


@pytest.mark.parametrize(
    ('side', 'arrow'),
    [
        (Side.TOP, 'M99.05 19.60L100.95 19.60L100.00 17.57Z'),
        (Side.RIGHT, 'M220.40 99.05L220.40 100.95L222.43 100.00Z'),
    ],
)
def test_draw_edge(side: Side, arrow: str, map_settings: Settings) -> None:
    """An arrow points out of the map, with a tag and a place."""
    root = Element('svg')
    draw_edge(
        parent=root, sheet=SHEET, edge=edge(('A:1', side, 100)),
        signs=SIGNS, settings=TAGS, lines=map_settings.lines,
    )
    path = next(root.iter('path'))
    assert (path.get('d'), path.get('fill')) == (arrow, '#C2316B')
    assert [text.text for text in root.iter('text')] == ['to Ely', '1']
    assert next(root.iter('rect')).get('stroke') == '#6F6F6F'


def test_draw_edge_where_coaches_only_arrive(map_settings: Settings) -> None:
    """The arrow points into the map, and the label says from where."""
    margin = edge((COACH_ROUTE, Side.RIGHT, 100))
    root = Element('svg')
    draw_edge(
        parent=root, sheet=SHEET, edge=margin, signs=SIGNS, settings=TAGS,
        lines=map_settings.lines,
    )
    assert says(margin) == [[([COACH_ROUTE], 'from Rugby')]]
    path = next(root.iter('path'))
    assert path.get('d') == 'M222.43 99.05L222.43 100.95L220.40 100.00Z'
