"""Tests for drawing the lines again for another time of day."""
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
from shapely import LineString, Point, Polygon

from cfm.exits import Exit, Side
from cfm.frequency import Frequency
from cfm.label_settings import LabelSettings, load_labels
from cfm.lettering import Lettering
from cfm.margin import Edge, Label, Row
from cfm.placing import Item, Placed
from cfm.restyle import Restyler, draw_band
from cfm.ribbons import Cloth, Ribbon
from cfm.settings import Settings
from cfm.sheet import Sheet
from cfm.signs import Sign
from cfm.stop_marks import Dot, StopMark
from cfm.tags import Reason, Tag

FREQUENT: Final = Frequency.FREQUENT
FEW: Final = Frequency.FEW
RARE: Final = Frequency.RARE
LABELS: Final[LabelSettings] = load_labels(
    path=Path(__file__).parents[1] / 'config' / 'labels.toml',
)
SHEET: Final[Sheet] = Sheet(
    width=100, height=100, extent=(0, 0, 1000, 1000), scale=10000,
    origin=(0, 0),
)


def ribbon(
    *,
    streets: tuple[int, int],
    line: LineString,
    routes: tuple[str, ...],
    kind: Frequency = FREQUENT,
) -> Ribbon:
    """Make a piece of a line.

    Parameters
    ----------
    streets : tuple[int, int]
        The street at each end, the same one unless it is a bend.
    line : LineString
        Its middle in mm.
    routes : tuple[str, ...]
        Its routes.
    kind : Frequency
        Its class.

    Returns
    -------
    Ribbon
        The piece.
    """
    one, two = streets
    return Ribbon(
        tips=(((one, 'x'), 1 if one != two else 0), ((two, 'x'), int(
            one == two,
        ))),
        kind=kind, routes=routes, line=line, width=1.5,
    )


STREET: Final[Ribbon] = ribbon(
    streets=(1, 1), line=LineString([(10, 50), (50, 50)]),
    routes=('A:1', 'A:2'),
)
BEND: Final[Ribbon] = ribbon(
    streets=(1, 2), line=LineString([(50, 50), (60, 50)]), routes=('A:1',),
)
COACHES: Final[Ribbon] = ribbon(
    streets=(1, 1), line=LineString([(10, 60), (50, 60)]), routes=('coach',),
    kind=Frequency.COACH,
)


def styler(
    *, kinds: Mapping[tuple[int, str], Frequency], settings: Settings,
) -> Restyler:
    """Make a restyler of the three pieces.

    Parameters
    ----------
    kinds : Mapping[tuple[int, str], Frequency]
        Class of each route on each street.
    settings : Settings
        The map's settings.

    Returns
    -------
    Restyler
        The restyler. Route 3 shares the line of route 2.
    """
    return Restyler(
        cloth=Cloth(
            ribbons=(STREET, BEND, COACHES), outlines={}, labels={},
            tight=(),
        ),
        kinds=kinds,
        drawn={'A:1': 'A:1', 'A:2': 'A:2', 'A:3': 'A:2'},
        lines=settings.lines,
    )


def test_restyler_best_route_of_a_line(map_settings: Settings) -> None:
    """A line has the best class of its routes and the width of that."""
    made = styler(
        kinds={(1, 'A:1'): RARE, (1, 'A:2'): FEW}, settings=map_settings,
    ).ribbon(ribbon=STREET)
    assert made.kind is FEW
    assert made.width == map_settings.lines.widths[FEW]
    assert made.line == STREET.line


def test_restyler_bend_has_the_worse_street(map_settings: Settings) -> None:
    """A bend is no better than either street, and coaches stay coaches."""
    made = styler(
        kinds={(1, 'A:1'): FREQUENT, (2, 'A:1'): FEW}, settings=map_settings,
    )
    assert made.ribbon(ribbon=BEND).kind is FEW
    assert made.ribbon(ribbon=COACHES).kind is Frequency.COACH


def test_restyler_nearest(map_settings: Settings) -> None:
    """A tag has the class of its own route on the line beside it."""
    made = styler(
        kinds={(1, 'A:1'): FREQUENT, (1, 'A:2'): FEW}, settings=map_settings,
    )
    assert made.nearest(route='A:1', x=20, y=40) is FREQUENT
    assert made.nearest(route='A:3', x=20, y=40) is FEW
    assert made.nearest(route='coach', x=20, y=40) is Frequency.COACH


def test_draw_band(map_settings: Settings) -> None:
    """The groups that change are there, with the new classes."""
    colours = map_settings.lines.colours
    thing = Tag(routes=('A:1', 'A:3'), kind=FREQUENT, reason=Reason.MIDDLE)
    root = draw_band(
        sheet=SHEET,
        lettering=Lettering(
            marks=(StopMark(
                name='Oak', dots=(Dot(20, 50, FREQUENT, 1.5),),
                stops=('S1', 'S2'),
            ),),
            signs={
                'A:1': Sign('1', '', False, 3), 'A:3': Sign('3', '', False, 3),
            },
            tags=(Placed(item=Item(
                thing=thing, name='', twins=0, apart=(0, 0), rank=0,
                must=True, limit=1, rects=np.array([[
                    [20, 48, 23, 51], [24, 48, 27, 51],
                ]], dtype=float), costs=np.zeros(1), halves=(),
            ), choice=0),),
            places=(), streets=(), spots=(), stations=(),
            busway=(Polygon(), Polygon()),
            edge=Edge(
                exits=(Exit(
                    side=Side.LEFT, along=50, routes=('A:1', 'A:3'),
                    kind=FREQUENT, width=1.5, spot=Point(10, 50),
                ),),
                labels=(Label(
                    side=Side.LEFT, box=(0, 48, 8, 52),
                    rows=(Row((('A:1', FREQUENT), ('A:3', FREQUENT)), 'Ely'),),
                ),),
            ),
            labels=LABELS,
        ),
        styler=styler(kinds={(1, 'A:2'): FEW}, settings=map_settings),
    )
    assert [group.get('id') for group in root] == [
        'lines', 'stops', 'tags', 'edge',
    ]
    lines, stops, tags, edge = root
    assert {
        path.get('class') for path in lines if path.get('data-routes')
    } == {'few', 'rare', 'coach'}
    stop, = stops
    assert stop.get('data-kerbs') == 'S1 S2'
    assert stop[0].get('stroke') == colours[FEW]
    assert [tag[1].get('stroke') for tag in tags] == [
        colours[RARE], colours[FEW],
    ]
    arrow = edge.findall('path')[0]
    assert arrow.get('fill') == colours[FEW]
