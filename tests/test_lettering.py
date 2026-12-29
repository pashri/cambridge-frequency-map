"""Tests for drawing the stops, the names and the tags."""
from dataclasses import replace
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import numpy as np
import pytest
from shapely import LineString, Point, Polygon

from cfm.frequency import Frequency
from cfm.icon_marks import Icon
from cfm.icons import IconKind
from cfm.label_settings import LabelSettings, load_labels
from cfm.lettering import (
    Lettering,
    draw_names,
    draw_stops,
    draw_tags,
    name_problems,
    tag_problems,
)
from cfm.names import PlaceName
from cfm.pieces import Reason
from cfm.placing import Item, Placed
from cfm.ribbons import Cloth, Ribbon
from cfm.settings import Settings
from cfm.sheet import Sheet
from cfm.signs import Sign
from cfm.stop_marks import Dot, StopMark
from cfm.street_names import StreetName
from cfm.tags import Tag

LABELS: Final[Path] = Path(__file__).parents[1] / 'config' / 'labels.toml'


@pytest.fixture(name='labels', scope='module')
def _labels() -> LabelSettings:
    """Return the settings of the labels.

    Returns
    -------
    LabelSettings
        Those of labels.toml.
    """
    return load_labels(path=LABELS)


def test_draw_stops_ring_on_thin_lines(
    labels: LabelSettings, map_settings: Settings,
) -> None:
    """A dot is white, with a ring in the line's colour if it is thin."""
    root = Element('svg')
    draw_stops(
        parent=root,
        marks=[StopMark(name="King's Road", dots=(
            Dot(x=1, y=2, kind=Frequency.FREQUENT, width=1.5),
            Dot(x=1, y=3, kind=Frequency.FEW, width=0.5),
        ))],
        settings=labels.stops,
        lines=map_settings.lines,
    )
    group = root.find("g[@id='stops']/g")
    assert group is not None and group.get('data-stop') == "King's Road"
    wide, thin = group
    assert (wide.get('r'), wide.get('fill'), wide.get('stroke')) == (
        '0.36', '#FFFFFF', None,
    )
    assert (thin.get('r'), thin.get('stroke'), thin.get('stroke-width')) == (
        '0.33', '#4FA3A0', '0.16',
    )


def group_of(
    *routes: str, kind: Frequency, reason: Reason = Reason.END,
) -> Item[Tag]:
    """Make a group of tags at the top left, one under another.

    Parameters
    ----------
    *routes : str
        Its routes, whose tags are 5 mm wide.
    kind : Frequency
        Its class.
    reason : Reason
        Why it is there.

    Returns
    -------
    Item[Tag]
        The group.
    """
    return Item(
        thing=Tag(routes, kind, reason), name=f'the tags {routes}',
        twins=routes, apart=(1, 1), rank=1, must=reason is Reason.END,
        limit=1, costs=np.zeros(1), rects=np.array([[
            [10, 10 + 4 * place, 15, 12.86 + 4 * place]
            for place in range(len(routes))
        ]]),
    )


def test_draw_tags_styles(
    labels: LabelSettings, map_settings: Settings,
) -> None:
    """Better classes are solid, others have an edge, and some round ends."""
    root = Element('svg')
    draw_tags(
        parent=root,
        placed=[
            Placed(group_of('A:1', kind=Frequency.HOURLY), 0),
            Placed(group_of('A:2', 'SESX:8', kind=Frequency.FEW), 0),
        ],
        signs={
            'A:1': Sign('1', 'es', False, 5),
            'A:2': Sign('2', '', False, 5),
            'SESX:8': Sign('8', '', True, 5),
        },
        settings=labels.tags,
        lines=map_settings.lines,
    )
    tags = root.findall("g[@id='tags']/g[@class='tag']")
    assert [tag.get('data-route') for tag in tags] == ['A:1', 'A:2', 'SESX:8']
    solid, edged, rounded = (tag.findall('rect')[-1] for tag in tags)
    assert (solid.get('fill'), solid.get('stroke')) == ('#F08A24', '#FFFFFF')
    assert (solid.get('stroke-width'), solid.get('rx')) == ('0.19', '0.56')
    assert (edged.get('fill'), edged.get('stroke')) == ('#FFFFFF', '#4FA3A0')
    assert edged.get('stroke-width') == '0.27'
    assert float(rounded.get('rx') or 0) == pytest.approx(1.43 - 0.27 / 2, 0.1)
    assert [text.text for text in tags[0].findall('text')] == ['1', 'es']
    assert tags[0].findall('text')[0].get('fill') == '#2B2B2B'
    assert [text.text for text in tags[1].findall('text')] == ['2']


def test_tag_problems() -> None:
    """A route with no tag and a group left out are named."""
    end = (1, 'A:U1')
    cloth = Cloth(
        ribbons=(Ribbon(
            tips=((end, 0), (end, 1)), kind=Frequency.FEW, routes=('A:U1',),
            line=LineString([(0, 50), (50, 50)]), width=1,
        ),),
        outlines={}, labels={}, tight=(),
        members={1: {'A:U1': ('A:U1', 'A:U2')}},
    )
    problems = tag_problems(
        sheet=Sheet(
            width=100, height=100, extent=(0, 0, 1000, 1000), scale=10000,
            origin=(0, 0),
        ),
        cloth=cloth,
        placed=[Placed(group_of('A:U1', kind=Frequency.FEW), 0)],
        left=[
            group_of('A:7', kind=Frequency.FEW),
            group_of('A:1', kind=Frequency.FEW, reason=Reason.PART),
            group_of('A:2', kind=Frequency.FEW, reason=Reason.PART),
            group_of('A:3', kind=Frequency.FEW, reason=Reason.SHORT),
        ],
    )
    assert problems[0] == 'no tag for A:U2'
    assert "the tags ('A:7',)" in problems[1]
    assert problems[2] == 'no room for some tags: 2 part, 1 short'
    assert len(problems) == 3


def name_of(
    thing: PlaceName | StreetName | Icon,
) -> Item[PlaceName | StreetName | Icon]:
    """Make a name with one position.

    Parameters
    ----------
    thing : PlaceName | StreetName | Icon
        The name.

    Returns
    -------
    Item[PlaceName | StreetName | Icon]
        The name, 20 mm wide and 10 mm down.
    """
    return Item(
        thing=thing, name=f'the name of {thing.name}', twins=thing.name,
        apart=(1, 1), rank=1, must=False, limit=1, costs=np.zeros(1),
        rects=np.array([[[10, 8, 30, 12]]], dtype=float),
    )


def test_draw_names(labels: LabelSettings) -> None:
    """Streets are written along a line, and places on straight ones."""
    root = Element('svg')
    defs = Element('defs')
    place = PlaceName(
        'Milton Park & Ride', 'park_and_ride',
        (('Milton', 'Park & Ride'),), Point(5, 10),
    )
    street = StreetName(
        'Mill Road', (LineString([(10, 30), (15, 30), (20, 30)]),),
    )
    draw_names(parent=root, defs=defs, lettering=Lettering(
        marks=(), signs={}, tags=(), labels=labels, spots=(Point(5, 10),),
        stations=(),
        busway=(Polygon(), Polygon()),
        edge=None,
        places=(
            Placed(name_of(place), 0),  # type: ignore[arg-type]
            Placed(name_of(PlaceName(  # type: ignore[arg-type]
                'Abbey', 'suburb', (('Abbey',),), None,
            )), 0),
            Placed(name_of(PlaceName(  # type: ignore[arg-type]
                'Coe Fen', 'green', (('Coe Fen',),), None,
            )), 0),
        ),
        streets=(Placed(name_of(street), 0),),  # type: ignore[arg-type]
    ))
    (path,) = defs
    assert (path.get('id'), path.get('d')) == (
        'street-0', 'M4 30L10 30 15 30 20 30 26 30',
    )
    halo, ink = root.findall("g[@id='street-names']/g")
    assert (halo.get('stroke'), ink.get('stroke')) == ('#FFFFFF', None)
    for layer in (halo, ink):
        written = layer.find('text/textPath')
        assert written is not None
        assert (written.text, written.get('href')) == (
            'Mill Road', '#street-0',
        )
    group = root.find("g[@id='places']")
    assert group is not None and len(group.findall('circle')) == 1
    one, two, district, green = group.findall('text')
    assert (one.text, two.text, one.get('x')) == ('Milton', 'Park & Ride', '20')
    assert float(two.get('y') or 0) - float(one.get('y') or 0) == (
        pytest.approx(2.4 * 1.12, abs=0.02)
    )
    assert (one.get('fill'), district.get('fill')) == (None, '#5A5A55')
    assert (green.get('fill'), green.get('font-size')) == ('#4B6B3A', '2.1')
    assert district.get('font-size') is None


def test_name_problems() -> None:
    """Names with no place are listed, and letters of unknown width."""
    def street(name: str) -> Item[PlaceName | StreetName | Icon]:
        return replace(name_of(StreetName(name, ())), name=name)

    assert name_problems(
        placed=[Placed(street('Mill Road'), 0), Placed(street('Rhŷl'), 0)],
        left=[
            street('Mill Road'), street('Short Street'), street('Bene\'t'),
            replace(street('Mill Road'), name='Mill Road (545000 258000)'),
            name_of(PlaceName('Coton', 'village', (), None)),
            name_of(PlaceName('Market', 'landmark', (), None)),
            name_of(PlaceName('Coe Fen', 'green', (), None)),
            name_of(PlaceName('Coton', 'green', (), None)),
            name_of(Icon('Tesco', IconKind.SHOP)),
            name_of(Icon('Asda', IconKind.SHOP)),
        ],
    ) == [
        'no room for the name of Coton',
        'no room to name the landmarks Coe Fen, Coton, Market',
        'no room for the icons of Asda, Tesco',
        'no room to name Bene\'t, Mill Road (545000 258000), Short Street',
        'the width of ŷ in "Rhŷl" is a guess',
    ]
