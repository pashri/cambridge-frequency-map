"""Tests for the notes under the stations, with numbers made up."""
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import LineString, Point, Polygon

from cfm.cover import Cover
from cfm.frequency import Frequency
from cfm.label_settings import load_labels
from cfm.lettering import Lettering
from cfm.names import PlaceName
from cfm.osm import GRID
from cfm.placing import Item, Placed
from cfm.railway import Station
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet
from cfm.station_notes import (
    Note,
    draw_notes,
    main_rows,
    note_rows,
    place_notes,
)

SHEET: Final[Sheet] = Sheet(
    width=200, height=200, extent=(0, 0, 2000, 2000), scale=10000,
    origin=(0, 0),
)


def trains(*rates: tuple[str, float]) -> pd.DataFrame:
    """List the trains of a station.

    Parameters
    ----------
    *rates : tuple[str, float]
        Last station, and trains an hour.

    Returns
    -------
    pd.DataFrame
        The trains of AAA, and one of another station.
    """
    return pd.DataFrame([
        *(('AAA', end, rate) for end, rate in rates), ('BBB', 'Yew', 9.0),
    ], columns=['station', 'end', 'hourly'])


def test_note_rows_order_and_wrap() -> None:
    """The first place has a row, and the others share rows that fit."""
    assert note_rows(trains=trains(
        ('Alder', 7.0), ('Oak', 1.0), ('Birch', 5.0), ('London Elm', 5.0),
        ('A place with quite a long name', 1.0),
    ), code='AAA', ends={'Oak': 'Holm Oak'}) == (
        '7 tph Alder', '5 London Elm · 5 Birch',
        '1 A place with quite a long name', '1 Holm Oak',
    )


def test_note_rows_adds_before_it_rounds() -> None:
    """Two rates for one written name add up, and tiny ones are left out."""
    assert note_rows(trains=trains(
        ('Oak', 0.3), ('Holm Oak', 0.3), ('Elm', 0.4),
    ), code='AAA', ends={'Oak': 'Holm Oak'}) == ('1 tph Holm Oak',)
    assert not note_rows(trains=trains(), code='AAA', ends={})


def lettering_of(*, at: tuple[float, float]) -> Lettering:
    """Name a station and nothing else.

    Parameters
    ----------
    at : tuple[float, float]
        Left and top of the name in mm. It is 10 by 3 mm.

    Returns
    -------
    Lettering
        The name.
    """
    left, top = at
    name = Placed(Item(
        thing=PlaceName('Alder', 'station', (('Alder',),), Point(at)),
        name='Alder', twins='Alder', apart=(0, 0), rank=0, must=False,
        limit=9, rects=np.array([[[left, top, left + 10, top + 3]]]),
        costs=np.zeros(1),
    ), 0)
    return Lettering(
        marks=(), signs={}, tags=(), places=(name,), streets=(), spots=(),
        stations=(
            Station('Alder', Point(left - 3, top + 1), 0),
            Station('Birch', Point(150, 150), 0),
        ),
        busway=(Polygon(), Polygon()), edge=None,
        labels=load_labels(
            path=Path(__file__).parents[1] / 'config' / 'labels.toml',
        ),
    )


def cover_of(*lines: LineString) -> Cover:
    """Measure some lines 1 mm wide.

    Parameters
    ----------
    *lines : LineString
        The lines in mm.

    Returns
    -------
    Cover
        The lines.
    """
    return Cover(sheet=SHEET, cloth=Cloth(ribbons=tuple(
        Ribbon(
            tips=(((street, 'A'), 0), ((street, 'A'), 1)),
            kind=Frequency.REGULAR, routes=('A',), line=line, width=1,
        )
        for street, line in enumerate(lines)
    ), outlines={}, labels={}, tight=()), marks=[])


def test_place_notes_under_the_name() -> None:
    """A note goes right under the name, and a station without one has none."""
    notes = place_notes(
        sheet=SHEET, cover=cover_of(), lettering=lettering_of(at=(50, 50)),
        rows={'Alder': ('7 tph Elm', '5 Oak')},
    )
    note = notes[0]
    assert len(notes) == 1 and note.station == 'Alder'
    assert note.box[:2] == (50, 53)
    assert note.box[3] == 53 + 2 * 2.75


def test_place_notes_moves_off_a_line() -> None:
    """A line under the name moves the note a little."""
    line = LineString([(20, 55), (90, 55)])
    note = place_notes(
        sheet=SHEET, cover=cover_of(line),
        lettering=lettering_of(at=(50, 50)), rows={'Alder': ('7 tph Elm',)},
    )[0]
    assert not line.intersects(Polygon.from_bounds(*note.box))
    assert Point(55, 51).distance(Polygon.from_bounds(*note.box)) < 9


def test_place_notes_stays_on_the_map() -> None:
    """A note at the corner of the map is all on it."""
    note = place_notes(
        sheet=SHEET, cover=cover_of(), lettering=lettering_of(at=(188, 195)),
        rows={'Alder': ('7 tph London Elm', '5 Oak')},
    )[0]
    assert note.box[2] <= 199 and note.box[3] <= 199


def test_main_rows() -> None:
    """A station in an inset has its note there."""
    places = gpd.GeoDataFrame(
        {'kind': ['station', 'village'], 'name': ['Alder', 'Birch']},
        geometry=[Point(5, 5), Point(6, 6)], crs=GRID,
    )
    assert main_rows(
        rows={'Alder': ('a',), 'Birch': ('b',)}, places=places,
        insets=[(0, 0, 9, 9)],
    ) == {'Birch': ('b',)}


def test_draw_notes() -> None:
    """Each row is a line of text."""
    root = Element('svg')
    draw_notes(parent=root, notes=[
        Note('Alder', ('7 tph Elm', '5 Oak'), (10, 20, 30, 25.5)),
    ])
    assert [
        (text.text, text.get('x'), text.get('y'))
        for text in root.iter('text')
    ] == [('7 tph Elm', '10', '22.04'), ('5 Oak', '10', '24.79')]
