"""The trains an hour written under the name of each station."""
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple
from xml.etree.ElementTree import Element

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray

from cfm.cover import Cover
from cfm.drawing import BASELINE
from cfm.elements import add
from cfm.frequency import Frequency
from cfm.lettering import NAME_HALO, Lettering
from cfm.settings import Box
from cfm.sheet import Sheet
from cfm.typeface import text_width

UNIT: Final[str] = 'tph'
JOIN: Final[str] = ' · '
LETTERS: Final[int] = 34  # of a row, at most
CAPITAL: Final[str] = 'London'  # its trains are first of those as frequent
SIZE: Final[float] = 1.9  # mm, size of the type
ROW: Final[float] = 2.75  # mm from one row to the next
INK: Final[str] = '#5C5C56'
REACH: Final[float] = 36  # mm from a station to its note, at most
STEP: Final[float] = 0.8  # mm between positions
AWAY_COST: Final[float] = 3  # of each mm from the station's name
LINE_COST: Final[float] = 1  # of each mm of line covered
RAIL_COST: Final[float] = 0.5  # of each mm of railway covered
LABEL_COST: Final[float] = 4  # of each square mm of a label covered

type Array = NDArray[np.float64]


class Note(NamedTuple):
    """The note of a station.

    Attributes
    ----------
    station : str
        The station.
    rows : tuple[str, ...]
        What it says.
    box : tuple[float, ...]
        Left, top, right and bottom in mm.
    """

    station: str
    rows: tuple[str, ...]
    box: tuple[float, ...]


def note_rows(
    *, trains: pd.DataFrame, code: str, ends: Mapping[str, str],
) -> tuple[str, ...]:
    """Write the note of a station.

    Parameters
    ----------
    trains : pd.DataFrame
        ``station``, ``end`` and ``hourly``.
    code : str
        Code of the station.
    ends : Mapping[str, str]
        How a last station is written.

    Returns
    -------
    tuple[str, ...]
        The rows, the most trains first. Places whose trains round to none
        are left out.
    """
    mine = trains[trains['station'] == code]
    rates = mine.groupby(
        mine['end'].map(lambda end: ends.get(end, end)),
    )['hourly'].sum()
    parts = [
        (int(rate + 0.5), str(end))
        for end, rate in rates.items()
        if rate >= 0.5
    ]
    parts.sort(key=lambda part: (
        -part[0], not part[1].startswith(CAPITAL), part[1],
    ))
    rows: list[str] = []
    for number, (rate, end) in enumerate(parts):
        text = f'{rate} {end}' if number else f'{rate} {UNIT} {end}'
        if number > 1 and len(rows[-1] + JOIN + text) <= LETTERS:
            rows[-1] += JOIN + text
        else:
            rows.append(text)
    return tuple(rows)


def place_notes(
    *,
    sheet: Sheet,
    cover: Cover,
    lettering: Lettering,
    rows: Mapping[str, tuple[str, ...]],
) -> list[Note]:
    """Put a note near the name of each station.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cover : Cover
        The lines on it.
    lettering : Lettering
        The names and tags, which stay where they are.
    rows : Mapping[str, tuple[str, ...]]
        What the note of each station says.

    Returns
    -------
    list[Note]
        The notes, each where it hides least. One is always placed, even
        over a line.
    """
    names = {
        put.item.thing.name: put.rects()[0]
        for put in lettering.places
        if put.item.thing.kind == 'station'
    }
    labels = [
        *(put.rects() for put in lettering.tags),
        *(put.rects() for put in lettering.places),
        *(put.rects() for put in lettering.streets),
        *(
            np.array(station.outline.bounds)[None]
            for station in lettering.stations
        ),
    ]
    notes = []
    for station in lettering.stations:
        if rows.get(station.name):
            name = names.get(station.name, np.array(station.outline.bounds))
            spots = _spots(sheet=sheet, name=name, rows=rows[station.name])
            costs = _costs(
                cover=cover, spots=spots, name=name,
                labels=np.concatenate(labels),
            )
            box = spots[int(costs.argmin())]
            labels.append(box[None])
            notes.append(Note(
                station.name, rows[station.name], tuple(box.tolist()),
            ))
    return notes


def main_rows(
    *,
    rows: Mapping[str, tuple[str, ...]],
    places: gpd.GeoDataFrame,
    insets: Sequence[Box],
) -> dict[str, tuple[str, ...]]:
    """Leave out the notes that an inset has room for.

    Parameters
    ----------
    rows : Mapping[str, tuple[str, ...]]
        What the note of each station says.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point on the National Grid.
    insets : Sequence[Box]
        The ground of each inset.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The notes for the main map.
    """
    ground = shapely.union_all([shapely.box(*inset) for inset in insets])
    there = places.loc[
        places['kind'].eq('station') & places.within(ground), 'name',
    ]
    return {
        name: text for name, text in rows.items() if name not in set(there)
    }


def _spots(*, sheet: Sheet, name: Array, rows: Sequence[str]) -> Array:
    """List where a note can go.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    name : Array
        Left, top, right and bottom of the station's name in mm.
    rows : Sequence[str]
        What the note says.

    Returns
    -------
    Array
        Left, top, right and bottom of each position on the map, in mm.
    """
    size = np.array([
        max(text_width(text=row, size=SIZE) for row in rows),
        len(rows) * ROW,
    ])
    left, top, right, bottom = sheet.frame
    moves = np.arange(-REACH, REACH + STEP / 2, STEP)
    corners = np.stack(np.meshgrid(
        name[0] + moves, name[3] + moves,
    ), axis=-1).reshape(-1, 2)
    corners = np.concatenate([[[name[0], name[3]]], corners])
    corners = np.clip(
        corners, [left + 1, top + 1], np.array([right, bottom]) - 1 - size,
    )
    return np.hstack([corners, corners + size])


def _costs(
    *, cover: Cover, spots: Array, name: Array, labels: Array,
) -> Array:
    """Add up what each position of a note costs.

    Parameters
    ----------
    cover : Cover
        The lines on the sheet.
    spots : Array
        The positions in mm.
    name : Array
        The station's name in mm.
    labels : Array
        What else is written, in mm.

    Returns
    -------
    Array
        The costs.
    """
    apart = np.maximum(
        np.maximum(name[:2] - spots[:, 2:], spots[:, :2] - name[2:]), 0,
    )
    over = np.minimum(
        spots[:, None, 2:], labels[None, :, 2:],
    ) - np.maximum(spots[:, None, :2], labels[None, :, :2])
    lines = sum(
        (cover.lines(kind=kind, rects=spots) for kind in Frequency),
        np.zeros(len(spots)),
    )
    return np.asarray(
        AWAY_COST * np.hypot(*apart.T)
        + LINE_COST * lines
        + RAIL_COST * cover.rail(rects=spots)
        + LABEL_COST * np.maximum(over, 0).prod(axis=2).sum(axis=1),
    )


def draw_notes(*, parent: Element, notes: Sequence[Note]) -> None:
    """Write the notes.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    notes : Sequence[Note]
        The notes.
    """
    group = add(
        parent, 'g', id='trains', font_size=SIZE, fill=INK, **NAME_HALO,
    )
    for note in notes:
        left, top = note.box[:2]
        for number, row in enumerate(note.rows):
            add(
                group, 'text', row, x=left,
                y=top + (number + 0.5) * ROW + BASELINE * SIZE,
            )
