"""Tests for the poster and the words round the map."""
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element, SubElement, tostring

import pytest

from cfm.drawing import CREDIT, Week
from cfm.elements import add
from cfm.frequency import Frequency
from cfm.furniture import draw_credits
from cfm.icon_marks import GLYPHS, WORDS
from cfm.icons import IconKind
from cfm.label_settings import LabelSettings, load_labels
from cfm.poster import INSETS, PosterParts, draw_poster
from cfm.poster_settings import PosterSettings, load_poster
from cfm.route_list import Entry, TagStyle, draw_list, list_routes
from cfm.settings import Settings, SettingsError
from cfm.sheet import Sheet
from cfm.signs import Sign

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
LABELS: Final[LabelSettings] = load_labels(path=CONFIG / 'labels.toml')
WEEK: Final[Week] = {
    'monday': '2027-02-08', 'feed_version': '20270203_053954',
    'extract_time': '2027-02-01T21:21:12Z',
}
FEW: Final = Frequency.FEW
ENTRIES: Final[tuple[Entry, ...]] = (
    Entry('A:1', Frequency.FREQUENT, 'Oak – Elm', 'every 10 min'),
    Entry('A:2', FEW, 'Oak – Ash', '4 a day'),
    Entry('B:2', FEW, 'Elm – Ash', '2 a day'),
)
SIGNS: Final[dict[str, Sign]] = {
    'A:1': Sign('1', 'e', False, 3), 'A:2': Sign('2', 's', False, 3),
    'B:2': Sign('2', '', True, 3),
}


def drawing_of(*, sheet: Sheet) -> Element:
    """Make a small drawing like those of the map.

    Parameters
    ----------
    sheet : Sheet
        Its sheet.

    Returns
    -------
    Element
        The root, with a clip, a name along a street and the credit.
    """
    root = Element('svg', {'width': f'{sheet.width}mm'})
    defs = SubElement(root, 'defs')
    add(add(defs, 'clipPath', id='frame'), 'rect', x=0)
    add(defs, 'path', id='street-1', d='M0 0L1 1')
    content = add(root, 'g', clip_path='url(#frame)')
    add(add(content, 'text'), 'textPath', 'Elm Street', href='#street-1')
    add(root, 'text', CREDIT)
    return root


@pytest.fixture(name='poster')
def _poster(map_settings: Settings) -> tuple[Element, list[str]]:
    """Return a poster of small drawings, and its problems.

    Parameters
    ----------
    map_settings : Settings
        The map's settings.

    Returns
    -------
    tuple[Element, list[str]]
        The root and the problems.
    """
    sheet = Sheet(
        width=90, height=166, extent=(0, 0, 900, 1600), scale=10000,
        origin=(0, 0),
    )
    main = Sheet(
        width=594, height=841, extent=(0, 0, 13500, 14300), scale=25000,
        origin=(27, 27),
    )
    return draw_poster(
        drawings={
            'main': (main, drawing_of(sheet=main)),
            **{name: (sheet, drawing_of(sheet=sheet)) for name in INSETS},
        },
        parts=PosterParts(
            words=PosterSettings(
                title='A map', subtitle='Of buses',
                captions={'centre': 'Middle'}, ends={}, places={},
                between={},
            ),
            entries=ENTRIES,
            style=TagStyle(
                signs=SIGNS, tags=LABELS.tags, lines=map_settings.lines,
            ),
            labels=LABELS,
            week=WEEK,
        ),
    )


def test_draw_poster_names_are_apart(
    poster: tuple[Element, list[str]],
) -> None:
    """Every id is there once, and every reference finds its own drawing."""
    root, problems = poster
    assert not problems
    text = tostring(root, encoding='unicode')
    ids = re.findall(r'\bid="([^"]*)"', text)
    assert len(ids) == len(set(ids))
    found = re.findall(r'url\(#([^)]*)\)|href="#([^"]*)"', text)
    assert {one or two for one, two in found} == {
        f'{prefix}{name}'
        for prefix in ('', 'centre-', 'station-', 'hospital-')
        for name in ('frame', 'street-1')
    } <= set(ids)


def test_draw_poster_insets(poster: tuple[Element, list[str]]) -> None:
    """The insets are in their places, cut at the frame."""
    nested = poster[0].findall('svg')
    assert [(svg.get('x'), svg.get('y')) for svg in nested] == [
        ('27', '655'), ('174', '655'), ('271', '655'),
    ]
    assert {svg.get('viewBox') for svg in nested} == {'0 0 90 160'}
    assert {svg.get('height') for svg in nested} == {'160'}


def test_draw_poster_words(poster: tuple[Element, list[str]]) -> None:
    """The heading, the credits and the scales have the build's values."""
    words = [text.text or '' for text in poster[0].iter('text')]
    assert CREDIT not in words
    assert {'A map', 'Of buses', 'Middle', 'Routes'} <= set(words)
    assert (
        'Tuesday to Thursday, 10:00 to 15:00, in the week of 8 February 2027'
    ) in words
    credit = ' '.join(words)
    assert 'Extract of 1 February 2027.' in credit
    assert 'file created 3 February 2027;' in credit
    assert 'openstreetmap.org/copyright' in credit
    assert {'Map, 1:25,000', '1 km', 'Insets, 1:10,000', '500 m'} <= set(
        words,
    )


@pytest.mark.parametrize(
    ('version', 'words'),
    [
        ('20270203_053954', 'Service, file created 3 February 2027; the'),
        ('2027-02-03', 'Service, file created 3 February 2027; the'),
        ('v12', 'Service; the'), ('', 'Service; the'),
    ],
)
def test_draw_credits_dates(version: str, words: str) -> None:
    """A date that the data does not have is left out."""
    root = Element('svg')
    draw_credits(parent=root, at=(0, 0), week={
        'monday': '2027-02-08', 'feed_version': version, 'extract_time': '',
    })
    text = ' '.join(line.text or '' for line in root.iter('text'))
    assert words in text and 'Extract of' not in text


def test_draw_poster_key(
    poster: tuple[Element, list[str]], map_settings: Settings,
) -> None:
    """The key has the lines and the tags as they are on the map."""
    key = next(
        group for group in poster[0].iter('g') if group.get('id') == 'key'
    )
    strokes = {
        (path.get('stroke'), path.get('stroke-width'))
        for path in key.iter('path')
    }
    lines = map_settings.lines
    assert strokes >= {
        (lines.colours[kind], str(lines.widths[kind])) for kind in Frequency
    }
    assert [
        tag.get('data-route')
        for tag in key.iter('g')
        if tag.get('class') == 'tag'
    ] == ['A:1', 'A:2', 'B:2']
    glyphs = [path.get('d') for path in key.iter('path')]
    words = [text.text for text in key.iter('text')]
    for kind in IconKind:
        assert GLYPHS[kind] in glyphs and WORDS[kind] in words


def test_list_routes() -> None:
    """Numbers come before letters, and wrong ends are named."""
    names = ['A:X3', 'A:13A', 'B:8', 'A:8', 'A:PR1', 'A:13', 'A:B', 'A:2']
    entries, problems = list_routes(
        words=dict.fromkeys(names, 'every hour'),
        kinds=dict.fromkeys(names, FEW),
        ends={**dict.fromkeys(names[1:], 'Oak – Elm'), 'A:99': 'Ash – Oak'},
    )
    assert [entry.route for entry in entries] == [
        'A:2', 'A:8', 'B:8', 'A:13', 'A:13A', 'A:B', 'A:PR1', 'A:X3',
    ]
    assert problems == [
        'poster.toml has no ends for A:X3',
        'poster.toml has ends for routes that are not on the map: A:99',
    ]


@pytest.mark.parametrize(
    ('ends', 'count', 'problems'),
    [
        ('Oak – Elm', 2, []),
        ('Oak – ' + 'Elm ' * 30, 1, [
            'poster: the ends of A:1 are too long for the list',
        ]),
        ('Oak – Elm', 60, ['poster: the list of the routes is too long']),
    ],
)
def test_draw_list_that_does_not_fit(
    ends: str, count: int, problems: list[str], map_settings: Settings,
) -> None:
    """A row that is too wide and a list that is too long are named."""
    root = Element('svg')
    assert draw_list(
        parent=root,
        entries=[Entry('A:1', FEW, ends, '4 a day')] * count,
        box=(400, 600, 509, 760),
        style=TagStyle(
            signs=SIGNS, tags=LABELS.tags, lines=map_settings.lines,
        ),
    ) == problems
    assert all(
        float(rect.get('y', 0)) + float(rect.get('height', 0)) < 760.5
        for rect in root.iter('rect')
    )


def test_load_poster_of_the_map() -> None:
    """The file of the map has a caption for each inset."""
    words = load_poster(path=CONFIG / 'poster.toml')
    assert words.captions.keys() == INSETS.keys()
    assert words.ends['SCCM:3'] == 'Barnwell – Fulbourn (Superstore)'


@pytest.mark.parametrize(
    ('old', 'new', 'problem'),
    [
        ('title = "Map"', '', 'missing title'),
        ('title = "Map"', 'title = 1', 'title is not a text'),
        ('title = "Map"', 'title = "Map"\nnote = "x"', 'unknown note'),
        ('"A:1" = "Oak"', '"A:1" = ""', 'ends is not a table of texts'),
        ('["Oak", "Elm"]', '["Oak"]', 'between is not a table of pairs'),
        ('["Oak Road", "Ash"]', '[]', 'places is not a table of lists'),
    ],
)
def test_load_poster_wrong(
    write: Callable[[str], Path], old: str, new: str, problem: str,
) -> None:
    """Each mistake is named."""
    text = (
        'title = "Map"\nsubtitle = "Buses"\n[captions]\ncentre = "Middle"\n'
        '[ends]\n"A:1" = "Oak"\n[places]\n"Oak" = ["Oak Road", "Ash"]\n'
        '[between]\n"A:1" = ["Oak", "Elm"]\n'
    )
    words = load_poster(path=write(text))
    assert words.title == 'Map'
    assert words.between == {'A:1': (('Oak Road', 'Ash'), ('Elm',))}
    with pytest.raises(SettingsError, match=problem):
        load_poster(path=write(text.replace(old, new)))


@pytest.fixture(name='write')
def _write(tmp_path: Path) -> Callable[[str], Path]:
    """Return a way to write a file.

    Parameters
    ----------
    tmp_path : Path
        A folder.

    Returns
    -------
    Callable[[str], Path]
        Takes the text and returns the file.
    """
    def write(text: str) -> Path:
        path = tmp_path / 'poster.toml'
        path.write_text(text, encoding='utf-8')
        return path

    return write
