"""Tests for the hand-kept corrections to the layout."""
from pathlib import Path
from typing import Final

import pytest
from shapely import Point

from cfm.corrections import (
    Area,
    BusBox,
    CorrectionError,
    Corrections,
    Join,
    Loop,
    SharedRoute,
    load_corrections,
)

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
JOIN: Final[str] = '[[join]]\nname = "Corner"\npoints = [[1, 2], [3, 4.5]]\n'
COLLAPSE: Final[str] = '[[collapse]]\nname = "Ring"\ninside = [1, 2]\n'
KEEP: Final[str] = '[[keep]]\nname = "Square"\ninside = [3, 4]\n'
BOX: Final[str] = (
    '[[box]]\n'
    'name = "Station"\n'
    'label = ["Station", "Place"]\n'
    'points = [[1, 2]]\n'
    'views = ["main", "hospital"]\n'
)
AREA: Final[str] = (
    '[[by_class]]\n'
    'name = "Middle"\n'
    'centre = [1, 2]\n'
    'radius = 400\n'
    'views = ["centre"]\n'
)
SHARED: Final[str] = (
    '[[shared]]\nname = "Both"\nroutes = ["A2BR:114", "STCB:114"]\n'
)


def write(*, folder: Path, text: str) -> Path:
    """Write a corrections file.

    Parameters
    ----------
    folder : Path
        Where it goes.
    text : str
        What it holds.

    Returns
    -------
    Path
        The file.
    """
    path = folder / 'layout.toml'
    path.write_text(text, encoding='utf-8')
    return path


def test_load_corrections_every_table(tmp_path: Path) -> None:
    """Each kind of table becomes its own kind of correction."""
    text = JOIN + COLLAPSE + KEEP + BOX + AREA + SHARED
    assert load_corrections(path=write(folder=tmp_path, text=text)) == (
        Corrections(
            joins=(Join(name='Corner', points=(Point(1, 2), Point(3, 4.5))),),
            collapses=(Loop(name='Ring', inside=Point(1, 2)),),
            keeps=(Loop(name='Square', inside=Point(3, 4)),),
            boxes=(
                BusBox(
                    name='Station',
                    label=('Station', 'Place'),
                    points=(Point(1, 2),),
                    views=('main', 'hospital'),
                ),
            ),
            areas=(
                Area(
                    name='Middle',
                    centre=Point(1, 2),
                    radius=400,
                    views=('centre',),
                ),
            ),
            shared=(
                SharedRoute(name='Both', routes=('A2BR:114', 'STCB:114')),
            ),
        )
    )


def test_load_corrections_project_file() -> None:
    """The project's own file is read."""
    found = load_corrections(path=CONFIG / 'layout.toml')
    assert [box.label for box in found.boxes] == [
        ('Drummer', 'Street'), ('Station', 'Place'),
    ]
    assert found.boxes[0].views == ('main', 'centre')
    assert found.shared[0].routes == ('A2BR:114', 'STCB:114')


def test_load_corrections_empty_file(tmp_path: Path) -> None:
    """A file with no tables corrects nothing."""
    assert load_corrections(path=write(folder=tmp_path, text='')) == (
        Corrections(
            joins=(), collapses=(), keeps=(), boxes=(), areas=(), shared=(),
        )
    )


@pytest.mark.parametrize(('text', 'problem'), [
    (JOIN.replace('join', 'joins'), 'unknown joins'),
    (f'{JOIN}note = "x"\n', 'unknown join "Corner" note'),
    ('[[join]]\nname = "Corner"\n', 'missing join "Corner" points'),
    (JOIN + '[[join]]\npoints = [[1, 2]]\n', 'missing join 2 name'),
    (JOIN.replace('"Corner"', '7'), 'join 1 name is not text'),
    (JOIN.replace('[3, 4.5]', '[3]'), 'join "Corner" points is not'),
    (JOIN.replace('4.5', 'nan'), 'join "Corner" points is not'),
    (COLLAPSE.replace('[1, 2]', '[1, inf]'), 'collapse "Ring" inside is not'),
    (KEEP.replace('[3, 4]', '[[3, 4]]'), 'keep "Square" inside is not'),
    (AREA.replace('[1, 2]', '["a", 2]'), 'by_class "Middle" centre is not'),
    (AREA.replace('400', '0'), 'by_class "Middle" radius is not'),
    (AREA.replace('400', 'true'), 'by_class "Middle" radius is not'),
    (AREA.replace('400', 'inf'), 'by_class "Middle" radius is not'),
    (AREA.replace('"centre"', '"mian"'), 'by_class "Middle" views is not'),
    (BOX.replace('"main", "hospital"', ''), 'box "Station" views is not'),
    (BOX.replace('["Station", "Place"]', '"Place"'), 'box "Station" label'),
    (SHARED.replace('"STCB:114"', '114'), 'shared "Both" routes is not'),
    (JOIN.replace('[[join]]', '[join]'), 'join is not a list of [[join]]'),
])
def test_load_corrections_refuses(
    tmp_path: Path, text: str, problem: str,
) -> None:
    """A mistake is refused with the path and the name of its entry."""
    path = write(folder=tmp_path, text=text)
    with pytest.raises(CorrectionError) as caught:
        load_corrections(path=path)
    assert str(caught.value).startswith(f'{path}: {problem}')


def test_load_corrections_reports_every_problem(tmp_path: Path) -> None:
    """The error names each entry that has something wrong."""
    text = JOIN.replace('4.5', 'nan') + AREA.replace('400', '-1')
    with pytest.raises(CorrectionError) as caught:
        load_corrections(path=write(folder=tmp_path, text=text))
    for problem in ('join "Corner" points', 'by_class "Middle" radius'):
        assert problem in str(caught.value)
