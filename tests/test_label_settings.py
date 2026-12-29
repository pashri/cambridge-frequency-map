"""Tests for loading the settings of the labels."""
from pathlib import Path
from typing import Final

import pytest
from shapely import Point

from cfm.label_settings import District, load_labels
from cfm.settings import SettingsError

LABELS: Final[Path] = Path(__file__).parents[1] / 'config' / 'labels.toml'


def test_load_labels_reads_labels_toml() -> None:
    """Values from each kind of table reach the settings."""
    labels = load_labels(path=LABELS)
    assert labels.tags.number == 2.1
    assert labels.tags.lift == 0.71
    assert labels.tags.part == {'main': 45, 'inset': 60}
    assert labels.tags.rounded == ('SESX:8', 'A2BR:18')
    assert labels.stops.place == 130
    assert labels.names.street == 2.1
    assert labels.names.icon == 3
    assert labels.districts[0] == District(
        name='Arbury', point=Point(544950, 260500),
    )
    assert len(labels.districts) == 3


@pytest.mark.parametrize(
    ('old', 'new', 'named'),
    [
        ('lift = 0.71', '', 'missing tags.lift'),
        ('lift = 0.71', 'lift = 0.71\nraise = 1', 'unknown tags.raise'),
        ('lift = 0.71', 'lift = "high"', 'tags.lift'),
        ('dot = 0.36', 'dot = 0', 'stops.dot'),
        ('inset = 60', '', 'tags.part'),
        ('rounded = ["SESX:8", "A2BR:18"]', 'rounded = "SESX:8"',
         'tags.rounded'),
        ('[names]', '[nmaes]', 'missing names'),
        ('point = [544950, 260500]', 'point = [544950]', 'district "Arbury"'),
        ('name = "Arbury"', '', 'district 1'),
    ],
)
def test_load_labels_names_the_mistake(
    old: str, new: str, named: str, tmp_path: Path,
) -> None:
    """A wrong key or value is named."""
    text = LABELS.read_text(encoding='utf-8')
    assert text.count(old) == 1
    copy = tmp_path / 'labels.toml'
    copy.write_text(text.replace(old, new), encoding='utf-8')
    with pytest.raises(SettingsError) as caught:
        load_labels(path=copy)
    assert named in str(caught.value)


def test_load_labels_without_districts(tmp_path: Path) -> None:
    """The districts can be left out."""
    text = LABELS.read_text(encoding='utf-8').partition('[[district]]')[0]
    copy = tmp_path / 'labels.toml'
    copy.write_text(text, encoding='utf-8')
    assert not load_labels(path=copy).districts
