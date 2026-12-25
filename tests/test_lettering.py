"""Tests for drawing the stops, the names and the tags."""
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import pytest

from cfm.frequency import Frequency
from cfm.label_settings import LabelSettings, load_labels
from cfm.lettering import draw_stops
from cfm.settings import Settings
from cfm.stop_marks import Dot, StopMark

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
