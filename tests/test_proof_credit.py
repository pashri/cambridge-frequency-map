"""Tests for the credit on the proof sheet."""
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd

from cfm.drawing import Tables
from cfm.osm import GRID
from cfm.proof import DAYS, write_proof

CREDIT: Final[str] = (
    'Map data <a href="https://www.openstreetmap.org/copyright">'
    '© OpenStreetMap contributors</a>'
)


def test_write_proof_credits_openstreetmap(tmp_path: Path) -> None:
    """The page credits OpenStreetMap, even with no route on it."""
    empty = gpd.GeoDataFrame(geometry=[], crs=GRID)
    write_proof(
        tables=Tables(
            base=empty,
            places=empty,
            streets=empty,
            stops=empty,
            patterns=pd.DataFrame({
                'pattern_id': ['p'],
                'operator': ['WHIP'],
                'route': ['U1'],
                'coach': [False],
                **dict.fromkeys(DAYS, [1]),
            }),
            week={
                'monday': '2027-01-04', 'feed_version': '', 'extract_time': '',
            },
            steps=pd.DataFrame(columns=['pattern_id']),
            calls=pd.DataFrame(columns=['pattern_id']),
            checks=pd.DataFrame({
                'pattern_id': ['p'],
                'source': ['shape'],
                'shape_gap': [0.0],
                'verdict': ['agrees'],
                'problems': [()],
                'via': [False],
            }),
        ),
        extent=(0, 0, 1000, 1000),
        folder=tmp_path,
    )
    text = (tmp_path / 'index.html').read_text(encoding='utf-8')
    assert text.count(CREDIT) == 1
