"""Cut the test fixtures from the stored downloads."""
import argparse
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import osmium

from cfm.settings import Box, load_settings
from cfm.sources import SourceName, latest

OSM_BOXES: Final[dict[str, Box]] = {  # degrees
    'centre': (0.1105, 52.1960, 0.1370, 52.2095),
    'south': (0.1050, 52.1655, 0.1460, 52.1800),
}
OSM_FILTERS: Final[tuple[str, ...]] = (
    'w/railway=rail,proposed',
    'w/waterway=river',
    'a/landuse=residential',
    'a/leisure=park',
    'a/natural=water',
    'a/amenity=parking',
    'n/place',
    'n/railway=station',
)


def street_filter(*, kinds: Iterable[str]) -> str:
    """Write the filter that keeps streets and their link roads.

    Parameters
    ----------
    kinds : Iterable[str]
        Values of the ``highway`` tag.

    Returns
    -------
    str
        An osmium-tool filter expression.
    """
    values = [value for kind in kinds for value in (kind, f'{kind}_link')]
    return f'w/highway={",".join(values)}'


def cut_osm(*, source: Path, target: Path, box: Box, streets: str) -> None:
    """Cut one piece out of an OSM extract.

    Parameters
    ----------
    source : Path
        The extract.
    target : Path
        File to write.
    box : Box
        Ground to keep, in degrees. Ways that touch it are kept whole.
    streets : str
        Filter for the streets.
    """
    time = osmium.FileProcessor(str(source)).header.get('timestamp')
    with tempfile.TemporaryDirectory() as folder:
        piece = Path(folder) / 'piece.osm.pbf'
        subprocess.run(
            [
                'osmium', 'extract', '--strategy', 'complete_ways',
                '--bbox', ','.join(map(str, box)),
                '--output', str(piece), str(source),
            ],
            check=True,
        )
        subprocess.run(
            [
                'osmium', 'tags-filter', '--overwrite',
                '--output-header', f'osmosis_replication_timestamp={time}',
                '--output', str(target),
                str(piece), streets, *OSM_FILTERS,
            ],
            check=True,
        )


def make_osm(*, store: Path, out: Path, config: Path) -> None:
    """Cut every OSM fixture.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    out : Path
        Folder to write to.
    config : Path
        Folder of the map's settings.
    """
    settings = load_settings(path=config / 'map.toml')
    for name, box in OSM_BOXES.items():
        cut_osm(
            source=latest(store=store, name=SourceName.OSM),
            target=out / f'{name}.osm.pbf',
            box=box,
            streets=street_filter(kinds=settings.streets.factors),
        )


def main() -> None:
    """Cut the fixtures named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['osm'])
    parser.add_argument('--store', type=Path, default=Path('data/sources'))
    parser.add_argument('--out', type=Path, default=Path('tests/fixtures'))
    parser.add_argument('--config', type=Path, default=Path('config'))
    args = parser.parse_args()
    make_osm(store=args.store, out=args.out, config=args.config)


if __name__ == '__main__':
    main()
