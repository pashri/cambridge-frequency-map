"""Shared fixtures: small timetable feeds and pieces of OpenStreetMap."""
import io
import shutil
import zipfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Final

import geopandas as gpd
import pytest
from shapely import LineString, Point

from cfm.cli import main
from cfm.network import Network, Street
from cfm.osm import GRID, Extract, read_extract
from cfm.settings import (
    BaseSettings,
    Box,
    Settings,
    StopSettings,
    StreetSettings,
    load_settings,
)
from cfm.sheet import to_grid
from cfm.streets import Graph, build_streets, load_graph
from cfm.timetable import Timetable, load_timetable

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
FIXTURES: Final[Path] = Path(__file__).parent / 'fixtures'
FEED_TABLES: Final[dict[str, str]] = {
    'agency': 'agency_id,agency_name,agency_noc\nA1,Stagecoach,SCCM\n',
    'stops': 'stop_id,stop_name,stop_lat,stop_lon\nS1,Drummer St,52.2,0.12\n',
    'routes': 'route_id,agency_id,route_short_name\nR1,A1,8\n',
    'trips': 'route_id,service_id,trip_id\nR1,WK,T1\n',
    'stop_times': (
        'trip_id,arrival_time,departure_time,stop_id,stop_sequence\n'
        'T1,10:00:00,10:00:00,S1,0\n'
    ),
    'calendar': (
        'service_id,monday,tuesday,wednesday,thursday,friday,saturday,'
        'sunday,start_date,end_date\n'
        'WK,1,1,1,1,1,0,0,20261201,20270131\n'
    ),
}
FEED_STOPS: Final[str] = (
    'stop_id,stop_name,stop_lat,stop_lon\n'
    'S1,Drummer St,52.2,0.12\n'
    'S2,Hills Rd,52.19,0.13\n'
    'FAR,Norwich,52.63,1.3\n'
    'AWAY,Ipswich,52.05,1.15\n'
)


def zip_tables(
    *,
    tables: Mapping[str, str | None],
    compression: int = zipfile.ZIP_DEFLATED,
) -> bytes:
    """Zip the standard tables, with some changed.

    Parameters
    ----------
    tables : Mapping[str, str | None]
        Text by table name. None leaves the table out.
    compression : int
        Compression method of the ``zipfile`` module.

    Returns
    -------
    bytes
        The zip.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression) as archive:
        for name, text in {**FEED_TABLES, **tables}.items():
            if text is not None:
                archive.writestr(f'{name}.txt', text)
    return buffer.getvalue()


@pytest.fixture
def make_feed(tmp_path: Path) -> Callable[..., Path]:
    """Give a function that writes a feed with some tables changed.

    Parameters
    ----------
    tmp_path : Path
        Where the feed goes.

    Returns
    -------
    Callable[..., Path]
        Takes the text of each changed table by keyword, or None to leave
        the table out, and returns the path of the zip.
    """
    def build(**tables: str | None) -> Path:
        """Write the feed.

        Parameters
        ----------
        **tables : str | None
            Text by table name.

        Returns
        -------
        Path
            The zip.
        """
        path = tmp_path / 'feed.zip'
        path.write_bytes(zip_tables(tables=tables))
        return path

    return build


def grid_box(*, west: float, south: float, east: float, north: float) -> Box:
    """Convert the corners of a box to the National Grid.

    Parameters
    ----------
    west, south, east, north : float
        Sides in degrees.

    Returns
    -------
    Box
        Sides in metres.
    """
    eastings, northings = to_grid(
        longitudes=[west, east], latitudes=[south, north],
    )
    return (
        float(eastings[0]),
        float(northings[0]),
        float(eastings[1]),
        float(northings[1]),
    )


def graph_of_streets(
    *,
    nodes: Mapping[int, tuple[float, float]],
    streets: Sequence[tuple[int, int, bool]],
    area: Box,
    folder: Path,
    guideway: Collection[tuple[int, int]] = (),
) -> Graph:
    """Make a graph of straight main roads.

    Parameters
    ----------
    nodes : Mapping[int, tuple[float, float]]
        Position by node id.
    streets : Sequence[tuple[int, int, bool]]
        Start, end and whether a bus can also go from end to start. The
        edge ids are ``<start>-<end>``.
    area : Box
        Ground that routes are fitted in.
    folder : Path
        Where the table goes.
    guideway : Collection[tuple[int, int]]
        Start and end of the streets that are guideway instead.

    Returns
    -------
    Graph
        The graph, with its edges in the order given.
    """
    path = folder / 'streets.parquet'
    gpd.GeoDataFrame(
        [
            {
                'edge_id': f'{start}-{end}',
                'start': start,
                'end': end,
                'kind': (
                    'bus_guideway'
                    if (start, end) in guideway
                    else 'secondary'
                ),
                'forward': True,
                'backward': both_ways,
                'factor': 1.0,
                'geometry': LineString([nodes[start], nodes[end]]),
            }
            for start, end, both_ways in streets
        ],
        crs=GRID,
    ).to_parquet(path)
    return load_graph(path=path, area=area)


@pytest.fixture(scope='session')
def map_settings() -> Settings:
    """Return every setting of map.toml.

    Returns
    -------
    Settings
        The settings.
    """
    return load_settings(path=CONFIG / 'map.toml')


@pytest.fixture(scope='session')
def base_settings() -> BaseSettings:
    """Return the base settings of map.toml.

    Returns
    -------
    BaseSettings
        The settings.
    """
    return load_settings(path=CONFIG / 'map.toml').base


@pytest.fixture(scope='session')
def street_settings() -> StreetSettings:
    """Return the street settings of map.toml.

    Returns
    -------
    StreetSettings
        The settings.
    """
    return load_settings(path=CONFIG / 'map.toml').streets


@pytest.fixture(scope='session')
def stop_settings() -> StopSettings:
    """Return the stop settings of map.toml.

    Returns
    -------
    StopSettings
        The settings.
    """
    return load_settings(path=CONFIG / 'map.toml').stops


@pytest.fixture(scope='session')
def centre_pbf() -> Path:
    """Return the piece of OpenStreetMap around the city centre.

    Returns
    -------
    Path
        A PBF file.
    """
    return FIXTURES / 'centre.osm.pbf'


@pytest.fixture(scope='session')
def centre_box() -> Box:
    """Return the ground the centre piece was cut to.

    Returns
    -------
    Box
        Sides in metres.
    """
    return grid_box(west=0.1105, south=52.1960, east=0.1370, north=52.2095)


@pytest.fixture(scope='session')
def centre_extract(centre_pbf: Path, centre_box: Box) -> Extract:
    """Return the features of the centre piece.

    Parameters
    ----------
    centre_pbf : Path
        The piece.
    centre_box : Box
        Its ground.

    Returns
    -------
    Extract
        The features.
    """
    return read_extract(path=centre_pbf, area=centre_box)


@pytest.fixture(scope='session')
def centre_graph(
    tmp_path_factory: pytest.TempPathFactory,
    centre_extract: Extract,
    centre_box: Box,
    street_settings: StreetSettings,
) -> Graph:
    """Return the street graph of the centre piece.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where its table goes.
    centre_extract : Extract
        Its features.
    centre_box : Box
        Its ground.
    street_settings : StreetSettings
        Street costs.

    Returns
    -------
    Graph
        The graph.
    """
    path = tmp_path_factory.mktemp('centre') / 'streets.parquet'
    build_streets(
        lines=centre_extract.lines, settings=street_settings,
    ).to_parquet(path)
    return load_graph(path=path, area=centre_box)


@pytest.fixture(scope='session')
def south_pbf() -> Path:
    """Return the piece of OpenStreetMap south of the city.

    Returns
    -------
    Path
        A PBF file.
    """
    return FIXTURES / 'south.osm.pbf'


@pytest.fixture(scope='session')
def south_box() -> Box:
    """Return the ground the south piece was cut to.

    Returns
    -------
    Box
        Sides in metres.
    """
    return grid_box(west=0.1050, south=52.1655, east=0.1460, north=52.1800)


@pytest.fixture(scope='session')
def south_extract(south_pbf: Path, south_box: Box) -> Extract:
    """Return the features of the south piece.

    Parameters
    ----------
    south_pbf : Path
        The piece.
    south_box : Box
        Its ground.

    Returns
    -------
    Extract
        The features.
    """
    return read_extract(path=south_pbf, area=south_box)


@pytest.fixture(scope='session')
def south_graph(
    tmp_path_factory: pytest.TempPathFactory,
    south_extract: Extract,
    south_box: Box,
    street_settings: StreetSettings,
) -> Graph:
    """Return the street graph of the south piece.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where its table goes.
    south_extract : Extract
        Its features.
    south_box : Box
        Its ground.
    street_settings : StreetSettings
        Street costs.

    Returns
    -------
    Graph
        The graph.
    """
    path = tmp_path_factory.mktemp('south') / 'streets.parquet'
    build_streets(
        lines=south_extract.lines, settings=street_settings,
    ).to_parquet(path)
    return load_graph(path=path, area=south_box)


@pytest.fixture(scope='session')
def buses_zip() -> Path:
    """Return the piece of the bus timetable.

    Returns
    -------
    Path
        A feed zip.
    """
    return FIXTURES / 'buses.zip'


@pytest.fixture(scope='session')
def naptan_csv() -> Path:
    """Return the NaPTAN rows of the stops in the timetable piece.

    Returns
    -------
    Path
        A CSV file.
    """
    return FIXTURES / 'naptan.csv'


@pytest.fixture(scope='session')
def map_extent() -> Box:
    """Return the ground the map shows.

    Returns
    -------
    Box
        Sides in metres.
    """
    return load_settings(path=CONFIG / 'map.toml').sheet.extent


@pytest.fixture(scope='session')
def timetable(
    buses_zip: Path, naptan_csv: Path, map_extent: Box,
) -> Timetable:
    """Return the timetable piece, loaded.

    Parameters
    ----------
    buses_zip : Path
        The piece.
    naptan_csv : Path
        Its stops in NaPTAN.
    map_extent : Box
        The ground the map shows.

    Returns
    -------
    Timetable
        The timetable.
    """
    return load_timetable(
        buses=buses_zip, naptan=naptan_csv, extent=map_extent,
    )


@pytest.fixture(scope='session')
def stop_at(timetable: Timetable) -> Callable[..., tuple[Point, str]]:
    """Give a function that looks up a stop of the timetable piece.

    Parameters
    ----------
    timetable : Timetable
        The timetable.

    Returns
    -------
    Callable[..., tuple[Point, str]]
        Takes ``stop``, an id, and returns its position and bearing.
    """
    stops = timetable.stops.set_index('stop_id')

    def look_up(*, stop: str) -> tuple[Point, str]:
        """Look up the stop.

        Parameters
        ----------
        stop : str
            Its id.

        Returns
        -------
        tuple[Point, str]
            Its position and bearing.
        """
        return stops.geometry[stop], stops['bearing'][stop]

    return look_up


@pytest.fixture
def load_feed(
    make_feed: Callable[..., Path], tmp_path: Path, map_extent: Box,
) -> Callable[..., Timetable]:
    """Give a function that loads a feed with some tables changed.

    Parameters
    ----------
    make_feed : Callable[..., Path]
        Writes the feed.
    tmp_path : Path
        Where the NaPTAN file goes.
    map_extent : Box
        The ground the map shows.

    Returns
    -------
    Callable[..., Timetable]
        Takes the text of each changed table by keyword.
    """
    naptan = tmp_path / 'naptan.csv'
    naptan.write_text(
        'ATCOCode,CommonName,Street,Bearing\nS1,Drummer St,,N\n',
        encoding='utf-8',
    )

    def load(**tables: str) -> Timetable:
        """Load the feed.

        Parameters
        ----------
        **tables : str
            Text by table name.

        Returns
        -------
        Timetable
            The timetable.
        """
        return load_timetable(
            buses=make_feed(**{'stops': FEED_STOPS, **tables}),
            naptan=naptan,
            extent=map_extent,
        )

    return load


@pytest.fixture(scope='session')
def make_network() -> Callable[..., Network]:
    """Give a function that joins nodes with straight streets.

    Returns
    -------
    Callable[..., Network]
        Takes ``nodes``, positions by node id, and ``streets``, the start
        and end of each street by street id.
    """
    def build(
        nodes: Mapping[int, tuple[float, float]],
        streets: Mapping[int, tuple[int, int]],
    ) -> Network:
        """Make the network.

        Parameters
        ----------
        nodes : Mapping[int, tuple[float, float]]
            Position by node id.
        streets : Mapping[int, tuple[int, int]]
            Start and end by street id.

        Returns
        -------
        Network
            The network.
        """
        return Network(
            nodes={node: Point(place) for node, place in nodes.items()},
            streets={
                street: Street(
                    start=start,
                    end=end,
                    line=LineString([nodes[start], nodes[end]]),
                )
                for street, (start, end) in streets.items()
            },
        )

    return build


@pytest.fixture
def _stored(
    tmp_path: Path, south_pbf: Path, buses_zip: Path, naptan_csv: Path,
) -> None:
    """Store a copy of every source.

    Parameters
    ----------
    tmp_path : Path
        Folder of the data.
    south_pbf : Path
        A piece of OpenStreetMap.
    buses_zip : Path
        A piece of the bus timetable.
    naptan_csv : Path
        Its stops in NaPTAN.
    """
    for name, path in (
        ('osm', south_pbf), ('buses', buses_zip), ('naptan', naptan_csv),
    ):
        assert main([
            '--data', str(tmp_path), 'adopt', name, str(path),
            '--date', '2026-12-23',
        ]) == 0


@pytest.fixture
def small_store(tmp_path: Path, _stored: None) -> list[str]:
    """Return the arguments that point to the small sources.

    Parameters
    ----------
    tmp_path : Path
        Folder of the data.
    _stored : None
        Puts the sources there.

    Returns
    -------
    list[str]
        What goes before the name of a command.
    """
    return ['--data', str(tmp_path), '--config', str(CONFIG)]


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """Return a copy of the map's settings to change.

    Parameters
    ----------
    tmp_path : Path
        Where the copy goes.

    Returns
    -------
    Path
        The folder.
    """
    return Path(shutil.copytree(CONFIG, tmp_path / 'config'))


@pytest.fixture
def fitted_store(small_store: list[str], config: Path) -> list[str]:
    """Run every command that comes before the network.

    Parameters
    ----------
    small_store : list[str]
        Arguments that point to the small sources.
    config : Path
        A copy of the settings. Its layout has no corrections.

    Returns
    -------
    list[str]
        What goes before the name of a command.
    """
    (config / 'layout.toml').write_text('', encoding='utf-8')
    arguments = [*small_store, '--config', str(config)]
    for command in ('base', 'landmarks', 'streets', 'timetable', 'paths'):
        assert main([*arguments, command]) == 0
    return arguments


def warnings_in(*, caplog: pytest.LogCaptureFixture) -> list[str]:
    """List the warnings, but for those of patterns with no chain.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        What was logged. The small sources have two patterns that go round
        a loop too far from the network to follow.

    Returns
    -------
    list[str]
        The other warnings, in order.
    """
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelname == 'WARNING'
        and not record.getMessage().endswith('are not joined within 700 m')
    ]
