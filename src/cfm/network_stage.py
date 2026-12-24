"""The command that merges the streets and follows every route on them."""
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import shapely

from cfm.corrections import Corrections, load_corrections
from cfm.drawing import Tables, load_drawable, write_svg
from cfm.linework import draw_network
from cfm.matching import match_pieces, turn_backs
from cfm.network import (
    Network,
    StreetChain,
    chain_table,
    route_pieces,
    save_network,
)
from cfm.records import take_record, write_record
from cfm.settings import Box, Settings, load_settings
from cfm.sheet import grown, sheet_from
from cfm.skeleton import centre_lines
from cfm.tidy import build_network, route_points

logger = logging.getLogger(__name__)


def run_network(*, data: Path, config: Path) -> None:
    """Merge the streets that buses use and follow every route on them.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder, where the new ones
        go too. The page to check them goes in its ``out`` folder.
    config : Path
        Folder of the map's settings and the corrections.
    """
    build = data / 'build'
    record = take_record(paths=network_inputs(build=build, config=config))
    settings = load_settings(path=config / 'map.toml')
    corrections = load_corrections(path=config / 'layout.toml')
    tables = load_drawable(folder=build)
    area = grown(box=settings.sheet.extent, margin=settings.network.margin)
    used = _used_streets(tables=tables, area=area)
    network, chains = _follow_streets(
        tables=tables,
        used=used,
        area=area,
        settings=settings,
        corrections=corrections,
    )
    _write_network(
        network=network, chains=chains, record=record, build=build,
    )
    page = draw_network(
        sheet=sheet_from(settings=settings),
        tables=replace(tables, streets=used),
        network=network,
        corrections=corrections,
        turns=turn_backs(network=network, chains=chains),
    )
    path = data / 'out' / 'network.svg'
    write_svg(root=page, path=path)
    logger.info(
        'network: %d nodes, %d streets, %d pieces of route; wrote %s',
        len(network.nodes), len(network.streets), len(chains), path,
    )


def network_inputs(*, build: Path, config: Path) -> list[Path]:
    """List the files that the network is made from.

    Parameters
    ----------
    build : Path
        Folder of the tables.
    config : Path
        Folder of the map's settings and the corrections.

    Returns
    -------
    list[Path]
        The files that ``network.json`` has the digests of.
    """
    return [
        build / 'streets.parquet',
        build / 'steps.parquet',
        build / 'calls.parquet',
        config / 'layout.toml',
        config / 'map.toml',
    ]


def _used_streets(*, tables: Tables, area: Box) -> gpd.GeoDataFrame:
    """Find the streets that buses use in an area.

    Parameters
    ----------
    tables : Tables
        The streets and the steps.
    area : Box
        The area in metres.

    Returns
    -------
    gpd.GeoDataFrame
        Rows of the streets that touch the area. They are not cut to it.
    """
    streets = tables.streets
    return streets[
        streets['edge_id'].isin(tables.steps['edge_id'])
        & streets.intersects(shapely.box(*area))
    ]


def _follow_streets(
    *,
    tables: Tables,
    used: gpd.GeoDataFrame,
    area: Box,
    settings: Settings,
    corrections: Corrections,
) -> tuple[Network, list[StreetChain]]:
    """Build the network and find every route on it.

    Parameters
    ----------
    tables : Tables
        The streets, and the paths of the routes.
    used : gpd.GeoDataFrame
        Streets that buses use, from `_used_streets`.
    area : Box
        Ground of the network, in metres.
    settings : Settings
        The map's settings.
    corrections : Corrections
        The corrections. One that finds nothing is logged.

    Returns
    -------
    tuple[Network, list[StreetChain]]
        The network and the chains. A piece with no chain is logged.
    """
    pieces = route_pieces(
        steps=tables.steps,
        calls=tables.calls,
        streets=tables.streets,
        area=area,
    )
    network, problems = build_network(
        raw=centre_lines(
            streets=used.geometry, area=area, settings=settings.network,
        ),
        points=route_points(pieces=pieces),
        streets=tables.streets,
        corrections=corrections,
        smooth=settings.network.smooth,
    )
    chains, unmatched = match_pieces(network=network, pieces=pieces)
    for problem in [*problems, *unmatched]:
        logger.warning('%s', problem)
    return network, chains


def _write_network(
    *,
    network: Network,
    chains: Sequence[StreetChain],
    record: dict[str, str],
    build: Path,
) -> None:
    """Write the network, the chains and what they were made from.

    Parameters
    ----------
    network : Network
        The network.
    chains : Sequence[StreetChain]
        The chains.
    record : dict[str, str]
        Digests of the files as they were when read.
    build : Path
        Folder of the tables.
    """
    save_network(network=network, folder=build)
    chain_table(chains=chains).to_parquet(build / 'chains.parquet')
    write_record(record=record, path=build / 'network.json')
