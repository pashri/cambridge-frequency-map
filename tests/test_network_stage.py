"""Tests for the network command."""
import json
from pathlib import Path
from typing import Any, Final
from xml.etree.ElementTree import parse

import geopandas as gpd
import pandas as pd
import pytest
from conftest import warnings_in
from shapely import box

from cfm.cli import main
from cfm.network import Network, load_network
from cfm.network_stage import network_inputs
from cfm.records import stale
from cfm.settings import Box
from cfm.sheet import grown
from cfm.tidy import build_network

SVG: Final[str] = '{http://www.w3.org/2000/svg}'


def test_network_writes_tables_and_page(
    tmp_path: Path, fitted_store: list[str],
) -> None:
    """The network command writes joined chains, digests and a page."""
    assert main([*fitted_store, 'network']) == 0
    build = tmp_path / 'build'
    network = load_network(folder=build)
    chains = pd.read_parquet(build / 'chains.parquet')
    assert network.nodes and not chains.empty
    assert set(chains['street']) <= set(network.streets)
    record = json.loads((build / 'network.json').read_text(encoding='utf-8'))
    assert set(record) == {
        'streets.parquet', 'steps.parquet', 'calls.parquet', 'layout.toml',
        'map.toml',
    }
    page = (tmp_path / 'out' / 'network.svg').read_text(encoding='utf-8')
    assert page.count('<title>') >= len(network.nodes)


def test_network_page_shows_the_used_streets(
    tmp_path: Path, fitted_store: list[str], map_extent: Box,
) -> None:
    """The page has the whole of each used street near the sheet."""
    assert main([*fitted_store, 'network']) == 0
    build = tmp_path / 'build'
    streets = gpd.read_parquet(build / 'streets.parquet')
    steps = pd.read_parquet(build / 'steps.parquet')
    used = streets[streets['edge_id'].isin(steps['edge_id'])]
    near = used.intersects(box(*grown(box=map_extent, margin=500)))
    page = parse(tmp_path / 'out' / 'network.svg')
    drawn = page.find(f".//{SVG}g[@id='used-streets']/{SVG}path")
    assert drawn is not None
    assert drawn.get('d', '').count('M') == near.sum() < len(streets)


def test_network_pattern_without_a_path(
    tmp_path: Path,
    fitted_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A pattern with no steps is left out, with no warning."""
    build = tmp_path / 'build'
    patterns = set(pd.read_parquet(build / 'patterns.parquet')['pattern_id'])
    fitted = set(pd.read_parquet(build / 'steps.parquet')['pattern_id'])
    assert len(patterns - fitted) > len(fitted)
    caplog.clear()
    assert main([*fitted_store, 'network']) == 0
    assert not warnings_in(caplog=caplog)
    assert not any(
        pattern_id in caplog.text for pattern_id in patterns - fitted
    )
    chains = pd.read_parquet(build / 'chains.parquet')
    assert set(chains['pattern_id']) <= fitted


def test_network_without_steps(
    tmp_path: Path,
    fitted_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no paths it says which command to run."""
    (tmp_path / 'build' / 'steps.parquet').unlink()
    caplog.clear()
    assert main([*fitted_store, 'network']) == 1
    assert [record.getMessage() for record in caplog.records] == [
        'network: no steps.parquet; run cfm paths',
    ]


def test_network_stale_correction(
    config: Path,
    fitted_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A correction that finds nothing is a warning, not a failure."""
    (config / 'layout.toml').write_text(
        '[[collapse]]\nname = "Gone"\ninside = [540000, 264000]\n',
        encoding='utf-8',
    )
    caplog.clear()
    assert main([*fitted_store, 'network']) == 0
    assert warnings_in(caplog=caplog) == [
        'collapse "Gone": no loop to shrink',
    ]


def test_network_missing_layout(
    config: Path, fitted_store: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """A layout file that is not there is named."""
    (config / 'layout.toml').unlink()
    caplog.clear()
    assert main([*fitted_store, 'network']) == 1
    assert [record.getMessage() for record in caplog.records] == [
        f'{config / "layout.toml"}: No such file or directory',
    ]


def test_stale_after_a_change(
    tmp_path: Path, config: Path, fitted_store: list[str],
) -> None:
    """The record is stale once any file it was made from has changed."""
    assert main([*fitted_store, 'network']) == 0
    build = tmp_path / 'build'
    record = build / 'network.json'
    paths = network_inputs(build=build, config=config)
    assert not stale(record=record, paths=paths)
    for path in paths:
        before = path.read_bytes()
        path.write_bytes(before + b'\n')
        assert stale(record=record, paths=paths)
        path.write_bytes(before)
    assert not stale(record=record, paths=paths)


def test_stale_after_a_change_during_the_run(
    tmp_path: Path,
    config: Path,
    fitted_store: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A correction saved while the network is built makes it stale."""
    def save_and_build(**inputs: Any) -> tuple[Network, list[str]]:
        """Change the corrections, then build from those already read.

        Parameters
        ----------
        **inputs : Any
            What `build_network` takes.

        Returns
        -------
        tuple[Network, list[str]]
            What it gives.
        """
        (config / 'layout.toml').write_text('# later', encoding='utf-8')
        return build_network(**inputs)

    monkeypatch.setattr('cfm.network_stage.build_network', save_and_build)
    assert main([*fitted_store, 'network']) == 0
    build = tmp_path / 'build'
    assert stale(
        record=build / 'network.json',
        paths=network_inputs(build=build, config=config),
    )
