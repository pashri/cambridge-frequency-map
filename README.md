# Cambridge frequency map

A to-scale bus frequency map of Cambridge, at 1:25,000 on an A1 portrait
sheet.

`config/map.toml` holds the sheet's size, extent and scale, and every
tolerance. Data goes in `data/`, which is not committed.

## Setup

Run every command from the repository root. Install the dependencies with
`uv sync`.

## Data

Download the sources: `osm`, `buses` and `naptan`. Name some to fetch only
those.

```sh
uv run cfm fetch
```

Each is stored as `data/sources/<name>/<date>` with its own suffix, and older
copies are kept. A download that fails its check is dropped and the newest
stored copy stays in use.

Store a file that is already downloaded:

```sh
uv run cfm adopt buses east_anglia.zip --date 2026-12-23
```

## Base map

```sh
uv run cfm base
```

This reads the newest OpenStreetMap extract and writes two tables to
`data/build/`: `base.parquet`, with one row per layer, and `places.parquet`,
with the settlements, stations and Park & Ride sites.

## Streets

```sh
uv run cfm streets
```

This reads the same extract and writes `data/build/streets.parquet`: the
streets that buses can use, cut at every junction, with one row per edge.

## Test fixtures

`tests/fixtures/*.osm.pbf` are small pieces of the OpenStreetMap extract.
Cutting them needs `osmium-tool`:

```sh
uv run python scripts/make_fixtures.py osm
```

They are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
available under the
[Open Database Licence](https://opendatacommons.org/licenses/odbl/1-0/).

## Checks

```sh
uv run pytest
uv run mypy src tests scripts
uv run pylint src tests scripts
uv run isort --check src tests scripts
```
