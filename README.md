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

## Checks

```sh
uv run pytest
uv run mypy src tests
uv run pylint src tests
uv run isort --check src tests
```
