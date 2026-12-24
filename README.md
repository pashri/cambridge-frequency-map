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

## Timetable

```sh
uv run cfm timetable
```

This reads the newest copy of all three sources and writes to `data/build/`:

- `patterns.parquet`: one row per list of stops that a route serves, with its
  trips on each day of the week
- `stops.parquet`: the stops
- `week.json`: the week used, and the versions of the timetable and the
  OpenStreetMap extract

The week is the first with no bank holiday, with Monday to Friday in term, and
with the same local buses on Tuesday, Wednesday and Thursday.
`config/terms.toml` holds Cambridgeshire's
[school terms](https://www.cambridgeshire.gov.uk/residents/children-and-families/schools-learning/school-term-dates-closures).
Name any day to use its week instead, if the timetable covers all of it:

```sh
uv run cfm timetable --week 2027-01-20
```

## Paths

```sh
uv run cfm paths
```

This reads the tables of `streets` and `timetable` with the newest bus
timetable and OpenStreetMap extract, fits every pattern to the streets and
writes to `data/build/`:

- `steps.parquet`: the street edges of each leg, in order of travel
- `calls.parquet`: the place on the streets of each stop
- `checks.parquet`: what each pattern was fitted to, how far it agrees with
  OpenStreetMap, and any problems

A pattern follows its shape in the timetable. One with no shape, or with a
shape that misses its stops or is far too long, takes the cheapest streets
from stop to stop.

A path is compared with the bus route relations in OpenStreetMap that have the
same number and operator, no missing streets and no gaps. It agrees when enough
of its length within the sheet is on the closest one, and is unchecked when
there is none.

`config/overrides.toml` corrects a route by hand. Each `[[via]]` names an
operator, a route, two stops that follow each other and the points to pass
between them. The command warns of any that no longer match a route or that
repeat a leg. One that cannot be followed is left out, and `checks.parquet`
says so.

## Test fixtures

`tests/fixtures/*.osm.pbf` are small pieces of the OpenStreetMap extract.
Cutting them needs `osmium-tool`:

```sh
uv run python scripts/make_fixtures.py osm
```

They are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
available under the
[Open Database Licence](https://opendatacommons.org/licenses/odbl/1-0/).

`tests/fixtures/buses.zip` is a few routes of the bus timetable, and
`tests/fixtures/naptan.csv` has their stops:

```sh
uv run python scripts/make_fixtures.py buses
```

They contain public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## Checks

```sh
uv run pytest
uv run mypy src tests scripts
uv run pylint src tests scripts
uv run isort --check src tests scripts
```
