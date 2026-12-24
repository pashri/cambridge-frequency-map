# Cambridge frequency map

A to-scale bus frequency map of Cambridge, at 1:25,000 on an A1 portrait
sheet.

It shows the streets, railways, water and green space of the city and the
villages around it, with every bus and coach route that stops there in one
normal week of term. Each route is a thin line along the streets it uses. The
lines do not show how often buses run. A proof sheet lists the routes whose
streets need checking by eye.

Data goes in `data/`, which is not committed.

## Setup

Run every command from the repository root. Install the dependencies with
`uv sync`.

## Build

```sh
uv run cfm build --refresh
```

This downloads the sources, then runs `base`, `streets`, `timetable`, `paths`,
`draw` and `proof` in that order. It writes the map to `data/out/map.svg` and
the proof sheet to `data/out/proof/index.html`. The stages take about two
minutes.

Leave out `--refresh` to build from the stored sources. The same sources and
settings give the same files. Add `--week` with any day to use the week it is
in, as for `timetable` below.

Each stage is also a command of its own. One that lacks a table says which
command to run first.

## Settings

These files are in `config/`:

- `map.toml`: the sheet's size, extent and scale, and every tolerance
- `terms.toml`: school terms and half-term breaks
- `overrides.toml`: corrections to the streets a route uses

### Correct a route

Add a `[[via]]` table to `config/overrides.toml`:

```toml
[[via]]
operator = "WHIP"
route = "U1"
from = "0500CCITY417"
to = "0500CCITY419"
points = [[544870, 257790]]
note = "Silver Street, not Mill Lane"
```

- `operator` and `route` are the operator's code and the route number.
- `from` and `to` are the ids of two stops that the route serves one after the
  other. The other direction needs a table of its own.
- `points` are the places to pass between them, in order, as eastings and
  northings in metres on the National Grid (EPSG:27700).
- `note` says what it puts right.

Every key is needed. The proof sheet gives the codes, the stop ids and a grid
to read points from. Then run:

```sh
uv run cfm paths
uv run cfm draw
uv run cfm proof
```

## Sources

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

The command warns of any override that no longer matches a route, that repeats
a leg, that cannot be followed or that is for a leg off the map. One that
cannot be followed is left out, and `checks.parquet` says so.

## Map

```sh
uv run cfm draw
```

This reads every table in `data/build/` and writes `data/out/map.svg`: the
base map with one thin line per route, at true size. Coaches are dashed. The
colours only tell neighbouring routes apart.

## Proof sheet

```sh
uv run cfm proof
```

This reads the same tables and writes a web page to `data/out/proof/`. Open
`index.html` in a browser. It has every route with a path that was guessed,
that has a problem, that disagrees with OpenStreetMap or that uses an
override, with a map of each direction and the streets between each stop and
the next. It says how many of a route's stopping patterns are shown and why
the others are not. The page ends with an empty override to copy to
`config/overrides.toml`.

## Test fixtures

`tests/fixtures/*.osm.pbf` are small pieces of the OpenStreetMap extract.
Cutting them needs `osmium-tool`:

```sh
uv run python scripts/make_fixtures.py osm
```

`tests/fixtures/buses.zip` is a few routes of the bus timetable, and
`tests/fixtures/naptan.csv` has their stops:

```sh
uv run python scripts/make_fixtures.py buses
```

## Credits and licences

- Streets, base map and route checks: ©
  [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
  available under the
  [Open Database Licence](https://opendatacommons.org/licenses/odbl/1-0/).
  The extract is from [Geofabrik](https://download.geofabrik.de/).
- Bus timetable: the Department for Transport's
  [Bus Open Data Service](https://www.bus-data.dft.gov.uk/).
- Stops: [NaPTAN](https://beta-naptan.dft.gov.uk/), from the Department for
  Transport.

The timetable and the stops contain public sector information licensed under
the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

The files in `tests/fixtures/` are pieces of the same data, under the same
licences.

## Checks

```sh
uv run pytest
uv run mypy src tests scripts
uv run pylint src tests scripts
uv run isort --check src tests scripts
```

With the sources of 2026-12-23 in `data/sources/`, check a whole build against
its known routes and stations:

```sh
uv run pytest -m data
```
