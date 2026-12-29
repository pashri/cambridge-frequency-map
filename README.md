# Cambridge frequency map

A to-scale bus frequency map of Cambridge, at 1:25,000 on an A1 portrait
sheet.

It shows the streets, railways, water and green space of the city and the
villages around it, with every bus and coach route that stops there in one
normal week of term. The colour and the width of a line say how often buses run
in the middle of a weekday, and lines on one street are side by side. Three
insets at 1:10,000 show the city centre, the station and the hospital. Every line has tags with its
route number, and the stops, the streets with buses and the places are marked.
Each line that goes on past the edge has an arrow and the place it goes to. The
A1 poster has the map, the insets and a list of every route. The
[web page](https://pashri.github.io/cambridge-frequency-map/) also has the
evening, Saturday and Sunday, and says how often each route runs. A proof sheet
lists the routes whose streets need checking by eye.

Data goes in `data/`, which is not committed.

## Setup

Run every command from the repository root. Install the dependencies with
`uv sync`.

## Build

```sh
uv run cfm build --refresh
```

This downloads the sources, then runs `base`, `landmarks`, `streets`, `timetable`,
`paths`, `network`, `counts`, `draw` and `proof` in that order. It writes the map and its
insets to `data/out/` and the proof sheet to `data/out/proof/index.html`. The
stages take about three minutes.

Leave out `--refresh` to build from the stored sources. The same sources and
settings give the same files. Add `--week` with any day to use the week it is
in, as for `timetable` below.

Each stage is also a command of its own, and writes a record of the settings
and tables that it read, such as `data/build/paths.json`. When a table is
missing, or a settings file or an earlier table has changed since, the later
commands stop and name the first command to run again. Run that one and try
again, until nothing is named. For `map.toml`, `base`, `landmarks`, `streets`,
`timetable` and `paths` only ask to run again when a group that they read has changed.
`network` and `counts` ask after any change to it.

New downloads do not make a table out of date. Run `build` to use them. `paths`
needs the bus timetable that `timetable` read, so after a newer one is stored it
stops and says to run `timetable` first.

## Settings

These files are in `config/`:

- `map.toml`: the sheet's size, extent and scale, and every tolerance
- `terms.toml`: school terms and half-term breaks
- `overrides.toml`: corrections to the streets a route uses
- `layout.toml`: corrections to how the lines are laid out
- `labels.toml`: sizes of the tags, the stops, the names and the icons, the routes whose
  tags have round ends, and districts that OpenStreetMap does not have
- `landmarks.toml`: hospitals, campuses, shops and greens to name
- `icons.toml`: churches, museums, supermarkets and the like to mark with an
  icon
- `poster.toml`: words of the poster, and the ends of each route
- `edge.toml`: places that the lines go to past the edge
- `web.toml`: times of day of the web page, and the names of the operators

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
uv run cfm network
uv run cfm counts
uv run cfm draw
uv run cfm proof
```

### Correct the layout

Add a table to `config/layout.toml`:

```toml
[[join]]
name = "Mitcham's Corner"
points = [[545189, 259453], [545319, 259494]]

[[collapse]]
name = "Quy Interchange"
inside = [551497, 259643]

[[keep]]
name = "A small square"
inside = [544870, 257790]

[[box]]
name = "Station Place"
label = ["Station", "Place"]
points = [[546043, 257067], [546034, 256955]]
views = ["main", "station"]

[[by_class]]
name = "Around Drummer Street"
centre = [545260, 258380]
radius = 400
views = ["centre"]

[[shared]]
name = "114, run by two operators"
routes = ["A2BR:114", "STCB:114"]
```

- `[[join]]` makes one junction of several. `points` has a point within 60 m of
  each.
- `[[collapse]]` shrinks a loop of streets to one junction. `inside` is a point
  within the loop, which is at most 1,200 m round.
- `[[keep]]` stops a loop from being shrunk. `inside` is a point within it.
- `[[box]]` draws several junctions as one white box with a label, and lines end
  at its edge. `points` has a point within 60 m of each junction, and `label`
  has the lines of the text.
- `[[by_class]]` gives each class one line, not each route, on the streets under
  600 m whose middle is within `radius` metres of `centre`. It is for the
  insets: the main map chooses for itself.
- `[[shared]]` counts several routes as one, under the name of the first.
  `routes` has the operator's code and the route number of each. Routes with
  different numbers share a line, and each has a tag where it runs.
- `views` are the drawings that a box or an area is in: `main`, `centre`,
  `station` and `hospital`.
- `name` is the place or the route, for messages.

Points are eastings and northings in metres on the National Grid (EPSG:27700).
Every key is needed. To read one off, open `data/out/network.svg` in a browser
and hold the pointer over a junction. Then run:

```sh
uv run cfm network
uv run cfm counts
uv run cfm draw
```

### Change the labels

Sizes in `config/labels.toml` are in mm on the sheet, and `place`, `reach` and
`side` of `[stops]` are in metres on the ground.

- `rounded` lists the routes whose tags have round ends, by operator's code and
  number. It tells two routes with the same number apart.
- `[[district]]` adds the name of a part of the city. `name` is what it says,
  and `point` is the middle of it, as an easting and a northing.

Then run `uv run cfm draw`.

### Name a landmark

Add a table to `config/landmarks.toml`:

```toml
[[landmark]]
name = "Addenbrooke's Hospital"
osm = ["Addenbrooke's Hospital (Main building)"]
shape = "outline"
```

`osm` has the names of its features in OpenStreetMap. A feature
much smaller than the largest of them is left out. `shape` is `outline` to draw
them, `filled` to draw them without their holes, `buildings` to draw the
buildings in them, or `none` for a name only. The other keys can be left out:

- `short`: another name, for where the first has no room
- `box`: west, south, east and north in metres to look in, when two places have
  one name. Without `osm`, the landmark is the buildings in the box
- `least`: size in square metres of the smallest building drawn, 150 if left
  out
- `green`: `true` for a green or a garden
- `first`: `true` to place the name before those of the villages, and let it be
  further away

Then run `uv run cfm landmarks` and `uv run cfm draw`. `draw` lists the
landmarks that have no room for a name.

### Add an icon

Add names to a table of `config/icons.toml`, or add another table:

```toml
[[icon]]
kind = "church"
tags = ["amenity=place_of_worship"]
osm = ["Holy Trinity", "Round Church"]
```

`kind` is `hospital`, `museum`, `stage`, `pool`, `church`, `mosque`, `shop`,
`library` or `school`. `osm` has the names of the features in OpenStreetMap, and
a feature needs one of the `tags` too. Every feature of a name has an icon, but
those within 150 metres of each other share one. The other keys can be left
out:

- `part`: a part of the name, instead of `osm`, for every feature that has it
- `first`: `true` to place the icon before the route tags, which then go round
  it

Then run `uv run cfm landmarks` and `uv run cfm draw`. `draw` lists the icons
that have no room.

### Change the words of the poster

`config/poster.toml` has the title and the captions of the insets, and two
things for each route, by operator's code and number:

- `[ends]` says where it starts and ends, in words.
- `[between]` has the name of a stop at each of these ends, as in the
  timetable, or a place of `[places]`, which lists the names of its stops. How
  often the route runs is worked out from the buses that go from one to the
  other, so choose stops that all of them serve.

Then run `uv run cfm draw`.

### Change the places at the edge

`config/edge.toml` says where the lines go past the edge of the map.

- `[to]` has a place for each route, by operator's code and number.
- `[[coach]]` has the place of the coaches that cross the edge within 500 m of
  `near`, an easting and a northing. With `arrives = true` they only come from
  there: the arrow points into the map.

Then run `uv run cfm draw`.

### Change the times of the web page

`config/web.toml` has:

- `[[time]]`, a time of day to choose on the page: its `name` in file names, its
  `title`, its days in words, the days to count, and the hours from and to. The
  first is the one that the drawings have. Give the page an input for each, in
  `site/index.html`.
- `[operators]`, the name of each operator by its code.

Then run `uv run cfm draw` and `uv run cfm site`.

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

## Landmarks

```sh
uv run cfm landmarks
```

This reads the same extract and writes `data/build/landmarks.parquet`: the
ground of each landmark in `config/landmarks.toml`, and the shape to draw. It
also writes `icons.parquet`: the place of each icon in `config/icons.toml`.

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
- `times.parquet`: one row per bus, with the seconds after midnight at which it
  leaves each stop and the days it runs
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

Give the same day each time you run it, or it goes back to its own choice.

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

## Network

```sh
uv run cfm network
```

This reads the tables of `base`, `streets`, `timetable` and `paths`. It merges
the streets that buses use, so that the two sides of a road are one line and a
roundabout is one junction, and finds the merged streets that every path
follows. It writes to `data/build/`:

- `nodes.parquet`: the junctions, and the places where routes end or turn back
- `network.parquet`: the merged streets, each between two nodes
- `chains.parquet`: the merged streets of each path, in order of travel

It also writes a page to check them by eye, `data/out/network.svg`:

- thin grey lines: the streets that buses use
- red lines: the merged streets
- black dots: the nodes, each with its easting and northing as a title
- blue rings: where a path turns back along the street it came by
- green crosses: the points in `config/layout.toml`

The command warns of any correction that finds nothing to change, and of any
path that it cannot follow along the merged streets. That path has no rows in
`chains.parquet`.

## Counts

```sh
uv run cfm counts
```

This reads the tables of `streets`, `timetable`, `paths` and `network` and
writes to `data/build/`:

- `counts.parquet`: one row per merged street and route, with its buses an hour
  and its class there

A bus counts on a street when it is halfway along it between the hours of
`band` in `config/map.toml`, at a time worked out from its stops on either
side. The figure is for the busier direction, as a mean of Tuesday to
Thursday. A bus that uses a street twice counts there once.

The classes are:

- `frequent`, `regular` and `hourly`: at least the buses an hour of
  `thresholds`
- `few`: fewer than that
- `rare`: none between those hours, or not on every day from Monday to Friday
- `coach`: every coach, all counted as one route

A street with at least `share` of the buses of the route's best street has the
class of the best street.

The command names each street that no route runs on, by the easting and
northing of its middle, and warns of any `[[shared]]` route that is not in the
timetable.

## Map

```sh
uv run cfm draw
```

This reads the tables of every stage before it and writes five drawings at true
size to `data/out/`:

- `map.svg`: the whole sheet
- `centre.svg`: the city centre inset
- `station.svg`: the inset of the station and Hills Road
- `hospital.svg`: the hospital inset
- `poster.svg`: the map with the insets, the list of the routes and the key

For the web page it also writes:

- `map-evening.svg` and the like, for each drawing but the poster and each other
  time of day in `web.toml`: only the parts that change. Nothing moves; the
  lines, the stops and the tags change class.
- `web.json`: how often each route runs at each time of day, when its first and
  last buses leave, its stops, and the routes of each stop

Each class has a line of its own colour and width, from `[lines]` in
`config/map.toml`. The more frequent a line is, the nearer the top it is drawn.
Rare lines are dashed. In the insets each route has its own line, but for the
areas of `[[by_class]]`. On the main map each route has its own line until a
street has too many for the width of `cap`; then the routes of a class share
one.

The lines of a street are in the order that makes the fewest cross at the
junctions. Short streets between wide bundles are made longer or left out, so
near busy junctions the lines are a few mm from the street, and up to about
14 mm in the insets.

Under the lines are the railway, with its tracks drawn as one line, and a pale
street with "Guided Busway" along it where the buses run on the guideway.

Every line in a drawing has its class as its `class`, and its routes as its
`data-routes`.

Over the lines are:

- stops: a white dot on each line that stops there. Stops of one name that are
  near each other are one. Coaches have none.
- tags: the number of each route, in the colour of its line. A tag is filled
  for `frequent`, `regular` and `hourly`, and white for `few` and `rare`. The
  letter `e` says that the last bus on weekdays starts before 21:00, and `s`
  that none runs on Sunday. A route that does not run every weekday has no
  letters.
- names: the stations, the Park & Rides, the villages and the districts, and
  every street with buses that has room for its name. A station is a box across
  the railway.
- the edge, on the main map: an arrow for each line that leaves, and labels with
  the tags of the routes and the place they go to

The places of the tags and the names are worked out on each run, and none is
over another. When there is no room for a tag or a name, it is left out.

The command warns of these, each with the drawing and the name or the easting
and northing:

- a box that it cannot make, or a point that adds no junction to its box
- a `[[by_class]]` area with no street in it, or in the main map
- a junction where the bundles of two streets still overlap
- a street whose lines changed after room was made for them
- a line that hides a part of another for more than 3 mm, with the routes of
  both; lines that join, that cross at 20 degrees or more, or that are under a
  box do not count
- a stop that is too far from the line of a route that calls there. The line may
  need a correction in `layout.toml`.
- a route with no tag. Make the tags smaller or closer in `labels.toml`.
- tags with no room at the end of a line, at a box, at the frame or in the
  middle of a line. Look whether the routes have a tag near there.
- how many other tags have no room. Nothing needs doing.
- a place with no room for its name, and the streets with none. Streets far
  apart with one name are told apart by an easting and a northing.
- a name with a letter whose width is a guess. Check that it fits.
- a route of `rounded` that is not in the timetable. Correct or remove it.
- a route without ends or stops in `poster.toml`, ends there for a route that is
  not on the map, and a pair of stops that no bus runs between. Correct the
  file.
- a route that leaves the map and has no place in `edge.toml`, and a place there
  whose route does not leave. Correct the file.
- routes of two operators with the same tag. Add one of them to `rounded`.
- a route on days when most of its buses do not run between its ends. Look
  whether they use another stop at one of them, and add it to `[places]`. Some
  routes do have many short runs.
- an operator without a name in `web.toml`. Add it; the web page has its code
  until then.

## PDF

```sh
uv run cfm pdf
```

This prints `poster.svg` to `data/out/poster.pdf`, one A1 page, with Google
Chrome. It is for a Mac with Chrome in its usual place.

## Trains

```sh
uv run cfm trains rail.zip
```

This draws the map and its insets again with a note at each station: the trains
an hour between 10:00 and 15:00 on weekdays, by where they end. It needs a
timetable of the trains as a GTFS zip that covers the week of the map. The
drawings go in `data/out/private/`.

Do not publish them: the licence of the train times is not settled. Nothing else
that the commands write has a train time in it.

A station that is in an inset has its note there, and not on the main map. A
rate is rounded after those for one place are added, and one under half a train
is left out. `config/trains.toml` has the code of each station, and how the note
writes the names of the places.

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

## Web page

`site/` is the page at <https://pashri.github.io/cambridge-frequency-map/>. It
is deployed when a push to `main` changes it. To put new drawings on it:

```sh
uv run cfm draw
uv run cfm pdf
uv run cfm site
```

The last copies the drawings, the poster and `web.json` to `site/`, and writes
the dates of the data in `site/index.html`.

The page needs no build. Its scripts are the modules in `site/`, and
`map.js` starts them. Without them the page shows the drawings as pictures. To
see it, serve the folder:

```sh
uv run python -m http.server --directory site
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
node --test 'tests/web/*.test.js'
```

With the sources of 2026-12-23 in `data/sources/`, check a whole build against
its known routes and stations:

```sh
uv run pytest -m data
```
