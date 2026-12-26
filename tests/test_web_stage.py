"""Tests for putting the files of the web page in place."""
import json
from pathlib import Path
from typing import Final

import pytest

from cfm.web_stage import SiteError, band_file, run_site, stamped

PAGE: Final[str] = (
    '<p><time data-from="monday" datetime="2001-01-01">old</time> '
    '<time data-from="feed_version" datetime="2001-01-01">old</time> '
    '<time data-from="extract_time" datetime="2001-01-01">old</time> '
    '<time datetime="2001-01-01">other</time></p>'
)


@pytest.fixture(name='store')
def _store(tmp_path: Path) -> Path:
    """Return a folder with every file of the page.

    Parameters
    ----------
    tmp_path : Path
        A new folder.

    Returns
    -------
    Path
        The folder, with ``out`` and ``site`` in it.
    """
    out, site = tmp_path / 'out', tmp_path / 'site'
    out.mkdir()
    site.mkdir()
    for view in ('map', 'centre', 'station', 'hospital'):
        for name in (f'{view}.svg', band_file(file=f'{view}.svg', band='b')):
            (out / name).write_text(name, encoding='utf-8')
    (out / 'poster.pdf').write_text('pdf', encoding='utf-8')
    (out / 'web.json').write_text(json.dumps({
        'times': [{'name': 'a'}, {'name': 'b'}],
        'week': {
            'monday': '2027-02-08', 'feed_version': '20270203_053954',
            'extract_time': '2027-02-01T21:21:12Z',
        },
    }), encoding='utf-8')
    (site / 'index.html').write_text(PAGE, encoding='utf-8')
    return tmp_path


def test_run_site(store: Path) -> None:
    """Every file is copied and the page has the dates of the data."""
    run_site(data=store, site=store / 'site')
    assert {path.name for path in (store / 'site').iterdir()} == {
        'index.html', *(path.name for path in (store / 'out').iterdir()),
    }
    page = (store / 'site' / 'index.html').read_text(encoding='utf-8')
    assert '"monday" datetime="2027-02-08">8 February 2027<' in page
    assert '"feed_version" datetime="2027-02-03">3 February 2027<' in page
    assert '"extract_time" datetime="2027-02-01">1 February 2027<' in page
    assert '<time datetime="2001-01-01">other</time>' in page


@pytest.mark.parametrize(
    ('name', 'words'),
    [
        ('out/web.json', 'run cfm draw'), ('out/poster.pdf', 'run cfm pdf'),
        ('out/map-b.svg', 'map-b.svg not in'), ('site/index.html', 'index'),
    ],
)
def test_run_site_missing(store: Path, name: str, words: str) -> None:
    """With a file missing nothing is copied."""
    (store / name).unlink()
    with pytest.raises(SiteError, match=words):
        run_site(data=store, site=store / 'site')
    assert not (store / 'site' / 'map.svg').exists()


def test_stamped_unknown_date() -> None:
    """A date that the data does not have stays as it was."""
    page = stamped(page=PAGE, week={
        'monday': '2027-02-08', 'feed_version': 'v7', 'extract_time': '',
    })
    assert '"feed_version" datetime="2001-01-01">old<' in page
