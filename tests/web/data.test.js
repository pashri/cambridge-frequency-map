// @ts-check
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';

import {
  bandFile, endsOf, firstAndLast, lettersInWords, routesOf, sharedWith,
  stopsOf,
} from '../../site/data.js';

const SITE = new URL('../../site/', import.meta.url);

/**
 * Make a route with only what a test needs.
 *
 * @param {string} number
 * @param {string} line
 * @returns {import('../../site/data.js').Route}
 */
function route(number, line) {
  return {
    number, line, letters: '', rounded: false, operator: 'A',
    ends: 'North – South', kinds: {}, often: {}, buses: {}, stops: [],
  };
}

/** @type {import('../../site/data.js').WebData} */
const DATA = {
  times: [],
  routes: {
    'A:1': route('1', 'A:1'),
    'A:U1': route('U1', 'A:U1'),
    'A:U2': route('U2', 'A:U1'),
  },
  stops: {
    one: { name: 'One', calls: [{ route: 'A:1', often: {} }] },
    two: { name: 'Two', calls: [{ route: 'A:U2', often: {} }] },
    three: { name: 'Three', calls: [] },
  },
};

test('routesOf finds every route of a line, in the order of the list', () => {
  assert.deepEqual(
    routesOf(DATA, ['A:U1', 'A:1']), ['A:1', 'A:U1', 'A:U2'],
  );
  assert.deepEqual(routesOf(DATA, ['coach']), []);
});

test('sharedWith names the other routes of a line', () => {
  assert.equal(sharedWith(DATA, 'A:U2'), 'U1');
  assert.equal(sharedWith(DATA, 'A:1'), '');
});

test('stopsOf finds the stops of some routes', () => {
  assert.deepEqual(stopsOf(DATA, ['A:U1', 'A:U2']), new Set(['two']));
});

test('endsOf splits the two ends', () => {
  assert.deepEqual(endsOf(DATA.routes['A:1']), ['North', 'South']);
});

test('lettersInWords explains each letter', () => {
  assert.equal(lettersInWords(''), '');
  assert.equal(lettersInWords('s'), 'No Sunday buses.');
  assert.equal(
    lettersInWords('es'),
    'The last weekday bus starts before 21:00. No Sunday buses.',
  );
});

test('firstAndLast says the times, one time, or none', () => {
  assert.equal(firstAndLast(['06:10', '23:05']), '06:10 to 23:05');
  assert.equal(firstAndLast(['07:15', '07:15']), '07:15');
  assert.equal(firstAndLast(null), 'none');
  assert.equal(firstAndLast([]), 'part of the way only');
});

test('the words of the site fit the drawings of the site', async () => {
  const data = JSON.parse(await readFile(new URL('web.json', SITE), 'utf8'));
  const drawing = await readFile(new URL('map.svg', SITE), 'utf8');
  const known = new Set([
    'coach', ...Object.values(data.routes).map(({ line }) => line),
  ]);
  for (const [, lines] of drawing.matchAll(/data-routes="([^"]*)"/g)) {
    lines.split(' ').forEach((line) => assert.ok(known.has(line), line));
  }
  for (const [, kerbs] of drawing.matchAll(/data-kerbs="([^"]*)"/g)) {
    assert.ok(kerbs in data.stops, kerbs);
  }
});

test('every view has a drawing for every other time of day', async () => {
  const data = JSON.parse(await readFile(new URL('web.json', SITE), 'utf8'));
  const page = await readFile(new URL('index.html', SITE), 'utf8');
  const values = (/** @type {string} */ name) => [
    ...page.matchAll(new RegExp(`name="${name}" value="(\\w+)"`, 'g')),
  ].map(([, value]) => value);
  assert.deepEqual(
    values('time'),
    data.times.map((/** @type {{name: string}} */ { name }) => name),
  );
  for (const view of values('view')) {
    for (const time of values('time').slice(1)) {
      await readFile(new URL(bandFile(view, time), SITE));
    }
  }
});

test('no name in a drawing is also a name in the page', async () => {
  const ids = async (/** @type {string} */ file) => [
    ...(await readFile(new URL(file, SITE), 'utf8')).matchAll(/ id="([^"]*)"/g),
  ].map(([, id]) => id);
  const page = new Set(await ids('index.html'));
  for (const view of ['map', 'centre', 'station', 'hospital']) {
    const both = (await ids(`${view}.svg`)).filter((id) => page.has(id));
    assert.deepEqual(both, [], view);
  }
});
