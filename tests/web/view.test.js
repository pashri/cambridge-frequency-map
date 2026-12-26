// @ts-check
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  MAX_ZOOM, clampView, fitView, transformTo, viewOf, zoomAt,
} from '../../site/view.js';

const BOX = { x: 10, y: 20, w: 200, h: 100 };
const SQUARE = { width: 400, height: 400 };

test('fitView puts a wide box in the middle of a square', () => {
  assert.deepEqual(
    fitView(BOX, SQUARE), { x: 10, y: -30, w: 200, h: 200 },
  );
});

test('fitView puts a tall box in the middle of a square', () => {
  assert.deepEqual(
    fitView({ x: 0, y: 0, w: 100, h: 200 }, SQUARE),
    { x: -50, y: 0, w: 200, h: 200 },
  );
});

test('clampView does not go further out than the whole map', () => {
  assert.deepEqual(
    clampView({ x: -500, y: 0, w: 900, h: 900 }, BOX, SQUARE),
    fitView(BOX, SQUARE),
  );
});

test('clampView does not go closer than the limit', () => {
  const { w, h } = clampView({ x: 50, y: 50, w: 1, h: 1 }, BOX, SQUARE);
  assert.equal(w, 200 / MAX_ZOOM);
  assert.equal(h, w);
});

test('clampView keeps a close view on the map', () => {
  const near = { x: 900, y: -900, w: 50, h: 50 };
  assert.deepEqual(
    clampView(near, BOX, SQUARE), { x: 160, y: 20, w: 50, h: 50 },
  );
});

test('clampView takes the shape of a frame that has changed', () => {
  const { w, h } = clampView(
    { x: 50, y: 50, w: 50, h: 50 }, BOX, { width: 200, height: 400 },
  );
  assert.equal(h, 2 * w);
});

test('zoomAt keeps the point where it is on the screen', () => {
  const view = { x: 0, y: 0, w: 100, h: 50 };
  const at = { x: 25, y: 10 };
  const near = zoomAt(view, 2, at);
  assert.deepEqual([near.w, near.h], [50, 25]);
  assert.equal((at.x - near.x) / near.w, (at.x - view.x) / view.w);
  assert.equal((at.y - near.y) / near.h, (at.y - view.y) / view.h);
});

test('transformTo is nothing for the view that is drawn', () => {
  assert.equal(
    transformTo(BOX, BOX, SQUARE), 'translate(0px, 0px) scale(1)',
  );
});

test('transformTo moves and scales from the top left corner', () => {
  const drawn = { x: 0, y: 0, w: 100, h: 100 };
  const wanted = { x: 25, y: 50, w: 50, h: 50 };
  assert.equal(
    transformTo(drawn, wanted, SQUARE),
    'translate(-200px, -400px) scale(2)',
  );
});

test('viewOf has all of some boxes, with room round them', () => {
  const view = viewOf([
    { x: 0, y: 0, w: 10, h: 10 }, { x: 190, y: 90, w: 10, h: 10 },
  ], SQUARE, 60);
  assert.equal(view.w, 200 * 1.15);
  assert.deepEqual([view.x + view.w / 2, view.y + view.h / 2], [100, 50]);
});

test('viewOf does not go too close to something small', () => {
  assert.deepEqual(
    viewOf([{ x: 99, y: 49, w: 2, h: 2 }], SQUARE, 60),
    { x: 70, y: 20, w: 60, h: 60 },
  );
});
