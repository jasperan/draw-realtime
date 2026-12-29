// However it was reached, by undo, redo or another sheet shape, a sheet must show
// what painting its list of operations from scratch shows.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { after, before, test } from 'node:test';
import { createServer } from 'vite';

const digest = (value) => createHash('sha1').update(JSON.stringify(value)).digest('base64');

/** A canvas that remembers what was painted on it, in order, instead of pixels. */
class Canvas {
  content = [];
  #size = [0, 0];
  #context = new Context(this);

  get width() { return this.#size[0]; }
  get height() { return this.#size[1]; }
  set width(value) { this.#resize(value, this.height); }
  set height(value) { this.#resize(this.width, value); }

  #resize(width, height) {
    this.#size = [width, height];
    this.content = [];
  }

  getContext() { return this.#context; }
}

class Context {
  static lastRead = [];
  #canvas;
  #path = [];
  #saved = [];
  #transform = [1, 0, 0, 1, 0, 0];
  globalCompositeOperation = 'source-over';
  imageSmoothingEnabled = true;

  constructor(canvas) {
    this.#canvas = canvas;
    for (const name of ['moveTo', 'lineTo', 'quadraticCurveTo', 'arc', 'ellipse', 'closePath']) {
      this[name] = (...args) => this.#path.push([name, ...args]);
    }
  }

  #paint(...what) {
    this.#canvas.content.push(digest([what, this.#transform, this.globalCompositeOperation]));
  }

  beginPath() { this.#path = []; }
  fill() { this.#paint('fill', this.fillStyle, this.#path); }
  stroke() { this.#paint('stroke', this.strokeStyle, this.lineWidth, this.#path); }
  fillRect(...box) { this.#paint('rect', this.fillStyle, box); }
  clearRect() { this.#canvas.content = []; }

  drawImage(source, ...place) {
    const copies = place.length === 2 && place.every((at) => at === 0) && this.#transform.join() === '1,0,0,1,0,0';
    if (copies) this.#canvas.content.push(...source.content);
    else this.#paint('image', this.imageSmoothingEnabled, source.content, place);
  }

  setTransform(...transform) { this.#transform = transform; }
  translate(x, y) {
    const [a, b, c, d, e, f] = this.#transform;
    this.#transform = [a, b, c, d, a * x + e, d * y + f];
  }
  scale(x, y) {
    const [a, b, c, d, e, f] = this.#transform;
    this.#transform = [a * x, b, c, d * y, e, f];
  }
  getTransform() {
    const [a, , , d, e, f] = this.#transform;
    return { transformPoint: ({ x, y }) => ({ x: a * x + e, y: d * y + f }) };
  }

  save() { this.#saved.push([this.#transform, this.globalCompositeOperation, this.imageSmoothingEnabled]); }
  restore() { [this.#transform, this.globalCompositeOperation, this.imageSmoothingEnabled] = this.#saved.pop(); }

  // The region a fill covers depends on everything painted before it.
  getImageData(x, y, width, height) {
    Context.lastRead = [...this.#canvas.content];
    return { data: new Uint8ClampedArray(width * height * 4).fill(255) };
  }
  putImageData() { this.#canvas.content = [digest(['region', Context.lastRead])]; }
}

const SQUARE = { width: 32, height: 32 };
const WIDE = { width: 40, height: 28 };
let vite;
let Drawing;

before(async () => {
  globalThis.document = { createElement: () => new Canvas() };
  globalThis.ImageData = class {
    constructor(width, height) { this.data = new Uint8ClampedArray(width * height * 4); }
  };
  vite = await createServer({ configFile: false, logLevel: 'error', server: { middlewareMode: true, ws: false } });
  ({ Drawing } = await vite.ssrLoadModule('/src/lib/drawing.ts'));
});
after(() => vite.close());

function randomly(seed) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

function anyOp(random, sheet) {
  const [x, y, z, w] = [random() * 512, 100 + random() * 300, random() * 512, random() * 512];
  const kind = random();
  if (kind < 0.55) return { kind: 'stroke', color: '#c03a2b', size: 9, erase: kind < 0.1, points: [x, y, 1, 0, z, w, 1, 9] };
  if (kind < 0.75) return { kind: 'rect', color: '#3f6b96', x0: x, y0: y, x1: z, y1: w };
  if (kind < 0.97) return { kind: 'fill', color: '#8fc4e0', x, y, sheet };
  return { kind: 'clear' };
}

function assertFresh(drawing, step) {
  const fresh = new Drawing(drawing.size, drawing.paper);
  fresh.load(drawing.ops, drawing.paper);
  fresh.finish();
  drawing.finish();
  assert.deepEqual(drawing.layer.content, fresh.layer.content, `after ${step} with ${drawing.ops.length} operations`);
}

for (const [seed, interrupted] of [[1], [2], [3], [4, true], [5, true]]) {
  const pace = interrupted ? ', repaints interrupted' : '';
  test(`every way back shows the sheet as if painted from scratch, session ${seed}${pace}`, (t) => {
    // Every operation takes too long, so a repaint only goes on when something needs it.
    let now = 0;
    if (interrupted) t.mock.method(performance, 'now', () => (now += 1000));
    const random = randomly(seed);
    const drawing = new Drawing(SQUARE, '#ffffff');
    for (let i = 0; i < 260; i++) drawing.commit(anyOp(random, drawing.size));
    for (let i = 0; i < 120; i++) {
      const action = random();
      const times = 1 + Math.floor(random() * 30);
      let step;
      if (action < 0.45) {
        step = `${times} undo`;
        for (let k = 0; k < times; k++) drawing.undo();
      } else if (action < 0.65) {
        step = `${times} redo`;
        for (let k = 0; k < times; k++) drawing.redo();
      } else if (action < 0.85) {
        step = `${times} new operations`;
        for (let k = 0; k < times; k++) drawing.commit(anyOp(random, drawing.size));
      } else if (action < 0.88) {
        step = 'another drawing on another shape';
        const { size } = drawing;
        drawing.resize(size === SQUARE ? WIDE : SQUARE);
        let other = size;
        drawing.load(drawing.ops.slice(0, 40), '#ffffff', () => {
          const current = drawing.size;
          drawing.resize(other);
          other = current;
        });
      } else if (action < 0.95) {
        step = 'another shape';
        drawing.resize(random() < 0.5 ? SQUARE : WIDE);
      } else {
        step = 'parking the drawing';
        const putBack = drawing.park();
        drawing.commit(anyOp(random, drawing.size));
        putBack();
      }
      if (i % 4 === 0) assertFresh(drawing, step);
    }
  });
}

test('undo repaints only what came after the nearest picture of the sheet', () => {
  const random = randomly(4);
  const drawing = new Drawing(SQUARE, '#ffffff');
  for (let i = 0; i < 1000; i++) drawing.commit({ ...anyOp(random, SQUARE), kind: 'rect' });
  const { paint } = drawing;
  let painted = 0;
  drawing.paint = (op) => {
    painted++;
    paint.call(drawing, op);
  };
  let most = 0;
  for (let i = 0; i < 200; i++) {
    painted = 0;
    drawing.undo();
    most = Math.max(most, painted);
  }
  assert.ok(most < 50, `one undo repainted ${most} operations`);
});

test('a shape that was shown before, and a stored picture, need no painting', () => {
  const random = randomly(5);
  const drawing = new Drawing(SQUARE, '#ffffff');
  for (let i = 0; i < 95; i++) drawing.commit(anyOp(random, SQUARE));
  const reopened = new Drawing(SQUARE, '#ffffff');
  const picture = { count: 95, image: Object.assign(new Canvas(), { width: 64, height: 64, content: drawing.layer.content }) };
  drawing.resize(WIDE);
  drawing.finish();

  drawing.paint = reopened.paint = () => assert.fail('painted an operation');
  drawing.resize(SQUARE);
  drawing.park()();
  reopened.load(drawing.ops, '#ffffff', undefined, picture);
  assert.deepEqual(reopened.layer.content, drawing.layer.content);
});
