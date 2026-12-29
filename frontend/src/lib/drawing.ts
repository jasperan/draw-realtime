// The drawing is a list of vector operations. Everything on screen is replayed
// from that list, which gives undo, resizing and the time-lapse for free.

/** x, y, pressure and milliseconds since the stroke began, flattened. */
export type Points = number[] | Float64Array;
const STRIDE = 4;

export type Op =
  | { kind: 'stroke'; color: string; size: number; erase: boolean; points: Points }
  | { kind: 'cutout'; color: string; points: Points }
  | { kind: 'rect' | 'ellipse'; color: string; x0: number; y0: number; x1: number; y1: number }
  /** `sheet` is the shape it was made on, whose edges held it in. */
  | { kind: 'fill'; color: string; x: number; y: number; sheet: Size }
  | { kind: 'image'; image: ImageBitmap; file: Blob }
  | { kind: 'clear' };

type StrokeOp = Extract<Op, { kind: 'stroke' }>;
type FillOp = Extract<Op, { kind: 'fill' }>;

/** A state of the sheet that undo can return to. */
type Moment = {
  ops: Op[];
  paper: string;
  /** Only the paper changed, by a colour picker that may still be moving. */
  picking?: boolean;
  /** Set where a whole other drawing came in: what else to put back. */
  swap?: () => void;
};

export type Size = { width: number; height: number };

/** What a sheet shows after the first `count` operations. */
export type Picture = { count: number; image: CanvasImageSource & Size };

/** What a sheet of the canvas's size shows after `ops`. */
type Checkpoint = { ops: Op[]; canvas: HTMLCanvasElement; stored?: boolean };

/** The pixels a fill covered, cut out of its sheet at `x`, `y`. */
type Mask = { canvas: HTMLCanvasElement; x: number; y: number };

/** Canvas pixels per sheet pixel, so strokes stay crisp when shown large. */
export const SCALE = 2;
/** Ops live on a square board of this size. Every sheet shows a crop of it. */
const BOARD = 512;
const FILL_TOLERANCE = 40;
const HISTORY = 200;
/** Ops between two pictures of the sheet: close together where the next undo goes,
 *  and further apart as far back as history reaches. That makes nine pictures of
 *  about 4 MB at most. */
const NEAR = 10;
const FAR = 50;
/** How long a repaint may keep the page from answering, in one go. */
const SLICE_MS = 30;

function sameSize(a: Size, b: Size): boolean {
  return a.width === b.width && a.height === b.height;
}

export function makeCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function context(canvas: HTMLCanvasElement, readBack = false): CanvasRenderingContext2D {
  return canvas.getContext('2d', { willReadFrequently: readBack })!;
}

/** Draw `source` over the whole of `target`, cropping instead of stretching. */
export function drawCover(
  ctx: CanvasRenderingContext2D,
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  width: number,
  height: number,
  mirror = false,
): void {
  const scale = Math.max(width / sourceWidth, height / sourceHeight);
  const w = sourceWidth * scale;
  const h = sourceHeight * scale;
  ctx.save();
  if (mirror) {
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(source, (width - w) / 2, (height - h) / 2, w, h);
  ctx.restore();
}

/** Draw all of `source` centred in a box that starts at `left`. */
export function drawContain(
  ctx: CanvasRenderingContext2D,
  source: HTMLCanvasElement,
  left: number,
  width: number,
  height: number,
): void {
  const scale = Math.min(width / source.width, height / source.height);
  const w = source.width * scale;
  const h = source.height * scale;
  ctx.drawImage(source, left + (width - w) / 2, (height - h) / 2, w, h);
}

/** Part of an op, for the time-lapse: `t` runs from 0 to 1. */
function partial(op: Op, t: number): Op | null {
  if (t >= 1) return op;
  switch (op.kind) {
    case 'stroke':
    case 'cutout': {
      const count = Math.floor((op.points.length / STRIDE) * t);
      return count < 1 ? null : { ...op, points: op.points.slice(0, count * STRIDE) };
    }
    case 'rect':
    case 'ellipse':
      return { ...op, x1: op.x0 + (op.x1 - op.x0) * t, y1: op.y0 + (op.y1 - op.y0) * t };
    default:
      return null;
  }
}

/** Seconds a hand would roughly need for an op. */
function effort(op: Op): number {
  if (op.kind === 'stroke' || op.kind === 'cutout') {
    let length = 0;
    for (let i = STRIDE; i < op.points.length; i += STRIDE) {
      length += Math.hypot(op.points[i] - op.points[i - STRIDE], op.points[i + 1] - op.points[i + 1 - STRIDE]);
    }
    return 0.12 + length / 900;
  }
  return op.kind === 'rect' || op.kind === 'ellipse' ? 0.35 : 0.2;
}

/** Milliseconds that painting ops roughly takes on a fast computer. */
export function labour(ops: Op[]): number {
  const cost = (op: Op) => (op.kind === 'stroke' ? op.points.length / STRIDE / 100 : op.kind === 'fill' ? 5 : 0.1);
  return ops.reduce((sum, op) => sum + cost(op), 0);
}

export class Drawing {
  /** The strokes, transparent where nothing is drawn. */
  readonly layer: HTMLCanvasElement;
  ops: Op[] = [];
  paper: string;
  private past: Moment[] = [];
  private future: Moment[] = [];
  private ctx: CanvasRenderingContext2D;
  /** What each fill covered, on the sheet it was made on. The ops before a
   *  committed op never change, so undo need not search the pixels again. */
  private fills = new WeakMap<Op, Mask>();
  /** The sheet after its first ops, for some counts of them, fewest first. Going
   *  back starts from one of these instead of from an empty sheet. Up to two of
   *  every other shape are kept as well, for when it is chosen again. */
  private checkpoints: Checkpoint[] = [];
  private playing: AbortController | null = null;
  /** The rest of a repaint that takes long, null when the sheet is complete. */
  private unfinished: Generator<void> | null = null;
  /** The operations that the sheet shows, null while it shows something in between. */
  private shown: Op[] | null = this.ops;
  /** Called whenever a long repaint has got further. */
  onprogress: (() => void) | null = null;
  /** The sheet as it was when the current shape was begun. */
  private held: HTMLCanvasElement | null = null;

  constructor(public size: Size, paper: string) {
    this.paper = paper;
    this.layer = makeCanvas(size.width * SCALE, size.height * SCALE);
    this.ctx = context(this.layer, true);
    this.useBoard();
  }

  /** Sheet pixels per board unit. The board always covers the sheet. */
  get zoom(): number {
    return Math.max(this.size.width, this.size.height) / BOARD;
  }

  /** Board coordinates of a point given in sheet pixels. */
  toBoard(x: number, y: number): { x: number; y: number } {
    const { width, height } = this.size;
    return { x: (x - width / 2) / this.zoom + BOARD / 2, y: (y - height / 2) / this.zoom + BOARD / 2 };
  }

  get canUndo(): boolean {
    return this.past.length > 0;
  }

  get canRedo(): boolean {
    return this.future.length > 0;
  }

  get isBlank(): boolean {
    return this.ops.length === 0 || this.ops.at(-1)!.kind === 'clear';
  }

  resize(size: Size): void {
    if (sameSize(size, this.size)) return this.finish();
    this.setAside();
    this.stop();
    this.size = size;
    this.layer.width = size.width * SCALE;
    this.layer.height = size.height * SCALE;
    this.redraw();
  }

  /** Commit an op that is already on the canvas, or paint it first. */
  commit(op: Op, alreadyPainted = false): void {
    this.finish();
    this.remember();
    this.ops = [...this.ops, op];
    if (!alreadyPainted) this.paint(op);
    this.shown = this.ops;
    this.checkpoint(this.ops.length);
  }

  undo(): void {
    this.travel(this.past, this.future);
  }

  redo(): void {
    this.travel(this.future, this.past);
  }

  /**
   * Put another drawing on the sheet. Undo brings the old one back, and calls
   * `swap` so the caller can exchange whatever belongs to it. A `picture` of the
   * drawing saves painting what is on it.
   */
  load(ops: Op[], paper: string, swap?: () => void, picture?: Picture): void {
    this.stop();
    this.remember(swap);
    this.ops = [...ops];
    this.paper = paper;
    if (picture) {
      const canvas = this.copy(picture.image);
      this.checkpoints.push({ ops: this.ops.slice(0, picture.count), canvas, stored: true });
    }
    this.redraw();
  }

  /** Take the drawing off the sheet for a while, history included. */
  park(): () => void {
    this.setAside();
    this.stop();
    const { ops, past, future, checkpoints } = this;
    this.ops = [];
    this.past = [];
    this.future = [];
    this.checkpoints = [];
    this.redraw();
    return () => {
      this.stop();
      Object.assign(this, { ops, past, future, checkpoints });
      this.redraw();
    };
  }

  /** Change the paper. One sweep through a colour picker is one step to undo. */
  setPaper(color: string): void {
    if (this.unfinished) this.finish();
    const last = this.past.at(-1);
    if (!last?.picking || last.ops !== this.ops) {
      this.remember();
      this.past.at(-1)!.picking = true;
    }
    this.paper = color;
  }

  /** The colour picker was let go. */
  settlePaper(): void {
    const last = this.past.at(-1);
    if (last) last.picking = false;
  }

  forgetHistory(): void {
    this.past = [];
    this.future = [];
  }

  private remember(swap?: () => void): void {
    this.past.push({ ops: this.ops, paper: this.paper, swap });
    if (this.past.length > HISTORY) this.past.shift();
    this.future = [];
  }

  private travel(from: Moment[], to: Moment[]): void {
    const moment = from.pop();
    if (!moment) return this.finish();
    to.push({ ops: this.ops, paper: this.paper, swap: moment.swap });
    const added = moment.ops.length === this.ops.length + 1 && moment.ops[this.ops.length - 1] === this.ops.at(-1);
    if (added) this.finish();
    else this.stop();
    this.ops = moment.ops;
    this.paper = moment.paper;
    moment.swap?.();
    if (added) {
      this.paint(this.ops.at(-1)!);
      this.shown = this.ops;
      this.checkpoint(this.ops.length);
    } else this.redraw();
  }

  /** Keep the sheet as it is, to preview a shape on top of it. */
  hold(): void {
    this.finish();
    this.held = this.copy(this.layer);
    this.shown = null;
  }

  /** The held sheet with `op` on top, or just the held sheet. */
  preview(op?: Op): void {
    if (!this.held) return;
    this.wipe();
    this.stamp(this.held);
    if (op) this.paint(op);
  }

  release(): void {
    this.held = null;
    this.shown ??= this.ops;
  }

  /** Paint the sheet from its operations. A long list goes on in the background. */
  redraw(): void {
    this.stop();
    this.shown = null;
    this.unfinished = this.repaint();
    this.advance(this.unfinished);
  }

  private advance(work: Generator<void>): void {
    const until = performance.now() + SLICE_MS;
    while (this.unfinished === work) {
      const { done } = work.next();
      // Browsers note down what to paint and do it later. Reading makes them do it
      // now, so that the clock sees it.
      this.ctx.getImageData(0, 0, 1, 1);
      if (done) this.unfinished = null;
      else if (performance.now() > until) {
        setTimeout(() => {
          if (this.unfinished !== work) return;
          this.advance(work);
          this.onprogress?.();
        });
        return;
      }
    }
  }

  private *repaint(): Generator<void> {
    this.wipe();
    // Nothing before the last clear can be visible.
    const start = this.ops.findLastIndex((op) => op.kind === 'clear') + 1;
    this.checkpoints = this.checkpoints.filter(({ ops }) => ops.every((op, i) => op === this.ops[i]));
    const nearest = this.checkpoints.findLast(({ canvas }) => sameSize(canvas, this.layer));
    const usable = nearest !== undefined && nearest.ops.length > start;
    const originals: { drawing: Drawing; painted: number }[] = [];
    if (usable) this.stamp(nearest.canvas);
    for (let i = usable ? nearest.ops.length : start; i < this.ops.length; i++) {
      const op = this.ops[i];
      if (op.kind === 'fill' && !this.fills.has(op) && !sameSize(op.sheet, this.size)) {
        // Read back from storage on a sheet of another shape. Paint the drawing
        // up to here on its own sheet once, to learn what the fill covered. The
        // next such fill goes on from there.
        let original = originals.find(({ drawing }) => sameSize(drawing.size, op.sheet));
        if (!original) {
          original = { drawing: new Drawing(op.sheet, this.paper), painted: start };
          original.drawing.fills = this.fills;
          originals.push(original);
        }
        while (original.painted <= i) original.drawing.paint(this.ops[original.painted++]);
      }
      this.paint(op);
      this.checkpoint(i + 1);
      yield;
    }
    this.shown = this.ops;
  }

  /** Keep a picture of the sheet, which now shows the first `count` ops. */
  private checkpoint(count: number): void {
    const useful = (n: number) => n % NEAR === 0 && this.ops.length - n < (n % FAR ? FAR : HISTORY + FAR);
    if (!useful(count)) return;
    this.checkpoints = this.checkpoints.filter(
      ({ ops, canvas, stored }) => stored || !sameSize(canvas, this.layer) || useful(ops.length),
    );
    this.checkpoints.push({ ops: this.ops.slice(0, count), canvas: this.copy(this.layer) });
  }

  /** Before the sheet changes: keep it as it is, and one picture to undo from. */
  private setAside(): void {
    const own = this.checkpoints.filter(({ canvas }) => sameSize(canvas, this.layer));
    this.checkpoints = this.checkpoints.filter((checkpoint) => !own.includes(checkpoint));
    this.checkpoints.push(...own.slice(-1));
    if (this.shown?.length) this.checkpoints.push({ ops: this.shown, canvas: this.copy(this.layer) });
  }

  private copy(image: CanvasImageSource & Size): HTMLCanvasElement {
    const canvas = makeCanvas(image.width, image.height);
    context(canvas, true).drawImage(image, 0, 0);
    return canvas;
  }

  /** Whether the sheet shows all of its operations. */
  get isComplete(): boolean {
    return this.shown === this.ops;
  }

  /**
   * Extend a stroke from point index `from`, without repainting the rest. Each
   * segment stops halfway to its point until the next one shows where to bend,
   * so `last` has to say when to go all the way.
   */
  extendStroke(op: StrokeOp, from: number, last = false): void {
    const { ctx } = this;
    const { points } = op;
    ctx.save();
    ctx.globalCompositeOperation = op.erase ? 'destination-out' : 'source-over';
    ctx.strokeStyle = ctx.fillStyle = op.color;
    ctx.lineCap = ctx.lineJoin = 'round';
    const count = points.length / STRIDE;
    const at = (i: number) => {
      const k = Math.max(0, Math.min(count - 1, i)) * STRIDE;
      return { x: points[k], y: points[k + 1], width: op.size * (0.25 + 0.75 * points[k + 2]) };
    };
    if (from === 0) {
      const dot = at(0);
      ctx.beginPath();
      ctx.arc(dot.x, dot.y, dot.width / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    // Quadratic segments between midpoints pass smoothly through a hand's
    // uneven samples.
    for (let i = Math.max(1, from); i < count; i++) {
      const before = at(i - 2);
      const previous = at(i - 1);
      const current = at(i);
      ctx.beginPath();
      ctx.moveTo((before.x + previous.x) / 2, (before.y + previous.y) / 2);
      ctx.quadraticCurveTo(previous.x, previous.y, (previous.x + current.x) / 2, (previous.y + current.y) / 2);
      ctx.lineWidth = current.width;
      ctx.stroke();
    }
    if (last && count > 1) {
      const previous = at(count - 2);
      const current = at(count - 1);
      ctx.beginPath();
      ctx.moveTo((previous.x + current.x) / 2, (previous.y + current.y) / 2);
      ctx.lineTo(current.x, current.y);
      ctx.lineWidth = current.width;
      ctx.stroke();
    }
    ctx.restore();
  }

  paint(op: Op): void {
    const target = this.ctx;
    target.fillStyle = 'color' in op ? op.color : this.paper;
    switch (op.kind) {
      case 'stroke':
        this.extendStroke(op, 0, true);
        break;
      case 'cutout':
        target.beginPath();
        for (let i = 0; i < op.points.length; i += STRIDE) target.lineTo(op.points[i], op.points[i + 1]);
        target.closePath();
        target.fill();
        break;
      case 'rect':
        target.fillRect(op.x0, op.y0, op.x1 - op.x0, op.y1 - op.y0);
        break;
      case 'ellipse':
        target.beginPath();
        target.ellipse(
          (op.x0 + op.x1) / 2,
          (op.y0 + op.y1) / 2,
          Math.abs(op.x1 - op.x0) / 2,
          Math.abs(op.y1 - op.y0) / 2,
          0,
          0,
          Math.PI * 2,
        );
        target.fill();
        break;
      case 'image':
        target.save();
        target.setTransform(1, 0, 0, 1, 0, 0);
        drawCover(target, op.image, op.image.width, op.image.height, this.layer.width, this.layer.height);
        target.restore();
        break;
      case 'fill':
        this.paintFill(op);
        break;
      case 'clear':
        this.wipe();
        break;
    }
  }

  /** Paint paper (or a live source) and strokes into `ctx` at its own size. */
  compose(ctx: CanvasRenderingContext2D, background?: (ctx: CanvasRenderingContext2D) => void): void {
    const { width, height } = ctx.canvas;
    ctx.fillStyle = this.paper;
    ctx.fillRect(0, 0, width, height);
    background?.(ctx);
    ctx.drawImage(this.layer, 0, 0, width, height);
  }

  colorAt(x: number, y: number): string {
    if (this.unfinished) this.finish();
    const pixel = this.toPixel(x, y);
    const [r, g, b, a] = this.ctx.getImageData(pixel.x, pixel.y, 1, 1).data;
    return a < 128 ? this.paper : `#${[r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('')}`;
  }

  /**
   * Draw the whole list again over `seconds`, calling `onFrame` after each
   * change. Any edit ends it at once, on the finished drawing.
   */
  async replay(seconds: number, onFrame: () => void): Promise<void> {
    this.finish();
    const { signal } = (this.playing = new AbortController());
    const { ops } = this;
    const efforts = ops.map(effort);
    const pace = seconds / efforts.reduce((sum, value) => sum + value, 0);
    const done = makeCanvas(this.layer.width, this.layer.height);
    const doneCtx = context(done);
    this.shown = null;
    this.wipe();
    for (let i = 0; i < ops.length; i++) {
      const started = performance.now();
      const duration = efforts[i] * pace * 1000;
      let t = 0;
      while (t < 1) {
        t = Math.min(1, ((await nextFrame()) - started) / duration);
        // finish() has already painted the whole drawing. Touch nothing.
        if (signal.aborted) return;
        const step = partial(ops[i], t);
        if (!step) continue;
        this.wipe();
        this.stamp(done);
        this.paint(step);
        onFrame();
      }
      doneCtx.clearRect(0, 0, done.width, done.height);
      doneCtx.drawImage(this.layer, 0, 0);
    }
    this.shown = ops;
    this.playing = null;
  }

  /** Complete the sheet now. What builds on it starts here, or it would build on half a drawing. */
  finish(): void {
    if (this.playing) this.redraw();
    while (this.unfinished) if (this.unfinished.next().done) this.unfinished = null;
  }

  /** Leave the sheet as it is, before it is painted anew. */
  private stop(): void {
    this.playing?.abort();
    this.playing = null;
    this.unfinished = null;
  }

  private useBoard(): void {
    const scale = SCALE * this.zoom;
    const { width, height } = this.layer;
    this.ctx.setTransform(scale, 0, 0, scale, (width - BOARD * scale) / 2, (height - BOARD * scale) / 2);
  }

  private toPixel(x: number, y: number): { x: number; y: number } {
    const point = this.ctx.getTransform().transformPoint({ x, y });
    return { x: Math.floor(point.x), y: Math.floor(point.y) };
  }

  private wipe(): void {
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.clearRect(0, 0, this.layer.width, this.layer.height);
    this.useBoard();
  }

  private stamp(canvas: HTMLCanvasElement): void {
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.drawImage(canvas, 0, 0);
    this.useBoard();
  }

  private paintFill(op: FillOp): void {
    let mask = this.fills.get(op);
    if (!mask) {
      mask = this.findRegion(op);
      this.fills.set(op, mask);
    }
    const { ctx } = this;
    const { canvas, x, y } = mask;
    ctx.save();
    const ownSheet = sameSize(op.sheet, this.size);
    if (ownSheet) {
      // Here the mask fits pixel for pixel and must stay sharp.
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.imageSmoothingEnabled = false;
    } else {
      // Elsewhere it goes where its sheet lay on the board.
      const zoom = Math.max(op.sheet.width, op.sheet.height) / BOARD;
      ctx.translate((BOARD - op.sheet.width / zoom) / 2, (BOARD - op.sheet.height / zoom) / 2);
      ctx.scale(1 / (SCALE * zoom), 1 / (SCALE * zoom));
      ctx.imageSmoothingEnabled = true;
    }
    // One pixel of this sheet, measured in pixels of the mask.
    const pixel = ownSheet ? 1 : Math.max(op.sheet.width, op.sheet.height) / Math.max(this.size.width, this.size.height);
    ctx.drawImage(canvas, x, y);
    // Slip the fill a little under its neighbours as well. Their antialiased
    // edges would otherwise leave a halo.
    ctx.globalCompositeOperation = 'destination-over';
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [2, 0], [-2, 0], [0, 2], [0, -2]]) {
      ctx.drawImage(canvas, x + dx * pixel, y + dy * pixel);
    }
    ctx.restore();
  }

  /** The region around a point that has its colour, painted. */
  private findRegion({ x, y, color }: FillOp): Mask {
    const { width, height } = this.layer;
    const pixels = this.ctx.getImageData(0, 0, width, height).data;
    const words = new Uint32Array(pixels.buffer);
    const from = this.toPixel(x, y);
    const start = (from.y * width + from.x) * 4;
    const [r, g, b, a] = pixels.slice(start, start + 4);
    const word = words[start / 4];
    const out = new ImageData(width, height);
    // Doubles as the list of pixels that are done, because the paint is opaque.
    const painted = new Uint32Array(out.data.buffer);
    let [minX, maxX, minY, maxY] = [width, -1, height, -1];
    const [paint] = new Uint32Array(new Uint8ClampedArray([...parseHex(color), 255]).buffer);
    const matches = (index: number) => {
      if (painted[index] !== 0) return false; // Done, or outside the sheet
      if (words[index] === word) return true;
      const k = index * 4;
      // Transparent pixels have no colour of their own.
      if (a < 8) return pixels[k + 3] < 128;
      return (
        Math.abs(pixels[k] - r) + Math.abs(pixels[k + 1] - g) + Math.abs(pixels[k + 2] - b) +
          Math.abs(pixels[k + 3] - a) <= FILL_TOLERANCE
      );
    };
    const stack = [start / 4];
    while (stack.length) {
      const index = stack.pop()!;
      if (!matches(index)) continue;
      const row = Math.floor(index / width) * width;
      let left = index;
      let right = index;
      while (left > row && matches(left - 1)) left--;
      while (right < row + width - 1 && matches(right + 1)) right++;
      painted.fill(paint, left, right + 1);
      minX = Math.min(minX, left - row);
      maxX = Math.max(maxX, right - row);
      minY = Math.min(minY, row / width);
      maxY = Math.max(maxY, row / width);
      for (const next of [-width, width]) {
        if (left + next < 0 || left + next >= painted.length) continue;
        let open = false;
        for (let i = left + next; i <= right + next; i++) {
          const match = matches(i);
          if (match && !open) stack.push(i);
          open = match;
        }
      }
    }
    // A whole sheet would take 4 MB for every fill. The margin keeps the edges as
    // they are where the mask is scaled.
    const corner = { x: Math.max(0, minX - 2), y: Math.max(0, minY - 2) };
    const canvas = makeCanvas(
      Math.max(1, Math.min(width, maxX + 3) - corner.x),
      Math.max(1, Math.min(height, maxY + 3) - corner.y),
    );
    context(canvas).putImageData(out, -corner.x, -corner.y);
    return { canvas, ...corner };
  }
}

function parseHex(color: string): [number, number, number] {
  const value = Number.parseInt(color.slice(1), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

function nextFrame(): Promise<number> {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}
