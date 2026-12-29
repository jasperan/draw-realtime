// The drawing, its settings and the keeps, stored in the browser so a reload or
// a closed tab does not cost them.

import type { Op, Points } from './drawing';

/** What the console says, everything that shapes the picture except the drawing. */
export type Scene = {
  shape: string;
  subject: string;
  medium: string;
  strength: number;
  grain: number;
  steps: number;
  seed: number;
};

/** `ops` are only here while they are not stored. They are read when somebody goes
 *  back to the keep. */
export type Keep = Scene & { id: number; blob: Blob; paper: string; ops?: Op[] };
/** What the sheet showed after the first `count` ops, to not paint them again. */
export type SketchPicture = { count: number; blob: Blob };
export type Sketch = { scene: Scene; ops: Op[]; paper: string; picture?: SketchPicture };

// Every keep has a record of its own, so two open tabs add to one collection
// instead of overwriting each other's. Its drawing is stored apart from it, next to
// the sketch, because all keeps are read at once to show them.
const SKETCH_KEY = 'live';
const drawingOf = (id: number) => `keep-${id}`;

type Stores = { sketch: IDBObjectStore; keeps: IDBObjectStore };

function settle<T>(request: IDBRequest<T>): Promise<T> {
  const { promise, resolve, reject } = Promise.withResolvers<T>();
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
  return promise;
}

/** Run one transaction. The connection never outlives it, because an open one can
 *  block other tabs. */
async function access<T>(mode: IDBTransactionMode, use: (stores: Stores) => Promise<T>): Promise<T> {
  const opening = indexedDB.open('draw-realtime-canvas', 1);
  opening.onupgradeneeded = () => {
    opening.result.createObjectStore('sketch');
    opening.result.createObjectStore('keeps', { keyPath: 'id' });
  };
  const db = await settle(opening);
  try {
    const transaction = db.transaction(['sketch', 'keeps'], mode);
    const done = Promise.withResolvers<void>();
    transaction.oncomplete = () => done.resolve();
    transaction.onabort = () => done.reject(transaction.error);
    const [result] = await Promise.all([
      use({ sketch: transaction.objectStore('sketch'), keeps: transaction.objectStore('keeps') }),
      done.promise,
    ]);
    return result;
  } finally {
    db.close();
  }
}

/** Private windows and full disks refuse storage. Drawing goes on without it. */
async function write(use: (stores: Stores) => Promise<unknown>): Promise<boolean> {
  try {
    await access('readwrite', use);
    return true;
  } catch (error) {
    console.warn('This browser did not store the change', error);
    return false;
  }
}

// Browsers can store a file but not a decoded bitmap. They copy one long typed array
// at once and lists number by number, so the points of all ops are stored in one.
type PackedOp = Exclude<Op, { kind: 'image' | 'stroke' | 'cutout' }>
  | { kind: 'image'; file: Blob }
  | WithoutPoints<Op>;
type WithoutPoints<T> = T extends { points: Points } ? Omit<T, 'points'> & { length: number } : never;
type PackedDrawing = { ops: PackedOp[]; points: Float64Array };
/** As drawings used to be stored. */
type OldOp = Exclude<Op, { kind: 'image' }> | { kind: 'image'; file: Blob };

function pack(ops: Op[]): PackedDrawing {
  const points = new Float64Array(ops.reduce((sum, op) => sum + ('points' in op ? op.points.length : 0), 0));
  let end = 0;
  const packed = ops.map((op): PackedOp => {
    if (op.kind === 'image') return { kind: op.kind, file: op.file };
    if (!('points' in op)) return op;
    const { points: own, ...rest } = op;
    points.set(own, end);
    end += own.length;
    return { ...rest, length: own.length };
  });
  return { ops: packed, points };
}

function unpack(stored: PackedDrawing | OldOp[]): Promise<Op[]> {
  const { ops, points } = Array.isArray(stored) ? { ops: stored, points: new Float64Array() } : stored;
  let end = 0;
  return Promise.all(
    ops.map((op): Op | Promise<Op> => {
      if (op.kind === 'image') return createImageBitmap(op.file).then((image) => ({ ...op, image }));
      if (!('length' in op)) return op;
      const { length, ...rest } = op;
      return { ...rest, points: points.subarray(end, (end += length)) } as Op;
    }),
  );
}

export async function saveSketch({ ops, ...rest }: Sketch): Promise<void> {
  await write(({ sketch }) => settle(sketch.put({ ...rest, drawing: pack(ops) }, SKETCH_KEY)));
}

/** Returns whether it was stored. */
export function saveKeep({ ops, ...keep }: Keep & { ops: Op[] }): Promise<boolean> {
  return write(({ sketch, keeps }) =>
    Promise.all([settle(sketch.put(pack(ops), drawingOf(keep.id))), settle(keeps.put(keep))]),
  );
}

export async function deleteKeep(id: number): Promise<void> {
  await write(({ sketch, keeps }) => Promise.all([settle(sketch.delete(drawingOf(id))), settle(keeps.delete(id))]));
}

/** Throws when the storage cannot be read, which is not the same as empty. */
export async function loadSketch(): Promise<Sketch | null> {
  const stored = await access('readonly', ({ sketch }) => settle(sketch.get(SKETCH_KEY)));
  if (!stored) return null;
  const { drawing, ops, ...rest } = stored;
  return { ...rest, ops: await unpack(drawing ?? ops) };
}

/** Newest first, without their drawings. */
export async function loadKeeps(): Promise<Keep[]> {
  const stored: (Omit<Keep, 'ops'> & { ops?: OldOp[] })[] = await access('readonly', ({ keeps }) => settle(keeps.getAll()));
  void separate(stored.filter(({ ops }) => ops).map(({ id }) => id));
  return stored.map(({ ops: _, ...keep }) => keep).reverse();
}

/** Keeps used to contain their drawing. One transaction each, so nothing waits for all of them. */
async function separate(ids: number[]): Promise<void> {
  for (const id of ids) {
    const stored = await write(async ({ sketch, keeps }) => {
      const old = await settle(keeps.get(id));
      if (!old?.ops) return;
      const { ops, ...keep } = old;
      await Promise.all([settle(sketch.put(ops, drawingOf(id))), settle(keeps.put(keep))]);
    });
    if (!stored) return;
  }
}

export async function loadKeepOps(id: number): Promise<Op[]> {
  const drawing = await access(
    'readonly',
    async ({ sketch, keeps }) => (await settle(sketch.get(drawingOf(id)))) ?? (await settle(keeps.get(id)))?.ops,
  );
  if (!drawing) throw new Error('The drawing of this picture is no longer in this browser');
  return unpack(drawing);
}
