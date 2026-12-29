// The drawing, its settings and the keeps, stored in the browser so a reload or
// a closed tab does not cost them.

import type { Op } from './drawing';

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

/** `ops` stay packed until somebody goes back to the keep. A photo takes up to a
 *  hundred times the memory once it is decoded. */
export type Keep = Scene & { id: number; blob: Blob; ops: PackedOp[]; paper: string };
export type Sketch = { scene: Scene; ops: Op[]; paper: string };

// Every keep has a record of its own, so two open tabs add to one collection
// instead of overwriting each other's.
type StoreName = 'sketch' | 'keeps';
const SKETCH_KEY = 'live';

function settle<T>(request: IDBRequest<T>): Promise<T> {
  const { promise, resolve, reject } = Promise.withResolvers<T>();
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
  return promise;
}

/** Run one request. The connection never outlives it, because an open one can
 *  block other tabs. */
async function access<T>(
  name: StoreName,
  mode: IDBTransactionMode,
  use: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  const opening = indexedDB.open('draw-realtime-canvas', 1);
  opening.onupgradeneeded = () => {
    opening.result.createObjectStore('sketch');
    opening.result.createObjectStore('keeps', { keyPath: 'id' });
  };
  const db = await settle(opening);
  try {
    return await settle(use(db.transaction(name, mode).objectStore(name)));
  } finally {
    db.close();
  }
}

/** Private windows and full disks refuse storage. Drawing goes on without it. */
async function write(name: StoreName, use: (store: IDBObjectStore) => IDBRequest): Promise<void> {
  try {
    await access(name, 'readwrite', use);
  } catch (error) {
    console.warn('This browser did not store the change', error);
  }
}

// Browsers can store a file but not a decoded bitmap.
export type PackedOp = Exclude<Op, { kind: 'image' }> | { kind: 'image'; file: Blob };

export function pack(ops: Op[]): PackedOp[] {
  return ops.map((op) => (op.kind === 'image' ? { kind: op.kind, file: op.file } : op));
}

export function unpack(ops: PackedOp[]): Promise<Op[]> {
  return Promise.all(
    ops.map(async (op) => (op.kind === 'image' ? { ...op, image: await createImageBitmap(op.file) } : op)),
  );
}

export function saveSketch({ scene, ops, paper }: Sketch): Promise<void> {
  return write('sketch', (store) => store.put({ scene, paper, ops: pack(ops) }, SKETCH_KEY));
}

export function saveKeep(keep: Keep): Promise<void> {
  return write('keeps', (store) => store.put(keep));
}

export function deleteKeep(id: number): Promise<void> {
  return write('keeps', (store) => store.delete(id));
}

/** Throws when the storage cannot be read, which is not the same as empty. */
export async function loadSketch(): Promise<Sketch | null> {
  const stored = await access('sketch', 'readonly', (store) => store.get(SKETCH_KEY));
  return stored ? { ...stored, ops: await unpack(stored.ops) } : null;
}

/** Newest first. */
export async function loadKeeps(): Promise<Keep[]> {
  const keeps: Keep[] = await access('keeps', 'readonly', (store) => store.getAll());
  return keeps.reverse();
}
