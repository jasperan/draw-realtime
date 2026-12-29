// Client side of the /ws/live protocol, documented in app/live_session.py.

export type LiveSettings = {
  model: string;
  prompt: string;
  medium: string;
  strength: number;
  steps: number;
  seed: number;
  grain: number;
};

export type LiveStatus =
  | { state: 'connecting' }
  | { state: 'loading'; model: string }
  | { state: 'ready'; model: string }
  /** `doing` is the job that has the GPU: a clip, five styles, or text to video. */
  | { state: 'busy'; doing: 'clip' | 'styles' | 'text' }
  /** `frame` is the one that failed, null when it was the settings. */
  | { state: 'error'; detail: string; frame: number | null };

export type LiveResult = { image: ImageBitmap; blob: Blob; gpuMs: number; roundTripMs: number };

/** The server says something every 5 seconds, also while it is loading or busy. */
const SILENCE_MS = 15_000;
/** Waits before each attempt to reconnect. Most drops are over at once; a server that is gone is asked less often. */
const RETRY_MS = [0, 250, 500, 1000, 1500];
/** Only a connection that lasted this long makes the next retry immediate again. */
const STABLE_MS = 1000;
const HEADER_BYTES = 8;

/**
 * One frame in flight at a time. `render()` resolves with the picture of
 * exactly the frame it was given, so callers decide what to send next from the
 * state of the canvas at that moment and nothing ever queues.
 */
export class LiveStream {
  private socket: WebSocket | null = null;
  private frameId = 0;
  private sentAt = 0;
  private pending: PromiseWithResolvers<LiveResult> | null = null;
  private sentSettings = '';
  private closed = false;
  private retry = 0;
  private heardAt = 0;
  private silence = 0;
  private attempts = 0;
  /** Infinity until the current connection opens. */
  private openedAt = Infinity;
  private opening = Promise.withResolvers<void>();

  constructor(private onStatus: (status: LiveStatus) => void) {
    this.connect();
  }

  get isOpen(): boolean {
    return this.socket?.readyState === WebSocket.OPEN;
  }

  /** Resolves when the next connection opens, or when the stream is closed for good. */
  get nextOpen(): Promise<void> {
    return this.opening.promise;
  }

  /** Send settings if they changed, then a frame. Rejects if the server cannot render it. */
  render(frame: Blob, settings: LiveSettings): Promise<LiveResult> {
    this.pending?.reject(new Error('superseded'));
    this.pending = null;
    if (!this.socket || !this.isOpen) return Promise.reject(new Error('not connected'));

    const pending = Promise.withResolvers<LiveResult>();
    this.pending = pending;
    const text = JSON.stringify(settings);
    if (text !== this.sentSettings) {
      this.sentSettings = text;
      this.socket.send(text);
    }
    this.sentAt = this.heardAt = performance.now();
    this.watch(this.socket);
    this.socket.send(new Blob([new Uint32Array([++this.frameId]), frame]));
    return pending.promise;
  }

  close(): void {
    this.closed = true;
    clearTimeout(this.retry);
    clearTimeout(this.silence);
    this.socket?.close();
    this.fail('closed');
    this.opening.resolve();
  }

  private connect(): void {
    this.onStatus({ state: 'connecting' });
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${scheme}://${location.host}/ws/live`);
    socket.binaryType = 'arraybuffer';
    this.openedAt = Infinity;
    socket.onopen = () => {
      this.openedAt = performance.now();
      this.opening.resolve();
      this.opening = Promise.withResolvers<void>();
    };
    socket.onmessage = (event) => {
      this.heardAt = performance.now();
      if (typeof event.data === 'string') this.receiveStatus(JSON.parse(event.data));
      else void this.receiveFrame(event.data);
    };
    socket.onclose = () => this.reconnect();
    this.socket = socket;
  }

  private reconnect(): void {
    clearTimeout(this.silence);
    this.sentSettings = '';
    this.fail('disconnected');
    if (this.closed) return;
    this.onStatus({ state: 'connecting' });
    if (performance.now() - this.openedAt > STABLE_MS) this.attempts = 0;
    const wait = RETRY_MS[Math.min(this.attempts++, RETRY_MS.length - 1)];
    this.retry = window.setTimeout(() => this.connect(), wait);
  }

  /** A network that went away does not close the connection. While a picture is
   *  due, silence is the only sign of it. */
  private watch(socket: WebSocket): void {
    clearTimeout(this.silence);
    this.silence = window.setTimeout(() => {
      if (!this.pending) return;
      if (performance.now() - this.heardAt < SILENCE_MS) return this.watch(socket);
      // Closing waits for an answer that will not come, so do not wait for it.
      socket.onclose = socket.onmessage = null;
      socket.close();
      this.reconnect();
    }, SILENCE_MS - (performance.now() - this.heardAt));
  }

  private receiveStatus(status: LiveStatus): void {
    this.onStatus(status);
    if (status.state === 'error' && status.frame === this.frameId) this.fail(status.detail);
  }

  private async receiveFrame(data: ArrayBuffer): Promise<void> {
    const header = new DataView(data);
    if (header.getUint32(0, true) !== this.frameId || !this.pending) return;
    const { resolve, reject } = this.pending;
    this.pending = null;
    const roundTripMs = performance.now() - this.sentAt;
    const blob = new Blob([new Uint8Array(data, HEADER_BYTES)], { type: 'image/jpeg' });
    try {
      resolve({ image: await createImageBitmap(blob), blob, gpuMs: header.getFloat32(4, true), roundTripMs });
    } catch (error) {
      reject(error as Error);
    }
  }

  private fail(reason: string): void {
    this.pending?.reject(new Error(reason));
    this.pending = null;
  }
}
