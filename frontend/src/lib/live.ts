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

const RECONNECT_MS = 1500;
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

  constructor(private onStatus: (status: LiveStatus) => void) {
    this.connect();
  }

  /** Send settings if they changed, then a frame. Rejects if the server cannot render it. */
  render(frame: Blob, settings: LiveSettings): Promise<LiveResult> {
    this.pending?.reject(new Error('superseded'));
    this.pending = null;
    if (this.socket?.readyState !== WebSocket.OPEN) return Promise.reject(new Error('not connected'));

    const pending = Promise.withResolvers<LiveResult>();
    this.pending = pending;
    const text = JSON.stringify(settings);
    if (text !== this.sentSettings) {
      this.sentSettings = text;
      this.socket.send(text);
    }
    this.sentAt = performance.now();
    this.socket.send(new Blob([new Uint32Array([++this.frameId]), frame]));
    return pending.promise;
  }

  close(): void {
    this.closed = true;
    clearTimeout(this.retry);
    this.socket?.close();
    this.fail('closed');
  }

  private connect(): void {
    this.onStatus({ state: 'connecting' });
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${scheme}://${location.host}/ws/live`);
    socket.binaryType = 'arraybuffer';
    socket.onmessage = (event) => {
      if (typeof event.data === 'string') this.receiveStatus(JSON.parse(event.data));
      else void this.receiveFrame(event.data);
    };
    socket.onclose = () => {
      this.sentSettings = '';
      this.fail('disconnected');
      if (this.closed) return;
      this.onStatus({ state: 'connecting' });
      this.retry = window.setTimeout(() => this.connect(), RECONNECT_MS);
    };
    this.socket = socket;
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
