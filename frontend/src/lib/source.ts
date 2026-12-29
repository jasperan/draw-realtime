export type SourceKind = 'draw' | 'camera' | 'clip' | 'screen';

/** A moving picture under the drawing: camera, screen share or a looping clip. */
export class VideoSource {
  private closed = false;

  private constructor(
    readonly video: HTMLVideoElement,
    readonly mirror: boolean,
    private release: () => void,
  ) {}

  static async camera(): Promise<VideoSource> {
    const devices = navigator.mediaDevices;
    if (!devices) throw new Error('Browsers only share the camera with localhost and https pages');
    try {
      return await VideoSource.fromStream(
        await devices.getUserMedia({ video: { width: { ideal: 1280 }, facingMode: 'user' } }),
        true,
      );
    } catch (error) {
      if ((error as Error).name === 'NotAllowedError') {
        throw new Error('The camera is blocked. Allow it from the address bar and try again');
      }
      if ((error as Error).name === 'NotFoundError') throw new Error('No camera found');
      throw error;
    }
  }

  static async screen(): Promise<VideoSource> {
    const devices = navigator.mediaDevices;
    if (!devices?.getDisplayMedia) throw new Error('Browsers only share the screen with localhost and https pages');
    try {
      return await VideoSource.fromStream(await devices.getDisplayMedia({ video: true }), false);
    } catch (error) {
      if ((error as Error).name === 'NotAllowedError') throw new Error('Screen sharing was cancelled');
      throw error;
    }
  }

  static async clip(file: File): Promise<VideoSource> {
    const url = URL.createObjectURL(file);
    const video = createVideo();
    video.src = url;
    video.loop = true;
    try {
      await video.play();
    } catch {
      URL.revokeObjectURL(url);
      throw new Error(`This browser cannot play ${file.name}`);
    }
    return new VideoSource(video, false, () => URL.revokeObjectURL(url));
  }

  private static async fromStream(stream: MediaStream, mirror: boolean): Promise<VideoSource> {
    const video = createVideo();
    video.srcObject = stream;
    await video.play();
    return new VideoSource(video, mirror, () => {
      for (const track of stream.getTracks()) track.stop();
    });
  }

  /** Called when the user stops sharing from the browser's own controls. */
  onEnded(callback: () => void): void {
    const stream = this.video.srcObject;
    if (stream instanceof MediaStream) stream.getVideoTracks()[0]?.addEventListener('ended', callback);
  }

  /** Called for every new picture. A shared screen that stands still has none. */
  onFrame(callback: () => void): void {
    const { video } = this;
    // Firefox before 132 cannot tell. There, every repaint counts as a new picture.
    const wait = (next: () => void) =>
      'requestVideoFrameCallback' in video ? video.requestVideoFrameCallback(next) : requestAnimationFrame(next);
    const next = () => {
      if (this.closed) return;
      callback();
      wait(next);
    };
    wait(next);
  }

  close(): void {
    this.closed = true;
    this.video.pause();
    this.video.srcObject = null;
    this.video.removeAttribute('src');
    this.release();
  }
}

function createVideo(): HTMLVideoElement {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  return video;
}
