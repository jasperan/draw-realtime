<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import type { Attachment } from 'svelte/attachments';
  import {
    Brush,
    Camera,
    Circle,
    Dices,
    Download,
    Eraser,
    Film,
    ImagePlus,
    PaintBucket,
    Pipette,
    Play,
    Plus,
    Redo2,
    Scissors,
    Square,
    Trash2,
    Undo2,
    X,
  } from '@lucide/svelte';
  import Mediums from '../components/Mediums.svelte';
  import Sheet from '../components/Sheet.svelte';
  import Slider from '../components/Slider.svelte';
  import Surface, { type Tool } from '../components/Surface.svelte';
  import { download, message, type Settings } from '../lib/api';
  import { Drawing, drawContain, drawCover, labour, makeCanvas, SCALE, type Op, type Picture, type Size } from '../lib/drawing';
  import { useOnClip } from '../lib/handoff.svelte';
  import { LiveStream, type LiveResult, type LiveSettings, type LiveStatus } from '../lib/live';
  import {
    deleteKeep,
    loadKeepOps,
    loadKeeps,
    loadSketch,
    saveKeep,
    saveSketch,
    type Keep,
    type Scene,
    type Sketch,
  } from '../lib/session';
  import { VideoSource, type SourceKind } from '../lib/source';
  import { FIRST_STARTER, STARTERS, type Starter } from '../lib/starters';

  type Props = { settings: Settings; active: boolean; status: LiveStatus };
  let { settings, active, status = $bindable() }: Props = $props();

  // Shapes the server renders without cropping. See fit_size() in app/live.py.
  const SHAPES: Record<string, Size> = {
    Square: { width: 512, height: 512 },
    Wide: { width: 640, height: 448 },
    Tall: { width: 448, height: 640 },
  };
  const TOOLS: { tool: Tool; name: string; key: string; icon: typeof Brush }[] = [
    { tool: 'brush', name: 'Brush', key: 'B', icon: Brush },
    { tool: 'cutout', name: 'Cut a shape', key: 'C', icon: Scissors },
    { tool: 'rect', name: 'Rectangle', key: 'R', icon: Square },
    { tool: 'ellipse', name: 'Ellipse', key: 'O', icon: Circle },
    { tool: 'fill', name: 'Fill', key: 'F', icon: PaintBucket },
    { tool: 'eraser', name: 'Eraser', key: 'E', icon: Eraser },
    { tool: 'pick', name: 'Pick a colour', key: 'I', icon: Pipette },
  ];
  const BRUSHES = [6, 16, 36, 72];
  const COLOURS = {
    '#191919': 'Black',
    '#fbf6ef': 'White',
    '#7a7f86': 'Grey',
    '#7b5238': 'Brown',
    '#c03a2b': 'Red',
    '#ea942c': 'Orange',
    '#f2cf63': 'Yellow',
    '#4a5e35': 'Dark green',
    '#7fae4e': 'Green',
    '#3f6b96': 'Blue',
    '#8fc4e0': 'Light blue',
    '#7d6f9c': 'Violet',
  };
  const SOURCES: { kind: SourceKind; name: string }[] = [
    { kind: 'draw', name: 'Draw' },
    { kind: 'camera', name: 'Camera' },
    { kind: 'clip', name: 'Clip' },
    { kind: 'screen', name: 'Screen' },
  ];
  const REPLAY_SECONDS = 7;
  const PROOFS_AFTER_MS = 900;
  const GRAIN_FOR_DRAWING = 0.5;
  const GRAIN_FOR_VIDEO = 0.35;

  const NARROW = matchMedia('(max-width: 560px)');
  const CALM = matchMedia('(prefers-reduced-motion: reduce)');
  const SAVE_AFTER_MS = 600;
  const SLOW_STORAGE_MS = 1500;
  /** A picture of the sketch is stored too once painting it takes about this long. */
  const LONG_PAINT_MS = 150;
  const PICTURE_AFTER_MS = 3000;
  // The opening drawing in every medium, to look at until your own proofs exist.
  const SAMPLES = Object.fromEntries(
    Object.entries(import.meta.glob<string>('../assets/mediums/*.webp', { eager: true, import: 'default' })).map(
      ([path, url]) => [path.split('/').pop()!.replace('.webp', ''), url],
    ),
  );

  const opening = STARTERS[FIRST_STARTER];
  let subject = $state(opening.subject);
  let medium = $state(opening.medium);
  let strength = $state(opening.strength);
  let grain = $state(GRAIN_FOR_DRAWING);
  let steps = $state(2);
  let seed = $state(2);
  let shape = $state('Square');

  let tool = $state<Tool>('brush');
  let brushSize = $state(16);
  let color = $state('#c03a2b');
  // Two sheets do not fit next to each other on a phone.
  let stacked = $state(NARROW.matches);
  let overlay = $state(0.35);

  let source = $state<VideoSource | null>(null);
  let sourceKind = $state<SourceKind>('draw');
  let sourceError = $state('');
  let clipInput: HTMLInputElement;
  let imageInput: HTMLInputElement;
  let surface: Surface;
  /** The drawing that a camera, clip or screen took the place of. */
  let parked: { ops: Op[]; paper: string; grain: number; putBack: () => void } | null = null;

  let shown = $state<LiveResult | null>(null);
  let fps = $state(0);
  let proofs = $state<Record<string, string>>({ ...SAMPLES });
  let staleProofs = $state<string[]>([]);
  let keeps = $state.raw<(Keep & { url: string })[]>([]);
  let recording = $state<{ stop: () => void } | null>(null);
  let replaying = $state(false);
  // Bumped on every change to the drawing, which lives outside Svelte's state.
  let revision = $state(0);

  const drawing = new Drawing(SHAPES.Square, opening.paper);
  drawing.onprogress = () => {
    dirty = true;
    wake.resolve();
  };
  const size = $derived(SHAPES[shape]);
  const canUndo = $derived(revision >= 0 && drawing.canUndo);
  const canRedo = $derived(revision >= 0 && drawing.canRedo);
  const isBlank = $derived(revision >= 0 && drawing.isBlank);
  const paper = $derived(revision >= 0 ? drawing.paper : '');

  let renderCanvas: HTMLCanvasElement;
  let stream: LiveStream;
  let dirty = true;
  let wake = Promise.withResolvers<void>();
  const resultTimes: number[] = [];

  function touch(): void {
    revision++;
    dirty = true;
    wake.resolve();
  }

  function scene(): Scene {
    return { shape, subject, medium, strength, grain, steps, seed };
  }

  function setScene(next: Scene): void {
    ({ subject, medium, strength, grain, steps, seed } = next);
    shape = next.shape;
    drawing.resize(SHAPES[shape]);
  }

  /** For Drawing.load(): undo and redo trade the console's settings too. */
  function swapScene(): () => void {
    let other = scene();
    return () => {
      const current = scene();
      setScene(other);
      other = current;
    };
  }

  // False until the stored sketch was read. Saving earlier would overwrite it.
  let canSave = false;
  let unsaved = false;
  let saving = 0;
  let picturing = 0;
  /** What was on the sheet when its picture was last encoded, for storage. */
  let pictured: { ops: Op[]; shape: string; blob: Blob } | null = null;

  /** Store the sketch. Only a tab in which something changed does, so the last
   *  one you worked in wins and not the last one you looked at. */
  function save(): void {
    clearTimeout(saving);
    if (!canSave || !unsaved) return;
    unsaved = false;
    const { ops, paper } = parked ?? drawing;
    if (pictured && (pictured.shape !== shape || !pictured.ops.every((op, i) => op === ops[i]))) pictured = null;
    const picture = pictured ? { count: pictured.ops.length, blob: pictured.blob } : undefined;
    void saveSketch({ scene: { ...scene(), grain: parked?.grain ?? grain }, ops, paper, picture });
    clearTimeout(picturing);
    if (!parked && labour(ops.slice(picture?.count ?? 0)) > LONG_PAINT_MS) {
      picturing = window.setTimeout(takePicture, PICTURE_AFTER_MS);
    }
  }

  function takePicture(): void {
    if (parked) return;
    if (!drawing.isComplete) {
      picturing = window.setTimeout(takePicture, PICTURE_AFTER_MS);
      return;
    }
    const { ops } = drawing;
    const taken = shape;
    drawing.layer.toBlob((blob) => {
      if (!blob || parked || drawing.ops !== ops || shape !== taken) return;
      pictured = { ops, shape, blob };
      unsaved = true;
      save();
    });
  }

  $effect(() => {
    void [revision, scene()];
    unsaved = true;
    clearTimeout(saving);
    saving = window.setTimeout(save, SAVE_AFTER_MS);
  });

  function liveSettings(forMedium: string): LiveSettings {
    return {
      model: settings.default_model,
      prompt: subject,
      medium: forMedium,
      strength,
      steps,
      seed,
      grain,
    };
  }

  // Any setting changes the picture, exactly like a stroke does.
  $effect(() => {
    void [subject, medium, strength, grain, steps, seed, shape, active];
    dirty = true;
    wake.resolve();
  });

  function paintSource(ctx: CanvasRenderingContext2D): void {
    if (!source?.video.videoWidth) return;
    const { video, mirror } = source;
    drawCover(ctx, video, video.videoWidth, video.videoHeight, ctx.canvas.width, ctx.canvas.height, mirror);
  }

  /** Show a source as it plays, without painting it. */
  function showVideo(video: HTMLVideoElement): Attachment {
    return (host) => {
      // The app pauses every video on the page when you go to another view. This
      // one is an input, which a recording still needs there.
      const resume = () => void video.play();
      video.addEventListener('pause', resume);
      host.append(video);
      return () => {
        video.removeEventListener('pause', resume);
        video.remove();
      };
    };
  }

  const frameCanvas = makeCanvas(512, 512);

  function captureFrame(): Promise<Blob> {
    frameCanvas.width = size.width;
    frameCanvas.height = size.height;
    drawing.compose(frameCanvas.getContext('2d')!, source ? paintSource : undefined);
    const { promise, resolve, reject } = Promise.withResolvers<Blob>();
    // Chrome encodes in the idle time between animation frames. A video plays
    // without asking for any, and encoding then waits for a second or more.
    let frame = 0;
    const keepFramesComing = () => (frame = requestAnimationFrame(keepFramesComing));
    if (source) keepFramesComing();
    frameCanvas.toBlob(
      (blob) => {
        cancelAnimationFrame(frame);
        if (blob) resolve(blob);
        else reject(new Error('No frame'));
      },
      'image/jpeg',
      0.95,
    );
    return promise;
  }

  function show(result: LiveResult): void {
    renderCanvas.width = result.image.width;
    renderCanvas.height = result.image.height;
    renderCanvas.getContext('2d')!.drawImage(result.image, 0, 0);
    shown?.image.close();
    shown = result;
    const now = performance.now();
    resultTimes.push(now);
    while (now - resultTimes[0] > 2000) resultTimes.shift();
    fps = resultTimes.length > 2 ? ((resultTimes.length - 1) * 1000) / (now - resultTimes[0]) : 0;
  }

  function setProof(key: string, blob: Blob): void {
    URL.revokeObjectURL(proofs[key]);
    proofs[key] = URL.createObjectURL(blob);
  }

  /** Render whatever changed last. When the hand rests, proof the other mediums. */
  async function pump(signal: AbortSignal): Promise<void> {
    let failures = 0;
    while (!signal.aborted) {
      const live = active && (source !== null || replaying);
      if (!active || !dirty) {
        wake = Promise.withResolvers<void>();
        const proofing = active && staleProofs.length > 0 && document.visibilityState === 'visible';
        const rested = await Promise.race([
          wake.promise.then(() => false),
          new Promise<boolean>((resolve) => setTimeout(resolve, proofing ? PROOFS_AFTER_MS : 60_000, true)),
        ]);
        while (rested && proofing && active && !dirty && !source && staleProofs.length && !signal.aborted) {
          const key = staleProofs[0];
          try {
            const { blob, image } = await stream.render(await captureFrame(), liveSettings(key));
            image.close();
            setProof(key, blob);
            staleProofs = staleProofs.slice(1);
          } catch {
            break;
          }
        }
        continue;
      }
      dirty = false;
      const rendered = medium;
      if (!live) staleProofs = Object.keys(settings.mediums).filter((key) => key !== rendered);
      try {
        const result = await stream.render(await captureFrame(), liveSettings(medium));
        show(result);
        failures = 0;
        if (!live) setProof(rendered, result.blob);
      } catch {
        // The status line already says why. Keep the change and try again: on
        // the next connection, or after a while if this one still stands.
        dirty = true;
        const retries = [stream.nextOpen];
        if (stream.isOpen) {
          failures++;
          retries.push(new Promise((resolve) => setTimeout(resolve, Math.min(5000, 400 * failures))));
        }
        await Promise.race(retries);
      }
    }
  }

  onMount(() => {
    const ending = new AbortController();
    stream = new LiveStream((next) => (status = next));
    void restore().then(() => pump(ending.signal));
    // Closing the tab does not wait for the timer.
    const hide = () => document.visibilityState === 'hidden' && save();
    document.addEventListener('visibilitychange', hide);
    return () => {
      document.removeEventListener('visibilitychange', hide);
      ending.abort();
      clearTimeout(picturing);
      wake.resolve();
      drawing.finish();
      recording?.stop();
      source?.close();
      stream.close();
      for (const url of Object.values(proofs)) URL.revokeObjectURL(url);
      for (const keep of keeps) URL.revokeObjectURL(keep.url);
    };
  });

  let restored = $state(false);
  let opened = false;

  async function restore(): Promise<void> {
    void loadKeeps().then(
      (stored) => (keeps = [...keeps, ...stored.map((keep) => ({ ...keep, url: URL.createObjectURL(keep.blob) }))]),
      (error) => console.warn('The kept pictures could not be read back', error),
    );
    // Storage that is slow to answer does not keep the canvas from opening. The
    // stored sketch then arrives later, and undo leads back to what is here.
    const reading = loadSketch().then(
      async (sketch) => {
        if (sketch) {
          const picture = await readPicture(sketch);
          opened = true;
          const swap = swapScene();
          setScene(sketch.scene);
          drawing.load(sketch.ops, sketch.paper, restored ? swap : undefined, picture);
          if (picture) pictured = { ops: sketch.ops.slice(0, picture.count), shape, blob: sketch.picture!.blob };
          staleProofs = Object.keys(settings.mediums);
          touch();
        }
        canSave = true;
      },
      (error) => console.warn('The last drawing could not be read back and will not be overwritten', error),
    );
    drawing.load(opening.ops, opening.paper);
    await Promise.race([reading, new Promise((resolve) => setTimeout(resolve, SLOW_STORAGE_MS))]);
    drawing.forgetHistory();
    restored = true;
    touch();
  }

  async function readPicture({ scene, picture }: Sketch): Promise<Picture | undefined> {
    if (!picture) return;
    const { width, height } = SHAPES[scene.shape];
    try {
      const image = await createImageBitmap(picture.blob, { colorSpaceConversion: 'none' });
      return image.width === width * SCALE && image.height === height * SCALE ? { count: picture.count, image } : undefined;
    } catch {
      return; // The sketch is painted from its strokes then.
    }
  }

  // The first thing a new visitor sees is the opening drawing being drawn, with
  // the model keeping up. That only works once the model is there.
  $effect(() => {
    if (status.state !== 'ready' || !restored || opened) return;
    opened = true;
    if (!drawing.canUndo && !CALM.matches) void untrack(replay);
  });

  async function replay(): Promise<void> {
    if (drawing.isBlank) return;
    const playing = drawing.replay(REPLAY_SECONDS, touch);
    replaying = true;
    wake.resolve();
    await playing;
    replaying = false;
    touch();
  }

  function startFrom(starter: Starter): Promise<void> {
    setSource('draw');
    const swap = swapScene();
    setScene({ ...scene(), ...starter, shape: 'Square', grain: GRAIN_FOR_DRAWING });
    drawing.load(starter.ops, starter.paper, swap);
    return replay();
  }

  function blankSheet(): void {
    setSource('draw');
    drawing.load([], '#fbf6ef');
    touch();
  }

  function setShape(next: string): void {
    shape = next;
    drawing.resize(SHAPES[next]);
    touch();
  }

  function setPaper(next: string): void {
    drawing.setPaper(next);
    touch();
  }

  function setSource(kind: SourceKind, opened: VideoSource | null = null): void {
    source?.close();
    source = opened;
    if (opened && !parked) {
      const { ops, paper } = drawing;
      parked = { ops, paper, grain, putBack: drawing.park() };
      grain = GRAIN_FOR_VIDEO;
    } else if (!opened && parked) {
      ({ grain } = parked);
      parked.putBack();
      parked = null;
    }
    sourceKind = kind;
    opened?.onEnded(() => setSource('draw'));
    opened?.onFrame(() => {
      dirty = true;
      wake.resolve();
    });
    touch();
  }

  async function chooseSource(kind: SourceKind): Promise<void> {
    sourceError = '';
    if (kind === 'draw') return setSource('draw');
    if (kind === 'clip') return clipInput.click();
    await openSource(kind, kind === 'camera' ? VideoSource.camera() : VideoSource.screen());
  }

  async function openSource(kind: SourceKind, opening: Promise<VideoSource>): Promise<void> {
    try {
      const opened = await opening;
        setSource(kind, opened);
    } catch (error) {
      sourceError = message(error);
    }
  }

  async function addImage(file: File | undefined | null): Promise<void> {
    if (!file?.type.startsWith('image/')) return;
    try {
      const image = await createImageBitmap(file);
        drawing.commit({ kind: 'image', image, file });
      grain = GRAIN_FOR_VIDEO;
      touch();
    } catch {
      sourceError = `Could not read ${file.name}`;
    }
  }

  function keep(): void {
    if (!shown) return;
    const { blob } = shown;
    const { ops, paper } = drawing;
    const kept: Keep & { url: string } = { id: Date.now(), blob, paper, ...scene(), ops, url: URL.createObjectURL(blob) };
    keeps = [kept, ...keeps];
    const { url: _, ...keep } = { ...kept, ops };
    // Once it is stored, its photos need not stay decoded.
    void saveKeep(keep).then((stored) => stored && delete kept.ops);
  }

  /** The keep that was asked for last, while its drawing is being read. */
  let returning: Keep | null = null;

  async function goBackTo(item: Keep): Promise<void> {
    returning = item;
    let ops: Op[];
    try {
      ops = item.ops ?? (await loadKeepOps(item.id));
    } catch (error) {
      sourceError = message(error);
      return;
    }
    if (returning !== item) return;
    returning = null;
    setSource('draw');
    const swap = swapScene();
    setScene(item);
    drawing.load(ops, item.paper, swap);
    touch();
  }

  function discard(item: Keep & { url: string }): void {
    if (!confirm('Remove this picture? Its drawing and settings go with it')) return;
    URL.revokeObjectURL(item.url);
    keeps = keeps.filter(({ id }) => id !== item.id);
    void deleteKeep(item.id);
  }

  function saveImage(): void {
    if (shown) download(shown.blob, `draw-realtime-${medium}-${seed}.jpg`);
  }

  /** Record drawing and render next to each other. */
  function record(): void {
    if (recording) return recording.stop();
    const { width, height } = size;
    const canvas = makeCanvas(width * 2, height);
    const ctx = canvas.getContext('2d')!;
    const half = makeCanvas(width, height);
    const type = ['video/mp4;codecs=avc1.42E01F', 'video/webm;codecs=vp9', 'video/webm'].find((candidate) =>
      MediaRecorder.isTypeSupported(candidate),
    );
    const recorder = new MediaRecorder(canvas.captureStream(30), {
      mimeType: type,
      videoBitsPerSecond: 12_000_000,
    });
    const chunks: Blob[] = [];
    let frame = 0;
    const paint = () => {
      // The sheet can change shape while the file keeps the size it began with.
      half.width = size.width;
      half.height = size.height;
      drawing.compose(half.getContext('2d')!, source ? paintSource : undefined);
      ctx.fillStyle = '#111111';
      ctx.fillRect(0, 0, width * 2, height);
      drawContain(ctx, half, 0, width, height);
      drawContain(ctx, renderCanvas, width, width, height);
      frame = requestAnimationFrame(paint);
    };
    paint();
    recorder.ondataavailable = ({ data }) => chunks.push(data);
    recorder.onstop = () => {
      cancelAnimationFrame(frame);
      recording = null;
      const extension = recorder.mimeType.includes('mp4') ? 'mp4' : 'webm';
      download(new Blob(chunks, { type: recorder.mimeType }), `draw-realtime.${extension}`);
    };
    recorder.start(1000);
    recording = { stop: () => recorder.state !== 'inactive' && recorder.stop() };
  }

  function keydown(event: KeyboardEvent): void {
    if (!active) return;
    const target = event.target as HTMLElement;
    if (target.closest('textarea, select, input:not([type="range"])')) return;
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && (key === 'z' || key === 'y')) {
      event.preventDefault();
      if (key === 'y' || event.shiftKey) redo();
      else undo();
      return;
    }
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const match = TOOLS.find((item) => item.key.toLowerCase() === key);
    if (match) tool = match.tool;
    else if (key === '[') brushSize = Math.max(2, Math.round(brushSize / 1.25));
    else if (key === ']') brushSize = Math.min(200, Math.round(brushSize * 1.25) + 1);
    else if (key === 'k') keep();
    else if (key === 'n') newVariation();
  }

  function undo(): void {
    // Undo during a stroke means that stroke.
    if (!surface.cancel()) drawing.undo();
    touch();
  }

  function redo(): void {
    surface.cancel();
    drawing.redo();
    touch();
  }

  function newVariation(): void {
    seed = Math.floor(Math.random() * 10_000);
  }

  const JOBS = { clip: 'A clip', styles: 'Five styles', text: 'A text-to-video clip' };
  /** Why the render does not follow the drawing right now. */
  const waiting = $derived.by(() => {
    switch (status.state) {
      case 'connecting':
        return 'Connecting to the server';
      case 'loading':
        return `Loading ${status.model}. The first time, this downloads about 2.5 GB`;
      case 'busy':
        return `${JOBS[status.doing]} is rendering. The canvas goes on when it is done`;
      case 'error':
        return status.detail;
      case 'ready':
        return shown ? '' : 'Draw something';
    }
  });
</script>

<svelte:window
  onkeydown={keydown}
  onpaste={(event) => active && addImage(event.clipboardData?.files[0])}
  ondragover={(event) => event.preventDefault()}
  ondrop={(event) => {
    event.preventDefault();
    if (active) void addImage(event.dataTransfer?.files[0]);
  }}
/>

<div class={['live', { stacked }]}>
  <div class="tools" role="toolbar" aria-label="Drawing tools" aria-orientation="vertical">
    <div class="pair">
    {#each TOOLS as item (item.tool)}
      <button
        class="icon"
        type="button"
        title="{item.name} ({item.key})"
        aria-label={item.name}
        aria-pressed={tool === item.tool}
        onclick={() => (tool = item.tool)}
      >
        <item.icon size={18} strokeWidth={1.75} />
      </button>
    {/each}
    <button class="icon" type="button" title="Add an image" aria-label="Add an image" onclick={() => imageInput.click()}>
      <ImagePlus size={18} strokeWidth={1.75} />
    </button>
    </div>

    <div class="pair brushes">
      {#each BRUSHES as preset (preset)}
        <button
          type="button"
          class="icon"
          title="Brush size {preset}. Use [ and ] for sizes in between"
          aria-label="Brush size {preset}"
          aria-pressed={brushSize === preset}
          onclick={() => (brushSize = preset)}
        >
          <i style:width="{4 + preset / 4}px"></i>
        </button>
      {/each}
    </div>

    <div class="colours">
      {#each Object.entries(COLOURS) as [swatch, name] (swatch)}
        <button
          type="button"
          style:background={swatch}
          title={name}
          aria-label={name}
          aria-pressed={color === swatch}
          onclick={() => {
            color = swatch;
            if (tool === 'eraser' || tool === 'pick') tool = 'brush';
          }}
        ></button>
      {/each}
    </div>
    <label class="well" title="Any colour" style:background={color}>
      <input type="color" bind:value={color} aria-label="Any colour" />
    </label>
  </div>

  <div class="bench">
    <Sheet title={source ? 'Your input' : 'Your drawing'} input ratio={size.width / size.height}>
      {#snippet actions()}
        <button class="icon" type="button" title="Undo (Ctrl Z)" aria-label="Undo" disabled={!canUndo}
          onclick={undo}><Undo2 size={16} /></button>
        <button class="icon" type="button" title="Redo (Ctrl Shift Z)" aria-label="Redo" disabled={!canRedo}
          onclick={redo}><Redo2 size={16} /></button>
        <button class="icon" type="button" title="Clear the sheet" aria-label="Clear the sheet" disabled={isBlank}
          onclick={() => { drawing.commit({ kind: 'clear' }); touch(); }}><Trash2 size={16} /></button>
        <button class="icon" type="button" title="Redraw it from the start" aria-label="Redraw it from the start" disabled={isBlank}
          onclick={replay}><Play size={16} /></button>
      {/snippet}
      <div class="paper" style:background={paper}></div>
      {#if source}
        <div
          class={['source', { mirror: source.mirror }]}
          style:opacity={stacked ? overlay : 1}
          {@attach showVideo(source.video)}
        ></div>
      {/if}
      <Surface
        bind:this={surface}
        {drawing}
        {tool}
        {color}
        {brushSize}
        opacity={stacked ? overlay : 1}
        onchange={touch}
        onpick={(picked) => { color = picked; tool = 'brush'; }}
      />
    </Sheet>

    <Sheet title="Render" ratio={size.width / size.height}>
      {#snippet actions()}
        {#if shown}
          <p class="speed">
            {#if fps}<span>{fps.toFixed(fps < 10 ? 1 : 0)} fps</span>{/if}
            <span title="{Math.round(shown.gpuMs)} ms of it on the GPU">{Math.round(shown.roundTripMs)} ms</span>
          </p>
        {/if}
      {/snippet}
      <canvas class={{ outdated: waiting }} bind:this={renderCanvas} aria-label="Rendered picture"></canvas>
      {#if waiting}<p class={['waiting', { trouble: status.state === 'error' }]}><span>{waiting}</span></p>{/if}
    </Sheet>
  </div>

  <aside class="keeps" aria-label="Keeps">
    <button class="button primary" type="button" title="Keep this picture (K)" disabled={!shown} onclick={keep}>
      <Plus size={16} />Keep
    </button>
    <button class="button" type="button" disabled={!shown} onclick={saveImage}><Download size={16} />Save</button>
    <button class={['button', { recording }]} type="button" disabled={!shown} onclick={record}>
      <i class="dot"></i>{recording ? 'Stop' : 'Record'}
    </button>
    <button class="button" type="button" title="Render a video with these words and settings"
      onclick={() => useOnClip({ prompt: subject, medium, steps, seed })}><Film size={16} />To clip</button>
    <div class="strip">
      {#each keeps as item (item.id)}
        <figure>
          <button type="button" title="Go back to this one" onclick={() => goBackTo(item)}>
            <img src={item.url} alt="Kept: {item.subject}" />
          </button>
          <button class="remove" type="button" title="Remove" aria-label="Remove: {item.subject}" onclick={() => discard(item)}><X size={14} /></button>
        </figure>
      {/each}
    </div>
  </aside>

  <div class="console">
    <div class="words">
      <label class="label" for="subject">What is it?</label>
      <textarea id="subject" class="field" rows="2" maxlength="600" bind:value={subject}></textarea>
      <div class="row">
        <div class="choice" role="group" aria-label="Input">
          {#each SOURCES as item (item.kind)}
            <button type="button" aria-pressed={sourceKind === item.kind} onclick={() => chooseSource(item.kind)}>
              {#if item.kind === 'camera'}<Camera size={16} />{/if}{item.name}
            </button>
          {/each}
        </div>
        <div class="choice" role="group" aria-label="Sheet shape">
          {#each Object.keys(SHAPES) as name (name)}
            <button type="button" aria-pressed={shape === name} onclick={() => setShape(name)}>{name}</button>
          {/each}
        </div>
      </div>
      <div class="row">
        <select class="field starter" aria-label="Start from" value="" onchange={(event) => {
          const key = event.currentTarget.value;
          event.currentTarget.value = '';
          if (key === 'blank') blankSheet();
          else void startFrom(STARTERS[key]);
        }}>
          <option value="" disabled>Start from</option>
          <option value="blank">A blank sheet</option>
          {#each Object.entries(STARTERS) as [key, starter] (key)}<option value={key}>{starter.name}</option>{/each}
        </select>
        <label class="paper-colour">
          <input type="color" value={paper} oninput={(event) => setPaper(event.currentTarget.value)}
            onchange={() => drawing.settlePaper()} />Paper
        </label>
        <div class="choice view" role="group" aria-label="View">
          <button type="button" aria-pressed={!stacked} onclick={() => (stacked = false)}>Side by side</button>
          <button type="button" aria-pressed={stacked} onclick={() => (stacked = true)}>Stacked</button>
        </div>
        {#if stacked}
          <label class="overlay">Drawing on top<input type="range" min="0" max="1" step="0.01" bind:value={overlay} /></label>
        {/if}
      </div>
      {#if sourceError}<p class="trouble" role="alert">{sourceError}</p>{/if}
    </div>

    <Mediums mediums={settings.mediums} bind:selected={medium} {proofs} stale={staleProofs} />

    <div class="dials">
      <Slider label="Strength" bind:value={strength} ends={['Your drawing', 'Your words']} />
      <Slider label="Paper grain" bind:value={grain} ends={['Flat', 'Rough']} />
      <div class="row">
        <div>
          <span class="label" id="passes">Passes</span>
          <div class="choice" role="group" aria-labelledby="passes">
            {#each [1, 2, 3, 4] as count (count)}
              <button type="button" aria-pressed={steps === count} onclick={() => (steps = count)}>{count}</button>
            {/each}
          </div>
        </div>
        <button class="button" type="button" title="New variation (N)" onclick={newVariation}>
          <Dices size={16} />Variation {seed}
        </button>
      </div>
    </div>
  </div>

  <input bind:this={clipInput} type="file" accept="video/*" hidden onchange={(event) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (file) void openSource('clip', VideoSource.clip(file));
  }} />
  <input bind:this={imageInput} type="file" accept="image/*" hidden onchange={(event) => {
    void addImage(event.currentTarget.files?.[0]);
    event.currentTarget.value = '';
  }} />
</div>

<style>
  .live {
    --rail: 88px;
    --keeps: 136px;
    --console: 256px;
    --sheet-max-width: calc((100vw - var(--rail) - var(--keeps) - 72px) / 2);
    --sheet-max-height: calc(100dvh - var(--header) - var(--console) - 92px);
    display: grid;
    grid-template: 1fr auto / var(--rail) minmax(0, 1fr) var(--keeps);
    min-height: calc(100dvh - var(--header));
  }

  .tools {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 12px 8px;
    background: var(--panel);
    border-right: 1px solid var(--line);
  }

  .pair {
    display: grid;
    grid-template-columns: repeat(2, 36px);
  }

  .brushes {
    padding: 8px 0;
    border-block: 1px solid var(--line);
  }

  .brushes i {
    aspect-ratio: 1;
    border-radius: 50%;
    background: currentColor;
  }

  .colours {
    display: grid;
    grid-template-columns: repeat(3, 20px);
    gap: 6px;
  }

  .colours button,
  .well {
    height: 20px;
    padding: 0;
    border: 0;
    border-radius: 2px;
    box-shadow: inset 0 0 0 1px var(--line-strong);
  }

  .colours button[aria-pressed='true'] {
    outline: 2px solid var(--ink);
    outline-offset: 1px;
  }

  .well {
    display: block;
    height: 28px;
    cursor: pointer;
  }

  .well input {
    opacity: 0;
    width: 100%;
    height: 100%;
    cursor: pointer;
  }

  .well:focus-within {
    outline: 2px solid var(--blue-ink);
    outline-offset: 2px;
  }

  .bench {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 24px;
    padding: 20px 24px;
    overflow: hidden;
    isolation: isolate;
  }

  .bench :global(canvas) {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
  }

  .paper,
  .source {
    position: absolute;
    inset: 0;
  }

  /* Cropped and mirrored like paintSource() does for the frames that are sent. */
  .source :global(video) {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }

  .source.mirror {
    transform: scaleX(-1);
  }

  .waiting {
    position: absolute;
    inset: 0;
    display: grid;
    place-content: center;
    padding: 32px;
    text-align: center;
    text-wrap: balance;
    pointer-events: none;
  }

  .waiting span {
    padding: 8px 12px;
    background: var(--paper);
    border-radius: 2px;
  }

  .outdated {
    opacity: 0.3;
  }

  .waiting.trouble {
    color: var(--red);
  }

  .speed {
    display: flex;
    gap: 12px;
    padding-right: 6px;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .stacked .bench :global(.sheet) {
    grid-area: 1 / 1;
  }

  .stacked .bench {
    display: grid;
    place-content: center;
    --sheet-max-width: calc(100vw - var(--rail) - var(--keeps) - 48px);
  }

  .stacked .bench :global(.sheet:first-child::before),
  .stacked .bench :global(.sheet:first-child .pegs) {
    visibility: hidden;
  }

  .stacked .bench :global(.sheet:first-child) {
    order: 2;
    z-index: 1;
    background: none;
    box-shadow: none;
  }

  .stacked .bench :global(.sheet:first-child .picture),
  .stacked .paper {
    background: none !important;
  }

  /* The drawing lies on top of the render, and must not lie on top of this. */
  .stacked .waiting {
    z-index: 2;
  }

  /* One strip of controls is enough for two sheets on the same pegs. */
  .stacked .bench :global(.sheet:nth-child(2) h2),
  .stacked .bench :global(.sheet:nth-child(2) .actions) {
    visibility: hidden;
  }

  .keeps {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 12px;
    background: var(--panel);
    border-left: 1px solid var(--line);
  }

  .keeps .button {
    justify-content: flex-start;
  }

  .dot {
    width: 10px;
    height: 10px;
    margin: 0 3px;
    border-radius: 50%;
    background: var(--red);
  }

  .recording .dot {
    border-radius: 1px;
  }

  .strip {
    flex: 1 1 0;
    min-height: 0;
    display: grid;
    align-content: start;
    gap: 8px;
    margin-top: 8px;
    overflow-y: auto;
  }

  figure {
    position: relative;
  }

  figure button:first-child {
    display: block;
    width: 100%;
    padding: 0;
    border: 0;
    background: none;
  }

  figure img {
    display: block;
    width: 100%;
  }

  .remove {
    position: absolute;
    top: 4px;
    right: 4px;
    display: grid;
    place-items: center;
    width: 24px;
    height: 24px;
    padding: 0;
    border: 0;
    border-radius: 2px;
    background: var(--paper);
    opacity: 0;
  }

  figure:hover .remove,
  .remove:focus-visible {
    opacity: 1;
  }

  @media (hover: none) {
    .remove {
      opacity: 1;
    }
  }

  .console {
    grid-column: 1 / -1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 320px);
    gap: 40px;
    min-height: var(--console);
    padding: 16px 24px 20px;
    background: var(--panel);
    border-top: 1px solid var(--line);
  }

  .words {
    display: grid;
    align-content: start;
  }

  #subject {
    font-size: 17px;
    line-height: 24px;
  }

  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: 8px;
    margin-top: 8px;
  }

  .dials {
    display: grid;
    align-content: start;
    gap: 8px;
  }

  .dials .row {
    justify-content: space-between;
    margin: 0;
  }

  .starter {
    width: 128px;
  }

  .overlay {
    display: flex;
    align-items: center;
    gap: 8px;
    min-height: 36px;
  }

  .overlay input {
    width: 96px;
    accent-color: var(--ink);
  }

  .paper-colour {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 36px;
    padding-right: 8px;
    cursor: pointer;
  }

  .paper-colour input {
    width: 28px;
    height: 28px;
    padding: 0;
    border: 1px solid var(--line-strong);
    background: none;
    cursor: pointer;
  }

  @media (max-width: 1180px) {
    .console {
      grid-template-columns: minmax(0, 1fr) auto;
    }

    .dials {
      grid-column: 1 / -1;
      grid-template-columns: 1fr 1fr auto;
      gap: 32px;
    }

    .dials .row {
      flex-wrap: nowrap;
    }

    .live {
      --console: 340px;
    }
  }

  @media (max-width: 860px) {
    .live {
      --sheet-max-width: calc((100vw - 36px) / 2);
      --sheet-max-height: 100vw;
      grid-template: auto / minmax(0, 1fr);
    }

    .bench {
      order: -1;
      gap: 12px;
      padding: 12px;
    }

    .stacked .bench {
      --sheet-max-width: calc(100vw - 24px);
    }

    .tools {
      flex-flow: row wrap;
      justify-content: center;
      border: 0;
      border-block: 1px solid var(--line);
    }

    .pair {
      grid-template-columns: repeat(4, 36px);
    }

    .brushes {
      padding: 0;
      border: 0;
    }

    .colours {
      grid-template-columns: repeat(6, 24px);
      align-content: center;
    }

    .colours button {
      height: 24px;
    }

    .well {
      width: 56px;
      align-self: center;
    }

    .keeps {
      flex-flow: row wrap;
      border: 0;
    }

    .strip {
      flex: 1 0 100%;
      grid-template-columns: repeat(auto-fill, minmax(88px, 1fr));
    }

    .console,
    .dials {
      grid-template-columns: minmax(0, 1fr);
      gap: 24px;
      padding-inline: 16px;
    }

    .dials {
      padding: 0;
      gap: 12px;
    }
  }

  /* Too narrow for two sheets next to each other. */
  @media (max-width: 560px) {
    .live {
      --sheet-max-width: calc(100vw - 24px);
    }

    .bench {
      flex-direction: column;
    }

    .view {
      display: none;
    }

    /* Within reach of the thumb, and always in sight of the sheet. */
    .tools {
      position: sticky;
      z-index: 2;
      bottom: 0;
      gap: 4px 12px;
      padding: 8px;
    }

    .tools .pair:first-child {
      grid-template-columns: repeat(8, 36px);
      justify-content: center;
      flex: 1 0 100%;
    }

    .brushes {
      flex: 1 0 100%;
      justify-content: center;
    }

    .colours {
      flex: 1;
      max-width: 420px;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 3px;
    }

    .well {
      width: 40px;
    }

    .colours button {
      height: 28px;
    }
  }

  @media (max-width: 359px) {
    .colours {
      grid-template-columns: repeat(6, minmax(0, 1fr));
    }
  }
</style>
