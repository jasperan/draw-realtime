<script lang="ts" module>
  export type Tool = 'brush' | 'eraser' | 'cutout' | 'rect' | 'ellipse' | 'fill' | 'pick';
</script>

<script lang="ts">
  import type { Drawing, Op } from '../lib/drawing';

  type Props = {
    drawing: Drawing;
    tool: Tool;
    color: string;
    brushSize: number;
    /** Opacity of the strokes, for drawing on top of the render. */
    opacity?: number;
    onchange: (committed: boolean) => void;
    onpick: (color: string) => void;
  };
  let { drawing, tool, color, brushSize, opacity = 1, onchange, onpick }: Props = $props();

  let host: HTMLDivElement;
  let ring = $state<{ x: number; y: number; width: number } | null>(null);
  let active: Op | null = null;
  /** The points of `active`, while they are being added. */
  let trail: number[] = [];
  let startedAt = 0;

  const strokes = $derived(tool === 'brush' || tool === 'eraser');

  $effect(() => {
    drawing.layer.className = 'layer';
    host.append(drawing.layer);
    return () => drawing.layer.remove();
  });

  function locate(event: PointerEvent) {
    const box = host.getBoundingClientRect();
    const scale = box.width / drawing.size.width;
    return drawing.toBoard((event.clientX - box.left) / scale, (event.clientY - box.top) / scale);
  }

  function down(event: PointerEvent) {
    if (event.button !== 0 || active) return;
    const { x, y } = locate(event);
    if (tool === 'pick' || event.altKey) {
      onpick(drawing.colorAt(x, y));
      return;
    }
    if (tool === 'fill') {
      drawing.commit({ kind: 'fill', color, x, y, sheet: drawing.size });
      onchange(true);
      return;
    }
    host.setPointerCapture(event.pointerId);
    drawing.hold();
    startedAt = event.timeStamp;
    trail = [x, y, pressure(event), 0];
    if (strokes) {
      active = { kind: 'stroke', color, size: brushSize, erase: tool === 'eraser', points: trail };
      drawing.extendStroke(active, 0);
      onchange(false);
    } else if (tool === 'cutout') {
      active = { kind: 'cutout', color, points: trail };
    } else {
      active = { kind: tool as 'rect' | 'ellipse', color, x0: x, y0: y, x1: x, y1: y };
    }
  }

  // Only a pen reports real pressure. A mouse always says 0.5.
  function pressure(event: PointerEvent): number {
    return event.pointerType === 'pen' ? event.pressure : 1;
  }

  function move(event: PointerEvent) {
    const box = host.getBoundingClientRect();
    ring = {
      x: event.clientX - box.left,
      y: event.clientY - box.top,
      width: (brushSize * drawing.zoom * box.width) / drawing.size.width,
    };
    if (!active) return;
    if (active.kind === 'stroke' || active.kind === 'cutout') {
      const from = trail.length / 4;
      const samples = event.getCoalescedEvents?.() ?? [];
      for (const sample of samples.length ? samples : [event]) {
        const { x, y } = locate(sample);
        trail.push(x, y, pressure(sample), sample.timeStamp - startedAt);
      }
      if (active.kind === 'stroke') drawing.extendStroke(active, from);
      else drawing.preview(active);
    } else if (active.kind === 'rect' || active.kind === 'ellipse') {
      let { x, y } = locate(event);
      if (event.shiftKey) {
        const side = Math.max(Math.abs(x - active.x0), Math.abs(y - active.y0));
        x = active.x0 + side * Math.sign(x - active.x0);
        y = active.y0 + side * Math.sign(y - active.y0);
      }
      active.x1 = x;
      active.y1 = y;
      drawing.preview(active);
    }
    onchange(false);
  }

  function up() {
    if (!active) return;
    // Repainted in one go, exactly as undo and the time-lapse will paint it.
    drawing.preview(active);
    drawing.commit(active, true);
    drawing.release();
    active = null;
    onchange(true);
  }

  /** Drop the mark being made. Returns whether there was one. */
  export function cancel(): boolean {
    if (!active) return false;
    active = null;
    drawing.preview();
    drawing.release();
    onchange(false);
    return true;
  }
</script>

<!-- Drawing needs a pointer. Every other control on the page works from the keyboard. -->
<div
  bind:this={host}
  class={["surface", { strokes }]}
  style:--opacity={opacity}
  role="img"
  aria-label="Drawing surface"
  onpointerdown={down}
  onpointermove={move}
  onpointerup={up}
  onpointercancel={cancel}
  onpointerleave={() => (ring = null)}
>
  {#if ring && strokes}
    <span
      class="ring"
      style:left="{ring.x}px"
      style:top="{ring.y}px"
      style:width="{ring.width}px"
    ></span>
  {/if}
</div>

<style>
  .surface {
    position: absolute;
    inset: 0;
    cursor: crosshair;
    touch-action: none;
    user-select: none;
  }

  .surface.strokes {
    cursor: none;
  }

  .surface :global(.layer) {
    display: block;
    width: 100%;
    height: 100%;
    opacity: var(--opacity);
  }

  .ring {
    position: absolute;
    z-index: 1;
    aspect-ratio: 1;
    min-width: 4px;
    border-radius: 50%;
    border: 1px solid #fff;
    outline: 1px solid #000;
    transform: translate(-50%, -50%);
    pointer-events: none;
  }
</style>
