<script lang="ts">
  import { Pause, Play } from '@lucide/svelte';
  import { clock } from '../lib/api';

  type Props = {
    /** The clip. Leave empty when there is only a preview pair to show. */
    before?: string;
    /** Rendered video. Leave empty to show only the clip. */
    after?: string;
    /** Latest still pair while a render is running. */
    preview?: { before: string; after: string } | null;
    /** Where the divider sits, in percent from the left. */
    split?: number;
  };
  let { before = '', after = '', preview = null, split = 50 }: Props = $props();

  let stage: HTMLDivElement;
  let beforeVideo = $state<HTMLVideoElement>();
  let afterVideo = $state<HTMLVideoElement>();
  let paused = $state(true);
  let time = $state(0);
  let duration = $state(0);
  let ratio = $state(16 / 9);

  const compared = $derived(Boolean(after || preview));

  // The render leads because it is what people look at. The clip follows it.
  const leader = $derived(afterVideo ?? beforeVideo);

  $effect(() => {
    void [before, after];
    time = 0;
    paused = true;
    // What was rendered is what people came for. A sliver of the clip shows
    // where to drag.
    if (after) split = 6;
  });

  $effect(() => {
    if (!leader) return;
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (!leader) return;
      time = leader.currentTime;
      duration = leader.duration || 0;
      paused = leader.paused;
      if (beforeVideo && beforeVideo !== leader && Math.abs(beforeVideo.currentTime - time) > 0.08) {
        beforeVideo.currentTime = time;
      }
    };
    tick();
    return () => cancelAnimationFrame(frame);
  });

  function toggle() {
    if (!leader) return;
    if (leader.paused) {
      if (beforeVideo && beforeVideo !== leader) beforeVideo.currentTime = leader.currentTime;
      void leader.play();
      if (beforeVideo !== leader) void beforeVideo?.play();
    } else {
      leader.pause();
      beforeVideo?.pause();
    }
  }

  function seek(to: number) {
    if (leader) leader.currentTime = to;
    if (beforeVideo) beforeVideo.currentTime = to;
  }

  function drag(event: PointerEvent) {
    if (!(event.buttons & 1)) return;
    const box = stage.getBoundingClientRect();
    split = Math.min(100, Math.max(0, ((event.clientX - box.left) / box.width) * 100));
  }
</script>

<div class="compare">
  <div
    class="stage"
    bind:this={stage}
    style:--split="{split}%"
    style:--ratio={ratio}
    role="presentation"
    onpointerdown={(event) => {
      if (!compared) return;
      stage.setPointerCapture(event.pointerId);
      drag(event);
    }}
    onpointermove={(event) => compared && drag(event)}
  >
    {#if before}
    <!-- svelte-ignore a11y_media_has_caption -->
    <video
      bind:this={beforeVideo}
      src={before}
      muted
      loop
      playsinline
      preload="auto"
      onloadedmetadata={(event) => (ratio = event.currentTarget.videoWidth / event.currentTarget.videoHeight || 16 / 9)}
    ></video>
    {/if}
    {#if after}
      <!-- svelte-ignore a11y_media_has_caption -->
      <video class="after" bind:this={afterVideo} src={after} loop playsinline preload="auto"></video>
    {:else if preview}
      <img src={preview.before} alt="" />
      <img class="after" src={preview.after} alt="Latest rendered frame" />
    {/if}
    {#if compared}
      <div class="wipe" aria-hidden="true"></div>
      <span class="tag before">Clip</span>
      <span class="tag render">Render</span>
    {/if}
  </div>
  {#if before || compared}<div class="transport">
    {#if before}
    <button class="icon" type="button" aria-label={paused ? 'Play' : 'Pause'} onclick={toggle} disabled={!duration || Boolean(preview)}>
      {#if paused}<Play size={18} />{:else}<Pause size={18} />{/if}
    </button>
    <input type="range" min="0" max={duration || 1} step="0.01" value={time} aria-label="Position" disabled={!duration || Boolean(preview)}
      oninput={(event) => seek(event.currentTarget.valueAsNumber)} />
    <span class="time">{clock(time, duration < 10)} / {clock(duration, duration < 10)}</span>
    {/if}
    {#if compared}
      <label class="split">Wipe<input type="range" min="0" max="100" bind:value={split} /></label>
    {/if}
  </div>{/if}
</div>

<style>
  .stage {
    position: relative;
    aspect-ratio: var(--ratio);
    max-height: calc(100dvh - var(--header) - 180px);
    max-width: 100%;
    margin-inline: auto;
    background: var(--bench-deep);
    overflow: hidden;
    touch-action: pan-y;
  }

  video,
  img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    pointer-events: none;
  }

  .after {
    clip-path: inset(0 0 0 var(--split));
  }

  .wipe {
    position: absolute;
    inset: 0 auto 0 var(--split);
    width: 2px;
    margin-left: -1px;
    background: var(--ink);
    box-shadow: 0 0 0 1px rgb(0 0 0 / 0.35);
    cursor: ew-resize;
  }

  .tag {
    position: absolute;
    bottom: 12px;
    padding: 2px 8px;
    border-radius: 2px;
    background: var(--paper);
    font-weight: 500;
    pointer-events: none;
  }

  .tag.before {
    left: 12px;
    color: var(--blue-ink);
  }

  .tag.render {
    right: 12px;
  }

  .transport {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 8px;
  }

  input[type='range'] {
    accent-color: var(--ink);
  }

  .transport > input {
    flex: 1;
    min-width: 0;
  }

  .time {
    color: var(--ink-2);
    white-space: nowrap;
  }

  .split {
    display: flex;
    margin-left: auto;
    align-items: center;
    gap: 8px;
    color: var(--ink-2);
  }

  .split input {
    width: 88px;
  }

  @media (max-width: 560px) {
    .transport {
      flex-wrap: wrap;
      gap: 4px 12px;
    }

    .split {
      flex: 1 0 100%;
      gap: 12px;
    }

    .split input {
      flex: 1;
      height: 24px;
    }
  }
</style>
