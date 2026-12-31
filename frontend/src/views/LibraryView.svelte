<script lang="ts">
  import { Download, Trash2, X } from '@lucide/svelte';
  import { clock, message, request, type Output, type Settings } from '../lib/api';
  import { useOnClip } from '../lib/handoff.svelte';

  let { settings }: { settings: Settings } = $props();

  // A long library fills in behind the first cards instead of holding them up.
  const CARDS_AT_ONCE = 40;

  let outputs = $state.raw<Output[] | null>(null);
  let filled = $state(CARDS_AT_ONCE);
  let error = $state('');
  /** The file that would not go, and why. */
  let kept = $state<{ filename: string; why: string } | null>(null);
  let playing = $state<Output | null>(null);
  let dialog: HTMLDialogElement;

  const day = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });

  async function load() {
    error = '';
    try {
      outputs = (await request<{ outputs: Output[] }>('/api/outputs')).outputs;
    } catch (failure) {
      error = message(failure);
    }
  }
  void load();

  $effect(() => {
    if (!outputs || filled >= outputs.length) return;
    const next = setTimeout(() => (filled += CARDS_AT_ONCE));
    return () => clearTimeout(next);
  });

  function percent(value: number | undefined): string {
    return String(Math.round((value ?? 0) * 100));
  }

  /** "Oil, SD-Turbo, strength 45, grain 35, variation 2" */
  function look({ made_with: made }: Output): string {
    if (!made) return '';
    const parts = [made.medium ? settings.mediums[made.medium] : made.style, settings.models[made.model]?.name ?? made.model];
    if (made.strength !== undefined) parts.push(`strength ${percent(made.strength)}, grain ${percent(made.grain)}`);
    if (made.seed !== undefined) parts.push(`variation ${made.seed}`);
    const text = parts.filter(Boolean).join(', ');
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  function open(output: Output) {
    playing = output;
    dialog.showModal();
  }

  async function remove(output: Output) {
    if (!confirm(`Delete ${output.filename}? The file is removed from disk`)) return;
    kept = null;
    try {
      await request(`/api/output/${encodeURIComponent(output.filename)}`, { method: 'DELETE' });
      outputs = outputs?.filter(({ filename }) => filename !== output.filename) ?? null;
    } catch (failure) {
      kept = { filename: output.filename, why: message(failure) };
    }
  }
</script>

<div class="page">
  <h2 class="title">Library</h2>
  {#if error}
    <p class="trouble" role="alert">{error}</p>
    <button class="button retry" type="button" onclick={load}>Try again</button>
  {:else if !outputs}
    <p class="note patience">Reading the outputs folder</p>
  {:else if outputs.length === 0}
    <p class="note">
      Nothing rendered yet. Clips you <a href="#clip">render</a> land here, and in the outputs folder on disk.
    </p>
  {:else}
    <div class="grid">
      {#each outputs.slice(0, filled) as output (output.filename)}
        <article>
          <button class="thumb" type="button" aria-label="Play {output.filename}" onclick={() => open(output)}>
            <img src={output.thumbnail} alt="" loading="lazy" />
            <span>{clock(output.duration, output.duration < 10)}</span>
          </button>
          <div class="meta">
            <h3 title={output.filename}>{output.made_with?.prompt || output.filename}</h3>
            <p class="note">
              {#if output.made_with}{look(output)}<br />{/if}
              {day.format(new Date(output.created_at))}, {output.width} × {output.height}, {output.size_human}
            </p>
          </div>
          {#if kept?.filename === output.filename}<p class="trouble" role="alert">Not deleted. {kept.why}</p>{/if}
          <div class="actions">
            {#if output.made_with?.source && !output.made_with.style}
              <button class="again" type="button" onclick={() => useOnClip(output.made_with!)}>Use these settings</button>
            {/if}
            <a class="icon" href="/api/output/{encodeURIComponent(output.filename)}" download={output.filename} title="Save" aria-label="Save {output.filename}"><Download size={16} /></a>
            <button class="icon" type="button" title="Delete" aria-label="Delete {output.filename}" onclick={() => remove(output)}><Trash2 size={16} /></button>
          </div>
        </article>
      {/each}
    </div>
  {/if}
</div>

<dialog bind:this={dialog} aria-label={playing?.filename} onclose={() => (playing = null)} onclick={(event) => event.target === dialog && dialog.close()}>
  {#if playing}
    <div class="bar">
      <p>{playing.made_with?.prompt || playing.filename}</p>
      <button class="icon" type="button" title="Close (Esc)" aria-label="Close" onclick={() => dialog.close()}><X size={18} /></button>
    </div>
    <!-- svelte-ignore a11y_media_has_caption -->
    <video src="/api/output/{encodeURIComponent(playing.filename)}" controls loop playsinline></video>
  {/if}
</dialog>

<style>
  .page {
    display: grid;
    gap: 24px;
    padding: 32px 24px;
  }

  .note a {
    color: var(--blue-ink);
  }

  .retry {
    justify-self: start;
  }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 24px 16px;
  }

  article {
    display: grid;
    grid-template-rows: auto 1fr;
    grid-auto-rows: auto;
    gap: 8px;
    /* Cards far off the screen cost nothing until they come near it. */
    content-visibility: auto;
    contain-intrinsic-size: auto 280px;
  }

  .thumb {
    position: relative;
    padding: 0;
    border: 0;
    background: var(--bench-deep);
    aspect-ratio: 16 / 9;
  }

  .thumb img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }

  .thumb span {
    position: absolute;
    right: 8px;
    bottom: 8px;
    padding: 0 6px;
    border-radius: 2px;
    background: var(--paper);
  }

  h3 {
    font-weight: 500;
    overflow-wrap: anywhere;
    text-wrap: balance;
  }

  .actions {
    display: flex;
    align-items: center;
    min-height: 36px;
  }

  .actions a {
    margin-left: auto;
  }

  .again {
    padding: 0;
    border: 0;
    background: none;
    color: var(--blue-ink);
    text-decoration: underline;
    text-underline-offset: 3px;
  }

  dialog {
    max-width: min(92vw, 1100px);
    max-height: 90dvh;
    padding: 0;
    border: 0;
    background: var(--panel);
    overflow: hidden;
  }

  .bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 4px 4px 4px 12px;
  }

  .bar p {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  dialog::backdrop {
    background: rgb(0 0 0 / 0.8);
  }

  dialog video {
    display: block;
    max-width: 100%;
    max-height: calc(90dvh - 44px);
    margin: 0 auto;
  }
</style>
