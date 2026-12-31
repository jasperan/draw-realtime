<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { type Job, type Settings } from '../lib/api';
  import { JobRunner } from '../lib/runner.svelte';

  let { settings }: { settings: Settings } = $props();

  const models = $derived(Object.entries(settings.models).filter(([, item]) => item.task === 'text-to-video'));
  const usable = $derived(models.filter(([, item]) => item.unavailable === null));
  let model = $derived((usable[0] ?? models[0])[0]);
  let prompt = $state('');
  let frames = $state(21);
  const runner = new JobRunner<Job>('/api/job', '/api/jobs');
  const job = $derived(runner.job);

  onMount(() => void runner.resume(({ input_path }) => input_path === ''));
  onDestroy(() => runner.close());
</script>

<div class="page">
  <header>
    <h2 class="title">Video from words alone</h2>
    <p class="note">MonarchRT writes a short 832 by 480 clip from a prompt. It is a separate install with its own weights.</p>
  </header>

  {#if usable.length}
    <form
      onsubmit={(event) => {
        event.preventDefault();
        void runner.start('/api/generate', { prompt, model, num_frames: frames });
      }}
    >
      <div class="wide">
        <label class="label" for="text-prompt">What happens</label>
        <textarea id="text-prompt" class="field" rows="3" bind:value={prompt} placeholder="a golden retriever running through a meadow, evening light"></textarea>
      </div>
      <div>
        <label class="label" for="text-model">Model</label>
        <select id="text-model" class="field" bind:value={model}>
          {#each models as [key, item] (key)}
            <option value={key} disabled={item.unavailable !== null}>{item.name}</option>
          {/each}
        </select>
      </div>
      <div>
        <label class="label" for="text-frames">Length</label>
        <select id="text-frames" class="field" bind:value={frames}>
          {#each [21, 41, 61, 81] as count (count)}<option value={count}>{count} frames</option>{/each}
        </select>
      </div>
      {#if runner.running}
        <button class="button" type="button" disabled={runner.stopping} onclick={() => runner.stop()}>
          {runner.stopping ? 'Stopping' : 'Stop'}
        </button>
      {:else}
        <button class="button primary" type="submit" disabled={!prompt.trim()}>Render video</button>
      {/if}
    </form>
    {#if runner.running}<progress max="100" aria-label="Render progress" value={job?.progress || undefined}></progress>{/if}
    {#if job?.status === 'completed'}
      <!-- svelte-ignore a11y_media_has_caption -->
      <video src="/api/output/{encodeURIComponent(job.output_filename)}" controls loop autoplay muted playsinline></video>
    {/if}
  {:else}
    <dl>
      {#each models as [key, item] (key)}
        <dt>{item.name}</dt>
        <dd>{item.unavailable}</dd>
      {/each}
    </dl>
    <p>
      The <a href="https://github.com/jasperan/draw-realtime#text-to-video" target="_blank" rel="noreferrer">README</a>
      says how to install MonarchRT. Restart the server afterwards.
    </p>
  {/if}
  {#if runner.error}<p class="trouble" role="alert">{runner.error}</p>{/if}
</div>

<style>
  .page {
    display: grid;
    gap: 24px;
    max-width: 880px;
    margin: 0 auto;
    padding: 48px 24px;
  }

  header {
    display: grid;
    gap: 8px;
    max-width: 60ch;
  }

  form {
    display: grid;
    grid-template-columns: 1fr 1fr auto;
    align-items: end;
    gap: 16px;
  }

  .wide {
    grid-column: 1 / -1;
  }

  video {
    display: block;
    width: 100%;
  }

  dl {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 8px 24px;
    margin: 0;
  }

  dt {
    font-weight: 500;
  }

  dd {
    margin: 0;
    color: var(--ink-2);
  }

  a {
    color: var(--blue-ink);
  }

  @media (max-width: 640px) {
    form {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
