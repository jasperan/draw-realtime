<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { Dices, Download } from '@lucide/svelte';
  import exampleClip from '../assets/example-clip.webp';
  import exampleRender from '../assets/example-render.webp';
  import ClipPicker from '../components/ClipPicker.svelte';
  import Compare from '../components/Compare.svelte';
  import Mediums from '../components/Mediums.svelte';
  import Slider from '../components/Slider.svelte';
  import { clock, type Clip, type Job, type Settings } from '../lib/api';
  import { handoff } from '../lib/handoff.svelte';
  import { JobRunner } from '../lib/runner.svelte';

  let { settings }: { settings: Settings } = $props();

  let clip = $state<Clip | null>(null);
  let model = $derived(settings.default_model);
  let subject = $state('');
  let medium = $state('oil');
  // CLIP_LOOK in app/video_processor.py
  let strength = $state(0.45);
  let grain = $state(0.35);
  let steps = $state(2);
  let seed = $state(2);
  const runner = new JobRunner<Job>('/api/job', '/api/jobs');

  const models = $derived(Object.entries(settings.models).filter(([, item]) => item.task === 'video-to-video'));
  const live = $derived(settings.models[model].live);
  // The last job stays on show until another clip is chosen.
  const job = $derived(runner.job && runner.job.input_path === clip?.name ? runner.job : null);
  const preview = $derived(
    runner.running && job?.preview_frame && job.input_frame
      ? {
          before: `/api/preview/${job.input_frame}?f=${job.current_frame}`,
          after: `/api/preview/${job.preview_frame}?f=${job.current_frame}`,
        }
      : null,
  );
  const result = $derived(
    job?.status === 'completed' ? `/api/output/${encodeURIComponent(job.output_filename)}` : '',
  );

  $effect(() => {
    const { look } = handoff;
    if (!look) return;
    subject = look.prompt;
    if (look.model && !settings.models[look.model]?.unavailable) model = look.model;
    if (look.medium) medium = look.medium;
    strength = look.strength ?? strength;
    grain = look.grain ?? grain;
    steps = look.steps ?? steps;
    seed = look.seed ?? seed;
    handoff.look = null;
  });

  onMount(async () => {
    const open = await runner.resume(({ input_path }) => input_path !== '');
    if (!open) return;
    // Uploads carry an id in front of their name.
    const uploaded = /^[0-9a-f]{8}_/.test(open.input_path);
    clip = {
      field: uploaded ? 'uploaded_file' : 'video_name',
      name: open.input_path,
      label: uploaded ? open.input_path.slice(9) : open.input_path,
      url: `/api/input/${encodeURIComponent(open.input_path)}`,
    };
    ({ prompt: subject, model } = open);
    medium = open.medium ?? medium;
    if (open.params) ({ strength, grain, steps, seed } = open.params);
  });
  onDestroy(() => runner.close());

  const missing = $derived.by(() => {
    if (!clip) return subject.trim() ? 'Choose a clip first' : 'Choose a clip and say what is in it';
    return subject.trim() ? '' : 'Say what is in the clip';
  });

  function render() {
    if (!clip) return;
    const fields: Record<string, string | number> = { [clip.field]: clip.name, model, prompt: subject, medium };
    if (live) Object.assign(fields, { strength, grain, steps, seed });
    void runner.start('/api/process', fields);
  }
</script>

<div class="clip">
  <section class="stage" aria-label="Clip">
    {#if clip}
      <Compare before={clip.url} after={result} {preview} />
      {#if runner.running && job}
        <div class="progress">
          <progress max="100" aria-label="Render progress" value={job.status === 'pending' ? undefined : job.progress}>{job.progress}%</progress>
          <p>
            {#if job.current_frame}
              Frame {job.current_frame} of {job.total_frames}, {job.processing_fps} fps, {clock(job.eta_seconds)} left
            {:else}
              {job.status === 'pending' ? 'Waiting for another render to finish' : 'Loading the model'}
            {/if}
          </p>
        </div>
      {:else if result && job}
        <a class="button" href={result} download={job.output_filename}><Download size={16} />Save video</a>
      {/if}
    {:else}
      <div class="empty">
        <Compare preview={{ before: exampleClip, after: exampleRender }} split={40} />
        <h2 class="title">Redraw a whole clip</h2>
        <p class="note">
          “A golden retriever running through a meadow”, in oil. Say what is in the clip and the picture holds together.
          Ask for something else and it changes from frame to frame.
        </p>
      </div>
    {/if}
  </section>

  <form
    class="controls"
    onsubmit={(event) => {
      event.preventDefault();
      render();
    }}
  >
    <ClipPicker bind:clip disabled={runner.running} />
    <div>
      <label class="label" for="clip-subject">What is it?</label>
      <textarea id="clip-subject" class="field" rows="2" maxlength="600" placeholder="a man walking along a pier" bind:value={subject}
      ></textarea>
    </div>
    <div>
      <label class="label" for="clip-model">Model</label>
      <select id="clip-model" class="field" bind:value={model}>
        {#each models as [key, item] (key)}
          <option value={key} disabled={item.unavailable !== null}>
            {item.name}{item.unavailable ? ` (${item.unavailable})` : ''}
          </option>
        {/each}
      </select>
      <p class="note">{settings.models[model].description}</p>
    </div>
    <Mediums mediums={settings.mediums} bind:selected={medium} compact />
    {#if live}
      <Slider label="Strength" bind:value={strength} ends={['The clip', 'Your words']} />
      <Slider label="Paper grain" bind:value={grain} ends={['Flat', 'Rough']} />
      <Slider label="Passes" bind:value={steps} min={1} max={4} step={1} percent={false} />
      <button class="button" type="button" onclick={() => (seed = Math.floor(Math.random() * 10_000))}>
        <Dices size={16} />Variation {seed}
      </button>
    {/if}
    <div class="go">
      {#if runner.error}<p class="trouble" role="alert">{runner.error}</p>{/if}
      {#if runner.running}
        <button class="button" type="button" disabled={runner.stopping} onclick={() => runner.stop()}>
          {runner.stopping ? 'Stopping' : 'Stop'}
        </button>
      {:else}
        {#if missing}<p class="note">{missing}</p>{/if}
        <button class="button primary" type="submit" disabled={missing !== ''}>Render clip</button>
      {/if}
    </div>
  </form>
</div>

<style>
  .clip {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 360px;
    height: calc(100dvh - var(--header));
  }

  .go {
    position: sticky;
    bottom: 0;
    display: grid;
    gap: 8px;
    margin: 0 -24px;
    padding: 12px 24px 16px;
    background: var(--panel);
    border-top: 1px solid var(--line);
  }

  .stage {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    align-content: start;
    gap: 16px;
    padding: 24px;
  }

  .stage:has(.empty) {
    align-content: center;
  }

  .stage > .button {
    justify-self: start;
  }

  .empty {
    width: min(100%, 720px);
    margin: auto;
    display: grid;
    gap: 12px;
  }

  .empty .note {
    font-size: 16px;
    line-height: 24px;
    color: var(--ink-2);
  }

  .controls {
    display: grid;
    align-content: start;
    gap: 20px;
    padding: 20px 24px 0;
    overflow-y: auto;
    background: var(--panel);
    border-left: 1px solid var(--line);
  }

  .controls div:not(.go) > .note {
    margin-top: 6px;
  }

  progress {
    margin-bottom: 8px;
  }

  @media (max-width: 900px) {
    .clip {
      grid-template-columns: minmax(0, 1fr);
      height: auto;
    }

    .controls {
      border-left: 0;
      border-top: 1px solid var(--line);
    }
  }
</style>
