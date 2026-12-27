<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import exampleStyles from '../assets/example-styles.webp';
  import ClipPicker from '../components/ClipPicker.svelte';
  import { type Clip, type Settings, type StylesJob } from '../lib/api';
  import { JobRunner } from '../lib/runner.svelte';

  let { settings }: { settings: Settings } = $props();

  const NAMES: Record<string, string> = {
    'oil-painting': 'Oil painting',
    watercolor: 'Watercolour',
    impressionist: 'Impressionist',
    'pop-art': 'Pop art',
    'ukiyo-e': 'Woodblock print',
  };

  let clip = $state<Clip | null>(null);
  let description = $state('');
  const runner = new JobRunner<StylesJob>('/api/multistyle/job', '/api/multistyle/jobs');
  const job = $derived(runner.job);
  const missing = $derived(settings.models['flux2-klein'].unavailable);

  onMount(() => void runner.resume());
  onDestroy(() => runner.close());

  const doing = $derived.by(() => {
    if (!job) return '';
    if (runner.stopping) return 'Stopping after this frame';
    if (job.status === 'analyzing') return 'Looking at the clip';
    if (job.status === 'creating_grid') return 'Putting the grid together';
    if (job.status === 'generating') {
      return `${NAMES[job.current_style_name] ?? 'Loading the model'}, ${job.current_style_index + 1} of 5`;
    }
    return 'Waiting for the GPU';
  });

  function url(name: string): string {
    return `/api/output/${encodeURIComponent(name)}`;
  }

  function nameOf(file: string): string {
    const slug = Object.keys(NAMES).find((key) => file.includes(`_${key}_`));
    return slug ? NAMES[slug] : file;
  }

  function render() {
    if (!clip) return;
    const fields: Record<string, string> = { [clip.field]: clip.name };
    if (description.trim()) fields.custom_description = description.trim();
    void runner.start('/api/multistyle/process', fields);
  }
</script>

<div class="page">
  <header>
    <h2 class="title">One clip, five painters</h2>
    <p class="note">
      FLUX.2 klein repaints the clip five times and lays the results out in a grid with the original. It takes seconds per
      frame, so use a clip of a second or two.
    </p>
  </header>

  <form
    onsubmit={(event) => {
      event.preventDefault();
      render();
    }}
  >
    <ClipPicker bind:clip disabled={runner.running} />
    <div>
      <label class="label" for="description">What happens in it</label>
      <input id="description" class="field" maxlength="600" bind:value={description} disabled={runner.running} placeholder="Leave empty to have LLaVA describe it" />
    </div>
    {#if runner.running}
      <button class="button" type="button" disabled={runner.stopping} onclick={() => runner.stop()}>{runner.stopping ? 'Stopping' : 'Stop'}</button>
    {:else}
      <button class="button primary" type="submit" disabled={!clip || missing !== null}>Render five styles</button>
    {/if}
  </form>
  {#if missing}<p class="trouble">FLUX.2 klein cannot run here. {missing}</p>{/if}
  {#if runner.error}<p class="trouble">{runner.error}</p>{/if}

  {#if !job}
    <figure>
      <img src={exampleStyles} width="1080" height="393" alt="The same retriever as an oil painting, a watercolour, an impressionist painting, pop art, a woodblock print, and as filmed" />
      <figcaption>One frame of a grid. Bottom right is the clip as it was filmed.</figcaption>
    </figure>
  {/if}

  {#if job && runner.running}
    <div class="progress">
      <progress max="100" value={job.overall_progress}></progress>
      <p>{doing}</p>
    </div>
  {/if}
  {#if job?.description}<p class="note">{job.description}</p>{/if}
  {#if job?.grid_output}
    <!-- svelte-ignore a11y_media_has_caption -->
    <video src={url(job.grid_output)} controls loop autoplay muted playsinline></video>
  {/if}
  {#if job?.completed_outputs.length}
    <div class="results">
      {#each job.completed_outputs as output (output)}
        <figure>
          <!-- svelte-ignore a11y_media_has_caption -->
          <video src={url(output)} controls loop muted playsinline></video>
          <figcaption>{nameOf(output)}</figcaption>
        </figure>
      {/each}
    </div>
  {/if}
</div>

<style>
  .page {
    display: grid;
    gap: 24px;
    max-width: 1080px;
    margin: 0 auto;
    padding: 48px 24px;
  }

  header {
    max-width: 60ch;
    display: grid;
    gap: 8px;
  }

  form {
    display: grid;
    grid-template-columns: 1fr 1fr auto;
    align-items: start;
    gap: 16px;
  }

  form .field {
    min-height: 56px;
  }

  form .button {
    min-height: 56px;
    margin-top: 28px;
  }

  progress {
    display: block;
    width: 100%;
    height: 4px;
    margin-bottom: 8px;
    accent-color: var(--ink);
  }

  video,
  img {
    display: block;
    width: 100%;
    height: auto;
    background: var(--bench-deep);
  }

  .results {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 24px 16px;
  }

  figcaption {
    margin-top: 8px;
    font-weight: 500;
  }

  @media (max-width: 760px) {
    form {
      grid-template-columns: minmax(0, 1fr);
    }

    form .button {
      margin-top: 0;
    }
  }
</style>
