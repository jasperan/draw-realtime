<script lang="ts">
  import { message, request, type Settings } from './lib/api';
  import type { LiveStatus } from './lib/live';
  import ClipView from './views/ClipView.svelte';
  import LibraryView from './views/LibraryView.svelte';
  import Live from './views/Live.svelte';
  import StylesView from './views/StylesView.svelte';
  import TextView from './views/TextView.svelte';

  const VIEWS = { live: 'Live', clip: 'Clip', styles: 'Five styles', text: 'Text to video', library: 'Library' };
  type View = keyof typeof VIEWS;

  let view = $state<View>(viewFromHash());
  let status = $state<LiveStatus>({ state: 'connecting' });
  let offline = $state(false);
  let loading = $state(loadSettings());
  // Text to video needs a separate install. Without it there is nothing to show.
  let canWrite = $state(false);

  async function loadSettings(): Promise<Settings> {
    offline = false;
    const settings = await request<Settings>('/api/settings').catch((error) => {
      offline = true;
      throw error;
    });
    canWrite = Object.values(settings.models).some((model) => model.task === 'text-to-video' && !model.unavailable);
    return settings;
  }

  function viewFromHash(): View {
    const name = location.hash.slice(1);
    return name in VIEWS ? (name as View) : 'live';
  }

  const opened = $state<Partial<Record<View, true>>>({ [viewFromHash()]: true });

  function show(): void {
    view = viewFromHash();
    opened[view] = true;
    scrollTo(0, 0);
    for (const video of document.querySelectorAll('main video')) (video as HTMLVideoElement).pause();
  }

  const says = $derived.by(() => {
    if (offline) return 'Not connected';
    switch (status.state) {
      case 'connecting':
        return 'Connecting';
      case 'loading':
        return `Loading ${status.model}`;
      case 'busy':
        return { clip: 'Rendering a clip', styles: 'Rendering five styles', text: 'Rendering text to video' }[status.doing];
      case 'error':
        return status.detail;
      case 'ready':
        return `${status.model} ready`;
    }
  });
</script>

<svelte:window onhashchange={show} />

<svelte:head>
  <title>{view === 'live' ? 'draw-realtime' : `${VIEWS[view]} · draw-realtime`}</title>
</svelte:head>

<header>
  <h1>draw-realtime</h1>
  <nav aria-label="Views">
    {#each Object.entries(VIEWS) as [key, name] (key)}
      {#if key !== 'text' || view === 'text' || canWrite}
        <a href="#{key}" aria-current={view === key ? 'page' : undefined}>{name}</a>
      {/if}
    {/each}
  </nav>
  <p class={['status', { trouble: offline || status.state === 'error' }]} role="status" title={says}>{says}</p>
</header>

<main>
  {#await loading}
    <p class="offline note patience">Connecting to the server</p>
  {:then settings}
    <!-- Views stay mounted once opened, so looking elsewhere never costs a
         drawing or the progress of a render. The library reloads on each visit. -->
    <div hidden={view !== 'live'}><Live {settings} active={view === 'live'} bind:status /></div>
    {#if opened.clip}<div hidden={view !== 'clip'}><ClipView {settings} /></div>{/if}
    {#if opened.styles}<div hidden={view !== 'styles'}><StylesView {settings} /></div>{/if}
    {#if opened.text}<div hidden={view !== 'text'}><TextView {settings} /></div>{/if}
    {#if view === 'library'}<LibraryView {settings} />{/if}
  {:catch error}
    <div class="offline">
      <p class="trouble" role="alert">{message(error)}</p>
      <button class="button" type="button" onclick={() => (loading = loadSettings())}>
        Try again
      </button>
    </div>
  {/await}
</main>

<style>
  :global(:root) {
    --header: 48px;
  }

  header {
    display: flex;
    align-items: center;
    gap: 40px;
    height: var(--header);
    padding: 0 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--line);
  }

  h1 {
    font-size: 18px;
    font-weight: 660;
    font-stretch: 125%;
    letter-spacing: -0.015em;
  }

  nav {
    display: flex;
    align-self: stretch;
    gap: 24px;
    overflow-x: auto;
    scrollbar-width: none;
  }

  nav a {
    display: flex;
    align-items: center;
    color: var(--ink-2);
    font-weight: 500;
    text-decoration: none;
    white-space: nowrap;
    border-block: 2px solid transparent;
  }

  nav a:hover {
    color: var(--ink);
  }

  nav a[aria-current] {
    color: var(--ink);
    border-bottom-color: var(--ink);
  }

  nav a:focus-visible {
    outline-offset: -2px;
  }

  .status {
    margin-left: auto;
    max-width: 44ch;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--ink-3);
  }

  .status.trouble {
    color: var(--red);
  }

  .offline {
    display: grid;
    justify-items: center;
    gap: 16px;
    padding: 20vh 24px;
  }

  @media (max-width: 720px) {
    :global(:root) {
      --header: 80px;
    }

    header {
      flex-wrap: wrap;
      gap: 0 16px;
      padding: 0 12px;
    }

    nav {
      order: 1;
      flex: 1 0 100%;
      height: 40px;
      gap: 16px;
    }

    .status {
      max-width: 24ch;
    }
  }
</style>
