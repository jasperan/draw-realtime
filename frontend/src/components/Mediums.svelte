<script lang="ts">
  type Props = {
    mediums: Record<string, string>;
    selected: string;
    /** Your current picture in each medium, as image URLs. */
    proofs?: Record<string, string>;
    /** Proofs of an earlier picture, waiting to be made again. */
    stale?: string[];
    /** Names only, where there is no picture to proof. */
    compact?: boolean;
  };
  let { mediums, selected = $bindable(), proofs = {}, stale = [], compact = false }: Props = $props();
</script>

<fieldset>
  <legend class="label">Medium</legend>
  <div class={['grid', { compact }]}>
    {#each Object.entries(mediums) as [key, name] (key)}
      <button type="button" aria-pressed={selected === key} onclick={() => (selected = key)}>
        {#if !compact}
          <span class="proof">{#if proofs[key]}<img class={{ stale: stale.includes(key) }} src={proofs[key]} alt="" />{/if}</span>
        {/if}
        <span class="name">{name}</span>
      </button>
    {/each}
  </div>
</fieldset>

<style>
  legend {
    padding: 0;
  }

  .grid {
    display: grid;
    grid-template-columns: repeat(4, 76px);
    gap: 8px 12px;
  }

  button {
    display: block;
    padding: 0;
    border: 0;
    background: none;
    text-align: left;
  }

  .compact {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 4px;
  }

  .compact button {
    padding: 6px 10px 8px;
    border-radius: var(--radius);
    box-shadow: inset 0 0 0 1px var(--line);
  }

  .compact button:hover {
    background: var(--panel-up);
  }

  .compact button[aria-pressed='true'] {
    background: var(--ink);
  }

  .compact button[aria-pressed='true'] .name {
    color: var(--paper);
  }

  .proof {
    display: block;
    height: 76px;
    background: var(--bench-deep);
    outline: 1px solid var(--line);
    outline-offset: -1px;
  }

  button[aria-pressed='true'] .proof {
    outline: 3px solid var(--ink);
    outline-offset: 0;
  }

  img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }

  .stale {
    opacity: 0.35;
  }

  .name {
    display: block;
    margin-top: 4px;
    font-size: 13px;
    line-height: 16px;
    color: var(--ink-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  button:hover .name,
  button[aria-pressed='true'] .name {
    color: var(--ink);
  }

  button[aria-pressed='true'] .name {
    font-weight: 560;
  }

  @media (max-width: 371px) {
    .grid:not(.compact) {
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }

    .proof {
      height: auto;
      aspect-ratio: 1;
    }
  }
</style>
