<script lang="ts">
  import type { Snippet } from 'svelte';

  type Props = {
    title: string;
    /** Your own marks are labelled in non-photo blue pencil. */
    input?: boolean;
    ratio: number;
    actions?: Snippet;
    children: Snippet;
  };
  let { title, input = false, ratio, actions, children }: Props = $props();
</script>

<!-- A punched sheet on the peg bar: both sheets hang from the same pegs, which
     is what keeps a drawing and its render registered. -->
<section class={["sheet", { input }]} style:--ratio={ratio} aria-label={title}>
  <header>
    <h2>{title}</h2>
    <div class="pegs" aria-hidden="true"><i class="slot"></i><i class="round"></i><i class="slot"></i></div>
    <div class="actions">{@render actions?.()}</div>
  </header>
  <div class="picture">{@render children()}</div>
</section>

<style>
  .sheet {
    position: relative;
    width: min(var(--sheet-max-width), calc(var(--sheet-max-height) * var(--ratio)));
    container-type: inline-size;
    padding: 0 8px 8px;
    background: var(--paper);
    box-shadow:
      0 1px 2px rgb(0 0 0 / 0.2),
      0 6px 16px rgb(0 0 0 / 0.08);
  }

  /* The steel bar runs the width of the bench, under every sheet. */
  .sheet::before {
    content: '';
    position: absolute;
    z-index: -1;
    top: 15px;
    right: -100vw;
    left: -100vw;
    height: 14px;
    background: linear-gradient(#e2e2e2, #b0b0b0 30%, #8f8f8f);
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.3);
  }

  header {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    height: 44px;
  }

  h2 {
    padding-left: 6px;
    font-weight: 560;
    white-space: nowrap;
  }

  .input h2 {
    color: var(--blue-ink);
  }

  .actions {
    display: flex;
    justify-content: flex-end;
    align-items: center;
  }

  .pegs {
    display: flex;
    align-items: center;
    gap: 40px;
  }

  /* Punched holes, each filled by its peg. */
  .pegs i {
    height: 10px;
    border-radius: 5px;
    background: linear-gradient(#ffffff, #a8a8a8 45%, #7e7e7e);
    box-shadow:
      0 0 0 1px #5a5a5a,
      0 0 0 2.5px #cfcfcf;
  }

  .slot {
    width: 28px;
  }

  .pegs .round {
    width: 14px;
    height: 14px;
    border-radius: 50%;
  }

  .picture {
    position: relative;
    aspect-ratio: var(--ratio);
    background: var(--panel);
    overflow: hidden;
  }

  @container (max-width: 460px) {
    .pegs {
      gap: 16px;
    }
  }

  @container (max-width: 400px) {
    .pegs .slot {
      display: none;
    }
  }
</style>
