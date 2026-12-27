<script lang="ts">
  type Props = {
    label: string;
    value: number;
    min?: number;
    max?: number;
    step?: number;
    /** What the two ends mean, when a number alone would not say it. */
    ends?: [string, string];
    percent?: boolean;
  };
  let { label, value = $bindable(), min = 0, max = 1, step = 0.01, ends, percent = true }: Props = $props();

  const id = $props.id();
  const position = $derived(((value - min) / (max - min)) * 100);
</script>

<div class="slider">
  <div class="head">
    <label for={id}>{label}</label>
    <output for={id}>{percent ? Math.round(value * 100) : value}</output>
  </div>
  <input {id} type="range" {min} {max} {step} bind:value style:--position="{position}%" />
  {#if ends}
    <div class="ends" aria-hidden="true"><span>{ends[0]}</span><span>{ends[1]}</span></div>
  {/if}
</div>

<style>
  .head,
  .ends {
    display: flex;
    justify-content: space-between;
  }

  label {
    color: var(--ink-2);
    font-weight: 500;
  }

  .ends {
    color: var(--ink-3);
    font-size: 13px;
    line-height: 16px;
  }

  input {
    appearance: none;
    display: block;
    width: 100%;
    height: 24px;
    margin: 0;
    background: linear-gradient(
        to right,
        var(--ink) var(--position),
        var(--line-strong) var(--position)
      )
      center / 100% 2px no-repeat;
    cursor: pointer;
  }

  input::-webkit-slider-thumb {
    appearance: none;
    width: 10px;
    height: 20px;
    border: 0;
    border-radius: 2px;
    background: var(--ink);
  }

  input::-moz-range-thumb {
    width: 10px;
    height: 20px;
    border: 0;
    border-radius: 2px;
    background: var(--ink);
  }
</style>
