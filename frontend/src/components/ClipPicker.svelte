<script lang="ts">
  import { onMount } from 'svelte';
  import { Upload } from '@lucide/svelte';
  import { libraryClips, message, uploadClip, type Clip } from '../lib/api';

  type Props = { clip: Clip | null; disabled?: boolean };
  let { clip = $bindable(), disabled = false }: Props = $props();

  let library = $state<Clip[]>([]);
  let uploading = $state('');
  let error = $state('');
  let over = $state(false);

  onMount(async () => {
    try {
      library = await libraryClips();
    } catch (failure) {
      error = message(failure);
    }
  });

  async function upload(file: File | undefined) {
    if (!file || disabled) return;
    error = '';
    uploading = file.name;
    try {
      clip = await uploadClip(file);
    } catch (failure) {
      error = message(failure);
    } finally {
      uploading = '';
    }
  }
</script>

<div>
  <span class="label">Clip</span>
  <label
    class={['drop', { over, disabled }]}
    ondragover={(event) => {
      event.preventDefault();
      over = true;
    }}
    ondragleave={() => (over = false)}
    ondrop={(event) => {
      event.preventDefault();
      event.stopPropagation();
      over = false;
      void upload(event.dataTransfer?.files[0]);
    }}
  >
    <input
      type="file"
      accept="video/*"
      {disabled}
      onchange={(event) => {
        void upload(event.currentTarget.files?.[0]);
        event.currentTarget.value = '';
      }}
    />
    <Upload size={18} />
    <span class="text">{uploading ? `Uploading ${uploading}` : clip?.field === 'uploaded_file' ? clip.label : 'Drop a video here, or browse'}</span>
  </label>
  {#if library.length}
    <select
      class="field"
      aria-label="Clips in the videos folder"
      {disabled}
      value={clip?.field === 'video_name' ? clip.name : ''}
      onchange={(event) => (clip = library.find((item) => item.name === event.currentTarget.value) ?? null)}
    >
      <option value="" disabled>Or pick one from the videos folder</option>
      {#each library as item (item.name)}<option value={item.name}>{item.name}</option>{/each}
    </select>
  {/if}
  {#if error}<p class="trouble" role="alert">{error}</p>{/if}
</div>

<style>
  .drop {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 56px;
    padding: 0 16px;
    border: 1px dashed var(--line-strong);
    border-radius: var(--radius);
    background: var(--panel-up);
    font-weight: 500;
    cursor: pointer;
  }

  .drop:hover,
  .drop.over {
    background: var(--blue);
  }

  .drop.disabled {
    cursor: default;
    background: none;
    color: var(--ink-3);
  }

  .drop:focus-within {
    outline: 2px solid var(--blue-ink);
    outline-offset: 2px;
  }

  input {
    position: absolute;
    opacity: 0;
    pointer-events: none;
  }

  .text {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  select {
    margin-top: 8px;
  }

  .trouble {
    margin-top: 8px;
  }
</style>
