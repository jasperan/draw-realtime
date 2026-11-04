<script lang="ts">
  import { onMount } from 'svelte';

  interface OutputVideo {
    filename: string;
    size_bytes: number;
    size_human: string;
    duration: number;
    width: number;
    height: number;
    created_at: string;
    thumbnail: string;
  }

  let outputs: OutputVideo[] = [];
  let loading = true;
  let error = '';
  let sortBy: 'date' | 'name' | 'size' | 'duration' = 'date';
  let filterText = '';
  let selectedVideo: OutputVideo | null = null;
  let deleteConfirm: OutputVideo | null = null;

  const blankCaptionTrack = 'data:text/vtt;charset=utf-8,WEBVTT%0A%0A';

  function handleWindowKeydown(event: KeyboardEvent) {
    if (event.key !== 'Escape') return;
    if (deleteConfirm) {
      deleteConfirm = null;
      return;
    }
    if (selectedVideo) {
      selectedVideo = null;
    }
  }

  onMount(() => {
    loadOutputs();
  });

  async function loadOutputs() {
    loading = true;
    error = '';
    try {
      const response = await fetch('/api/outputs');
      if (!response.ok) throw new Error('Failed to load outputs');
      const data = await response.json();
      outputs = data.outputs || [];
    } catch (e) {
      error = e instanceof Error ? e.message : 'Failed to load outputs';
    } finally {
      loading = false;
    }
  }

  async function deleteVideo(video: OutputVideo) {
    try {
      const response = await fetch(`/api/output/${encodeURIComponent(video.filename)}`, {
        method: 'DELETE'
      });
      if (!response.ok) throw new Error('Failed to delete video');
      outputs = outputs.filter(o => o.filename !== video.filename);
      deleteConfirm = null;
      if (selectedVideo?.filename === video.filename) {
        selectedVideo = null;
      }
    } catch (e) {
      alert('Failed to delete video: ' + (e instanceof Error ? e.message : 'Unknown error'));
    }
  }

  function formatDate(isoString: string): string {
    const date = new Date(isoString);
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function formatDuration(seconds: number): string {
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const mins = Math.floor(seconds / 60);
    const secs = (seconds % 60).toFixed(0);
    return `${mins}:${secs.padStart(2, '0')}`;
  }

  $: sortedOutputs = [...outputs]
    .filter(o => filterText === '' || o.filename.toLowerCase().includes(filterText.toLowerCase()))
    .sort((a, b) => {
      switch (sortBy) {
        case 'name': return a.filename.localeCompare(b.filename);
        case 'size': return b.size_bytes - a.size_bytes;
        case 'duration': return b.duration - a.duration;
        default: return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
      }
    });
</script>

<svelte:window on:keydown={handleWindowKeydown} />

<div class="output-gallery">
  <div class="gallery-header">
    <h3>Output library</h3>
    <div class="gallery-controls">
      <input
        type="text"
        name="outputFilter"
        autocomplete="off"
        placeholder="Filter"
        aria-label="Filter outputs"
        bind:value={filterText}
        class="filter-input"
      />
      <select bind:value={sortBy} class="sort-select" name="outputSort" aria-label="Sort outputs">
        <option value="date">Newest first</option>
        <option value="name">Name</option>
        <option value="size">Size</option>
        <option value="duration">Duration</option>
      </select>
      <button class="refresh-btn" on:click={loadOutputs} disabled={loading} type="button" aria-label="Refresh outputs" title="Refresh outputs">
        {#if loading}
          <span class="spinner" aria-hidden="true"></span>
        {:else}
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
            <path d="M21 12a9 9 0 1 1-2.64-6.36"/>
            <path d="M21 3v6h-6"/>
          </svg>
        {/if}
      </button>
    </div>
  </div>

  {#if error}
    <div class="error-message">{error}</div>
  {:else if loading}
    <div class="loading" role="status" aria-live="polite">Loading outputs…</div>
  {:else if sortedOutputs.length === 0}
    <div class="empty-state">
      {filterText ? 'No videos match your filter' : 'No output videos yet'}
    </div>
  {:else}
    <div class="video-grid">
      {#each sortedOutputs as video}
        <div class="video-card">
          <button
            class="thumbnail-container"
            type="button"
            aria-label={`Preview ${video.filename}`}
            on:click={() => selectedVideo = video}
          >
            <img
              src={video.thumbnail}
              alt={video.filename}
              loading="lazy"
              on:error={(e) => e.currentTarget.style.display = 'none'}
            />
            <div class="play-overlay" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <polygon points="6 4 20 12 6 20 6 4"/>
              </svg>
            </div>
            <div class="duration-badge">{formatDuration(video.duration)}</div>
          </button>
          <div class="video-info">
            <div class="video-name" title={video.filename}>
              {video.filename.length > 30 ? video.filename.slice(0, 27) + '…' : video.filename}
            </div>
            <div class="video-meta">
              <span>{video.size_human}</span>
              <span>{video.width}×{video.height}</span>
            </div>
            <div class="video-date">{formatDate(video.created_at)}</div>
          </div>
          <div class="video-actions">
            <a
              href={`/api/output/${encodeURIComponent(video.filename)}`}
              download={video.filename}
              class="action-btn download-btn"
              title="Download"
              aria-label={`Download ${video.filename}`}
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                <path d="M12 3v12"/>
                <path d="m7 10 5 5 5-5"/>
                <path d="M5 21h14"/>
              </svg>
            </a>
            <button
              class="action-btn delete-btn"
              type="button"
              title="Delete"
              aria-label={`Delete ${video.filename}`}
              on:click|stopPropagation={() => deleteConfirm = video}
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                <path d="M18 6 6 18"/>
                <path d="m6 6 12 12"/>
              </svg>
            </button>
          </div>
        </div>
      {/each}
    </div>
  {/if}

  <div class="gallery-footer">
    {sortedOutputs.length} video{sortedOutputs.length !== 1 ? 's' : ''}
    {filterText && outputs.length !== sortedOutputs.length ? ` (${outputs.length} total)` : ''}
  </div>
</div>

<!-- Video Player Modal -->
{#if selectedVideo}
  <div class="modal-overlay">
    <button class="modal-backdrop" type="button" tabindex="-1" aria-label="Close video preview" on:click={() => selectedVideo = null}></button>
    <div class="modal-content" role="dialog" aria-modal="true" aria-labelledby="output-preview-title">
      <div class="modal-header">
        <h4 class="modal-title" id="output-preview-title">{selectedVideo.filename}</h4>
        <button class="modal-close" type="button" aria-label="Close video preview" on:click={() => selectedVideo = null}>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
            <path d="M18 6 6 18"/>
            <path d="m6 6 12 12"/>
          </svg>
        </button>
      </div>
      <video
        src={`/api/output/${encodeURIComponent(selectedVideo.filename)}`}
        controls
        autoplay
        class="modal-video"
      >
        <track kind="captions" srclang="en" label="Captions" src={blankCaptionTrack} />
        Your browser does not support video playback.
      </video>
      <div class="modal-info">
        <span>{selectedVideo.size_human}</span>
        <span>{selectedVideo.width}×{selectedVideo.height}</span>
        <span>{formatDuration(selectedVideo.duration)}</span>
        <span>{formatDate(selectedVideo.created_at)}</span>
      </div>
    </div>
  </div>
{/if}

<!-- Delete Confirmation Modal -->
{#if deleteConfirm}
  <div class="modal-overlay">
    <button class="modal-backdrop" type="button" tabindex="-1" aria-label="Close delete confirmation" on:click={() => deleteConfirm = null}></button>
    <div class="confirm-modal" role="dialog" aria-modal="true" aria-labelledby="delete-confirm-title">
      <div class="confirm-title" id="delete-confirm-title">Delete Video?</div>
      <div class="confirm-message">
        Are you sure you want to delete<br/>
        <strong>{deleteConfirm.filename}</strong>?
      </div>
      <div class="confirm-actions">
        <button class="cancel-btn" type="button" on:click={() => deleteConfirm = null}>Cancel</button>
        <button class="delete-confirm-btn" type="button" on:click={() => { if (deleteConfirm) deleteVideo(deleteConfirm); }}>Delete</button>
      </div>
    </div>
  </div>
{/if}

<style>
  .output-gallery {
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-xl);
    padding: var(--space-lg);
  }

  .gallery-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: var(--space-md);
    flex-wrap: wrap;
    gap: var(--space-sm);
  }

  .gallery-header h3 {
    margin: 0;
    font-size: var(--text-lg);
    font-weight: 500;
    color: var(--color-text-primary);
  }

  .gallery-controls {
    display: flex;
    gap: var(--space-sm);
    align-items: center;
  }

  .filter-input,
  .sort-select {
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    padding: var(--space-xs) var(--space-md);
    color: var(--color-text-primary);
    font-family: var(--font-body);
    font-size: var(--text-sm);
    transition: border-color var(--transition-fast);
  }

  .filter-input {
    width: 160px;
  }

  .filter-input:hover,
  .filter-input:focus,
  .sort-select:hover,
  .sort-select:focus {
    border-color: var(--color-border-focus);
  }

  .sort-select {
    cursor: pointer;
  }

  .refresh-btn {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    color: var(--color-text-secondary);
    cursor: pointer;
    transition: border-color var(--transition-fast), color var(--transition-fast);
  }

  .refresh-btn:hover:not(:disabled) {
    border-color: var(--color-border-strong);
    color: var(--color-text-primary);
  }

  .refresh-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }

  .refresh-btn svg {
    width: 16px;
    height: 16px;
  }

  .spinner {
    width: 14px;
    height: 14px;
    border: 2px solid var(--color-border-strong);
    border-top-color: var(--color-accent-primary);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin {
    to { transform: rotate(360deg); }
  }

  /* Contact sheet: 16:10 takes, duration in the corner, one amber spine on hover */
  .video-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: var(--space-md);
  }

  .video-card {
    display: flex;
    flex-direction: column;
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-left: 2px solid transparent;
    border-radius: var(--radius-lg);
    overflow: hidden;
    transition: border-color var(--transition-fast);
  }

  .video-card:hover,
  .video-card:focus-within {
    border-color: var(--color-border-strong);
    border-left-color: var(--color-accent-primary);
  }

  .thumbnail-container {
    position: relative;
    aspect-ratio: 16 / 10;
    background: #000;
    cursor: pointer;
    overflow: hidden;
    display: block;
    width: 100%;
    padding: 0;
    border: none;
    text-align: left;
  }

  .thumbnail-container img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

  .play-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--color-text-primary);
    background: rgba(14, 13, 12, 0.45);
    opacity: 0;
    transition: opacity var(--transition-fast);
  }

  .play-overlay svg {
    width: 28px;
    height: 28px;
  }

  .thumbnail-container:hover .play-overlay,
  .thumbnail-container:focus-visible .play-overlay {
    opacity: 1;
  }

  .duration-badge {
    position: absolute;
    bottom: var(--space-xs);
    right: var(--space-xs);
    background: rgba(14, 13, 12, 0.82);
    color: var(--color-text-primary);
    padding: 0 var(--space-xs);
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
  }

  .video-info {
    padding: var(--space-sm) var(--space-md) var(--space-xs);
  }

  .video-name {
    color: var(--color-text-primary);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    margin-bottom: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .video-meta {
    display: flex;
    gap: var(--space-sm);
    color: var(--color-text-muted);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
  }

  .video-date {
    color: var(--color-text-muted);
    font-size: var(--text-xs);
    margin-top: 2px;
  }

  .video-actions {
    display: flex;
    padding: var(--space-xs) var(--space-md) var(--space-sm);
    gap: var(--space-sm);
    margin-top: auto;
  }

  .action-btn {
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1;
    height: 28px;
    border: 1px solid var(--color-border);
    border-radius: var(--radius-sm);
    background: transparent;
    color: var(--color-text-secondary);
    cursor: pointer;
    transition: color var(--transition-fast), border-color var(--transition-fast), background var(--transition-fast);
  }

  .action-btn svg {
    width: 14px;
    height: 14px;
  }

  .download-btn:hover {
    background: var(--color-bg-hover);
    border-color: var(--color-border-strong);
    color: var(--color-text-primary);
  }

  .delete-btn:hover {
    background: rgba(229, 72, 77, 0.12);
    border-color: rgba(229, 72, 77, 0.4);
    color: var(--color-error);
  }

  .loading,
  .empty-state,
  .error-message {
    text-align: center;
    padding: var(--space-xl) var(--space-md);
    color: var(--color-text-muted);
    font-size: var(--text-sm);
  }

  .error-message {
    color: var(--color-error);
  }

  .gallery-footer {
    margin-top: var(--space-md);
    color: var(--color-text-muted);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
  }

  /* Modal */
  .modal-overlay {
    position: fixed;
    inset: 0;
    background: rgba(14, 13, 12, 0.88);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 1000;
    padding: var(--space-md);
  }

  .modal-backdrop {
    position: absolute;
    inset: 0;
    border: none;
    background: transparent;
    padding: 0;
    margin: 0;
    cursor: pointer;
  }

  .modal-content {
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border-strong);
    border-radius: var(--radius-xl);
    max-width: 90vw;
    max-height: 90vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    position: relative;
    z-index: 1;
  }

  .modal-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    border-bottom: 1px solid var(--color-border);
  }

  .modal-title {
    color: var(--color-text-primary);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: calc(100% - 40px);
    margin: 0;
  }

  .modal-close {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    background: none;
    border: none;
    border-radius: var(--radius-sm);
    color: var(--color-text-secondary);
    cursor: pointer;
    padding: 0;
    transition: color var(--transition-fast), background var(--transition-fast);
  }

  .modal-close:hover {
    background: var(--color-bg-hover);
    color: var(--color-text-primary);
  }

  .modal-close svg {
    width: 16px;
    height: 16px;
  }

  .modal-video {
    max-width: 100%;
    max-height: 70vh;
    background: #000;
  }

  .modal-info {
    display: flex;
    gap: var(--space-md);
    padding: var(--space-sm) var(--space-md);
    border-top: 1px solid var(--color-border);
    color: var(--color-text-muted);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
    flex-wrap: wrap;
  }

  .confirm-modal {
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border-strong);
    border-radius: var(--radius-xl);
    padding: var(--space-lg);
    max-width: 400px;
    position: relative;
    z-index: 1;
  }

  .confirm-title {
    color: var(--color-text-primary);
    font-size: var(--text-lg);
    font-weight: 500;
    margin-bottom: var(--space-sm);
  }

  .confirm-message {
    color: var(--color-text-secondary);
    margin-bottom: var(--space-lg);
    line-height: 1.55;
    font-size: var(--text-sm);
  }

  .confirm-message strong {
    color: var(--color-text-primary);
    word-break: break-all;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
  }

  .confirm-actions {
    display: flex;
    gap: var(--space-sm);
  }

  .cancel-btn,
  .delete-confirm-btn {
    flex: 1;
    min-height: 40px;
    padding: 0 var(--space-md);
    border-radius: var(--radius-md);
    cursor: pointer;
    font-family: var(--font-body);
    font-size: var(--text-sm);
    font-weight: 500;
    transition: border-color var(--transition-fast), background var(--transition-fast);
  }

  .cancel-btn {
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    color: var(--color-text-primary);
  }

  .cancel-btn:hover {
    border-color: var(--color-border-strong);
    background: var(--color-bg-hover);
  }

  .delete-confirm-btn {
    background: var(--color-error);
    border: 1px solid var(--color-error);
    color: #fff;
  }

  .delete-confirm-btn:hover {
    opacity: 0.9;
  }

  @media (max-width: 600px) {
    .gallery-header {
      flex-direction: column;
      align-items: stretch;
    }

    .gallery-controls {
      justify-content: space-between;
    }

    .filter-input {
      flex: 1;
    }

    .video-grid {
      grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    }
  }
</style>
