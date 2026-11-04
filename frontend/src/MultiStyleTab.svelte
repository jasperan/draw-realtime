<script lang="ts">
  import { onMount, onDestroy } from 'svelte';

  interface StyleInfo {
    slug: string;
    description: string;
  }

  interface MultiStyleJob {
    job_id: string;
    input_path: string;
    status: string;
    description: string;
    current_style_index: number;
    current_style_name: string;
    style_progress: number;
    overall_progress: number;
    completed_outputs: string[];
    grid_output: string | null;
    error: string | null;
    total_styles: number;
  }

  interface ServerVideo {
    name: string;
    duration: number;
    fps: number;
  }

  let styles: StyleInfo[] = [];
  let serverVideos: ServerVideo[] = [];
  let selectedVideo = '';
  let uploadedFile = '';
  let customDescription = '';
  let useCustomDescription = false;

  let currentJob: MultiStyleJob | null = null;
  let isProcessing = false;
  let error = '';
  let pollInterval: number | null = null;

  const blankCaptionTrack = 'data:text/vtt;charset=utf-8,WEBVTT%0A%0A';

  onMount(async () => {
    await loadStyles();
    await loadServerVideos();
  });

  onDestroy(() => {
    if (pollInterval) {
      clearInterval(pollInterval);
    }
  });

  async function loadStyles() {
    try {
      const response = await fetch('/api/multistyle/styles');
      if (response.ok) {
        const data = await response.json();
        styles = data.styles || [];
      }
    } catch (e) {
      console.error('Failed to load styles:', e);
    }
  }

  async function loadServerVideos() {
    try {
      const response = await fetch('/api/videos');
      if (response.ok) {
        const data = await response.json();
        serverVideos = data.videos || [];
      }
    } catch (e) {
      console.error('Failed to load videos:', e);
    }
  }

  async function handleFileUpload(event: Event) {
    const input = event.target as HTMLInputElement;
    if (!input.files || !input.files[0]) return;

    const file = input.files[0];
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });

      if (response.ok) {
        const data = await response.json();
        uploadedFile = data.filename;
        selectedVideo = '';
      } else {
        error = 'Failed to upload video';
      }
    } catch (e) {
      error = e instanceof Error ? e.message : 'Upload failed';
    }
  }

  async function startProcessing() {
    if (!selectedVideo && !uploadedFile) {
      error = 'Please select or upload a video';
      return;
    }

    error = '';
    isProcessing = true;

    const formData = new FormData();
    if (uploadedFile) {
      formData.append('uploaded_file', uploadedFile);
    } else {
      formData.append('video_name', selectedVideo);
    }

    if (useCustomDescription && customDescription.trim()) {
      formData.append('custom_description', customDescription.trim());
    }

    try {
      const response = await fetch('/api/multistyle/process', {
        method: 'POST',
        body: formData,
      });

      if (response.ok) {
        currentJob = await response.json();
        startPolling();
      } else {
        const data = await response.json();
        error = data.detail || 'Failed to start processing';
        isProcessing = false;
      }
    } catch (e) {
      error = e instanceof Error ? e.message : 'Processing failed';
      isProcessing = false;
    }
  }

  function startPolling() {
    if (pollInterval) clearInterval(pollInterval);

    pollInterval = setInterval(async () => {
      if (!currentJob) return;

      try {
        const response = await fetch(`/api/multistyle/job/${currentJob.job_id}`);
        if (response.ok) {
          currentJob = await response.json();

          if (currentJob.status === 'completed' || currentJob.status === 'failed') {
            if (pollInterval) {
              clearInterval(pollInterval);
              pollInterval = null;
            }
            isProcessing = false;

            if (currentJob.status === 'failed') {
              error = currentJob.error || 'Processing failed';
            }
          }
        }
      } catch (e) {
        console.error('Poll error:', e);
      }
    }, 1000);
  }

  function getOutputUrl(jobId: string, outputPath: string): string {
    const filename = outputPath.split('/').pop() || outputPath;
    return `/api/multistyle/output/${jobId}/${encodeURIComponent(filename)}`;
  }

  function getStatusText(status: string): string {
    switch (status) {
      case 'pending': return 'Pending…';
      case 'analyzing': return 'Analyzing with LLaVA…';
      case 'generating': return 'Generating styles with FLUX…';
      case 'creating_grid': return 'Creating comparison grid…';
      case 'completed': return 'Complete!';
      case 'failed': return 'Failed';
      default: return status;
    }
  }

  function getStyleDisplayName(slug: string): string {
    return slug.split('-').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
  }
</script>

<div class="multistyle-tab">
  <div class="tab-header">
    <h2>Multi-Style Generator</h2>
    <p class="tab-description">
      Analyze your video with LLaVA AI, then generate 5 artistic style variations using FLUX.
    </p>
  </div>

  <div class="content-grid">
    <!-- Left: Input Section -->
    <div class="input-section">
      <h3>Source</h3>

      <div class="input-options">
        <div class="option-group">
          <label for="multistyle-upload-input">Upload a video</label>
          <input
            id="multistyle-upload-input"
            name="multistyleUpload"
            type="file"
            accept="video/*"
            on:change={handleFileUpload}
            disabled={isProcessing}
          />
          {#if uploadedFile}
            <div class="selected-file">Selected: {uploadedFile}</div>
          {/if}
        </div>

        <div class="divider">or</div>

        <div class="option-group">
          <label for="multistyle-server-select">Or pick one on the server</label>
          <select id="multistyle-server-select" name="multistyleServerVideo" bind:value={selectedVideo} disabled={isProcessing} on:change={() => uploadedFile = ''}>
            <option value="">Select a video</option>
            {#each serverVideos as video}
              <option value={video.name}>{video.name} ({video.duration}s)</option>
            {/each}
          </select>
        </div>
      </div>

      <div class="description-section">
        <label class="checkbox-label">
          <input type="checkbox" bind:checked={useCustomDescription} disabled={isProcessing} />
          Use custom description (skip LLaVA analysis)
        </label>

        {#if useCustomDescription}
          <textarea
            bind:value={customDescription}
            name="customDescription"
            aria-label="Custom video description"
            placeholder="Describe what's happening in the video…"
            disabled={isProcessing}
            rows="3"
          ></textarea>
        {/if}
      </div>

      <button
        class="start-btn"
        type="button"
        on:click={startProcessing}
        disabled={isProcessing || (!selectedVideo && !uploadedFile)}
      >
        {isProcessing ? 'Processing…' : 'Generate Styles'}
      </button>

      {#if error}
        <div class="error-message" role="alert">{error}</div>
      {/if}
    </div>

    <!-- Right: Info Section -->
    <div class="info-section">
      <h3>Styles</h3>
      <ul class="styles-list">
        {#each styles as style, i}
          <li class:active={currentJob && currentJob.current_style_index === i && currentJob.status === 'generating'}>
            <span class="style-num">{i + 1}</span>
            <span class="style-name">{getStyleDisplayName(style.slug)}</span>
            {#if currentJob && currentJob.completed_outputs.length > i}
              <span class="check" aria-label="done">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                  <path d="M20 6 9 17l-5-5"/>
                </svg>
              </span>
            {/if}
          </li>
        {/each}
      </ul>
    </div>
  </div>

  <!-- Progress Section -->
  {#if currentJob}
    <div class="progress-section">
      <h3>Progress</h3>

      <div class="status-row">
        <span class="status-label">status</span>
        <span class="status-value {currentJob.status}">{getStatusText(currentJob.status)}</span>
      </div>

      {#if currentJob.description}
        <div class="description-row">
          <span class="desc-label">description</span>
          <span class="desc-value">"{currentJob.description}"</span>
        </div>
      {/if}

      {#if currentJob.status === 'generating'}
        <div class="current-style">
          rendering <strong>{getStyleDisplayName(currentJob.current_style_name)}</strong>
          ({currentJob.current_style_index + 1}/{currentJob.total_styles})
        </div>
      {/if}

      <div class="progress-bar-container">
        <div class="progress-bar" style="width: {currentJob.overall_progress}%"></div>
      </div>
      <div class="progress-text">{currentJob.overall_progress.toFixed(1)}%</div>
    </div>
  {/if}

  <!-- Results Section -->
  {#if currentJob && currentJob.completed_outputs.length > 0}
    <div class="results-section">
      <h3>Results</h3>

      <div class="results-grid">
        {#each currentJob.completed_outputs as output, i}
          <div class="result-card">
            <video
              src={getOutputUrl(currentJob.job_id, output)}
              controls
              preload="metadata"
            >
              <track kind="captions" srclang="en" label="Captions" src={blankCaptionTrack} />
            </video>
            <div class="result-label">{getStyleDisplayName(styles[i]?.slug || '')}</div>
            <a
              href={getOutputUrl(currentJob.job_id, output)}
              download
              class="download-link"
            >Download</a>
          </div>
        {/each}
      </div>

      {#if currentJob.grid_output}
        <div class="grid-section">
          <h4>Comparison grid</h4>
          <video
            src={getOutputUrl(currentJob.job_id, currentJob.grid_output)}
            controls
            class="grid-video"
          >
            <track kind="captions" srclang="en" label="Captions" src={blankCaptionTrack} />
          </video>
          <a
            href={getOutputUrl(currentJob.job_id, currentJob.grid_output)}
            download
            class="download-link"
          >Download Grid</a>
        </div>
      {/if}
    </div>
  {/if}
</div>

<style>
  .multistyle-tab {
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
    margin-top: var(--space-lg);
  }

  .tab-header h2 {
    margin: 0 0 var(--space-sm) 0;
    color: var(--color-text-primary);
    font-size: var(--text-lg);
    font-weight: 500;
  }

  .tab-description {
    color: var(--color-text-secondary);
    margin: 0;
    font-size: var(--text-base);
    max-width: 70ch;
  }

  .content-grid {
    display: grid;
    grid-template-columns: 1fr 280px;
    gap: var(--space-md);
  }

  .input-section,
  .info-section,
  .progress-section,
  .results-section {
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-xl);
    padding: var(--space-lg);
  }

  .input-section h3,
  .info-section h3,
  .progress-section h3,
  .results-section h3,
  .results-section h4 {
    margin: 0 0 var(--space-md) 0;
    color: var(--color-text-primary);
    font-size: var(--text-base);
    font-weight: 500;
  }

  .input-options {
    display: flex;
    flex-direction: column;
    gap: var(--space-md);
  }

  .option-group {
    display: flex;
    flex-direction: column;
    gap: var(--space-sm);
  }

  .option-group label,
  .checkbox-label {
    color: var(--color-text-secondary);
    font-size: var(--text-sm);
  }

  .option-group input[type="file"],
  .option-group select,
  .description-section textarea {
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    padding: var(--space-sm) var(--space-md);
    color: var(--color-text-primary);
    font-family: var(--font-body);
    font-size: var(--text-sm);
    transition: border-color var(--transition-fast);
  }

  .option-group input[type="file"]::file-selector-button {
    margin-right: var(--space-sm);
    padding: var(--space-xs) var(--space-sm);
    background: var(--color-bg-hover);
    border: 1px solid var(--color-border-strong);
    border-radius: var(--radius-sm);
    color: var(--color-text-primary);
    font-family: var(--font-body);
    font-size: var(--text-sm);
    cursor: pointer;
  }

  .option-group input[type="file"]::file-selector-button:hover {
    border-color: var(--color-accent-primary);
  }

  .option-group input[type="file"]:hover,
  .option-group select:hover,
  .description-section textarea:hover,
  .option-group select:focus,
  .description-section textarea:focus {
    border-color: var(--color-border-focus);
  }

  .selected-file {
    color: var(--color-success);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
  }

  .divider {
    text-align: center;
    color: var(--color-text-muted);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    padding: var(--space-xs) 0;
  }

  .description-section {
    margin-top: var(--space-md);
    padding-top: var(--space-md);
    border-top: 1px solid var(--color-border);
  }

  .checkbox-label {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    cursor: pointer;
  }

  .checkbox-label input {
    appearance: none;
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border-strong);
    border-radius: 4px;
    cursor: pointer;
    transition: border-color var(--transition-fast), background var(--transition-fast);
  }

  .checkbox-label input:hover {
    border-color: var(--color-accent-primary);
  }

  .checkbox-label input:checked {
    background: var(--color-accent-primary);
    border-color: var(--color-accent-primary);
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230e0d0c' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M20 6 9 17l-5-5'/%3E%3C/svg%3E");
    background-size: 10px;
    background-position: center;
    background-repeat: no-repeat;
  }

  .description-section textarea {
    width: 100%;
    margin-top: var(--space-sm);
    resize: vertical;
  }

  .start-btn {
    width: 100%;
    min-height: 48px;
    margin-top: var(--space-md);
    padding: 0 var(--space-md);
    background: var(--color-accent-primary);
    border: 1px solid var(--color-accent-primary);
    border-radius: var(--radius-md);
    color: var(--color-text-inverse);
    font-family: var(--font-body);
    font-size: var(--text-base);
    font-weight: 500;
    cursor: pointer;
    transition: opacity var(--transition-fast);
  }

  .start-btn:hover:not(:disabled) {
    opacity: 0.9;
  }

  .start-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .error-message {
    margin-top: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-left: 2px solid var(--color-error);
    border-radius: var(--radius-md);
    color: var(--color-text-primary);
    font-size: var(--text-sm);
  }

  .styles-list {
    list-style: none;
    padding: 0;
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-xs);
  }

  .styles-list li {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm);
    border-radius: var(--radius-md);
    border: 1px solid transparent;
    transition: border-color var(--transition-fast);
  }

  .styles-list li.active {
    border-color: var(--color-accent-glow);
    background: var(--color-accent-subtle);
  }

  .style-num {
    width: 20px;
    height: 20px;
    background: var(--color-bg-tertiary);
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    color: var(--color-text-muted);
    flex-shrink: 0;
  }

  .style-name {
    flex: 1;
    color: var(--color-text-primary);
    font-size: var(--text-sm);
    min-width: 0;
  }

  .check {
    display: flex;
    color: var(--color-success);
  }

  .check svg {
    width: 14px;
    height: 14px;
  }

  .status-row,
  .description-row {
    margin-bottom: var(--space-sm);
    font-size: var(--text-sm);
  }

  .status-label,
  .desc-label {
    color: var(--color-text-muted);
    margin-right: var(--space-sm);
  }

  .status-value {
    font-family: var(--font-mono);
    font-size: var(--text-xs);
  }

  .status-value.analyzing { color: var(--color-text-secondary); }
  .status-value.generating { color: var(--color-accent-primary); }
  .status-value.creating_grid { color: var(--color-text-secondary); }
  .status-value.completed { color: var(--color-success); }
  .status-value.failed { color: var(--color-error); }

  .desc-value {
    color: var(--color-text-secondary);
  }

  .current-style {
    color: var(--color-text-secondary);
    font-size: var(--text-sm);
    margin-bottom: var(--space-sm);
  }

  .current-style strong {
    color: var(--color-text-primary);
    font-weight: 500;
  }

  .progress-bar-container {
    height: 4px;
    background: var(--color-bg-primary);
    border-radius: 2px;
    overflow: hidden;
  }

  .progress-bar {
    height: 100%;
    background: var(--color-accent-primary);
    transition: width 150ms var(--ease);
  }

  .progress-text {
    margin-top: var(--space-sm);
    color: var(--color-text-secondary);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
  }

  .results-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
    gap: var(--space-md);
    margin-bottom: var(--space-md);
  }

  .result-card {
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-lg);
    overflow: hidden;
  }

  .result-card video {
    width: 100%;
    aspect-ratio: 16 / 9;
    object-fit: cover;
    background: #000;
    display: block;
  }

  .result-label {
    padding: var(--space-sm) var(--space-md);
    color: var(--color-text-primary);
    font-size: var(--text-sm);
  }

  .download-link {
    display: block;
    padding: var(--space-sm) var(--space-md);
    border-top: 1px solid var(--color-border);
    color: var(--color-text-secondary);
    font-size: var(--text-sm);
    text-decoration: none;
    transition: color var(--transition-fast), background var(--transition-fast);
  }

  .download-link:hover {
    background: var(--color-bg-hover);
    color: var(--color-text-primary);
  }

  .grid-section {
    border-top: 1px solid var(--color-border);
    padding-top: var(--space-md);
  }

  .grid-video {
    max-width: 100%;
    max-height: 500px;
    border-radius: var(--radius-lg);
    margin-bottom: var(--space-sm);
    background: #000;
  }

  @media (max-width: 768px) {
    .content-grid {
      grid-template-columns: 1fr;
    }

    .results-grid {
      grid-template-columns: 1fr;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .progress-bar {
      transition: none;
    }
  }
</style>
