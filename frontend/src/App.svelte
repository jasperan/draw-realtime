<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import OutputGallery from './OutputGallery.svelte';
  import MultiStyleTab from './MultiStyleTab.svelte';

  // Tab state
  let activeTab: 'processing' | 'multistyle' = 'processing';
  let processingTabButton: HTMLButtonElement;
  let multistyleTabButton: HTMLButtonElement;

  // State
  let settings: any = null;
  let selectedModel = '';
  let selectedPreset = '';
  let prompt = '';

  // MonarchRT generate mode
  let numFrames = 21;

  // Check if current model is a MonarchRT text-to-video model
  $: isMonarchRT = settings?.models?.[selectedModel]?.includes?.('MonarchRT') || false;
  $: isGenerateMode = selectedModel.startsWith('monarchrt-');

  // Video sources
  let serverVideos: any[] = [];
  let selectedServerVideo = '';
  let uploadedFile: any = null;

  // Processing state
  let currentJob: any = null;
  let isProcessing = false;
  let pollInterval: any = null;

  // Video URLs for playback
  let inputVideoUrl = '';
  let outputVideoUrl = '';

  // Video elements for sync playback
  let inputVideoEl: HTMLVideoElement;
  let outputVideoEl: HTMLVideoElement;
  let syncPlayback = true;

  // Job history
  let jobHistory: any[] = [];

  // Real-time preview state
  let previewInputUrl = '';
  let previewOutputUrl = '';
  let previewTimestamp = 0;
  let lastPreviewFrame = -1;

  // Before/after split: share of the frame where the render begins (0–100)
  let splitPercent = 50;
  let isSplitDragging = false;
  let compareEl: HTMLDivElement;

  function setSplitFromPointer(clientX: number) {
    if (!compareEl) return;
    const rect = compareEl.getBoundingClientRect();
    if (rect.width === 0) return;
    const next = ((clientX - rect.left) / rect.width) * 100;
    splitPercent = Math.min(100, Math.max(0, next));
  }

  function handleSplitPointerDown(event: PointerEvent) {
    if (event.button !== 0) return;
    isSplitDragging = true;
    const target = event.currentTarget as HTMLElement;
    target.focus({ preventScroll: true });
    target.setPointerCapture(event.pointerId);
    event.preventDefault();
  }

  function handleSplitPointerMove(event: PointerEvent) {
    if (!isSplitDragging) return;
    setSplitFromPointer(event.clientX);
  }

  function handleSplitPointerUp(event: PointerEvent) {
    if (!isSplitDragging) return;
    isSplitDragging = false;
    const target = event.currentTarget as HTMLElement;
    if (target.hasPointerCapture(event.pointerId)) {
      target.releasePointerCapture(event.pointerId);
    }
  }

  function handleSplitKeydown(event: KeyboardEvent) {
    const step = event.shiftKey ? 10 : 2;
    let next = splitPercent;
    switch (event.key) {
      case 'ArrowLeft':
      case 'ArrowDown':
        next -= step;
        break;
      case 'ArrowRight':
      case 'ArrowUp':
        next += step;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = 100;
        break;
      default:
        return;
    }
    event.preventDefault();
    splitPercent = Math.min(100, Math.max(0, next));
  }

  const blankCaptionTrack = 'data:text/vtt;charset=utf-8,WEBVTT%0A%0A';

  function focusTab(tab: 'processing' | 'multistyle') {
    if (tab === 'processing') {
      processingTabButton?.focus();
      return;
    }
    multistyleTabButton?.focus();
  }

  function activateTab(tab: 'processing' | 'multistyle', shouldFocus = true) {
    activeTab = tab;
    if (shouldFocus) {
      focusTab(tab);
    }
  }

  function handleTabKeydown(event: KeyboardEvent, currentTab: 'processing' | 'multistyle') {
    switch (event.key) {
      case 'ArrowRight':
        event.preventDefault();
        activateTab(currentTab === 'processing' ? 'multistyle' : 'processing');
        break;
      case 'ArrowLeft':
        event.preventDefault();
        activateTab(currentTab === 'processing' ? 'multistyle' : 'processing');
        break;
      case 'Home':
        event.preventDefault();
        activateTab('processing');
        break;
      case 'End':
        event.preventDefault();
        activateTab('multistyle');
        break;
      case 'Enter':
      case ' ':
        event.preventDefault();
        activateTab(currentTab);
        break;
    }
  }

  // Format seconds to MM:SS
  function formatTime(seconds: number): string {
    if (!seconds || seconds <= 0) return '--:--';
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  }

  // Handle preset selection
  function selectPreset(presetKey: string) {
    selectedPreset = presetKey;
    if (settings.presets && settings.presets[presetKey]) {
      prompt = settings.presets[presetKey].prompt;
    }
  }

  let loadError = '';

  onMount(async () => {
    try {
      // Load settings
      const res = await fetch('/api/settings');
      if (!res.ok) throw new Error(`Settings API returned ${res.status}`);
      settings = await res.json();
      selectedModel = settings.default_model;
      selectedPreset = settings.default_preset;
      if (settings.presets && settings.presets[selectedPreset]) {
        prompt = settings.presets[selectedPreset].prompt;
      } else {
        prompt = settings.default_prompt;
      }

      // Load server videos
      const videosRes = await fetch('/api/videos');
      if (videosRes.ok) {
        const videosData = await videosRes.json();
        serverVideos = videosData.videos || [];
      }

      // Load existing jobs
      await refreshJobs();
    } catch (e) {
      console.error('Failed to initialize:', e);
      loadError = e instanceof Error ? e.message : 'Failed to connect to server';
    }
  });

  async function refreshJobs() {
    try {
      const res = await fetch('/api/jobs');
      const data = await res.json();
      jobHistory = data.jobs || [];
    } catch (e) {
      console.error('Failed to load jobs:', e);
    }
  }

  async function handleFileUpload(event: Event) {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const error = await res.json();
        alert(`Upload failed: ${error.detail}`);
        return;
      }

      uploadedFile = await res.json();
      selectedServerVideo = '';
      inputVideoUrl = `/api/input/${uploadedFile.filename}`;
      outputVideoUrl = '';
    } catch (e) {
      console.error('Upload error:', e);
      alert('Failed to upload file');
    }
  }

  function selectServerVideo(video: any) {
    selectedServerVideo = video.name;
    uploadedFile = null;
    inputVideoUrl = `/api/input/${video.name}`;
    outputVideoUrl = '';
  }

  async function startProcessing() {
    if (isGenerateMode) {
      return startGenerating();
    }

    if (!inputVideoUrl) {
      alert('Please select or upload a video first');
      return;
    }

    isProcessing = true;
    currentJob = null;
    outputVideoUrl = '';
    lastPreviewFrame = -1;

    const formData = new FormData();
    formData.append('prompt', prompt);
    formData.append('model', selectedModel);

    if (uploadedFile) {
      formData.append('uploaded_file', uploadedFile.filename);
    } else if (selectedServerVideo) {
      formData.append('video_name', selectedServerVideo);
    }

    try {
      const res = await fetch('/api/process', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const error = await res.json();
        alert(`Processing failed: ${error.detail}`);
        isProcessing = false;
        return;
      }

      currentJob = await res.json();
      startPolling();
    } catch (e) {
      console.error('Processing error:', e);
      alert('Failed to start processing');
      isProcessing = false;
    }
  }

  async function startGenerating() {
    if (!prompt.trim()) {
      alert('Please enter a text prompt for video generation');
      return;
    }

    isProcessing = true;
    currentJob = null;
    outputVideoUrl = '';
    inputVideoUrl = '';
    lastPreviewFrame = -1;

    const formData = new FormData();
    formData.append('prompt', prompt);
    formData.append('model', selectedModel);
    formData.append('num_frames', numFrames.toString());

    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const error = await res.json();
        alert(`Generation failed: ${error.detail}`);
        isProcessing = false;
        return;
      }

      currentJob = await res.json();
      startPolling();
    } catch (e) {
      console.error('Generation error:', e);
      alert('Failed to start generation');
      isProcessing = false;
    }
  }

  function startPolling() {
    if (pollInterval) {
      clearInterval(pollInterval);
    }

    pollInterval = setInterval(async () => {
      if (!currentJob) return;

      try {
        const res = await fetch(`/api/job/${currentJob.job_id}`);
        if (!res.ok) {
          stopPolling();
          return;
        }

        currentJob = await res.json();

        if (currentJob.status === 'processing' && currentJob.preview_frame && currentJob.input_frame) {
          const currentFrame = Math.floor(currentJob.current_frame / 100) * 100;
          if (currentFrame !== lastPreviewFrame) {
            lastPreviewFrame = currentFrame;
            previewTimestamp = Date.now();
            previewInputUrl = `/api/preview/${currentJob.input_frame}?t=${previewTimestamp}`;
            previewOutputUrl = `/api/preview/${currentJob.preview_frame}?t=${previewTimestamp}`;
          }
        }

        if (currentJob.status === 'completed') {
          stopPolling();
          outputVideoUrl = `/api/output/${currentJob.output_filename}`;
          previewInputUrl = '';
          previewOutputUrl = '';
          isProcessing = false;
          await refreshJobs();
        } else if (currentJob.status === 'failed') {
          stopPolling();
          previewInputUrl = '';
          previewOutputUrl = '';
          isProcessing = false;
          alert(`Processing failed: ${currentJob.error}`);
          await refreshJobs();
        }
      } catch (e) {
        console.error('Polling error:', e);
      }
    }, 500);
  }

  function stopPolling() {
    if (pollInterval) {
      clearInterval(pollInterval);
      pollInterval = null;
    }
  }

  function loadJob(job: any) {
    if (job.status !== 'completed') return;

    inputVideoUrl = `/api/input/${job.input_path}`;
    outputVideoUrl = `/api/output/${job.output_filename}`;
    prompt = job.prompt;
    selectedModel = job.model;
    currentJob = job;
  }

  async function deleteJob(job: any, event: Event) {
    event.stopPropagation();

    if (!confirm('Delete this job and its output?')) return;

    try {
      await fetch(`/api/job/${job.job_id}`, { method: 'DELETE' });
      await refreshJobs();

      if (currentJob?.job_id === job.job_id) {
        outputVideoUrl = '';
        currentJob = null;
      }
    } catch (e) {
      console.error('Delete error:', e);
    }
  }

  // Sync video playback
  function handleInputPlay() {
    if (syncPlayback && outputVideoEl && outputVideoUrl) {
      outputVideoEl.currentTime = inputVideoEl.currentTime;
      outputVideoEl.play();
    }
  }

  function handleInputPause() {
    if (syncPlayback && outputVideoEl) {
      outputVideoEl.pause();
    }
  }

  function handleInputSeek() {
    if (syncPlayback && outputVideoEl && outputVideoUrl) {
      outputVideoEl.currentTime = inputVideoEl.currentTime;
    }
  }

  function handleOutputPlay() {
    if (syncPlayback && inputVideoEl && inputVideoUrl) {
      inputVideoEl.currentTime = outputVideoEl.currentTime;
      inputVideoEl.play();
    }
  }

  function handleOutputPause() {
    if (syncPlayback && inputVideoEl) {
      inputVideoEl.pause();
    }
  }

  function handleOutputSeek() {
    if (syncPlayback && inputVideoEl && inputVideoUrl) {
      inputVideoEl.currentTime = outputVideoEl.currentTime;
    }
  }

  function playBoth() {
    if (inputVideoEl) inputVideoEl.play();
    if (outputVideoEl && outputVideoUrl) outputVideoEl.play();
  }

  function pauseBoth() {
    if (inputVideoEl) inputVideoEl.pause();
    if (outputVideoEl) outputVideoEl.pause();
  }

  function restartBoth() {
    if (inputVideoEl) {
      inputVideoEl.currentTime = 0;
      inputVideoEl.play();
    }
    if (outputVideoEl && outputVideoUrl) {
      outputVideoEl.currentTime = 0;
      outputVideoEl.play();
    }
  }

  onDestroy(() => {
    stopPolling();
  });
</script>

<main class="studio-container">
  <!-- Header -->
  <header class="studio-header">
    <div class="header-brand">
      <div class="brand-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <circle cx="12" cy="12" r="10"/>
          <path d="M8 14s1.5 2 4 2 4-2 4-2"/>
          <line x1="9" y1="9" x2="9.01" y2="9"/>
          <line x1="15" y1="9" x2="15.01" y2="9"/>
        </svg>
      </div>
      <div class="brand-text">
        <h1>Draw Realtime</h1>
        <span class="brand-meta">local diffusion studio</span>
      </div>
    </div>
    <p class="header-description">
      Re-render a clip frame by frame on your own GPU.
    </p>
  </header>

  <!-- Navigation Tabs -->
  <nav aria-label="Workspace modes">
    <div class="tab-navigation" role="tablist" aria-label="Workspace modes">
      <button
        bind:this={processingTabButton}
        id="processing-tab"
        class="tab-button"
        class:active={activeTab === 'processing'}
        on:click={() => activateTab('processing', false)}
        on:keydown={(event) => handleTabKeydown(event, 'processing')}
        role="tab"
        type="button"
        aria-controls="processing-panel"
        aria-selected={activeTab === 'processing'}
        tabindex={activeTab === 'processing' ? 0 : -1}
      >
        <span class="tab-icon">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
            <polygon points="6 4 20 12 6 20 6 4"/>
          </svg>
        </span>
        <span class="tab-label">Video Processing</span>
      </button>
      <button
        bind:this={multistyleTabButton}
        id="multistyle-tab"
        class="tab-button"
        class:active={activeTab === 'multistyle'}
        on:click={() => activateTab('multistyle', false)}
        on:keydown={(event) => handleTabKeydown(event, 'multistyle')}
        role="tab"
        type="button"
        aria-controls="multistyle-panel"
        aria-selected={activeTab === 'multistyle'}
        tabindex={activeTab === 'multistyle' ? 0 : -1}
      >
        <span class="tab-icon">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
            <rect x="3" y="3" width="7" height="7" rx="1"/>
            <rect x="14" y="3" width="7" height="7" rx="1"/>
            <rect x="14" y="14" width="7" height="7" rx="1"/>
            <rect x="3" y="14" width="7" height="7" rx="1"/>
          </svg>
        </span>
        <span class="tab-label">Multi-Style</span>
      </button>
    </div>
  </nav>

  {#if loadError}
    <div class="error-toast" role="alert">
      <svg class="error-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
        <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>
        <path d="M12 9v4"/>
        <path d="M12 17h.01"/>
      </svg>
      <span>Failed to connect to server: {loadError}</span>
    </div>
  {/if}

  {#if activeTab === 'multistyle'}
    <div id="multistyle-panel" role="tabpanel" aria-labelledby="multistyle-tab">
      <MultiStyleTab />
    </div>
  {:else}
    <div class="workspace" id="processing-panel" role="tabpanel" aria-labelledby="processing-tab">
      <!-- Real-time Preview Panel -->
      {#if isProcessing && previewInputUrl && previewOutputUrl}
        <section class="preview-panel" aria-label="Real-time processing preview">
          <div class="panel-header">
            <h2>Live preview</h2>
            <div class="processing-badge">
              <span class="pulse-dot"></span>
              rendering
            </div>
          </div>

          <div
            class="compare"
            class:dragging={isSplitDragging}
            style="--split: {splitPercent}%"
            bind:this={compareEl}
          >
            <div class="compare-layer">
              <img src={previewInputUrl} alt="Original frame" loading="lazy" draggable="false"/>
            </div>
            <div class="compare-layer compare-render">
              <img src={previewOutputUrl} alt="Generated frame" loading="lazy" draggable="false"/>
            </div>

            <span class="compare-tag source">source</span>
            <span class="compare-tag render">render</span>
            <span class="frame-tc">f&nbsp;{String(currentJob?.current_frame || 0).padStart(4, '0')}</span>

            <div
              class="compare-handle"
              role="slider"
              tabindex="0"
              aria-label="Comparison split between source and render"
              aria-valuemin="0"
              aria-valuemax="100"
              aria-valuenow={Math.round(splitPercent)}
              aria-valuetext={`${Math.round(splitPercent)} percent render`}
              on:pointerdown={handleSplitPointerDown}
              on:pointermove={handleSplitPointerMove}
              on:pointerup={handleSplitPointerUp}
              on:pointercancel={handleSplitPointerUp}
              on:keydown={handleSplitKeydown}
            >
              <span class="handle-grip" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                  <path d="m9 6-6 6 6 6"/>
                  <path d="m15 6 6 6-6 6"/>
                </svg>
              </span>
            </div>
          </div>

          <div class="progress-metrics">
            <span class="tc-gutter">TC</span>
            <span class="metric-value">{currentJob?.current_frame || 0}<span class="metric-unit"> / {currentJob?.total_frames || 0} f</span></span>
            <span class="metric-sep">·</span>
            <span class="metric-value">{currentJob?.processing_fps || 0}<span class="metric-unit"> fps</span></span>
            <span class="metric-sep">·</span>
            <span class="metric-value">{formatTime(currentJob?.eta_seconds || 0)}<span class="metric-unit"> left</span></span>
            <span class="metric-spacer"></span>
            <span class="metric-progress">{(currentJob?.progress || 0).toFixed(1)}%</span>
          </div>

          <div class="progress-track">
            <div class="progress-fill" style="width: {currentJob?.progress || 0}%"></div>
          </div>
        </section>
      {/if}

      <!-- Video Player Section -->
      <section class="player-section" aria-label="Video players">
        {#if isGenerateMode}
          <!-- MonarchRT Single View -->
          <div class="player-grid single">
            <div class="player-card wide">
              <div class="card-header">
                <h3>Generated Output</h3>
              </div>
              <div class="player-container">
                {#if outputVideoUrl}
                  <video
                    bind:this={outputVideoEl}
                    src={outputVideoUrl}
                    controls
                    loop
                    playsinline
                  >
                    <track kind="captions" srclang="en" label="Captions" src={blankCaptionTrack} />
                  </video>
                {:else if isProcessing}
                  <div class="loading-state">
                    <div class="spinner-artistic" aria-hidden="true"></div>
                    <p class="loading-text">Generating with MonarchRT</p>
                    <p class="loading-subtext">{(currentJob?.progress || 0).toFixed(1)}% complete</p>
                    {#if currentJob}
                      <div class="mini-progress">
                        <div class="mini-progress-fill" style="width: {currentJob.progress || 0}%"></div>
                      </div>
                    {/if}
                  </div>
                {:else}
                  <div class="empty-state">
                    <div class="empty-icon">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <path d="M12 19l7-7 3 3-7 7-3-3z"/>
                        <path d="M18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5z"/>
                        <path d="M2 2l7.586 7.586"/>
                        <circle cx="11" cy="11" r="2"/>
                      </svg>
                    </div>
                    <p>Enter a prompt to generate video</p>
                  </div>
                {/if}
              </div>
            </div>
          </div>
        {:else}
          <!-- Side-by-side Comparison -->
          <div class="player-grid">
            <div class="player-card">
              <div class="card-header">
                <h3>Input</h3>
                {#if inputVideoUrl}
                  <span class="file-badge">ready</span>
                {/if}
              </div>
              <div class="player-container">
                {#if inputVideoUrl}
                  <video
                    bind:this={inputVideoEl}
                    src={inputVideoUrl}
                    controls
                    loop
                    playsinline
                    on:play={handleInputPlay}
                    on:pause={handleInputPause}
                    on:seeked={handleInputSeek}
                  >
                    <track kind="captions" srclang="en" label="Captions" src={blankCaptionTrack} />
                  </video>
                {:else}
                  <div class="empty-state">
                    <div class="empty-icon">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                        <polyline points="17 8 12 3 7 8"/>
                        <line x1="12" y1="3" x2="12" y2="15"/>
                      </svg>
                    </div>
                    <p>Select or upload a video</p>
                  </div>
                {/if}
              </div>
            </div>

            <div class="player-card">
              <div class="card-header">
                <h3>Output</h3>
                {#if outputVideoUrl}
                  <span class="file-badge success">ready</span>
                {:else if isProcessing}
                  <span class="file-badge processing">rendering</span>
                {/if}
              </div>
              <div class="player-container">
                {#if outputVideoUrl}
                  <video
                    bind:this={outputVideoEl}
                    src={outputVideoUrl}
                    controls
                    loop
                    playsinline
                    on:play={handleOutputPlay}
                    on:pause={handleOutputPause}
                    on:seeked={handleOutputSeek}
                  >
                    <track kind="captions" srclang="en" label="Captions" src={blankCaptionTrack} />
                  </video>
                {:else if isProcessing}
                  <div class="loading-state">
                    <div class="spinner-artistic" aria-hidden="true"></div>
                    <p class="loading-text">Rendering</p>
                    <p class="loading-subtext">frames appear in the live preview above</p>
                  </div>
                {:else}
                  <div class="empty-state">
                    <div class="empty-icon">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <polygon points="12 2 2 7 12 12 22 7 12 2"/>
                        <polyline points="2 17 12 22 22 17"/>
                        <polyline points="2 12 12 17 22 12"/>
                      </svg>
                    </div>
                    <p>Output appears here</p>
                  </div>
                {/if}
              </div>
            </div>
          </div>
        {/if}

        <!-- Playback Controls -->
        {#if inputVideoUrl && outputVideoUrl}
          <div class="playback-bar">
            <button class="control-btn" on:click={playBoth} title="Play both">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <polygon points="6 4 20 12 6 20 6 4"/>
              </svg>
              <span>Play</span>
            </button>
            <button class="control-btn" on:click={pauseBoth} title="Pause both">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <rect x="7" y="5" width="3" height="14" rx="1"/>
                <rect x="14" y="5" width="3" height="14" rx="1"/>
              </svg>
              <span>Pause</span>
            </button>
            <button class="control-btn" on:click={restartBoth} title="Restart">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <polyline points="23 4 23 10 17 10"/>
                <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>
              </svg>
              <span>Restart</span>
            </button>
            <div class="sync-toggle">
              <label class="toggle-switch">
                <input type="checkbox" bind:checked={syncPlayback} />
                <span class="toggle-slider"></span>
              </label>
              <span class="toggle-label">Sync playback</span>
            </div>
          </div>
        {/if}
      </section>

      <!-- Control Panel -->
      <section class="control-panel" aria-label="Processing controls">
        {#if isGenerateMode}
          <div class="mode-indicator generate">
            <span class="mode-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M12 19l7-7 3 3-7 7-3-3z"/>
                <path d="M18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5z"/>
              </svg>
            </span>
            <span class="mode-text">MonarchRT text-to-video</span>
          </div>
        {/if}

        <div class="controls-grid">
          {#if !isGenerateMode}
            <fieldset class="control-group wide">
              <legend class="control-label">Video Source</legend>
              <div class="source-controls">
                <label class="upload-button">
                  <input id="video-upload-input" name="videoUpload" type="file" accept="video/*" on:change={handleFileUpload} />
                  <span class="upload-content">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                      <polyline points="17 8 12 3 7 8"/>
                      <line x1="12" y1="3" x2="12" y2="15"/>
                    </svg>
                    Upload MP4
                  </span>
                </label>

                {#if serverVideos.length > 0}
                  <div class="select-wrapper">
                    <select
                      id="video-library-select"
                      name="videoLibrary"
                      value={selectedServerVideo}
                      aria-label="Select video from library"
                      on:change={(e) => {
                        const video = serverVideos.find(v => v.name === e.currentTarget.value);
                        if (video) selectServerVideo(video);
                      }}
                    >
                      <option value="">Select from library…</option>
                      {#each serverVideos as video}
                        <option value={video.name}>{video.name} ({video.duration}s)</option>
                      {/each}
                    </select>
                    <span class="select-arrow">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                        <polyline points="6 9 12 15 18 9"/>
                      </svg>
                    </span>
                  </div>
                {/if}
              </div>

              {#if uploadedFile}
                <span class="selected-indicator">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                    <polyline points="20 6 9 17 4 12"/>
                  </svg>
                  {uploadedFile.original_name}
                </span>
              {:else if selectedServerVideo}
                <span class="selected-indicator">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                    <polyline points="20 6 9 17 4 12"/>
                  </svg>
                  {selectedServerVideo}
                </span>
              {/if}
            </fieldset>
          {/if}

          <div class="control-group">
            <label class="control-label" for="model-select">AI Model</label>
            <div class="select-wrapper">
              {#if settings}
                <select id="model-select" name="model" bind:value={selectedModel}>
                  {#each Object.entries(settings.models) as [key, desc]}
                    <option value={key}>{desc}</option>
                  {/each}
                </select>
              {:else}
                <select id="model-select" name="model" disabled>
                  <option>Loading models…</option>
                </select>
              {/if}
              <span class="select-arrow">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                  <polyline points="6 9 12 15 18 9"/>
                </svg>
              </span>
            </div>
          </div>

          {#if isGenerateMode}
            <div class="control-group">
              <label class="control-label" for="duration-select">Duration</label>
              <div class="select-wrapper">
                <select id="duration-select" name="duration" bind:value={numFrames}>
                  <option value={21}>21 frames (~1.3s)</option>
                  <option value={41}>41 frames (~2.6s)</option>
                  <option value={61}>61 frames (~3.8s)</option>
                  <option value={81}>81 frames (~5s)</option>
                </select>
                <span class="select-arrow">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                    <polyline points="6 9 12 15 18 9"/>
                  </svg>
                </span>
              </div>
            </div>
          {/if}
        </div>

        {#if !isGenerateMode}
          <fieldset class="control-group full">
            <legend class="control-label">Style Preset</legend>
            <div class="preset-grid">
              {#if settings?.presets}
                {#each Object.entries(settings.presets) as [key, preset]}
                  <button
                    class="preset-chip"
                    class:active={selectedPreset === key}
                    on:click={() => selectPreset(key)}
                    type="button"
                  >
                    {preset.description}
                  </button>
                {/each}
              {/if}
            </div>
          </fieldset>
        {/if}

        <div class="control-group full">
          <label class="control-label" for="prompt-input">
            {isGenerateMode ? 'Describe your video' : 'Transformation prompt'}
          </label>
          <input
            id="prompt-input"
            name="prompt"
            type="text"
            class="prompt-input"
            bind:value={prompt}
            autocomplete="off"
            placeholder={isGenerateMode
              ? 'A golden retriever running through wildflowers, cinematic lighting…'
              : 'oil painting, vibrant colors, masterpiece quality…'}
          />
        </div>

        <button
          class="action-button"
          on:click={startProcessing}
          disabled={isProcessing || (!isGenerateMode && !inputVideoUrl)}
          type="button"
        >
          {#if isProcessing}
            <span class="btn-spinner"></span>
            <span>{isGenerateMode ? 'Generating…' : 'Processing…'}</span>
          {:else}
            <span>{isGenerateMode ? 'Generate Video' : 'Process Video'}</span>
          {/if}
        </button>
      </section>

      <!-- Job History -->
      {#if jobHistory.length > 0}
        <section class="history-panel" aria-label="Job history">
          <h3 class="panel-title">Recent Jobs</h3>
          <div class="job-list">
            {#each jobHistory as job}
              <button
                class="job-item"
                class:completed={job.status === 'completed'}
                class:failed={job.status === 'failed'}
                class:processing={job.status === 'processing'}
                on:click={() => loadJob(job)}
                disabled={job.status !== 'completed'}
                type="button"
              >
                <div class="job-content">
                  <span class="job-name">{job.input_path}</span>
                  <span class="job-prompt">{job.prompt.substring(0, 45)}{job.prompt.length > 45 ? '...' : ''}</span>
                </div>
                <div class="job-meta">
                  {#if job.status === 'processing'}
                    <span class="status-badge processing">{(job.progress || 0).toFixed(0)}%</span>
                  {:else if job.status === 'completed'}
                    <span class="status-badge completed">done</span>
                  {:else if job.status === 'failed'}
                    <span class="status-badge failed">failed</span>
                  {:else}
                    <span class="status-badge pending">queued</span>
                  {/if}
                  {#if job.status === 'completed' || job.status === 'failed'}
                    <button
                      class="delete-action"
                      on:click={(e) => deleteJob(job, e)}
                      title="Delete job"
                      type="button"
                    >
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <path d="M18 6 6 18"/>
                        <path d="m6 6 12 12"/>
                      </svg>
                    </button>
                  {/if}
                </div>
              </button>
            {/each}
          </div>
        </section>
      {/if}

      <!-- Output Gallery -->
      <OutputGallery />
    </div>
  {/if}
</main>

<style>
  /* ---------------------------------------------------------------- shell */
  .studio-container {
    max-width: 1440px;
    margin: 0 auto;
    padding: var(--space-xl);
  }

  @media (max-width: 768px) {
    .studio-container {
      padding: var(--space-md);
    }
  }

  /* Single header row: mark and name on the left, one line of context right. */
  .studio-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-lg);
    flex-wrap: wrap;
    padding-bottom: var(--space-lg);
    border-bottom: 1px solid var(--color-border);
  }

  .header-brand {
    display: flex;
    align-items: center;
    gap: var(--space-md);
  }

  /* Flat tile: one solid glyph, no gradient, no glow. */
  .brand-icon {
    width: 40px;
    height: 40px;
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border-strong);
    border-radius: var(--radius-md);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--color-accent-primary);
  }

  .brand-icon svg {
    width: 22px;
    height: 22px;
  }

  .brand-text h1 {
    font-size: var(--text-3xl);
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--color-text-primary);
    margin: 0;
    line-height: 1.2;
  }

  .brand-meta {
    display: block;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    color: var(--color-text-muted);
    letter-spacing: 0.02em;
  }

  .header-description {
    color: var(--color-text-secondary);
    font-size: var(--text-base);
    margin: 0;
    max-width: 42ch;
  }

  /* --------------------------------------------------------------- tabs */
  .tab-navigation {
    display: flex;
    gap: var(--space-lg);
    margin: var(--space-lg) 0 0;
    border-bottom: 1px solid var(--color-border);
  }

  .tab-button {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) 0 var(--space-md);
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    color: var(--color-text-secondary);
    font-family: var(--font-body);
    font-size: var(--text-base);
    font-weight: 500;
    cursor: pointer;
    transition: color var(--transition-fast), border-color var(--transition-fast);
  }

  .tab-button:hover {
    color: var(--color-text-primary);
  }

  .tab-button.active {
    color: var(--color-text-primary);
    border-bottom-color: var(--color-accent-primary);
  }

  .tab-icon {
    display: flex;
  }

  .tab-icon svg {
    width: 16px;
    height: 16px;
  }

  @media (max-width: 640px) {
    .tab-label {
      display: none;
    }
  }

  /* -------------------------------------------------------------- notices */
  .error-toast {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-md);
    margin-top: var(--space-md);
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border-strong);
    border-left: 2px solid var(--color-error);
    border-radius: var(--radius-md);
    color: var(--color-text-primary);
    font-size: var(--text-base);
  }

  .error-icon {
    width: 18px;
    height: 18px;
    flex-shrink: 0;
    color: var(--color-error);
  }

  /* ----------------------------------------------------------- workspace */
  .workspace {
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
    margin-top: var(--space-lg);
  }

  /* Panels are a step plus a hairline. Nothing glows. */
  .preview-panel,
  .control-panel,
  .history-panel {
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-xl);
    padding: var(--space-lg);
  }

  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-md);
    margin-bottom: var(--space-md);
  }

  .panel-header h2 {
    font-size: var(--text-lg);
    font-weight: 500;
    color: var(--color-text-primary);
    margin: 0;
  }

  .processing-badge {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: 2px var(--space-sm);
    border: 1px solid var(--color-border-strong);
    border-radius: var(--radius-sm);
    color: var(--color-text-secondary);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
  }

  .pulse-dot {
    width: 6px;
    height: 6px;
    background: var(--color-accent-primary);
    border-radius: 50%;
    animation: pulse 1.6s var(--ease) infinite;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.35; }
  }

  /* -------------------------------------------------- before / after */
  .compare {
    position: relative;
    aspect-ratio: 16 / 9;
    background: #000;
    border: 1px solid var(--color-border-strong);
    border-radius: var(--radius-lg);
    overflow: hidden;
    touch-action: pan-y;
    user-select: none;
  }

  .compare-layer {
    position: absolute;
    inset: 0;
  }

  .compare-layer img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }

  /* The render sits over the source and is clipped from the left at the split. */
  .compare-render {
    clip-path: inset(0 0 0 var(--split));
  }

  .compare-tag {
    position: absolute;
    top: var(--space-sm);
    z-index: 2;
    padding: 2px var(--space-sm);
    background: rgba(14, 13, 12, 0.82);
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    color: var(--color-text-secondary);
    pointer-events: none;
  }

  .compare-tag.source {
    left: var(--space-sm);
  }

  .compare-tag.render {
    right: var(--space-sm);
    color: var(--color-text-primary);
  }

  /* One hairline on the split, with a grip that is the only lit control here. */
  .compare-handle {
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--split);
    z-index: 3;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    margin-left: -22px;
    cursor: ew-resize;
    touch-action: none;
  }

  .compare-handle::before {
    content: '';
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 1px;
    margin-left: -0.5px;
    background: rgba(255, 255, 255, 0.55);
  }

  .compare-handle:focus-visible {
    outline: none;
  }

  .handle-grip {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 36px;
    height: 36px;
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border-strong);
    border-radius: 50%;
    color: var(--color-text-secondary);
    transition: border-color var(--transition-fast), color var(--transition-fast);
  }

  .handle-grip svg {
    width: 16px;
    height: 16px;
  }

  .compare-handle:hover .handle-grip,
  .compare.dragging .handle-grip {
    border-color: var(--color-accent-primary);
    color: var(--color-accent-primary);
  }

  .compare-handle:focus-visible .handle-grip {
    border-color: var(--color-accent-primary);
    color: var(--color-accent-primary);
    outline: 2px solid var(--color-accent-primary);
    outline-offset: 2px;
  }

  /* Timecode readout on the frame edge */
  .frame-tc {
    position: absolute;
    right: var(--space-sm);
    bottom: var(--space-sm);
    z-index: 2;
    padding: 2px var(--space-sm);
    background: rgba(14, 13, 12, 0.82);
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
    color: var(--color-text-primary);
    pointer-events: none;
  }

  /* Metrics are one mono line under the frames. */
  .progress-metrics {
    display: flex;
    align-items: baseline;
    gap: var(--space-sm);
    margin-top: var(--space-md);
    margin-bottom: var(--space-sm);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
    color: var(--color-text-secondary);
    flex-wrap: wrap;
  }

  .tc-gutter {
    color: var(--color-text-muted);
    letter-spacing: 0.08em;
  }

  .metric-value {
    color: var(--color-text-primary);
  }

  .metric-unit {
    color: var(--color-text-muted);
  }

  .metric-sep {
    color: var(--color-text-muted);
  }

  .metric-spacer {
    flex: 1;
  }

  .metric-progress {
    color: var(--color-accent-primary);
    font-size: var(--text-base);
  }

  .progress-track {
    height: 4px;
    background: var(--color-bg-primary);
    border-radius: 2px;
    overflow: hidden;
  }

  .progress-fill {
    height: 100%;
    background: var(--color-accent-primary);
    border-radius: 2px;
    transition: width 150ms var(--ease);
  }

  /* ------------------------------------------------------------ players */
  .player-section {
    display: flex;
    flex-direction: column;
    gap: var(--space-md);
  }

  .player-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: var(--space-md);
  }

  .player-grid.single {
    grid-template-columns: 1fr;
    max-width: 900px;
    margin: 0 auto;
    width: 100%;
  }

  @media (max-width: 900px) {
    .player-grid {
      grid-template-columns: 1fr;
    }
  }

  .player-card {
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-lg);
    overflow: hidden;
    transition: border-color var(--transition-fast);
  }

  .player-card:hover {
    border-color: var(--color-border-strong);
  }

  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    border-bottom: 1px solid var(--color-border);
  }

  .card-header h3 {
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--color-text-secondary);
    margin: 0;
  }

  .file-badge {
    padding: 0 var(--space-sm);
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    color: var(--color-text-muted);
  }

  .file-badge.success {
    color: var(--color-success);
  }

  .file-badge.processing {
    color: var(--color-accent-primary);
  }

  .player-container {
    aspect-ratio: 16 / 9;
    background: #000;
    position: relative;
  }

  .player-container video {
    width: 100%;
    height: 100%;
    object-fit: contain;
  }

  /* --------------------------------------------------- empty / loading */
  .empty-state,
  .loading-state {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: var(--space-sm);
    color: var(--color-text-muted);
    padding: var(--space-lg);
    text-align: center;
  }

  .empty-icon {
    width: 32px;
    height: 32px;
    color: var(--color-text-muted);
  }

  .empty-icon svg {
    width: 100%;
    height: 100%;
  }

  .empty-state p {
    margin: 0;
    font-size: var(--text-sm);
  }

  /* One arc, not three rings. */
  .spinner-artistic {
    width: 20px;
    height: 20px;
    border: 2px solid var(--color-border-strong);
    border-top-color: var(--color-accent-primary);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin {
    to { transform: rotate(360deg); }
  }

  .loading-text {
    font-size: var(--text-base);
    color: var(--color-text-primary);
    margin: 0;
  }

  .loading-subtext {
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    color: var(--color-text-muted);
    margin: 0;
  }

  .mini-progress {
    width: 200px;
    height: 4px;
    background: var(--color-bg-primary);
    border-radius: 2px;
    overflow: hidden;
    margin-top: var(--space-sm);
  }

  .mini-progress-fill {
    height: 100%;
    background: var(--color-accent-primary);
    border-radius: 2px;
    transition: width 150ms var(--ease);
  }

  /* --------------------------------------------------------- playback */
  .playback-bar {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-secondary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-lg);
  }

  .control-btn {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    color: var(--color-text-primary);
    font-family: var(--font-body);
    font-size: var(--text-sm);
    font-weight: 500;
    cursor: pointer;
    transition: border-color var(--transition-fast), background var(--transition-fast);
  }

  .control-btn:hover {
    background: var(--color-bg-hover);
    border-color: var(--color-border-strong);
  }

  .control-btn svg {
    width: 16px;
    height: 16px;
  }

  .sync-toggle {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    margin-left: auto;
    padding-left: var(--space-md);
    border-left: 1px solid var(--color-border);
  }

  .toggle-switch {
    position: relative;
    width: 36px;
    height: 20px;
    cursor: pointer;
  }

  .toggle-switch input {
    opacity: 0;
    width: 0;
    height: 0;
  }

  .toggle-slider {
    position: absolute;
    inset: 0;
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border-strong);
    border-radius: 10px;
    transition: background var(--transition-base), border-color var(--transition-base);
  }

  .toggle-slider::before {
    content: '';
    position: absolute;
    top: 2px;
    left: 2px;
    width: 14px;
    height: 14px;
    background: var(--color-text-muted);
    border-radius: 50%;
    transition: transform var(--transition-base), background var(--transition-base);
  }

  .toggle-switch input:checked + .toggle-slider {
    border-color: var(--color-accent-glow);
  }

  .toggle-switch input:checked + .toggle-slider::before {
    transform: translateX(16px);
    background: var(--color-accent-primary);
  }

  .toggle-label {
    font-size: var(--text-sm);
    color: var(--color-text-secondary);
  }

  @media (max-width: 640px) {
    .playback-bar {
      flex-wrap: wrap;
    }

    .sync-toggle {
      margin-left: 0;
      padding-left: 0;
      border-left: none;
      width: 100%;
      justify-content: center;
    }
  }

  /* ---------------------------------------------------------- controls */
  .control-panel {
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
  }

  .mode-indicator {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    border-radius: var(--radius-md);
    font-size: var(--text-sm);
  }

  .mode-indicator.generate {
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    color: var(--color-text-secondary);
  }

  .mode-icon {
    display: flex;
    color: var(--color-accent-primary);
  }

  .mode-icon svg {
    width: 16px;
    height: 16px;
  }

  .controls-grid {
    display: grid;
    grid-template-columns: 2fr 1fr;
    gap: var(--space-md);
  }

  @media (max-width: 768px) {
    .controls-grid {
      grid-template-columns: 1fr;
    }
  }

  .control-group {
    display: flex;
    flex-direction: column;
    gap: var(--space-sm);
    min-width: 0;
  }

  fieldset.control-group {
    border: none;
    padding: 0;
    margin: 0;
    min-width: 0;
  }

  .control-group.full {
    grid-column: 1 / -1;
  }

  .control-label {
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--color-text-secondary);
    padding: 0;
  }

  .source-controls {
    display: flex;
    gap: var(--space-sm);
    flex-wrap: wrap;
  }

  .upload-button {
    position: relative;
    cursor: pointer;
    flex-shrink: 0;
  }

  .upload-button input {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
  }

  .upload-content {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px dashed var(--color-border-strong);
    border-radius: var(--radius-md);
    color: var(--color-text-primary);
    font-size: var(--text-sm);
    font-weight: 500;
    transition: border-color var(--transition-fast), color var(--transition-fast);
  }

  .upload-button:hover .upload-content,
  .upload-button:focus-within .upload-content {
    border-color: var(--color-accent-primary);
    color: var(--color-accent-secondary);
  }

  .upload-content svg {
    width: 16px;
    height: 16px;
  }

  .select-wrapper {
    position: relative;
    flex: 1;
    min-width: 200px;
  }

  .select-wrapper select {
    width: 100%;
    padding: var(--space-sm) var(--space-xl) var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    color: var(--color-text-primary);
    font-family: var(--font-body);
    font-size: var(--text-sm);
    cursor: pointer;
    appearance: none;
    transition: border-color var(--transition-fast);
  }

  .select-wrapper select:hover,
  .select-wrapper select:focus {
    border-color: var(--color-border-focus);
  }

  .select-arrow {
    position: absolute;
    right: var(--space-md);
    top: 50%;
    transform: translateY(-50%);
    pointer-events: none;
    display: flex;
    color: var(--color-text-muted);
  }

  .select-arrow svg {
    width: 16px;
    height: 16px;
  }

  .selected-indicator {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding-top: var(--space-sm);
    color: var(--color-text-secondary);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
  }

  .selected-indicator svg {
    width: 14px;
    height: 14px;
    color: var(--color-success);
  }

  /* ------------------------------------------------------------ presets */
  .preset-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: var(--space-sm);
  }

  .preset-chip {
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    color: var(--color-text-secondary);
    font-family: var(--font-body);
    font-size: var(--text-sm);
    cursor: pointer;
    transition: border-color var(--transition-fast), color var(--transition-fast), background var(--transition-fast);
    text-align: center;
  }

  .preset-chip:hover {
    background: var(--color-bg-hover);
    border-color: var(--color-border-strong);
    color: var(--color-text-primary);
  }

  .preset-chip.active {
    background: var(--color-accent-subtle);
    border-color: var(--color-accent-glow);
    color: var(--color-accent-secondary);
  }

  /* ------------------------------------------------------------- prompt */
  .prompt-input {
    width: 100%;
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    color: var(--color-text-primary);
    font-family: var(--font-body);
    font-size: var(--text-base);
    transition: border-color var(--transition-fast);
  }

  .prompt-input:hover,
  .prompt-input:focus {
    border-color: var(--color-border-focus);
  }

  .prompt-input::placeholder {
    color: var(--color-text-muted);
  }

  /* ------------------------------------------------------------- action */
  .action-button {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: var(--space-sm);
    min-height: 48px;
    padding: 0 var(--space-xl);
    background: var(--color-accent-primary);
    border: 1px solid var(--color-accent-primary);
    border-radius: var(--radius-md);
    color: var(--color-text-inverse);
    font-family: var(--font-body);
    font-size: var(--text-base);
    font-weight: 500;
    cursor: pointer;
    transition: opacity var(--transition-fast);
    align-self: center;
    min-width: 240px;
  }

  .action-button:hover:not(:disabled) {
    opacity: 0.9;
  }

  .action-button:active:not(:disabled) {
    transform: scale(0.99);
  }

  .action-button:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .btn-spinner {
    width: 16px;
    height: 16px;
    border: 2px solid currentColor;
    border-top-color: transparent;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }

  /* ------------------------------------------------------------ history */
  .panel-title {
    font-size: var(--text-lg);
    font-weight: 500;
    color: var(--color-text-primary);
    margin: 0 0 var(--space-md) 0;
  }

  .job-list {
    display: flex;
    flex-direction: column;
    gap: var(--space-sm);
    max-height: 280px;
    overflow-y: auto;
  }

  .job-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-md);
    padding: var(--space-sm) var(--space-md);
    background: var(--color-bg-tertiary);
    border: 1px solid var(--color-border);
    border-left: 2px solid var(--color-border-strong);
    border-radius: var(--radius-md);
    text-align: left;
    cursor: pointer;
    transition: background var(--transition-fast), border-color var(--transition-fast);
    width: 100%;
  }

  .job-item:hover:not(:disabled) {
    background: var(--color-bg-hover);
  }

  .job-item:disabled {
    opacity: 0.6;
    cursor: default;
  }

  .job-item.completed {
    border-left-color: var(--color-success);
  }

  .job-item.failed {
    border-left-color: var(--color-error);
  }

  .job-item.processing {
    border-left-color: var(--color-accent-primary);
  }

  .job-content {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }

  .job-name {
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    color: var(--color-text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .job-prompt {
    font-size: var(--text-xs);
    color: var(--color-text-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .job-meta {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    flex-shrink: 0;
  }

  .status-badge {
    padding: 0 var(--space-sm);
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
  }

  .status-badge.completed {
    color: var(--color-success);
  }

  .status-badge.failed {
    color: var(--color-error);
  }

  .status-badge.processing {
    color: var(--color-accent-primary);
  }

  .status-badge.pending {
    color: var(--color-text-muted);
  }

  .delete-action {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    background: transparent;
    border: none;
    border-radius: var(--radius-sm);
    color: var(--color-text-muted);
    cursor: pointer;
    padding: 0;
    transition: color var(--transition-fast), background var(--transition-fast);
  }

  .delete-action:hover {
    background: rgba(229, 72, 77, 0.12);
    color: var(--color-error);
  }

  .delete-action svg {
    width: 14px;
    height: 14px;
  }

  @media (prefers-reduced-motion: reduce) {
    .pulse-dot,
    .spinner-artistic,
    .btn-spinner {
      animation: none;
    }

    .progress-fill,
    .mini-progress-fill {
      transition: none;
    }
  }
</style>
