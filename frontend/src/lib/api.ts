export type Model = {
  name: string;
  description: string;
  task: 'video-to-video' | 'text-to-video';
  live: boolean;
  unavailable: string | null;
};

export type Settings = {
  models: Record<string, Model>;
  default_model: string;
  /** Name of each medium by key. */
  mediums: Record<string, string>;
};

export type Job = {
  job_id: string;
  input_path: string;
  output_filename: string;
  prompt: string;
  model: string;
  medium: string | null;
  params: { strength: number; grain: number; steps: number; seed: number } | null;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  current_frame: number;
  total_frames: number;
  processing_fps: number;
  eta_seconds: number;
  error: string | null;
  preview_frame: string | null;
  input_frame: string | null;
};

export type StylesJob = {
  job_id: string;
  status: 'pending' | 'analyzing' | 'generating' | 'creating_grid' | 'completed' | 'failed' | 'cancelled';
  description: string;
  current_style_index: number;
  current_style_name: string;
  overall_progress: number;
  completed_outputs: string[];
  grid_output: string | null;
  error: string | null;
};

export type Output = {
  filename: string;
  size_human: string;
  duration: number;
  width: number;
  height: number;
  created_at: string;
  thumbnail: string;
  /** Null for files from before the app kept notes. */
  made_with: {
    source?: string;
    prompt: string;
    model: string;
    medium?: string;
    /** One of the five styles, or "five styles" for their grid. */
    style?: string;
    strength?: number;
    grain?: number;
    steps?: number;
    seed?: number;
  } | null;
};

/** A clip on the server: an upload, or a file from the videos folder. */
export type Clip = { field: 'uploaded_file' | 'video_name'; name: string; label: string; url: string };

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new Error('The server is not answering. Check that it is still running');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === 'string' ? detail : `The server answered ${response.status}`);
  }
  return response.json();
}

export function post<T>(path: string, fields: Record<string, string | number | Blob>): Promise<T> {
  const body = new FormData();
  for (const [key, value] of Object.entries(fields)) {
    body.append(key, value instanceof Blob ? value : String(value));
  }
  return request<T>(path, { method: 'POST', body });
}

export async function uploadClip(file: File): Promise<Clip> {
  const saved = await post<{ filename: string; original_name: string }>('/api/upload', { file });
  return {
    field: 'uploaded_file',
    name: saved.filename,
    label: saved.original_name,
    url: `/api/input/${encodeURIComponent(saved.filename)}`,
  };
}

export async function libraryClips(): Promise<Clip[]> {
  const { videos } = await request<{ videos: { name: string }[] }>('/api/videos');
  return videos.map(({ name }) => ({
    field: 'video_name',
    name,
    label: name,
    url: `/api/input/${encodeURIComponent(name)}`,
  }));
}

/** 1:05, or with tenths for clips where whole seconds say too little: 0:01.3 */
export function clock(seconds: number, tenths = false): string {
  const value = Math.max(0, tenths ? Math.round(seconds * 10) / 10 : Math.round(seconds));
  return `${Math.floor(value / 60)}:${(value % 60).toFixed(tenths ? 1 : 0).padStart(tenths ? 4 : 2, '0')}`;
}

export function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function download(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  // The browser reads the URL after this handler returns.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
