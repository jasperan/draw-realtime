import { message, post, request } from './api';

type AnyJob = { job_id: string; status: string; error: string | null };

const POLL_MS = 400;
const FINISHED = ['completed', 'failed', 'cancelled'];

/** Starts one server job at a time and follows it, also across a page reload. */
export class JobRunner<T extends AnyJob> {
  job = $state<T | null>(null);
  error = $state('');
  stopping = $state(false);
  private sending = $state(false);
  private following = new AbortController();

  /** `path` is where one job is read and deleted, `list` where all are. */
  constructor(
    private path: string,
    private list: string,
  ) {}

  get running(): boolean {
    return this.sending || (this.job !== null && !FINISHED.includes(this.job.status));
  }

  async start(url: string, fields: Record<string, string | number>): Promise<void> {
    if (this.running) return;
    this.error = '';
    this.job = null;
    this.stopping = false;
    this.sending = true;
    try {
      this.job = await post<T>(url, fields);
    } catch (failure) {
      this.error = message(failure);
    } finally {
      this.sending = false;
    }
    if (this.job) await this.follow(this.job.job_id);
  }

  /** Pick up a job that was started before the page was reloaded. */
  async resume(isMine: (job: T) => boolean = () => true): Promise<T | null> {
    const { jobs } = await request<{ jobs: T[] }>(this.list).catch(() => ({ jobs: [] as T[] }));
    const open = jobs.filter((job) => isMine(job) && !FINISHED.includes(job.status));
    if (this.running || !open.length) return null;
    // The one that is rendering, before any that wait behind it.
    this.job = open.find((job) => job.status !== 'pending') ?? open[0];
    void this.follow(this.job.job_id);
    return this.job;
  }

  async stop(): Promise<void> {
    if (!this.job) return;
    this.stopping = true;
    try {
      await request(`${this.path}/${this.job.job_id}`, { method: 'DELETE' });
    } catch (failure) {
      this.error = message(failure);
    }
  }

  close(): void {
    this.following.abort();
  }

  private async follow(id: string): Promise<void> {
    this.following.abort();
    const { signal } = (this.following = new AbortController());
    let misses = 0;
    while (!signal.aborted && this.running) {
      await new Promise((resolve) => setTimeout(resolve, POLL_MS));
      try {
        const job = await request<T>(`${this.path}/${id}`);
        if (signal.aborted) return;
        this.job = job;
        misses = 0;
      } catch (failure) {
        if (signal.aborted) return;
        // A stopped job is gone from the server. A server that restarts is not
        // back within the first few tries.
        if (!this.stopping && ++misses < 10) continue;
        if (!this.stopping) this.error = message(failure);
        this.job = null;
        return;
      }
    }
    if (this.job?.status === 'failed') this.error = this.job.error ?? 'The render failed';
  }
}
