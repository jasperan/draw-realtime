/** Settings on their way to the Clip page, from the canvas or from a finished render. */
export type ClipLook = {
  prompt: string;
  model?: string;
  medium?: string;
  strength?: number;
  grain?: number;
  steps?: number;
  seed?: number;
};

export const handoff = $state<{ look: ClipLook | null }>({ look: null });

export function useOnClip(look: ClipLook): void {
  handoff.look = look;
  location.hash = 'clip';
}
