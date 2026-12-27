// Drawings to start from. Written as the same operations a hand produces, so
// they replay, undo and edit like anything else on the canvas.

import type { Op } from './drawing';

export type Starter = {
  name: string;
  subject: string;
  medium: string;
  paper: string;
  strength: number;
  ops: Op[];
};

/** Points for a drawn line: corners in, evenly spaced samples out. */
function trace(corners: number[], smooth: boolean): number[] {
  const at = (i: number): [number, number] => {
    const k = Math.max(0, Math.min(corners.length / 2 - 1, i)) * 2;
    return [corners[k], corners[k + 1]];
  };
  const points: number[] = [];
  const last = corners.length / 2 - 1;
  for (let i = 0; i < last; i++) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    const samples = Math.max(2, Math.round(Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 8));
    for (let s = 0; s < samples; s++) {
      const t = s / samples;
      const axis = (k: 0 | 1) => {
        if (!smooth) return p1[k] + (p2[k] - p1[k]) * t;
        // Catmull-Rom through p1 and p2
        return (
          0.5 *
          (2 * p1[k] +
            (p2[k] - p0[k]) * t +
            (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t +
            (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t * t * t)
        );
      };
      points.push(axis(0), axis(1), 1, 0);
    }
  }
  points.push(...at(last), 1, 0);
  return points;
}

const line = (color: string, size: number, ...corners: number[]): Op => ({
  kind: 'stroke',
  color,
  size,
  erase: false,
  points: trace(corners, true),
});
const cut = (color: string, ...corners: number[]): Op => ({
  kind: 'cutout',
  color,
  points: trace([...corners, corners[0], corners[1]], false),
});
const blob = (color: string, ...corners: number[]): Op => ({
  kind: 'cutout',
  color,
  points: trace([...corners, corners[0], corners[1]], true),
});
const box = (color: string, x0: number, y0: number, x1: number, y1: number): Op => ({
  kind: 'rect',
  color,
  x0,
  y0,
  x1,
  y1,
});
const oval = (color: string, x0: number, y0: number, x1: number, y1: number): Op => ({
  kind: 'ellipse',
  color,
  x0,
  y0,
  x1,
  y1,
});

export const STARTERS: Record<string, Starter> = {
  lighthouse: {
    name: 'Lighthouse',
    subject: 'a lighthouse on a rocky headland at sunset, mountains across the bay',
    medium: 'oil',
    paper: '#f5c39a',
    strength: 0.42,
    ops: [
      oval('#fff0c0', 338, 74, 418, 154),
      cut('#7d6f9c', 0, 300, 128, 192, 258, 300, 380, 214, 512, 306, 512, 350, 0, 350),
      box('#3f6b96', 0, 338, 512, 512),
      line('#8fb4cf', 7, 330, 392, 392, 386, 470, 392),
      line('#8fb4cf', 6, 360, 442, 430, 436, 500, 442),
      blob('#4a5e35', -30, 540, -20, 404, 70, 376, 168, 370, 268, 398, 314, 448, 338, 540),
      cut('#5b4738', 262, 402, 314, 448, 344, 512, 268, 512),
      cut('#f1ece0', 98, 232, 136, 232, 144, 384, 90, 384),
      box('#c03a2b', 92, 214, 142, 236),
      cut('#8f2a20', 98, 214, 117, 190, 136, 214),
      box('#d9cfbb', 146, 352, 186, 384),
      cut('#a33a2c', 140, 354, 166, 334, 192, 354),
    ],
  },
  fruit: {
    name: 'Still life',
    subject: 'a red apple, a round orange and a green pear on a wooden table, soft window light',
    medium: 'photo',
    paper: '#cdbfab',
    strength: 0.42,
    ops: [
      box('#7b5238', 0, 338, 512, 512),
      oval('#5a3a27', 48, 380, 232, 412),
      oval('#5a3a27', 338, 380, 482, 412),
      oval('#5a3a27', 216, 392, 340, 420),
      blob('#7f9a3a', 410, 168, 438, 208, 456, 284, 470, 344, 416, 396, 356, 350, 366, 284, 386, 208),
      line('#4a3020', 8, 412, 174, 416, 152, 426, 138),
      oval('#c8302a', 52, 232, 218, 398),
      line('#4a3020', 9, 134, 244, 138, 214, 150, 198),
      line('#f0b0a0', 10, 86, 282, 96, 266, 112, 256),
      oval('#ee8a1d', 220, 298, 334, 412),
      oval('#6b7a2a', 270, 310, 282, 318),
    ],
  },
  cabin: {
    name: 'Lake cabin',
    subject: 'a small red cabin beside a still lake, pine forest and mountains, tall summer clouds',
    medium: 'anime',
    paper: '#86c2e6',
    strength: 0.45,
    ops: [
      blob('#f7f7f2', 40, 190, 70, 120, 140, 84, 214, 96, 258, 140, 330, 150, 352, 200, 200, 214),
      cut('#7f98b4', 170, 300, 300, 150, 372, 214, 430, 170, 512, 250, 512, 320, 170, 320),
      cut('#eef2f5', 270, 186, 300, 150, 336, 184, 312, 200, 296, 188),
      blob('#2f5b41', -20, 330, 40, 250, 110, 268, 170, 236, 260, 280, 360, 262, 450, 286, 540, 262, 540, 350, -20, 350),
      box('#5b9bc0', 0, 346, 512, 512),
      line('#9ccbe0', 8, 210, 392, 300, 388, 420, 394),
      blob('#7fae4e', -30, 540, -30, 366, 90, 352, 200, 366, 262, 410, 214, 462, 90, 540),
      box('#b5392c', 74, 290, 182, 372),
      cut('#4c3d38', 60, 294, 104, 240, 198, 240, 196, 294),
      box('#f3e3a5', 128, 314, 156, 340),
      box('#e8dcc8', 88, 318, 110, 372),
      line('#c9b184', 14, 100, 374, 120, 412, 176, 440),
    ],
  },
  fox: {
    name: 'Fox in snow',
    subject: 'a red fox sitting in the snow in a birch forest, winter morning',
    medium: 'watercolour',
    paper: '#d9e2ea',
    strength: 0.46,
    ops: [
      line('#a9b6c2', 30, 60, 0, 66, 330),
      line('#a9b6c2', 24, 156, 0, 150, 300),
      line('#a9b6c2', 30, 430, 0, 436, 330),
      line('#bcc8d2', 18, 352, 0, 350, 280),
      blob('#f6f8fa', -20, 540, -20, 350, 130, 326, 300, 340, 540, 322, 540, 540),
      blob('#d9682a', 318, 456, 392, 452, 430, 402, 408, 356, 372, 366, 380, 408, 330, 420),
      line('#fbf6ef', 26, 412, 362, 402, 350),
      blob('#d9682a', 210, 458, 216, 356, 240, 288, 300, 290, 332, 370, 338, 458),
      blob('#fbf6ef', 246, 420, 250, 320, 274, 306, 292, 330, 288, 420),
      blob('#d9682a', 216, 262, 216, 214, 262, 194, 310, 214, 314, 262, 270, 306),
      cut('#b84f1e', 214, 224, 212, 160, 250, 200),
      cut('#b84f1e', 282, 200, 318, 160, 316, 226),
      blob('#fbf6ef', 238, 264, 268, 250, 296, 264, 270, 302),
      oval('#1e1a18', 260, 284, 278, 298),
      oval('#1e1a18', 240, 232, 251, 243),
      oval('#1e1a18', 284, 232, 295, 243),
      line('#3a2a22', 18, 240, 420, 238, 458),
      line('#3a2a22', 18, 292, 420, 296, 458),
    ],
  },
  street: {
    name: 'Night street',
    subject: 'a narrow city street with glowing shop signs, one person with an umbrella, reflections',
    medium: 'neon',
    paper: '#1b2036',
    strength: 0.45,
    ops: [
      cut('#3d4a78', 200, 0, 312, 0, 296, 250, 216, 250),
      cut('#262a44', 0, 0, 176, 0, 216, 300, 0, 420),
      cut('#2c2743', 512, 0, 336, 0, 296, 300, 512, 420),
      cut('#2b3350', 0, 420, 216, 290, 296, 290, 512, 420, 512, 512, 0, 512),
      box('#ff4f78', 60, 150, 92, 262),
      box('#35d6d0', 122, 196, 144, 268),
      box('#ffb347', 402, 170, 438, 256),
      box('#ff4f78', 352, 214, 370, 268),
      box('#ffd98a', 20, 316, 96, 370),
      box('#8ae6ff', 424, 312, 496, 366),
      line('#a13a62', 20, 84, 420, 96, 492),
      line('#2f8f95', 16, 164, 380, 170, 470),
      line('#b07a3c', 22, 420, 420, 404, 496),
      blob('#c2283a', 206, 328, 226, 292, 258, 282, 292, 294, 310, 328, 258, 320),
      line('#0f1120', 30, 258, 344, 258, 396),
      line('#0f1120', 11, 250, 396, 246, 440),
      line('#0f1120', 11, 266, 396, 272, 440),
    ],
  },
  teapot: {
    name: 'Teapot',
    subject: 'a round blue teapot and a small cup on a yellow table',
    medium: 'clay',
    paper: '#e9b7a4',
    strength: 0.45,
    ops: [
      box('#e8bd45', 0, 336, 512, 512),
      oval('#c79c33', 92, 388, 336, 424),
      line('#2f6fa8', 26, 118, 330, 66, 310, 66, 250, 122, 246),
      line('#2f6fa8', 30, 300, 330, 346, 300, 362, 246),
      oval('#3b82bf', 104, 216, 316, 408),
      oval('#2f6fa8', 156, 204, 264, 234),
      oval('#f2efe6', 196, 176, 226, 206),
      line('#a9d0ea', 14, 150, 266, 164, 248, 186, 240),
      oval('#c79c33', 366, 412, 466, 432),
      cut('#f2efe6', 374, 342, 460, 342, 446, 424, 388, 424),
      oval('#8a5636', 380, 336, 454, 354),
    ],
  },
};

export const FIRST_STARTER = 'lighthouse';
