import RECORDINGS from './recordings.js';

const NAMES = {
  oil: 'Oil', woodblock: 'Woodblock', anime: 'Anime film', watercolour: 'Watercolour',
  clay: 'Clay', pencil: 'Pencil', photo: 'Photograph', neon: 'Neon night',
};
const ICONS = { play: '<path d="M4 2l12 7-12 7z"/>', pause: '<path d="M3 2h4v14H3zM11 2h4v14h-4z"/>' };
const $ = (id) => document.getElementById(id);
const bench = document.querySelector('.bench');
const sheets = [$('mine'), $('render')];
const kinds = [...document.querySelectorAll('[data-kind]')].filter((b) => b.matches('button'));

// Each file holds the input on the left and the painting on the right, so the two cannot drift apart.
const cache = new Map();
const load = (kind, medium) => {
  const key = `${kind}-${medium}`;
  if (!cache.has(key)) {
    const video = Object.assign(document.createElement('video'), { muted: true, loop: true, playsInline: true, preload: 'auto', src: `media/${key}.mp4` });
    for (const event of ['loadeddata', 'seeked']) video.addEventListener(event, () => video === current && paint());
    for (const event of ['play', 'pause']) video.addEventListener(event, () => video === current && button());
    cache.set(key, video);
  }
  return cache.get(key);
};

let kind = 'launch';
let medium = 'oil';
let current;
let wanted = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let onScreen = true;

const button = () => {
  $('play').innerHTML = `<svg viewBox="0 0 18 18" aria-hidden="true">${wanted ? ICONS.pause : ICONS.play}</svg>`;
  $('play').setAttribute('aria-label', wanted ? 'Pause' : 'Play');
};
const run = () => {
  if (wanted && onScreen) current.play().catch(() => { if (current.paused) { wanted = false; button(); } });
  else current.pause();
};

function paint() {
  if (current.readyState < 2) return;
  const { width, height, media } = RECORDINGS[kind];
  sheets.forEach((sheet, i) => sheet.getContext('2d').drawImage(current, i * width, 0, width, height, 0, 0, width, height));
  const now = current.currentTime;
  const { at, ms } = media[medium];
  const last = Math.max(0, at.findLastIndex((t) => t <= now));
  const from = Math.max(0, last - 9);
  const rate = last > from ? (last - from) / (at[last] - at[from]) : 0;
  $('rate').textContent = rate ? `${rate.toFixed(1)} pictures a second` : '';
  $('trip').textContent = `${ms[last]} ms`;
  if (document.activeElement !== $('seek') || !current.paused) $('seek').value = (now / current.duration) * 1000;
  $('clock').textContent = `${now.toFixed(1)} / ${current.duration.toFixed(1)} s`;
}

/** Shows another recording. A new medium keeps its place in the clip. */
function show(nextKind, nextMedium) {
  const time = current && nextKind === kind ? current.currentTime : 0;
  const before = current;
  if (nextKind !== kind || !before) {
    kind = nextKind;
    const { width, height, media, prompt } = RECORDINGS[kind];
    bench.dataset.kind = kind;
    for (const sheet of sheets) Object.assign(sheet, { width, height });
    $('mine-title').textContent = kind === 'launch' ? 'Your clip' : 'Your drawing';
    $('credit').hidden = kind !== 'launch';
    $('prompt').textContent = prompt;
    const names = Object.keys(media);
    $('media').style.setProperty('--n', names.length);
    $('media').replaceChildren(...names.map((name) => {
      const b = Object.assign(document.createElement('button'), { type: 'button', innerHTML: `<img src="media/${kind}-${name}.webp" alt=""><span>${NAMES[name]}</span>` });
      b.dataset.medium = name;
      b.addEventListener('pointerenter', () => load(kind, name));
      b.addEventListener('click', () => show(kind, name));
      return b;
    }));
    for (const b of kinds) b.setAttribute('aria-pressed', b.dataset.kind === kind);
  }
  medium = nextMedium;
  for (const b of $('media').children) b.setAttribute('aria-pressed', b.dataset.medium === medium);
  const next = load(kind, medium);
  if (next === before) return;
  before?.pause();
  current = next;
  const start = () => { if (current !== next) return; next.currentTime = time; paint(); run(); };
  if (next.readyState >= 1) start();
  else next.addEventListener('loadedmetadata', start, { once: true });
  button();
}

for (const b of kinds) b.addEventListener('click', () => b.dataset.kind !== kind && show(b.dataset.kind, medium in RECORDINGS[b.dataset.kind].media ? medium : 'oil'));
$('play').addEventListener('click', () => { wanted = !wanted; button(); run(); });
$('seek').addEventListener('input', (e) => { if (current.duration) current.currentTime = Math.min(current.duration - 0.05, (e.target.value / 1000) * current.duration); });
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('commands').textContent); $('copy').textContent = 'Copied'; }
  catch { getSelection().selectAllChildren($('commands')); $('copy').textContent = 'Selected'; }
  setTimeout(() => ($('copy').textContent = 'Copy'), 1600);
});
new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; run(); }).observe(document.querySelector('.sheets'));

show('launch', 'oil');
const frame = () => { if (!current.paused) paint(); requestAnimationFrame(frame); };
requestAnimationFrame(frame);
