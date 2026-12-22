// Przewodnik krok po kroku po decyzji sieci: przyciemnienie ekranu z wycięciami
// (maska SVG wokół podświetlonych elementów), okno opisu i nawigacja.
// Treść kroków: tour_content.js. Plansza, oceny i scena ustawiane są przez hooks.applyStep.

import { STEPS } from './tour_content.js';

const TARGETS = { board: 'board-wrap', viz: 'viz-wrap', bars: 'bars', caption: 'caption', topbar: 'topbar' };
const PAD = 8;
const MAX_HOLES = 3;
const SVGNS = 'http://www.w3.org/2000/svg';

export class Tour {
  constructor(hooks) {
    this.hooks = hooks;
    this.active = false;
    this.i = 0;
    this.steps = [];
    this.build();
    window.addEventListener('resize', () => { if (this.active) this.layout(); });
  }

  build() {
    const root = document.createElement('div');
    root.id = 'tour';
    root.className = 'hidden';
    const svg = document.createElementNS(SVGNS, 'svg');
    svg.id = 'tour-mask';
    svg.innerHTML = `<defs><mask id="tour-holes"><rect x="0" y="0" width="100%" height="100%" fill="white"/>${
      '<rect class="hole" fill="black" rx="12"/>'.repeat(MAX_HOLES)}</mask></defs>
      <rect x="0" y="0" width="100%" height="100%" fill="rgba(3,6,12,0.76)" mask="url(#tour-holes)"/>${
      '<rect class="ring" fill="none" rx="12"/>'.repeat(MAX_HOLES)}`;
    root.appendChild(svg);
    const card = document.createElement('div');
    card.id = 'tour-card';
    card.innerHTML = `<div class="tour-head"><span class="tour-count"></span><span class="tour-label">Jak sieć podjęła decyzję</span></div>
      <h2></h2><p class="what"></p><p class="why"></p><div class="extra"></div>
      <div class="tour-nav"><button class="prev">← Wstecz</button><div class="dots"></div>
      <button class="next">Dalej →</button><button class="close" title="Esc">✕</button></div>`;
    card.querySelector('.prev').addEventListener('click', () => this.prev());
    card.querySelector('.next').addEventListener('click', () => this.next());
    card.querySelector('.close').addEventListener('click', () => this.close());
    root.appendChild(card);
    document.body.appendChild(root);
    this.root = root;
    this.card = card;
    this.holes = [...svg.querySelectorAll('rect.hole')];
    this.rings = [...svg.querySelectorAll('rect.ring')];
  }

  start(data) {
    this.data = data;
    this.steps = STEPS.filter((s) => !(s.skip && s.skip(data)));
    this.i = 0;
    this.active = true;
    this.root.classList.remove('hidden');
    this.render(true);
  }

  next() {
    if (this.i < this.steps.length - 1) { this.i++; this.render(); } else this.close();
  }

  prev() {
    if (this.i > 0) { this.i--; this.render(); }
  }

  close() {
    if (!this.active) return;
    this.active = false;
    this.root.classList.add('hidden');
    this.hooks.onClose();
  }

  render(first = false) {
    const step = this.steps[this.i];
    const d = this.data;
    this.hooks.applyStep(step);
    this.card.classList.add('fading');
    const fill = () => {
      this.card.querySelector('.tour-count').textContent = `${this.i + 1} / ${this.steps.length}`;
      this.card.querySelector('h2').textContent = step.title;
      this.card.querySelector('.what').innerHTML = `<b>Co się dzieje.</b> ${step.what(d)}`;
      this.card.querySelector('.why').innerHTML = `<b>Dlaczego tak.</b> ${step.why(d)}`;
      this.card.querySelector('.extra').innerHTML = step.extra ? step.extra(d) : '';
      this.card.querySelector('.dots').innerHTML = this.steps
        .map((_, k) => `<span class="${k === this.i ? 'on' : k < this.i ? 'done' : ''}"></span>`).join('');
      this.card.querySelector('.prev').disabled = this.i === 0;
      this.card.querySelector('.next').textContent = this.i === this.steps.length - 1 ? 'Koniec ✓' : 'Dalej →';
      this.layout();
      this.card.classList.remove('fading');
    };
    if (first) fill();
    else setTimeout(fill, 150);
  }

  targetRects(step) {
    return step.targets.map((t) => document.getElementById(TARGETS[t]))
      .filter(Boolean).map((el) => el.getBoundingClientRect())
      .map((r) => {
        // ramka z marginesem, przycięta do okna (z odstępem, żeby obrys nie wychodził za krawędź)
        const x1 = Math.max(3, r.left - PAD);
        const y1 = Math.max(3, r.top - PAD);
        const x2 = Math.min(window.innerWidth - 3, r.right + PAD);
        const y2 = Math.min(window.innerHeight - 3, r.bottom + PAD);
        return { x: x1, y: y1, w: Math.max(0, x2 - x1), h: Math.max(0, y2 - y1) };
      });
  }

  layout() {
    const step = this.steps[this.i];
    const rects = this.targetRects(step);
    this.holes.forEach((h, k) => {
      const r = rects[k] || { x: window.innerWidth / 2, y: window.innerHeight / 2, w: 0, h: 0 };
      for (const el of [h, this.rings[k]]) {
        el.setAttribute('x', r.x); el.setAttribute('y', r.y);
        el.setAttribute('width', r.w); el.setAttribute('height', r.h);
        el.style.x = `${r.x}px`; el.style.y = `${r.y}px`;
        el.style.width = `${r.w}px`; el.style.height = `${r.h}px`;
      }
      this.rings[k].style.opacity = rects[k] ? '1' : '0';
    });
    this.placeCard(rects);
  }

  placeCard(rects) {
    const W = window.innerWidth;
    const H = window.innerHeight;
    const m = 24;
    const overlap = (x, y, cw, ch) => rects.reduce((a, r) => a + Math.max(0, Math.min(x + cw, r.x + r.w) - Math.max(x, r.x))
      * Math.max(0, Math.min(y + ch, r.y + r.h) - Math.max(y, r.y)), 0);
    const hits = (x, y, cw, ch) => overlap(x, y, cw, ch) > 0;
    let pos = null;
    let best = null;
    // próbujemy zwykłej szerokości, a gdy okno się nie mieści, szerszego (niższego) okna
    for (const width of [560, Math.min(960, W - 2 * m)]) {
      this.card.style.width = `${width}px`;
      const cw = this.card.offsetWidth;
      const ch = this.card.offsetHeight;
      if (!rects.length) { pos = [(W - cw) / 2, (H - ch) / 2]; break; }
      const u = rects.reduce((a, r) => ({ x1: Math.min(a.x1, r.x), y1: Math.min(a.y1, r.y),
        x2: Math.max(a.x2, r.x + r.w), y2: Math.max(a.y2, r.y + r.h) }), { x1: Infinity, y1: Infinity, x2: -Infinity, y2: -Infinity });
      const cy = Math.max(80, Math.min(H - ch - 16, (u.y1 + u.y2) / 2 - ch / 2));
      const cands = [[u.x2 + m, cy], [u.x1 - m - cw, cy], [W - cw - m, 80], [W - cw - m, H - ch - 110],
        [m, H - ch - 110], [m, 80], [W - cw - m, H - ch - 16], [m, H - ch - 16], [(W - cw) / 2, H - ch - 16]];
      const inside = cands.filter(([x, y]) => x >= 0 && y >= 0 && x + cw <= W && y + ch <= H);
      pos = inside.find(([x, y]) => !hits(x, y, cw, ch));
      if (pos) break;
      for (const [x, y] of inside) {
        const o = overlap(x, y, cw, ch);
        if (!best || o < best.o) best = { o, x, y, width };
      }
    }
    if (!pos) {
      this.card.style.width = `${best ? best.width : 560}px`;
      pos = best ? [best.x, best.y] : [W - this.card.offsetWidth - m, H - this.card.offsetHeight - 16];
    }
    this.card.style.left = `${Math.round(pos[0])}px`;
    this.card.style.top = `${Math.round(pos[1])}px`;
  }
}
