/**
 * Old-television surface: static, and the bruise a finger leaves on the glass.
 * The noise is one small tile drawn once; CSS moves it. The bruise only runs while it is
 * moving or healing, so an idle screen costs nothing.
 */
export function createCrt(overlay) {
  const tile = document.createElement('canvas');
  tile.width = tile.height = 128;
  const ctx = tile.getContext('2d');
  const img = ctx.createImageData(128, 128);
  for (let i = 0; i < img.data.length; i += 4) {
    img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.random() < 0.5 ? 0 : 255;
    img.data[i + 3] = Math.random() * 255;
  }
  ctx.putImageData(img, 0, 0);
  overlay.querySelector('.crt-noise').style.backgroundImage = `url(${tile.toDataURL()})`;

  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) createPress(overlay.querySelector('.crt-press'));
}

const STEP_MS = 1000 / 60;
const MAX_CELLS = 30000;
const REST_MS = 900; // a mouse that stops moving lets the glass recover

/** Colour for each pressure level: rainbow fringes outside, a dark bruise in the middle. */
function pressColors() {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const p = i / 255;
    const dark = Math.max(0, (p - 0.45) / 0.55) ** 1.3;
    const wave = (shift) => 138 + 78 * Math.cos(2 * Math.PI * (p * 2.6 + shift));
    lut[i * 4] = wave(0.55) * (1 - dark) + 22 * dark;
    lut[i * 4 + 1] = wave(0.2) * (1 - dark) + 26 * dark;
    lut[i * 4 + 2] = wave(0.88) * (1 - dark) + 74 * dark;
    lut[i * 4 + 3] = 255 * Math.min(1, p * 5) * (0.2 + 0.42 * p);
  }
  return lut;
}

/** A coarse grid of pressure: the pointer pushes it in, it spreads a little, then heals. */
function createPress(canvas) {
  const ctx = canvas.getContext('2d');
  const lut = pressColors();
  let cell, w, h, field, next, grain, image;

  function resize() {
    cell = Math.max(5, Math.sqrt((innerWidth * innerHeight) / MAX_CELLS));
    canvas.width = w = Math.ceil(innerWidth / cell);
    canvas.height = h = Math.ceil(innerHeight / cell);
    canvas.style.width = `${w * cell}px`;
    canvas.style.height = `${h * cell}px`;
    field = new Float32Array(w * h);
    next = new Float32Array(w * h);
    image = ctx.createImageData(w, h);
    // Uneven glass, so the rings are never perfect circles
    const [a, b, c] = [0, 0, 0].map(() => Math.random() * 6.28);
    grain = Float32Array.from({ length: w * h }, (_, i) => {
      const x = (i % w) * cell;
      const y = Math.floor(i / w) * cell;
      return 1 + 0.1 * Math.sin(x / 31 + a + Math.sin(y / 43)) + 0.1 * Math.sin(y / 27 + b + Math.sin(x / 37 + c));
    });
  }

  const target = { x: 0, y: 0, force: 0 };
  const finger = { x: 0, y: 0, force: 0 };
  let movedAt = 0;
  let held = false;
  let frame = 0;
  let last = 0;
  let owed = 0;

  function push(x, y, force) {
    const r = (34 + 26 * force) / cell;
    const reach = Math.ceil(r * 2.2);
    const cx = x / cell;
    const cy = y / cell;
    for (let j = Math.max(1, Math.floor(cy - reach)); j <= Math.min(h - 2, cy + reach); j++) {
      for (let i = Math.max(1, Math.floor(cx - reach)); i <= Math.min(w - 2, cx + reach); i++) {
        const k = j * w + i;
        const goal = force * grain[k] * Math.exp(-((i - cx) ** 2 + (j - cy) ** 2) / (r * r));
        if (goal > field[k]) field[k] += (goal - field[k]) * 0.35;
      }
    }
  }

  function step(now) {
    if (!held && now - movedAt > REST_MS) target.force = 0;
    const fromX = finger.x;
    const fromY = finger.y;
    finger.x += (target.x - finger.x) * 0.4;
    finger.y += (target.y - finger.y) * 0.4;
    finger.force += (target.force - finger.force) * 0.14;

    let peak = 0;
    for (let j = 1; j < h - 1; j++) {
      for (let k = j * w + 1; k < j * w + w - 1; k++) {
        const around = (field[k - 1] + field[k + 1] + field[k - w] + field[k + w]) / 4;
        const v = (field[k] * 0.8 + around * 0.2) * 0.955 - 0.0006;
        next[k] = v > 0 ? v : 0;
        if (v > peak) peak = v;
      }
    }
    [field, next] = [next, field];

    if (finger.force > 0.02) {
      const distance = Math.hypot(finger.x - fromX, finger.y - fromY);
      const stamps = Math.min(8, 1 + Math.floor(distance / 14));
      const tremor = held ? 1 + 0.05 * Math.sin(now / 90) + 0.04 * Math.sin(now / 37) : 1;
      const force = (finger.force * tremor) / (1 + distance / 160); // a fast swipe presses less
      for (let i = 1; i <= stamps; i++) {
        push(fromX + ((finger.x - fromX) * i) / stamps, fromY + ((finger.y - fromY) * i) / stamps, force);
      }
    }
    return peak > 0.01 || target.force > 0;
  }

  function draw() {
    const { data } = image;
    for (let k = 0; k < field.length; k++) {
      const c = Math.min(255, (field[k] * 255) | 0) * 4;
      data[k * 4] = lut[c];
      data[k * 4 + 1] = lut[c + 1];
      data[k * 4 + 2] = lut[c + 2];
      data[k * 4 + 3] = lut[c + 3];
    }
    ctx.putImageData(image, 0, 0);
  }

  function tick(now) {
    owed = Math.min(owed + now - last, STEP_MS * 4);
    last = now;
    let alive = true;
    let stepped = false;
    for (; owed >= STEP_MS && alive; owed -= STEP_MS) {
      alive = step(now);
      stepped = true;
    }
    if (!alive) field.fill(0);
    if (stepped) draw();
    frame = alive ? requestAnimationFrame(tick) : 0;
  }

  function wake() {
    if (frame) return;
    // Start where the pointer is, not where it was last time
    Object.assign(finger, { x: target.x, y: target.y, force: 0 });
    last = performance.now();
    owed = STEP_MS;
    frame = requestAnimationFrame(tick);
  }

  function touch(e, force) {
    target.x = e.clientX;
    target.y = e.clientY;
    target.force = force;
    movedAt = performance.now();
    wake();
  }

  const release = () => {
    held = false;
    target.force = 0;
  };

  // A mouse presses lightly wherever it goes and harder on click.
  const mouse = (type, fn) => addEventListener(type, (e) => e.pointerType === 'mouse' && fn(e), { passive: true });
  mouse('pointerdown', (e) => {
    held = true;
    touch(e, 1);
  });
  mouse('pointermove', (e) => touch(e, held ? 1 : 0.5));
  mouse('pointerup', release);
  mouse('pointercancel', release);

  // A finger presses only while it is down. Touch events, because the browser cancels a
  // finger's pointer events as soon as a drag could be a scroll.
  addEventListener('touchstart', (e) => {
    const { clientX: x, clientY: y } = e.touches[0];
    if (!held) Object.assign(finger, { x, y });
    held = true;
    touch(e.touches[0], 1);
  }, { passive: true });
  addEventListener('touchmove', (e) => touch(e.touches[0], 1), { passive: true });
  for (const type of ['touchend', 'touchcancel']) {
    addEventListener(type, (e) => e.touches.length || release(), { passive: true });
  }

  addEventListener('blur', release);
  document.documentElement.addEventListener('pointerleave', (e) => e.pointerType === 'mouse' && release());
  addEventListener('resize', resize);
  resize();
}
