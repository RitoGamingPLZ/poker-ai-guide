/**
 * Old-television surface: static, and the bruise that spreads when you press the glass.
 * The noise is one small tile drawn once; CSS moves it. Nothing runs per frame when idle.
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

  const press = overlay.querySelector('.crt-press');
  let frame = 0;
  let x = 0;
  let y = 0;
  const move = (e) => {
    x = e.clientX;
    y = e.clientY;
    frame ||= requestAnimationFrame(() => {
      frame = 0;
      press.style.translate = `${x}px ${y}px`;
    });
  };
  const release = () => press.classList.remove('is-down');

  addEventListener('pointerdown', (e) => {
    move(e);
    press.classList.add('is-down');
  }, { passive: true });
  addEventListener('pointermove', move, { passive: true });
  for (const type of ['pointerup', 'pointercancel', 'blur']) addEventListener(type, release);
}
