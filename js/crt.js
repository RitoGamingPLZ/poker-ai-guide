/**
 * Old-television static: one small noise tile drawn once; CSS moves it.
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
}
