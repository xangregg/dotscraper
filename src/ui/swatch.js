// A family's swatch in the list: one of its dots drawn by the app's own model (core/render.js) on the image's
// background, at the family's radius, alpha, blur and outline, so the list shows what the fit looks for rather than a
// flat color. A dot much smaller or larger than a list row is drawn at a clamped radius, its blur scaled with it (an
// outline is a share of the radius already); the tooltip gives the measured values.

import { renderDots, solidImage } from '../core/render.js';

const SWATCH_SIZE = 22; // CSS px, the swatch's side (styles.css .family-list .swatch)
const MIN_RADIUS = 3; // CSS px, the smallest dot drawn
const MAX_RADIUS = 8; // CSS px, the largest: room for its blur inside SWATCH_SIZE
const MAX_BLUR = 1; // CSS px, sd
const UNKNOWN_RADIUS = 5; // CSS px, a family whose radius isn't known
const HATCH_PERIOD = 4; // CSS px, the stripes of a fill whose color varies by dot
const HATCH_INK = 0.5; // share of the period in ink
// 0–255: light, so a gray ring over a hatched fill still shows (pathogen-trade-time-scatter's, 155, was lost in 128
// stripes at the fills' α 0.74)
const HATCH_COLOR = [190, 190, 190];

/**
 * Draw one dot of a family into a canvas sized for the list.
 *
 * Fills: 'own' is the style's color (and its level table, so a translucent dot shows its measured one-dot color);
 * colors, as seen, are drawn opaque in equal sectors, clockwise from the top (outlined dots or a palette of a few fill
 * colors); 'hatch'
 * is gray stripes, for colors that vary by dot (no single color is honest); 'none' leaves the fill out (hollow rings).
 * A family fitted by its rings (style.layered without style.outline: outline.js) is a fill at its fill alpha with the
 * ring, between style.ring.inner × radius and the radius, drawn over it in ring.color at ring.alpha; other outlines
 * are the style's own (render(), main.js renderModel).
 *
 * @param {HTMLCanvasElement} canvas
 * @param {object} spec
 * @param {number[]} spec.background  0–255, the image's
 * @param {import('../core/render.js').DotStyle & {layered?: {fillAlpha: number}}} spec.style  in image px; its radius
 *   null or 0 when unknown
 * @param {'own'|'hatch'|'none'|number[][]} spec.fill  0–255 for colors
 * @param {{color: number[], alpha: number}|null} spec.ring  0–255 and 0–1, the ring of a family fitted by its rings,
 *   or null
 * @param {function(object, {x: number, y: number}[], object): {data: Float32Array}} spec.render  renders dots with a
 *   style over an RgbImage (main.js renderModel)
 * @returns {number}  the radius drawn, CSS px
 */
export function drawSwatch(canvas, { background, style, fill, ring, render }) {
    const dpr = Math.max(1, Math.round(globalThis.devicePixelRatio || 1));
    const size = SWATCH_SIZE * dpr;
    canvas.width = size;
    canvas.height = size;
    const known = style.radius > 0;
    const drawn = known ? Math.min(MAX_RADIUS, Math.max(MIN_RADIUS, style.radius)) : UNKNOWN_RADIUS;
    const scale = known ? drawn / style.radius : 1;
    const st = { ...style, radius: drawn * dpr, blur: Math.min(MAX_BLUR, (style.blur ?? 0) * scale) * dpr };
    const center = [{ x: size / 2, y: size / 2 }];
    const bg = solidImage(size, size, background);
    // Fill colors listed are as seen, read from the dots' pixels (outline.js fillFamilies, colormap.js
    // paletteColors): drawn at the family's alpha they would be lightened twice, so they are drawn opaque
    const seen = Array.isArray(fill);
    // one rendering with the given fill color ('own', a color, or null for none)
    const one = color => {
        if (ring) {
            const filled = color ? renderDots(bg, center, { color, alpha: seen ? 1 : st.layered.fillAlpha, radius: st.radius }) : bg;
            return renderDots(filled, center, { color: ring.color, alpha: 0, radius: st.radius, ring: { ...st.ring, alpha: ring.alpha }, blur: st.blur });
        }
        if (!color)
            return bg;
        return render(bg, center, color === 'own' ? st : { ...st, color, alpha: seen ? 1 : st.alpha, levels: undefined });
    };
    const options = fill === 'own' ? ['own'] : fill === 'none' ? [null] : fill === 'hatch' ? [HATCH_COLOR, null] : fill;
    const images = options.map(one);
    // which rendering each pixel takes
    const pick = (x, y) => {
        if (fill === 'hatch')
            return ((x - y) / dpr % HATCH_PERIOD + HATCH_PERIOD) % HATCH_PERIOD < HATCH_INK * HATCH_PERIOD ? 0 : 1;
        if (images.length === 1)
            return 0;
        const turn = (Math.atan2(x + 0.5 - size / 2, size / 2 - y - 0.5) / (2 * Math.PI) + 1) % 1;
        return Math.min(images.length - 1, Math.floor(turn * images.length));
    };
    const out = new ImageData(size, size);
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const p = y * size + x;
            const src = images[pick(x, y)].data;
            for (let ch = 0; ch < 3; ch++)
                out.data[4 * p + ch] = Math.round(src[3 * p + ch]);
            out.data[4 * p + 3] = 255;
        }
    }
    canvas.getContext('2d').putImageData(out, 0, 0);
    return drawn;
}
