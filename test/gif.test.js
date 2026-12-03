import { test } from 'node:test';
import assert from 'node:assert/strict';
import { encodeGif, decodeGif } from '../tools/gif.mjs';
import { createRng } from '../src/core/rng.js';

const W = 151; // px, odd so rows don't align with bytes; 13 439 noisy pixels pass 4096 codes
const H = 89; // px

// frames of a still noisy background with a square moving over it: the frames after the first are stored as the box
// that changed, its unchanged pixels transparent
function movingSquare(colors) {
    const rng = createRng(5);
    const background = Uint8Array.from({ length: W * H }, () => Math.floor(rng.uniform() * (colors - 1)));
    return Array.from({ length: 6 }, (_, k) => {
        const indices = Uint8Array.from(background);
        for (let y = 5; y < 12; y++) {
            for (let x = 3 + 4 * k; x < 10 + 4 * k; x++)
                indices[y * W + x] = colors - 2;
        }
        return { indices, delay: 5 + k };
    });
}

test('GIF round trip: whole frames', () => {
    const palette = Array.from({ length: 16 }, (_, i) => [i * 16, 255 - i * 16, i * 7]);
    const frames = movingSquare(16);
    const back = decodeGif(encodeGif(W, H, palette, frames));
    assert.equal(back.width, W);
    assert.equal(back.height, H);
    assert.deepEqual(back.palette.slice(0, 16), palette);
    assert.equal(back.frames.length, frames.length);
    back.frames.forEach((f, k) => {
        assert.ok(f.indices.every((v, p) => v === frames[k].indices[p]), `frame ${k} differs`);
        assert.equal(f.delay, frames[k].delay);
    });
});

test('GIF round trip: changed boxes over a transparent index, random enough to fill the 12-bit code table', () => {
    const palette = Array.from({ length: 256 }, (_, i) => [i, i, 255 - i]);
    const frames = movingSquare(256);
    const file = encodeGif(W, H, palette, frames, 255);
    const whole = encodeGif(W, H, palette, frames);
    assert.ok(file.length < whole.length, `${file.length} bytes, whole frames ${whole.length}`);
    const back = decodeGif(file);
    back.frames.forEach((f, k) => assert.ok(f.indices.every((v, p) => v === frames[k].indices[p]), `frame ${k} differs`));
});
