// Animated GIFs for tools (tools/fit-movie.mjs): an encoder and a decoder, for frames of palette indices.
//
// The encoder writes one global palette (up to 256 RGB colors), LZW, a per-frame delay and endless looping. Given a
// transparent index (a palette entry no pixel uses), every frame after the first stores only the box of pixels that
// changed, its unchanged pixels transparent over the frame before, which is left in place (disposal 1): a movie of
// dots moving over a still image drops from 15 MB to 1.3 MB. The decoder reads such files back the way a viewer
// draws them, for tests and checks.

const MAX_CODE = 4096; // GIF's LZW codes are at most 12 bits

/**
 * @param {number} width  px
 * @param {number} height  px
 * @param {number[][]} palette  [r, g, b] 0–255, at most 256
 * @param {{indices: Uint8Array, delay: number}[]} frames  width × height palette indices, row-major; delay in 1/100 s
 * @param {number} [transparent]  a palette index no frame uses, to store only what changed; -1 for whole frames
 * @returns {Uint8Array}  the GIF file
 */
export function encodeGif(width, height, palette, frames, transparent = -1) {
    const out = [];
    const bytes = (...b) => {
        for (const v of b)
            out.push(v);
    };
    const word = v => bytes(v & 255, (v >> 8) & 255);
    const ascii = s => bytes(...[...s].map(c => c.charCodeAt(0)));
    let bits = 1;
    while ((1 << bits) < palette.length)
        bits++;
    ascii('GIF89a');
    word(width);
    word(height);
    bytes(0x80 | ((bits - 1) << 4) | (bits - 1), 0, 0);
    for (let i = 0; i < 1 << bits; i++)
        bytes(...(palette[i] ?? [0, 0, 0]));
    // NETSCAPE2.0: loop forever
    bytes(0x21, 0xff, 11);
    ascii('NETSCAPE2.0');
    bytes(3, 1, 0, 0, 0);
    const minCode = Math.max(2, bits);
    let last = null;
    for (const f of frames) {
        const box = last && transparent >= 0 ? changedBox(last, f.indices, width, height) : [0, 0, width, height];
        const [x0, y0, x1, y1] = box;
        const indices = new Uint8Array((x1 - x0) * (y1 - y0));
        let k = 0;
        for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
                const p = y * width + x;
                indices[k++] = last && transparent >= 0 && f.indices[p] === last[p] ? transparent : f.indices[p];
            }
        }
        last = f.indices;
        // graphic control: disposal 1 (leave in place), the transparent flag, the delay
        bytes(0x21, 0xf9, 4, transparent >= 0 ? (1 << 2) | 1 : 0);
        word(f.delay);
        bytes(Math.max(0, transparent), 0);
        bytes(0x2c);
        word(x0);
        word(y0);
        word(x1 - x0);
        word(y1 - y0);
        bytes(0, minCode);
        const data = lzw(indices, minCode);
        for (let i = 0; i < data.length; i += 255) {
            const chunk = data.slice(i, i + 255);
            bytes(chunk.length, ...chunk);
        }
        bytes(0);
    }
    bytes(0x3b);
    return Uint8Array.from(out);
}

// the box [x0, y0, x1, y1) of the pixels that differ (one pixel when none does: a frame can't be empty)
function changedBox(a, b, width, height) {
    let [x0, y0, x1, y1] = [width, height, 0, 0];
    for (let p = 0; p < a.length; p++) {
        if (a[p] !== b[p]) {
            const x = p % width;
            const y = Math.floor(p / width);
            x0 = Math.min(x0, x);
            y0 = Math.min(y0, y);
            x1 = Math.max(x1, x + 1);
            y1 = Math.max(y1, y + 1);
        }
    }
    return x1 > x0 ? [x0, y0, x1, y1] : [0, 0, 1, 1];
}

// LZW with variable code size, as GIF has it: the code size grows when the next code needs another bit, and a clear
// code starts over when the table is full
function lzw(indices, minCode) {
    const clear = 1 << minCode;
    const eoi = clear + 1;
    const out = [];
    let acc = 0;
    let nbits = 0;
    let codeSize = minCode + 1;
    const emit = code => {
        acc |= code << nbits;
        nbits += codeSize;
        while (nbits >= 8) {
            out.push(acc & 255);
            acc >>>= 8;
            nbits -= 8;
        }
    };
    let dict = new Map();
    let next = eoi + 1;
    emit(clear);
    let prefix = indices[0];
    for (let i = 1; i < indices.length; i++) {
        const k = indices[i];
        const key = prefix * MAX_CODE + k;
        if (dict.has(key)) {
            prefix = dict.get(key);
            continue;
        }
        emit(prefix);
        if (next < MAX_CODE) {
            dict.set(key, next++);
            if (next > 1 << codeSize && codeSize < 12)
                codeSize++;
        }
        else {
            emit(clear);
            dict = new Map();
            next = eoi + 1;
            codeSize = minCode + 1;
        }
        prefix = k;
    }
    emit(prefix);
    emit(eoi);
    if (nbits > 0)
        out.push(acc & 255);
    return out;
}

/**
 * Decode a GIF as a viewer draws it: each frame's box over the frame before, transparent pixels left as they were.
 * Only what encodeGif writes is handled: a global palette, no local palettes, no interlacing, disposal 0 or 1.
 *
 * @param {Uint8Array} file
 * @returns {{width: number, height: number, palette: number[][], frames: {indices: Uint8Array, delay: number}[]}}
 *   each frame whole, width × height palette indices; delay in 1/100 s
 */
export function decodeGif(file) {
    const b = file;
    const width = b[6] | b[7] << 8;
    const height = b[8] | b[9] << 8;
    const size = 2 << (b[10] & 7);
    const palette = [];
    for (let k = 0; k < size; k++)
        palette.push([b[13 + 3 * k], b[14 + 3 * k], b[15 + 3 * k]]);
    let i = 13 + 3 * size;
    const canvas = new Uint8Array(width * height);
    const frames = [];
    let transparent = -1;
    let delay = 0;
    while (b[i] !== 0x3b) {
        if (b[i] === 0x21) {
            if (b[i + 1] === 0xf9) {
                transparent = b[i + 3] & 1 ? b[i + 6] : -1;
                delay = b[i + 4] | b[i + 5] << 8;
            }
            i += 2;
            while (b[i])
                i += b[i] + 1;
            i++;
            continue;
        }
        const left = b[i + 1] | b[i + 2] << 8;
        const top = b[i + 3] | b[i + 4] << 8;
        const w = b[i + 5] | b[i + 6] << 8;
        const h = b[i + 7] | b[i + 8] << 8;
        i += 10;
        const minCode = b[i++];
        const data = [];
        while (b[i]) {
            for (let k = 1; k <= b[i]; k++)
                data.push(b[i + k]);
            i += b[i] + 1;
        }
        i++;
        const px = unlzw(data, minCode);
        if (px.length !== w * h)
            throw new Error(`GIF frame ${frames.length}: ${px.length} pixels, expected ${w * h}`);
        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
                const v = px[y * w + x];
                if (v !== transparent)
                    canvas[(top + y) * width + left + x] = v;
            }
        }
        frames.push({ indices: Uint8Array.from(canvas), delay });
    }
    return { width, height, palette, frames };
}

function unlzw(data, minCode) {
    const clear = 1 << minCode;
    const eoi = clear + 1;
    const px = [];
    let dict;
    let codeSize;
    let prev;
    const reset = () => {
        dict = [];
        for (let k = 0; k < clear; k++)
            dict[k] = [k];
        dict[clear] = null;
        dict[eoi] = null;
        codeSize = minCode + 1;
        prev = null;
    };
    reset();
    for (let pos = 0; pos + codeSize <= 8 * data.length;) {
        let code = 0;
        for (let k = 0; k < codeSize; k++, pos++)
            code |= ((data[pos >> 3] >> (pos & 7)) & 1) << k;
        if (code === clear) {
            reset();
            continue;
        }
        if (code === eoi)
            break;
        const entry = dict[code] ?? [...prev, prev[0]];
        for (const v of entry)
            px.push(v);
        if (prev)
            dict.push([...prev, entry[0]]);
        prev = entry;
        if (dict.length === 1 << codeSize && codeSize < 12)
            codeSize++;
    }
    return px;
}
