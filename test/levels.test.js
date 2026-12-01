import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { alongLine, colorLine, projectOnLine, fitGeometric, familyCandidates } from '../src/core/levels.js';
import { scanOf } from '../src/core/scan.js';
import { solidImage, createDotModel, toRgba, pixelCoverage } from '../src/core/render.js';
import { createRng } from '../src/core/rng.js';
import { readImage } from '../tools/png.mjs';
import { readTruthCsv, truthPixelsByTicks, laneCentersFromDots } from '../tools/truth-csv.mjs';
import { laneRow } from '../tools/bench.mjs';
import { detectAxes } from '../src/core/axes.js';
import { estimateFamilies } from '../src/core/families.js';
import { extractAll } from '../src/core/extract.js';

const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b} (±${tol})`);

test('fitGeometric recovers α and c from exact levels, and flags a single level as underdetermined', () => {
    const B = [255, 250, 245];
    const c = [40, 120, 200];
    const levels = Array.from({ length: 5 }, (_, n) => c.map((v, ch) => v + (B[ch] - v) * 0.7 ** n));
    const fit = fitGeometric(levels);
    near(fit.alpha, 0.3, 1e-6, 'α');
    for (let ch = 0; ch < 3; ch++)
        near(fit.c[ch], c[ch], 1e-3, 'c');
    assert.ok(fitGeometric(levels.slice(0, 2)).underdetermined);
});

test('fitGeometric with a missing level: counts 1, 2 and 4 fit exactly; read as 1, 2, 3 they do not', () => {
    const B = [255, 255, 255];
    const c = [239, 49, 70];
    const at = n => c.map((v, ch) => v + (B[ch] - v) * 0.5 ** n);
    const colors = [B, at(1), at(2), at(4)];
    const fit = fitGeometric(colors, [0, 1, 2, 4]);
    near(fit.alpha, 0.5, 1e-6, 'α');
    for (let ch = 0; ch < 3; ch++)
        near(fit.c[ch], c[ch], 1e-3, 'c');
    assert.ok(fitGeometric(colors).rms > 1, 'consecutive counts should not fit');
});

test('alongLine: a color 30% of the way from one to another, 5 units off the line', () => {
    const w = [60, -20, 30];
    const perp = [1, 3, 0]; // w · perp = 0
    const k = 5 / Math.hypot(...perp);
    const { m, off } = alongLine(w.map((x, ch) => 0.3 * x + k * perp[ch]), w);
    near(m, 0.3, 1e-12, 'm');
    near(off, 5, 1e-12, 'off');
});

test('colorLine and projectOnLine: distance along the line from B toward a color, and off it', () => {
    const B = [255, 255, 255];
    const line = colorLine(B, [55, 155, 255]);
    near(Math.hypot(...line.u), 1, 1e-12, '|u|');
    // B itself, the seed, a color halfway, and one 6 units off the line at the seed (0, 0, 6 is across u)
    const colors = [B, [55, 155, 255], [155, 205, 255], [55, 155, 249]];
    const image = { width: 4, height: 1, data: Uint8ClampedArray.from(colors.flatMap(c => [...c, 255])) };
    const { t, perp } = projectOnLine(image, line);
    const length = Math.hypot(200, 100, 0);
    near(t[0], 0, 1e-4, 't at B');
    near(t[1], length, 1e-3, 't at the seed');
    near(t[2], length / 2, 1e-3, 't halfway');
    near(perp[1], 0, 1e-3, 'perp at the seed');
    near(perp[3], 6, 1e-3, 'perp off the line');
});

// 60 gray dots of radius 3 on a white page, apart, and `pairs` more 2.5 px from as many of them: their lenses hold no
// flat pixel. Opaque gray 178 (#666 at α 0.5 over white) or #666 at α 0.5; `lines`, 2 px lines of 140 (level 2's
// color) across the plot, over the dots
function smallDots({ alpha, pairs = 0, lines = false }) {
    const W = 400;
    const H = 300;
    const rng = createRng(1);
    const dots = [];
    while (dots.length < 60) {
        const d = { x: 20 + 360 * rng.uniform(), y: 20 + 260 * rng.uniform() };
        if (dots.every(e => Math.hypot(e.x - d.x, e.y - d.y) > 14))
            dots.push(d);
    }
    for (const d of dots.slice(0, pairs)) {
        const a = 2 * Math.PI * rng.uniform();
        dots.push({ x: d.x + 2.5 * Math.cos(a), y: d.y + 2.5 * Math.sin(a) });
    }
    const model = createDotModel(solidImage(W, H, [255, 255, 255]), { color: alpha < 1 ? [102, 102, 102] : [178, 178, 178], alpha, radius: 3 });
    model.addAll(dots);
    const image = toRgba(model.image);
    for (const y0 of lines ? [100, 200] : []) {
        for (let y = y0; y < y0 + 2; y++) {
            for (let x = 10; x < W - 10; x++)
                image.data.set([140, 140, 140, 255], 4 * (y * W + x));
        }
    }
    return image;
}

test('regression: a level 2 seen only in nearly flat pixels, the lenses of small translucent dots (bench-d3 smooth)', () => {
    // before: no lens of dots this small holds a flat 3×3, so the line had one level and the dots read as opaque,
    // each pair as one dot (bench-d3 smooth: level 2 at 1 flat pixel, 10 nearly flat)
    const scan = scanOf(smallDots({ alpha: 0.5, pairs: 6 }));
    const [c] = familyCandidates(scan);
    assert.ok(c.translucent, 'translucent');
    assert.equal(c.levels.length, 2);
    assert.deepEqual(c.levels[1].color.map(Math.round), [140, 140, 140]);
    assert.ok(c.levels[1].count >= 6, `level 2: ${c.levels[1].count} px`);
    near(c.fit.alpha, 0.5, 0.03, 'α');
    // and with flat pixels alone, the one level
    const [flatOnly] = familyCandidates({ ...scan, nearlyFlat: null });
    assert.equal(flatOnly.translucent, false);
});

test('findLevels: a 2 px line in a darker gray across opaque gray dots is no level 2', () => {
    // nearly flat all along, 1520 px of 140 on the line from the page to the dots' 178: α 0.5 without the test of
    // the pieces' length (NEARLY_FLAT_MAX_EXTENT)
    const [c] = familyCandidates(scanOf(smallDots({ alpha: 1, lines: true })));
    assert.equal(c.translucent, false);
    assert.equal(c.levels.length, 1);
});

// courtship's orange as drawn, overlap counts 0–6: no one α in sRGB gives them (red stays at 255 for two levels, then
// falls; a color outside sRGB, composited, then converted)
const ORANGE = [[255, 255, 255], [255, 197, 154], [255, 158, 91], [249, 132, 58], [244, 118, 39], [242, 110, 29], [240, 105, 22]];

// 30 single dots of radius 12 and 30 clusters of 2–5 within 10 px, colored by their overlap count through `levels`
// (between counts by coverage)
function stackedDots(levels) {
    const W = 400;
    const H = 300;
    const R = 12; // px
    const rng = createRng(3);
    const dots = [];
    for (let k = 0; k < 60; k++) {
        const cx = 25 + 350 * rng.uniform();
        const cy = 25 + 250 * rng.uniform();
        const n = k < 30 ? 1 : 2 + (k % 4);
        for (let i = 0; i < n; i++)
            dots.push({ x: cx + 10 * (rng.uniform() - 0.5), y: cy + 10 * (rng.uniform() - 0.5) });
    }
    const top = levels.length - 1;
    const data = new Uint8ClampedArray(4 * W * H);
    for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
            let n = 0;
            for (const d of dots)
                n += pixelCoverage(d.x, d.y, R, x, y);
            const lo = Math.min(top, Math.floor(n));
            const f = lo === top ? 0 : n - lo;
            const color = levels[lo].map((v, ch) => Math.round(v + (levels[Math.min(top, lo + 1)][ch] - v) * f));
            data.set([...color, 255], 4 * (y * W + x));
        }
    }
    return { width: W, height: H, data };
}

test('levels of a color clipped to sRGB: consecutive, not one skipped, and the deeper ones followed off the line', () => {
    // before: no fit inside the cube took levels 1 and 2 as consecutive (blue's c −22), so level 2 was read as 3 with
    // an inferred level 2 of no flat pixels (α 0.56, c 255, 150, 75), and stacks of 3–5 lay off the line, unmeasured
    const [c] = familyCandidates(scanOf(stackedDots(ORANGE)));
    assert.ok(c.translucent, 'translucent');
    assert.ok(c.fit.clipped, 'c clipped to the cube');
    assert.ok(c.levels.every(L => !L.inferred), 'no inferred level');
    assert.ok(c.levels.length >= 5, `${c.levels.length} levels`);
    for (let n = 1; n <= 5; n++)
        assert.ok(Math.hypot(...c.levels[n - 1].color.map((v, ch) => v - ORANGE[n][ch])) <= 2, `level ${n}: ${c.levels[n - 1].color.map(Math.round)}`);
    assert.ok(c.levels.slice(2).every(L => L.followed), 'levels 3 on followed');
    near(c.fit.alpha, 0.4, 0.02, 'α');
});

test('fitGeometric in the cube: c clamped per channel', () => {
    const fit = fitGeometric([[255, 255, 255], ...ORANGE.slice(1, 3)], undefined, true);
    assert.ok(fit.c.every(v => v >= 0 && v <= 255), `c ${fit.c}`);
    assert.ok(fit.rms < 2, `rms ${fit.rms}`);
    assert.ok(fitGeometric([[255, 255, 255], ...ORANGE.slice(1, 3)]).c[2] < -10, 'unclamped c outside the cube');
});

const R2 = new URL('../bench-r2/', import.meta.url).pathname;

test('regression: bench-r2 gg-alpha-groups, a level too rare to show isn\'t followed by the one after it', { skip: !existsSync(`${R2}gg-alpha-groups.png`) && 'bench-r2 absent' }, () => {
    // before: blue's level 3 has too few flat pixels, and its level 4 (89, 140, 254, 20 px) was followed as level 3
    const { estimates } = estimateFamilies(readImage(`${R2}gg-alpha-groups.png`));
    for (const e of estimates)
        assert.equal(e.familyMeasure.levels.length, 2, `${e.style.color.map(Math.round)}: ${e.familyMeasure.levels.length} levels`);
});

const NATURE = new URL('../bench-nature/', import.meta.url).pathname;
const COURTSHIP = 'courtship-10.1038-s41586-026-11209-9';

test('regression: courtship, orange dots clipped to sRGB are counted as drawn', { skip: !existsSync(`${NATURE}${COURTSHIP}.png`) && 'bench-nature courtship absent' }, () => {
    // before: orange's level 2 read as level 3, so each overlap took 2–3 coincident dots (168 found for 145, P 0.902)
    const image = readImage(`${NATURE}${COURTSHIP}.png`);
    const px = truthPixelsByTicks(readTruthCsv(`${NATURE}${COURTSHIP}.csv`), detectAxes(image));
    const results = extractAll(image);
    const lanes = laneCentersFromDots(results.flatMap(r => r.fit.dots.map(d => d.x)), 8);
    const r = laneRow('courtship', px.dots, lanes, results, 0);
    assert.ok(r.precision >= 0.98 && r.recall >= 0.94, `P ${r.precision} R ${r.recall} (${r.found} found)`);
});
