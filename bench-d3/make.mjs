// Draws bench-d3's figures (make.html and make.js, d3 on a canvas in headless Chrome through tools/check-page.mjs)
// and writes each one's PNG and CSV here. Then checks the truth: each CSV placed in its PNG through the ticks Dot
// Scraper detects (tools/truth-csv.mjs truthPixelsByTicks, as the benchmark places it) against the dots' exact
// positions as drawn, so that a misplaced truth isn't scored as the detector's failure. And on linear scales (lanes
// too), the truth placed through the header's plot area alone (truthPixels), which checks the header without the
// detector.
//
// Usage, from the repository's root with the server running (npm run serve):
//   node bench-d3/make.mjs [url]   (default http://localhost:8003/bench-d3/make.html)

import { execFileSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readImage } from '../tools/png.mjs';
import { readTruthCsv, truthPixels, truthPixelsByTicks } from '../tools/truth-csv.mjs';
import { detectAxes } from '../src/core/axes.js';

const DIR = dirname(fileURLToPath(import.meta.url));
const ROOT = join(DIR, '..');
const TIMEOUT = 120; // s, for the page to draw every figure
const OUTPUT_LIMIT = 1 << 28; // bytes of check-page output: every PNG as a data URL

const url = process.argv[2] ?? 'http://localhost:8003/bench-d3/make.html';
const out = execFileSync('node', [join(ROOT, 'tools/check-page.mjs'), url, '--until', 'window.benchD3', '--eval', 'JSON.stringify(window.benchD3)', '--timeout', String(TIMEOUT)],
    { encoding: 'utf8', maxBuffer: OUTPUT_LIMIT });
const line = out.split('\n').find(l => l.startsWith('eval: '));
if (!line)
    throw new Error(`no result from ${url}:\n${out}`);
const figures = JSON.parse(JSON.parse(line.slice('eval: '.length)));

// the largest |dx| and |dy| between placed truth and the dots as drawn, px; '–' where x isn't placed
const worst = (dots, px) => [0, 1].map(k => Math.max(...dots.map((d, i) => Math.abs((k ? d.y : d.x) - px[i][k])))).map(v => (Number.isNaN(v) ? '–' : v.toFixed(2)));

console.log('                             by plot area     by detected ticks');
console.log('figure                dots  dpr  max |dx|  max |dy|   max |dx|  max |dy| px');
let bad = 0;
for (const f of figures) {
    const png = join(DIR, `${f.name}.png`);
    const csv = join(DIR, `${f.name}.csv`);
    writeFileSync(png, Buffer.from(f.png.slice(f.png.indexOf(',') + 1), 'base64'));
    writeFileSync(csv, f.csv);
    const truth = readTruthCsv(csv);
    const area = truthPixels(truth);
    const [ax, ay] = area.error ? ['–', '–'] : worst(area.dots, f.px);
    const head = `${f.name.padEnd(20)} ${String(f.px.length).padStart(5)}  ${f.dpr}x  ${ax.padStart(8)}  ${ay.padStart(8)}`;
    const px = truthPixelsByTicks(truth, detectAxes(readImage(png)));
    if (px.error) {
        console.log(`${head}   truth not placed: ${px.error}`);
        bad++;
        continue;
    }
    // on a lane axis without detected x ticks truthPixelsByTicks gives no x (NaN): the scorer finds the lanes itself
    const [tx, ty] = worst(px.dots, f.px);
    console.log(`${head}   ${tx.padStart(8)}  ${ty.padStart(8)}`);
}
console.log(`${figures.length} figures written to ${DIR}${bad ? `; ${bad} whose truth the detected ticks can't place` : ''}`);
