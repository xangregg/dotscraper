// Module worker that runs the fit off the main thread, so the page stays responsive and can show progress.
// Messages in: { inputs: [{ family, input } or { family, unmasked }], opts } (see fitDots), one per dot family,
// fitted in turn. `unmasked` is { image, estimate, style, maskOpts }: the worker builds the family's mask
// (layers.js buildMask; seconds on a large image, wages2025 8 s, which froze the page when the page built it) and
// its fit input (extract.js fitInput). Out: { type: 'progress', family, progress } while fitting ({ stage: 'mask' }
// while building the mask), { type: 'family', family, result } as each family finishes, then { type: 'done' }, or
// { type: 'error', message }. Stopping is done by terminating the worker.
// The page (main.js runFit) gives each worker one family and runs several at once.

import { fitDots } from './core/fit.js';
import { buildMask } from './core/layers.js';
import { fitInput } from './core/extract.js';

function withMask(family, { image, estimate, style, maskOpts }) {
    self.postMessage({ type: 'progress', family, progress: { stage: 'mask', round: 0, dots: [] } });
    const mask = buildMask(image, { ...estimate, style }, maskOpts).mask;
    return fitInput(image, estimate, mask, style);
}

self.onmessage = e => {
    const { inputs, opts } = e.data;
    try {
        for (const { family, input, unmasked } of inputs) {
            const result = fitDots(input ?? withMask(family, unmasked), opts, progress => self.postMessage({ type: 'progress', family, progress }));
            self.postMessage({ type: 'family', family, result });
        }
        self.postMessage({ type: 'done' });
    }
    catch (err) {
        self.postMessage({ type: 'error', message: err.message });
    }
};
