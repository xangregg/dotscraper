# Dot Scraper

Finds the dots in an image of a scatterplot or dot plot and reports where they are, in pixels and, once the axes have
values, in data units. It is made for the hard case: dots that overlap, drawn with transparency, where counting blobs
or circles fails.

**Try it:** https://xangregg.github.io/dotscraper/ (everything runs in your browser; images are never uploaded)

<p align="center">
  <img src="images/synthetic-before.png" width="45%" alt="Part of a scatterplot: overlapping translucent green dots under a black curve and dashed gray lines">
  &nbsp;
  <img src="images/synthetic-after.png" width="45%" alt="The same part with a circle and a center cross on every dot found, blue or red">
</p>

Part of a scatterplot (a synthetic one, drawn to resemble a published figure), and the same part with the dots
Dot Scraper finds: blue for a dot it is sure of, red for one it flags as doubtful (mostly hidden, deep in a stack, or
weakly supported).

## How it works

Analysis by synthesis: rather than look for dots one at a time, Dot Scraper draws candidate dots and adjusts them
until the drawing matches the image. It measures the dots' style (color, size, transparency, edge blur, outline),
sets aside what isn't dots (text, lines, axes, shaded bands), and then searches for the set of dot positions whose
rendering reproduces the image. A dot hidden in a stack of translucent dots shows up as a darker level, not as an
edge, so stacks can be counted. Each dot gets a position, a standard error and flags for anything doubtful; ticks on
the axes turn positions into data values. Everything runs in the browser, with the long steps in background workers.

### The steps

1. **Axes and tick values.** The axes are long straight lines (carried on past dots drawn over them), a filled
   panel's edges, rows of tick marks with no line, or gridlines, with tick marks along them and label boxes beside
   the ticks. The labels are read as numbers by matching their glyphs against the shapes of digits and signs in
   common fonts, including exponents, scientific notation ("1e+05", "2 × 10³") and multipliers ("50k", "0.2M"), and
   turned along the y axis or slanted 45° under the x axis. Values are offered only when the labels agree on one
   linear or log scale; otherwise you type them. The plot's bounds also tell the next step where to look.
2. **Dot families.** One family per dot color. The page is the most common color; the image's other colors are
   clustered and each cluster is tested as dots:
   - A **translucent** family's pixels lie on the line from the page's color toward the dots' color, at a few
     plateaus, one more dot deep each.
   - An **opaque** family's pixels form round shapes of one size: whole dots standing alone, or circles that
     edges vote for.
   - Dots under 2 px in radius have no inside, as text has none, so they count only when nothing else in the image
     is dots: many specks of one size standing alone and not in rows (dotted lines, a row of decimal points).
   - A color with no whole dot of its own, its dots all touching or under others, is measured at the radius of
     the families already found, since a figure draws its groups with one marker size.
   - Two shades of one color at one transparency, such as gray and black, lie on one color line: a dot of the
     darker reads as more than one of the lighter. A flat color on a family's line that is none of its levels,
     with a whole dot of the family's size, is a second family, and each patch of dot ink goes to the family
     whose whole counts it shows.
   - Dots in an outline, dots in rings with no fill, and dots colored along a continuous color scale each have
     their own reading.

   *Noisy color matching*, for JPEGs and screenshots, widens the tolerances and first restores the colors along
   edges: a JPEG stores color at half resolution, so it bleeds across them, and the sharper brightness guides it
   back. The app also tries it by itself when an image shows JPEG noise, and keeps it if it finds more families,
   or as many with more of them translucent and their overlaps showing as a level deeper.
   For such an image it also reads the colors as decoded, unrestored, and keeps them if the same families then
   hold noticeably more of the ink: the restoration can misplace colors where three meet.
3. **Each family's style.** The radius is the median of the whole dots standing alone, or else comes from the
   shapes. The edge blur is fitted to the profile across those dots' edges. For translucent dots, the plateaus'
   colors give the transparency α and the full color c: with n dots stacked, the color is c + (page − c)(1 − α)ⁿ,
   in sRGB values as browsers and plotting programs composite them. The fit uses the plateaus' measured colors and
   extrapolates beyond the deepest one.
4. **What isn't dots.** A shaded band or box under the dots becomes their local background. A translucent layer
   drawn over them, such as a confidence band, is divided out of the image. Overlapping families of translucent
   dots are separated, pixel by pixel, into one image per family. The rest is masked, and the fit ignores masked
   pixels:
   - other colors;
   - lines of text and legend markers;
   - the axes;
   - lines, curves and dashes drawn in the dots' own color, which are narrower than a dot, carried on across the
     translucent dots they cross;
   - a stroke in the page's color drawn around opaque dots.
5. **The fit.** The model draws each dot as a disc of the family's radius and blur and compares the drawing with
   the image, pixel by pixel. The score is a robust sum of the pixels' differences plus a price for each dot, what
   twenty pixels each 10 levels of 255 off would cost, so a dot stays only where it explains more than that. It
   runs in rounds:
   - **Start:** every visible stretch of dot edge votes for the point one radius inward (a Hough vote), so dots
     inside clusters are found where blob detection fails.
   - **Refine:** each center moves in shrinking steps, down to 1/16 px.
   - **Add:** a dot goes where the residual shows a level missing, such as a dot stacked exactly on another.
   - **Split, move, remove, merge:** an opaque dot standing for two is split, and one between two is moved. Dots
     that don't pay for themselves, or show too little to report, are removed, and pairs that read better as one are
     merged. The rounds end when one changes nothing, or leaves the same dots as the one before: a dot added and
     then refined to where it is removed would otherwise be added again in every round.
   - **Radius:** after the rounds, the radius is refitted, and two opaque dots nearly on top of each other in a
     blurred or JPEG image are merged. When most of an opaque family's dots end up in close pairs, the radius was
     too small to cover a dot, and the fit runs again 0.5 px larger (up to three times); when a few pairs lie nearly
     on one spot, it tries 0.5 px larger, step by step while that scores better. Each such fit starts from the
     Hough candidates at its radius and the dots already found.

   The moves resemble those of marked point process methods (birth, death, split, merge), which often explore them
   by simulated annealing. This search is greedy instead: a move is kept only when it lowers the score, with no
   random or uphill steps, so the same image always gives the same dots. It starts from the Hough vote's
   candidates, already near the answer, rather than from a random arrangement, which is what a greedy search
   needs. Every change redraws and rescores only the patch it touches, which keeps even the largest test images,
   with up to two thousand dots, to about two minutes.
6. **Doubts.** Each dot's standard error comes from how sharply the score rises as the dot moves, scaled by the
   pixel noise. Its margin is what removing it would cost. A dot is flagged when its margin is small, when most of
   its disc is masked, when it lies deeper in a stack than the levels measured, or when it lies close enough to
   another to be the same dot found twice. A family whose dots come in a few fill colors is split by each dot's
   color after the fit.
7. **Data values.** Each axis's scale, linear or log, is fitted to its tick values. That turns each dot's position
   and standard error into data units, and gives the axis's resolution in data units per pixel.

## Using it

1. Open an image (Open…, paste or drop). A PNG straight from the source works best; screenshots and JPEGs work with
   *Noisy color matching*.
2. Check the dot families it found, one per dot color. Add a missing one with *Add family by color*.
3. Find dots, then review: hover a dot for its numbers; flagged dots are red, possible duplicates have a magenta
   double ring, and the Residual view shows what the dots don't explain.
4. Fix with Add, Remove and Move (Option-click edits without refitting the dots nearby), and mark a flagged dot
   you have checked reviewed with Flag.
5. Check the tick values read from the labels, or type them where none were read, for data units (hovering or
   editing a tick's row in the Axes section picks out its tick and label in the image); then Copy table or Save
   CSV.

The About panel in the app has the details and the keys.

## Limits

- Opaque dots hide one another: a dot entirely behind others can't be found, so a stack's count is a lower bound.
- Dots under 2 px in radius are found only when they are the image's one kind of dot, and overlapping ones can't
  be counted from their union.
- The ± values come from pixel noise alone; the real error is a few tenths of a pixel.
- Data values are only as good as the tick values, read or typed, and the ticks found. The Axes section gives each
  axis's resolution in data units per pixel.
- Round markers only. Triangles, squares and other shapes are future work.

## Development

Plain ES modules, no build step and no runtime dependencies. Node 22 or later for the tests and tools.
The code was largely written with [Claude Code](https://claude.com/claude-code), working from `PLAN.md` and
`CLAUDE.md`.

```bash
npm install
```

```bash
npm test
```

```bash
npm run serve
```

`npm run serve` serves the app at http://localhost:8003/. With the server running,
`npm run check:page -- http://localhost:8003/` loads the page headless and fails on any console error.

**Dev mode** adds what only development needs: the list of local test images (and the `#image=` URL that reopens
one), *Save truth* for placing ground truth by hand, and the diagnostic views (Count, Mask, Classes, Model; Image and
Residual are for everyone). It is on for a local server and off on the deployed site;
`?dev` turns it on anywhere and `?dev=0` off, to see the public view locally. A "dev" badge by the title shows it.

`npm run bench` scores the detector against ground truth: synthetic presets, and the renderings in `bench1/`–`bench3/`
with their exact data, R's renderings in `bench-r/` and `bench-r2/` (drawn by their `make.R` from random points), d3's
renderings on a canvas in `bench-d3/` (drawn by its `make.js`),
and figures from PLOS ONE articles in `bench-plos/` and from other articles in PubMed Central
in `bench-pmc/`, which are CC BY 4.0 and credited in each folder's README. The other real-world test images
(`bench-local/`, `bench-nature/`) are third-party figures that are not cleared for redistribution, so they stay local
and out of the repository; the benchmark and the tests skip them when they're absent.

`npm run results` runs the whole benchmark and rewrites `RESULTS.md`: every image's counts, precision, recall and a
note. `PLAN.md` has the design, the decisions and every measurement; `CLAUDE.md` has the conventions.

## Deployment

GitHub Pages serves the repository as it is: Settings → Pages → *Deploy from a branch*, branch `main`, folder `/`
(root). There is nothing to build. The local test images are git-ignored, so the deployed site never has them; out of
dev mode the app doesn't look for them.

## License

BSD Zero Clause License (0BSD). See `LICENSE`.
