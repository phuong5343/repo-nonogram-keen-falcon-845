// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Exact DP line solver (forward/backward placement reachability + placement
// counting) + queue propagation + failed-literal cell probing + DFS.
// Fully deterministic: every budget is counted in DP work units, never wall
// clock, no Date, no Math.random, no environment reads for decisions.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Placement counts are capped; ratios above the cap are still monotone enough
// to pick a balanced branching cell.
const CAP = 100000;
// Thrown when a step budget is exhausted. Caught at puzzle level (never a
// contradiction) or at probe level (inconclusive probe).
const BUDGET = { tag: 'budget' };

// ---- global deterministic work accounting (DP cell units) ----
let steps = 0;
let stepLimit = Infinity; // absolute steps cap for the current probe, if any
let budgetLeft = 0; // remaining units for the current puzzle

function charge(cost: number): void {
  steps += cost;
  budgetLeft -= cost;
  if (budgetLeft < 0 || steps > stepLimit) throw BUDGET;
}

export type LineResult = {
  forced: Int8Array; // -1 unknown, 0 empty, 1 filled (for every cell)
  placements: number; // placements consistent with known cells, capped at CAP
  fillCount: Int32Array; // placements where the cell is filled, capped at CAP
};

// ---- reusable DP scratch (solveLine is never re-entrant, so one set of
// buffers serves every call; this removes ~10 typed-array allocations per
// line solve, the dominant cost at this size) ----
let bufBadF = new Int32Array(0);
let bufBadE = new Int32Array(0);
let bufPre = new Uint8Array(0);
let bufSuf = new Uint8Array(0);
let bufCntPre = new Int32Array(0);
let bufCntSuf = new Int32Array(0);
let bufForced = new Int8Array(0);
let bufFill = new Int32Array(0);
let bufDiff = new Int32Array(0);
function ensureBuffers(n: number, m: number): void {
  const cells = (m + 1) * (n + 1);
  if (bufPre.length < cells) {
    const size = cells * 2;
    bufPre = new Uint8Array(size);
    bufSuf = new Uint8Array(size);
    bufCntPre = new Int32Array(size);
    bufCntSuf = new Int32Array(size);
  }
  if (bufBadF.length < n + 1) {
    bufBadF = new Int32Array((n + 1) * 2);
    bufBadE = new Int32Array((n + 1) * 2);
  }
  if (bufForced.length < n) {
    bufForced = new Int8Array(n * 2);
    bufFill = new Int32Array(n * 2);
    bufDiff = new Int32Array(n * 2 + 1);
  }
}

// Exact solve of one line of length n with the given clues and known cells.
// Returns null when no placement is consistent with the known cells.
// NOTE: the returned forced/fillCount arrays are shared scratch: consume
// them before the next solveLine call.
function solveLine(n: number, clues: number[], known: Int8Array): LineResult | null {
  const m = clues.length;
  charge(n * (m + 1));
  ensureBuffers(n, m);
  const W = n + 1;
  const badF = bufBadF;
  const badE = bufBadE;
  for (let i = 0; i < n; i++) {
    badF[i + 1] = badF[i] + (known[i] === 0 ? 1 : 0);
    badE[i + 1] = badE[i] + (known[i] === 1 ? 1 : 0);
  }
  const canFill = (a: number, b: number): boolean => badF[b] - badF[a] === 0;
  const canEmpty = (a: number, b: number): boolean => badE[b] - badE[a] === 0;

  const pre = bufPre;
  const suf = bufSuf;
  const cntPre = bufCntPre;
  const cntSuf = bufCntSuf;
  for (let i = 0; i <= n; i++) {
    const e0 = canEmpty(0, i) ? 1 : 0;
    pre[i] = e0;
    cntPre[i] = e0;
    const s0 = canEmpty(i, n) ? 1 : 0;
    suf[i] = s0;
    cntSuf[i] = s0;
  }
  for (let k = 1; k <= m; k++) {
    const L = clues[k - 1]!;
    for (let i = 0; i <= n; i++) {
      let v = 0;
      let c = 0;
      if (i > 0 && known[i - 1] !== 1 && pre[k * W + i - 1]) {
        v = 1;
        c = cntPre[k * W + i - 1]!;
      }
      const s = i - L;
      if (s >= 0 && canFill(s, i)) {
        const prev = s === 0 ? 0 : s - 1;
        if ((s === 0 || known[s - 1] !== 1) && pre[(k - 1) * W + prev]) {
          v = 1;
          c = Math.min(CAP, c + cntPre[(k - 1) * W + prev]!);
        }
      }
      pre[k * W + i] = v;
      cntPre[k * W + i] = c;
    }
  }
  for (let k = 1; k <= m; k++) {
    const L = clues[m - k]!;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      let c = 0;
      if (i < n && known[i] !== 1 && suf[k * W + i + 1]) {
        v = 1;
        c = cntSuf[k * W + i + 1]!;
      }
      const e = i + L;
      if (e <= n && canFill(i, e)) {
        const nxt = e === n ? n : e + 1;
        if ((e === n || known[e] !== 1) && suf[(k - 1) * W + nxt]) {
          v = 1;
          c = Math.min(CAP, c + cntSuf[(k - 1) * W + nxt]!);
        }
      }
      suf[k * W + i] = v;
      cntSuf[k * W + i] = c;
    }
  }
  if (!pre[m * W + n]) return null;

  const forced = bufForced;
  const fillCount = bufFill;
  // Difference array: for every valid block placement (b, s), add its
  // placement multiplicity to every cell it covers.
  const diff = bufDiff;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < m; b++) {
    const L = clues[b]!;
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      const prev = s === 0 ? 0 : s - 1;
      if (s > 0 && known[s - 1] === 1) continue;
      if (e < n && known[e] === 1) continue;
      if (!canFill(s, e)) continue;
      if (!pre[b * W + prev]) continue;
      const nxt = e === n ? n : e + 1;
      if (!suf[(m - b - 1) * W + nxt]) continue;
      let mult = cntPre[b * W + prev]! * cntSuf[(m - b - 1) * W + nxt]!;
      if (mult > CAP) mult = CAP;
      diff[s] += mult;
      diff[e] -= mult;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j]!;
    fillCount[j] = Math.min(CAP, run);
  }
  for (let j = 0; j < n; j++) {
    if (known[j] !== -1) {
      forced[j] = known[j]!;
      continue;
    }
    let canE = false;
    for (let k = 0; k <= m; k++) {
      if (pre[k * W + j] && suf[(m - k) * W + j + 1]) {
        canE = true;
        break;
      }
    }
    const canF = fillCount[j]! > 0;
    if (canF && !canE) forced[j] = 1;
    else if (canE && !canF) forced[j] = 0;
    else if (!canE && !canF) return null;
    else forced[j] = -1;
  }
  return { forced, placements: cntPre[m * W + n]!, fillCount };
}

// ---- puzzle context ----
type Ctx = {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  placements: Int32Array; // last placement count per line (H rows then W cols)
  lineUnknown: Uint8Array; // 1 when the line still has unknown cells
  scratch: Int8Array; // max(W, H) scratch for one line's known cells
};

function makeCtx(W: number, H: number, rows: number[][], cols: number[][]): Ctx {
  return {
    W,
    H,
    rows,
    cols,
    placements: new Int32Array(H + W),
    lineUnknown: new Uint8Array(H + W),
    scratch: new Int8Array(Math.max(W, H)),
  };
}

// Propagate line solving to a fixpoint. Returns 0 ok, 1 contradiction.
// Throws BUDGET when the step budget is exhausted.
// seeds: line ids to start dirty (null = every line). A grid that is already
// at a fixpoint only needs the lines touching a changed cell re-solved, so
// search/probe children start from just their changed row and column: this
// is what makes deep search affordable, since a full re-solve per node costs
// ~one whole pass over every line.
function propagate(ctx: Ctx, grid: Int8Array, seeds: number[] | null): number {
  const { W, H } = ctx;
  const total = H + W;
  const dirty = new Uint8Array(total);
  // Each cell is set at most once and each setting enqueues at most one
  // perpendicular line, so area + total slots always suffice. (An undersized
  // typed-array queue silently drops writes and reads undefined past its
  // end, which crashed solveLine on an undefined clue list.)
  const queue = new Int32Array(W * H + total + 16);
  let qh = 0;
  let qt = 0;
  if (seeds === null) {
    for (let i = 0; i < total; i++) {
      dirty[i] = 1;
      queue[qt++] = i;
    }
  } else {
    for (const id of seeds) {
      if (!dirty[id]) {
        dirty[id] = 1;
        queue[qt++] = id;
      }
    }
  }
  while (qh < qt) {
    const id = queue[qh++]!;
    dirty[id] = 0;
    if (id < H) {
      const r = id;
      for (let c = 0; c < W; c++) ctx.scratch[c] = grid[r * W + c]!;
      const res = solveLine(W, ctx.rows[r]!, ctx.scratch.subarray(0, W));
      if (res === null) return 1;
      ctx.placements[id] = res.placements;
      let unk = 0;
      for (let c = 0; c < W; c++) {
        const v = res.forced[c]!;
        if (v === -1) {
          unk = 1;
        } else if (grid[r * W + c] === -1) {
          grid[r * W + c] = v;
          const colId = H + c;
          if (!dirty[colId]) {
            dirty[colId] = 1;
            queue[qt++] = colId;
          }
        }
      }
      ctx.lineUnknown[id] = unk;
    } else {
      const c = id - H;
      for (let r = 0; r < H; r++) ctx.scratch[r] = grid[r * W + c]!;
      const res = solveLine(H, ctx.cols[c]!, ctx.scratch.subarray(0, H));
      if (res === null) return 1;
      ctx.placements[id] = res.placements;
      let unk = 0;
      for (let r = 0; r < H; r++) {
        const v = res.forced[r]!;
        if (v === -1) {
          unk = 1;
        } else if (grid[r * W + c] === -1) {
          grid[r * W + c] = v;
          if (!dirty[r]) {
            dirty[r] = 1;
            queue[qt++] = r;
          }
        }
      }
      ctx.lineUnknown[id] = unk;
    }
  }
  return 0;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) n++;
  return n;
}

// Pick the branching cell: the unknown cell of the most constrained line
// (fewest placements) whose fill ratio is closest to a half. Deterministic
// tie-break by scan order.
function chooseCell(ctx: Ctx, grid: Int8Array): { idx: number; fillFirst: boolean } | null {
  const { W, H } = ctx;
  let bestLine = -1;
  let bestPlace = Infinity;
  for (let id = 0; id < H + W; id++) {
    if (!ctx.lineUnknown[id]) continue;
    const p = ctx.placements[id]!;
    if (p < bestPlace) {
      bestPlace = p;
      bestLine = id;
    }
  }
  if (bestLine < 0) return null;
  let res: LineResult | null = null;
  let lineLen = 0;
  if (bestLine < H) {
    const r = bestLine;
    lineLen = W;
    for (let c = 0; c < W; c++) ctx.scratch[c] = grid[r * W + c]!;
    res = solveLine(W, ctx.rows[r]!, ctx.scratch.subarray(0, W));
  } else {
    const c = bestLine - H;
    lineLen = H;
    for (let r = 0; r < H; r++) ctx.scratch[r] = grid[r * W + c]!;
    res = solveLine(H, ctx.cols[c]!, ctx.scratch.subarray(0, H));
  }
  if (res === null) return null;
  const total = Math.max(1, res.placements);
  let bestIdx = -1;
  let bestScore = Infinity;
  let bestFillFirst = true;
  for (let j = 0; j < lineLen; j++) {
    const known = bestLine < H
      ? grid[bestLine * W + j]!
      : grid[j * W + (bestLine - H)]!;
    if (known !== -1) continue;
    const fc = res.fillCount[j]!;
    const ratio = fc / total;
    const score = Math.abs(ratio - 0.5);
    if (score < bestScore) {
      bestScore = score;
      bestIdx = bestLine < H ? bestLine * W + j : j * W + (bestLine - H);
      bestFillFirst = ratio >= 0.5;
    }
  }
  if (bestIdx < 0) {
    // The chosen line held no unknown cell (its per-line metadata was
    // stale after a backtrack restore). Fall back to the first unknown cell
    // in row-major order rather than wrongly giving up the search.
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === -1) return { idx: i, fillFirst: true };
    }
    return null;
  }
  return { idx: bestIdx, fillFirst: bestFillFirst };
}

// Failed-literal probing: try both values of one cell with a bounded
// propagation; a contradiction forces the other value. One pass scans every
// unknown cell once (most constrained lines first) and forces every cell it
// can, instead of stopping at the first hit: restarting the scan after each
// single forced cell re-probes hundreds of hopeless cells per hit. Returns
// the number of cells forced. Throws BUDGET when the puzzle budget is
// exhausted.
const PROBE_CAP = 300000; // max DP units spent inside one probe

function probePass(ctx: Ctx, grid: Int8Array): number {
  // Unknown cells, most constrained first: a cell whose row or column has
  // few placements is the likeliest to be forced by a failed literal.
  const cells: number[] = [];
  for (let idx = 0; idx < grid.length; idx++) if (grid[idx] === -1) cells.push(idx);
  cells.sort((a, b) => {
    const ka = Math.min(
      ctx.placements[Math.floor(a / ctx.W)]!,
      ctx.placements[ctx.H + (a % ctx.W)]!,
    );
    const kb = Math.min(
      ctx.placements[Math.floor(b / ctx.W)]!,
      ctx.placements[ctx.H + (b % ctx.W)]!,
    );
    return ka - kb || a - b;
  });
  const savedLimit = stepLimit;
  const savedPlacements = ctx.placements.slice();
  const savedUnknown = ctx.lineUnknown.slice();
  let forcedCount = 0;
  for (const idx of cells) {
    if (grid[idx] !== -1) continue; // forced by an earlier probe this pass
    const r = Math.floor(idx / ctx.W);
    const c = idx % ctx.W;
    let forced = -1;
    for (const v of [1, 0]) {
      const trial = grid.slice();
      trial[idx] = v;
      stepLimit = steps + PROBE_CAP;
      try {
        const st = propagate(ctx, trial, [r, ctx.H + c]);
        if (st === 1) {
          forced = 1 - v;
          break;
        }
      } catch (e) {
        if (e !== BUDGET) throw e;
        // Inconclusive probe: the other value may still contradict, so try it.
        stepLimit = steps + PROBE_CAP;
        continue;
      } finally {
        stepLimit = savedLimit;
        // A trial must not leave its line metadata behind: the main grid
        // never changed, so the parent's per-line state stays authoritative.
        ctx.placements.set(savedPlacements);
        ctx.lineUnknown.set(savedUnknown);
      }
      stepLimit = savedLimit;
    }
    if (forced !== -1) {
      grid[idx] = forced;
      if (propagate(ctx, grid, [r, ctx.H + c]) === 1) return forcedCount; // should not happen
      forcedCount++;
      // The main grid changed: later trials must restore to this metadata.
      savedPlacements.set(ctx.placements);
      savedUnknown.set(ctx.lineUnknown);
    }
  }
  return forcedCount;
}

// Depth-first search with propagation at every node. The grid on entry is
// already at a fixpoint; each child sets one cell and propagates only from
// that cell's row and column, and the per-line metadata is restored on
// backtrack so the parent's view stays exact.
function search(ctx: Ctx, grid: Int8Array, depth: number): Int8Array | null {
  if (countUnknown(grid) === 0) return grid;
  if (depth > 2000) return null;
  const choice = chooseCell(ctx, grid);
  if (choice === null) return null;
  const r = Math.floor(choice.idx / ctx.W);
  const c = choice.idx % ctx.W;
  const order = choice.fillFirst ? [1, 0] : [0, 1];
  const savedPlacements = ctx.placements.slice();
  const savedUnknown = ctx.lineUnknown.slice();
  for (const v of order) {
    const next = grid.slice();
    next[choice.idx] = v;
    let st = 0;
    try {
      st = propagate(ctx, next, [r, ctx.H + c]);
    } catch (e) {
      if (e !== BUDGET) throw e;
      return null;
    }
    if (st === 1) {
      ctx.placements.set(savedPlacements);
      ctx.lineUnknown.set(savedUnknown);
      continue;
    }
    const solved = search(ctx, next, depth + 1);
    if (solved !== null) return solved;
    ctx.placements.set(savedPlacements);
    ctx.lineUnknown.set(savedUnknown);
    if (budgetLeft < 0) return null;
  }
  return null;
}

// ---- puzzle driver ----
type Puzzle = {
  id: string;
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < H!; r++) rows.push(clue(lines[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < W!; c++) cols.push(clue(lines[1 + H! + c]));
  return { id, W: W!, H: H!, rows, cols };
}

// Solve one puzzle. Returns the best grid found (-1 cells rendered as '.').
// Work caps are deterministic functions of the grid area, per size class:
// small grids solve by search almost immediately; the 40-50 class needs
// real probing/search work; the 60-70 class gets a bounded lottery ticket.
function solvePuzzle(p: Puzzle, globalLeft: () => number): Int8Array {
  const area = p.W * p.H;
  const cap =
    area < 1000 ? 5000000 : area < 2500 ? 130000000 : 40000000;
  const myCap = Math.min(cap, globalLeft());
  const ctx = makeCtx(p.W, p.H, p.rows, p.cols);
  const grid = new Int8Array(area).fill(-1);
  const startSteps = steps;
  budgetLeft = myCap;
  try {
    if (propagate(ctx, grid, null) === 1) return grid;
    if (countUnknown(grid) === 0) return grid;
    // Probe in passes until a pass forces nothing. Each pass is bounded by
    // the puzzle budget, so this always terminates. probePass propagates
    // after every forced cell itself, so no extra pass is needed here.
    while (countUnknown(grid) > 0) {
      let forced = 0;
      try {
        forced = probePass(ctx, grid);
      } catch (e) {
        if (e !== BUDGET) throw e;
        break;
      }
      if (forced === 0) break;
      if (countUnknown(grid) === 0) return grid;
    }
    if (countUnknown(grid) === 0) return grid;
    const solved = search(ctx, grid, 0);
    if (solved !== null) return solved;
    return grid;
  } catch (e) {
    if (e !== BUDGET) throw e;
    return grid; // budget exhausted: best effort so far
  } finally {
    // Hand unspent puzzle budget back to the set pool.
    void startSteps;
  }
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
    puzzles.push(parsePuzzle(id, text));
  }
  // Smallest first: bank the easy points before spending work on the big
  // grids. Order is a deterministic function of the input.
  puzzles.sort((a, b) => a.W * a.H - b.W * b.H || (a.id < b.id ? -1 : 1));

  // Total deterministic work budget for the whole set, in DP units.
  // Sized from the per-class caps above: 4 small + 2 medium + 4 large.
  // Worst case ~19 s at local speed, well inside the 60 s wall.
  const TOTAL = 440000000;
  let spent = 0;
  const globalLeft = (): number => TOTAL - spent;

  for (const p of puzzles) {
    const before = steps;
    const grid = solvePuzzle(p, globalLeft);
    spent += steps - before;
    const out: string[] = [];
    for (let r = 0; r < p.H; r++) {
      let line = '';
      for (let c = 0; c < p.W; c++) line += grid[r * p.W + c] === 1 ? '#' : '.';
      out.push(line);
    }
    mkdirSync(join(OUTPUT, p.id), { recursive: true });
    writeFileSync(join(OUTPUT, p.id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
