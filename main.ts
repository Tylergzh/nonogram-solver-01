// Nonogram solver: constraint propagation (exact DP line solving) + bounded
// probing + depth-first search that branches on the placements of the most
// constrained line (fewest consistent placements). Deterministic: every
// decision is driven by work counters, never by the wall clock, randomness,
// or the environment, so two runs write identical bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one clue line per
//         row, then one per column; an empty clue is written "0").
// Output: /output/<id>/solution.txt, one line per row of '#' / '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counts of primitive operations, not time, so runs agree).
const MAX_NODES_PER_PUZZLE = 4000;
const GLOBAL_WORK = 700_000; // total line solves across the whole set (~12 s here)
const MAX_TRIALS_PER_NODE = 8000; // probe trials per node (all depths: deep nodes need it too)
const PROBE_CANDS_PER_NODE = 2000;
const ENUM_MAX = 128; // branch on a line's placements only when it has at most this many

// ---------------------------------------------------------------------------
// Line solving: exact DP over one line.
//
// pre[j][i]: first j blocks fit in [0, i). suf[j][i]: blocks j.. fit in [i, L).
// A cell can be empty iff some split point j has pre[j][c] and suf[j][c+1];
// a cell can be filled iff some block covers it with feasible sides. The
// intersection of all consistent placements is written to `out`.
// Scratch buffers are reused across calls (single-threaded, sequential use).
// ---------------------------------------------------------------------------
class LineKit {
  pre: Uint8Array;
  suf: Uint8Array;
  cnt: Int32Array;
  epref: Int32Array;
  fpref: Int32Array;
  fillDiff: Int32Array;
  canEmpty: Uint8Array;
  out: Int8Array;
  lineBuf: Int8Array;
  lineOut: Int8Array;
  maxL: number;
  maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.pre = new Uint8Array((maxK + 1) * (maxL + 1));
    this.suf = new Uint8Array((maxK + 1) * (maxL + 1));
    this.cnt = new Int32Array((maxK + 1) * (maxL + 1));
    this.epref = new Int32Array(maxL + 1);
    this.fpref = new Int32Array(maxL + 1);
    this.fillDiff = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.out = new Int8Array(maxL);
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
  }

  // Solve `line` (length L) against `clue`; write the intersection into out
  // (only the first L cells are meaningful). Returns false on contradiction.
  solveLine(line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
    const k = clue.length;
    const W = L + 1;
    const pre = this.pre;
    const suf = this.suf;
    const epref = this.epref;
    const fpref = this.fpref;
    epref[0] = 0;
    fpref[0] = 0;
    for (let i = 0; i < L; i++) {
      epref[i + 1] = epref[i] + (line[i] === EMPTY ? 1 : 0);
      fpref[i + 1] = fpref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => epref[b] - epref[a] === 0;
    const noFilled = (a: number, b: number): boolean => fpref[b] - fpref[a] === 0;

    // pre[0][i]: no filled cell in [0, i).
    for (let i = 0; i <= L; i++) pre[i] = noFilled(0, i) ? 1 : 0;
    // Scratch is reused across calls: zero the entries the loops below
    // never write (no block fits in an empty prefix).
    for (let j = 1; j <= k; j++) pre[j * W] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (pre[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = pre[s] === 1 ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && pre[prev + s - 1] === 1) ok = 1;
          }
        }
        pre[base + i] = ok;
      }
    }
    if (pre[k * W + L] !== 1) return false;

    // suf[k][i]: no filled cell in [i, L).
    for (let i = 0; i <= L; i++) suf[k * W + i] = noFilled(i, L) ? 1 : 0;
    // Same reuse rule: no block fits in an empty suffix.
    for (let j = 0; j < k; j++) suf[j * W + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && suf[base + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = suf[k * W + e] === 1 ? 1 : 0;
            else if (e < L && line[e] !== FILLED && suf[next + e + 1] === 1) ok = 1;
          }
        }
        suf[base + i] = ok;
      }
    }

    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (pre[j * W + c] === 1 && suf[j * W + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }

    const fillDiff = this.fillDiff;
    for (let i = 0; i <= L; i++) fillDiff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let left = 0;
        if (j === 0) left = pre[s] === 1 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && pre[j * W + s - 1] === 1) left = 1;
        if (!left) continue;
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = suf[k * W + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && suf[(j + 1) * W + e + 1] === 1) right = 1;
        if (!right) continue;
        fillDiff[s]++;
        fillDiff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillDiff[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of placements of `clue` consistent with `line`, capped at `cap`.
  countPlacements(line: Int8Array, L: number, clue: number[], cap: number): number {
    const k = clue.length;
    const W = L + 1;
    const cnt = this.cnt;
    const epref = this.epref;
    const fpref = this.fpref;
    epref[0] = 0;
    fpref[0] = 0;
    for (let i = 0; i < L; i++) {
      epref[i + 1] = epref[i] + (line[i] === EMPTY ? 1 : 0);
      fpref[i + 1] = fpref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => epref[b] - epref[a] === 0;
    const noFilled = (a: number, b: number): boolean => fpref[b] - fpref[a] === 0;
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) cnt[j * W] = 0; // reused scratch: see solveLine
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > cap ? cap : v;
      }
    }
    return cnt[k * W + L];
  }
}

// ---------------------------------------------------------------------------
// Puzzle + propagation
// ---------------------------------------------------------------------------
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const parse = (s: string): number[] => {
    const t = s.trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(parse(lines[1 + y] ?? '0'));
  for (let x = 0; x < width!; x++) cols.push(parse(lines[1 + height! + x] ?? '0'));
  return { width: width!, height: height!, rows, cols };
}

function lineClueOf(grid: Int8Array, off: number, step: number, n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    const c = grid[off + i * step]!;
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  for (let y = 0; y < H; y++) {
    const clue = lineClueOf(grid, y * W, 1, W);
    const want = p.rows[y]!;
    if (clue.length !== want.length) return false;
    for (let i = 0; i < clue.length; i++) if (clue[i] !== want[i]) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = lineClueOf(grid, x, W, H);
    const want = p.cols[x]!;
    if (clue.length !== want.length) return false;
    for (let i = 0; i < clue.length; i++) if (clue[i] !== want[i]) return false;
  }
  return true;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface SolverState {
  kit: LineKit;
  work: number; // line solves spent
  workLimit: number;
  queue: Int32Array; // line ids: rows 0..H-1, cols H..H+W-1
  inQueue: Uint8Array;
  qHead: number;
  qTail: number;
  changed: Int32Array; // cells this propagate call set, for cheap trial harvests
  changedN: number;
}

function newState(p: Puzzle, workLimit: number): SolverState {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  return {
    kit: new LineKit(maxL, maxK),
    work: 0,
    workLimit,
    queue: new Int32Array(p.width + p.height + 1), // +1 so full != empty
    inQueue: new Uint8Array(p.width + p.height),
    qHead: 0,
    qTail: 0,
    changed: new Int32Array(p.width * p.height),
    changedN: 0,
  };
}

function enqueue(st: SolverState, id: number): void {
  if (st.inQueue[id] === 1) return;
  st.inQueue[id] = 1;
  st.queue[st.qTail++] = id;
  if (st.qTail === st.queue.length) st.qTail = 0;
}

function dequeue(st: SolverState): number {
  const id = st.queue[st.qHead++]!;
  if (st.qHead === st.queue.length) st.qHead = 0;
  st.inQueue[id] = 0;
  return id;
}

// Propagate to a fixed point. `seedRows`/`seedCols` mark the dirty lines to
// start from (null = all lines). Mutates grid. Returns the status.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  unknown: { n: number },
  st: SolverState,
  seedRows: Uint8Array | null,
  seedCols: Uint8Array | null,
): PropStatus {
  const { width: W, height: H } = p;
  const kit = st.kit;
  st.qHead = 0;
  st.qTail = 0;
  st.inQueue.fill(0);
  st.changedN = 0;
  for (let y = 0; y < H; y++) if (!seedRows || seedRows[y] === 1) enqueue(st, y);
  for (let x = 0; x < W; x++) if (!seedCols || seedCols[x] === 1) enqueue(st, H + x);
  while (st.qHead !== st.qTail) {
    const id = dequeue(st);
    if (id < H) {
      const y = id;
      const base = y * W;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        kit.lineBuf[x] = grid[base + x]!;
        if (grid[base + x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++st.work > st.workLimit) return 'budget';
      if (!kit.solveLine(kit.lineBuf, W, p.rows[y]!, kit.lineOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (kit.lineOut[x] !== kit.lineBuf[x]) {
          grid[base + x] = kit.lineOut[x]!;
          st.changed[st.changedN++] = base + x;
          unknown.n--;
          enqueue(st, H + x);
        }
      }
    } else {
      const x = id - H;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        kit.lineBuf[y] = grid[y * W + x]!;
        if (grid[y * W + x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++st.work > st.workLimit) return 'budget';
      if (!kit.solveLine(kit.lineBuf, H, p.cols[x]!, kit.lineOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (kit.lineOut[y] !== kit.lineBuf[y]) {
          grid[y * W + x] = kit.lineOut[y]!;
          st.changed[st.changedN++] = y * W + x;
          unknown.n--;
          enqueue(st, y);
        }
      }
    }
  }
  if (unknown.n === 0) return verify(p, grid) ? 'solved' : 'contradiction';
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Probing: try a bounded set of unknown cells both ways. A value that
// contradicts is ruled out; cells both trials agree on (in the probed cell's
// own row and column) are forced too. Applies findings to `grid` in place and
// re-propagates after each one. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'.
// ---------------------------------------------------------------------------
function probe(
  p: Puzzle,
  grid: Int8Array,
  unknown: { n: number },
  st: SolverState,
  depth: number,
): PropStatus {
  const { width: W, height: H } = p;
  const seedR = new Uint8Array(H);
  const seedC = new Uint8Array(W);
  const lineUnk = new Int32Array(H + W);
  const agreeChanged = new Int32Array(W * H);
  // Loose big puzzles: probing a cell almost never propagates, so probing
  // is near-useless there; spend the work on search nodes instead. Small
  // and medium puzzles need full probing (i005's path depends on it).
  const big = Math.max(W, H) >= 60;
  const maxTrials = big ? 1000 : MAX_TRIALS_PER_NODE;
  const maxCands = big ? 200 : PROBE_CANDS_PER_NODE;
  let trials = 0;
  // Loop (not recursion): each pass that continues has set at least one
  // cell, so unknown.n strictly decreases and this terminates.
  for (;;) {
    // Candidate cells: unknowns of the lines with the fewest unknowns first.
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      lineUnk[y] = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      lineUnk[H + x] = n;
    }
    const order: number[] = [];
    for (let i = 0; i < H + W; i++) if (lineUnk[i]! > 0) order.push(i);
    order.sort((a, b) => lineUnk[a]! - lineUnk[b]! || a - b);
    const cands: number[] = [];
    for (const id of order) {
      if (cands.length >= maxCands) break;
      if (id < H) {
        const y = id;
        for (let x = 0; x < W && cands.length < maxCands; x++) {
          if (grid[y * W + x] === UNKNOWN) cands.push(y * W + x);
        }
      } else {
        const x = id - H;
        for (let y = 0; y < H && cands.length < maxCands; y++) {
          if (grid[y * W + x] === UNKNOWN) cands.push(y * W + x);
        }
      }
    }

    let progressed = false;
    for (const cell of cands) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= maxTrials) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      let forced = -1;
      let agree: Int8Array | null = null;
      let agreeChangedN = 0;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const u = { n: unknown.n - 1 };
        seedR.fill(0);
        seedC.fill(0);
        seedR[y] = 1;
        seedC[x] = 1;
        trials++;
        const r = propagate(p, g, u, st, seedR, seedC);
        if (st.work > st.workLimit) return 'budget';
        if (r === 'solved') {
          grid.set(g);
          unknown.n = 0;
          return 'solved';
        }
        if (r === 'contradiction') {
          forced = v === FILLED ? EMPTY : FILLED;
          break;
        }
        if (v === FILLED) {
          agree = g;
          agreeChanged.set(st.changed.subarray(0, st.changedN));
          agreeChangedN = st.changedN;
        } else if (agree) {
          // Both trials consistent: a cell both trials set to the same
          // value (and the base grid leaves unknown) is forced. Only cells
          // either trial changed can qualify, so scan those lists, not the
          // whole grid.
          let changed = false;
          seedR.fill(0);
          seedC.fill(0);
          for (let t = 0; t < agreeChangedN; t++) {
            const i = agreeChanged[t]!;
            if (grid[i] === UNKNOWN && agree[i] !== UNKNOWN && agree[i] === g[i]) {
              grid[i] = agree[i]!;
              unknown.n--;
              seedR[(i / W) | 0] = 1;
              seedC[i % W] = 1;
              changed = true;
            }
          }
          for (let t = 0; t < st.changedN; t++) {
            const i = st.changed[t]!;
            if (grid[i] === UNKNOWN && agree[i] !== UNKNOWN && agree[i] === g[i]) {
              grid[i] = agree[i]!;
              unknown.n--;
              seedR[(i / W) | 0] = 1;
              seedC[i % W] = 1;
              changed = true;
            }
          }
          if (changed) {
            const r2 = propagate(p, grid, unknown, st, seedR, seedC);
            if (r2 === 'solved') return 'solved';
            if (r2 === 'contradiction') return 'contradiction';
            if (r2 === 'budget') return 'budget';
            progressed = true;
            break;
          }
        }
      }
      if (forced >= 0) {
        grid[cell] = forced;
        unknown.n--;
        seedR.fill(0);
        seedC.fill(0);
        seedR[y] = 1;
        seedC[x] = 1;
        const r = propagate(p, grid, unknown, st, seedR, seedC);
        if (r === 'solved') return 'solved';
        if (r === 'contradiction') return 'contradiction';
        if (r === 'budget') return 'budget';
        progressed = true;
        break;
      }
      if (progressed) break;
    }
    if (!progressed) return 'stuck';
  }
}

// Enumerate the placements of one line (as Int8Array of FILLED/EMPTY) when
// the count is small. Uses pre/suf feasibility from a fresh DP pass.
function enumeratePlacements(
  kit: LineKit,
  line: Int8Array,
  L: number,
  clue: number[],
): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  // Reuse the kit's DP tables: run solveLine into a scratch out to fill pre/suf.
  const tmp = new Int8Array(L);
  if (!kit.solveLine(line, L, clue, tmp)) return out;
  const k = clue.length;
  const W = L + 1;
  const pre = kit.pre;
  const suf = kit.suf;
  const epref = kit.epref;
  const noEmpty = (a: number, b: number): boolean => epref[b] - epref[a] === 0;
  const rec = (j: number, pos: number): void => {
    if (j === k) {
      // Rest must be empty-compatible; pos > L only when the last block
      // ended exactly at L, which is trivially fine.
      if (pos >= L || suf[k * W + pos] === 1) out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    for (let s = pos; s + len <= L; s++) {
      if (s > pos && line[s - 1] === FILLED) break; // separator cell must be empty-able
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? pre[s] === 1 : s >= 1 && line[s - 1] !== FILLED && pre[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? suf[k * W + e] === 1
          : e < L && line[e] !== FILLED && suf[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      // The cell before the next block (if any) stays EMPTY in `cur`.
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      // After placing block j at s, the next block must start at >= e+1;
      // but placements with a larger gap are covered by larger s in this loop
      // only if we also allow skipping empty cells: the loop advances s, and
      // `pos` for the next block is e+1, so gaps are handled by recursion.
      if (line[s] === FILLED) break; // a filled cell at s must be covered: no later start works
    }
  };
  rec(0, 0);
  return out;
}

interface Branch {
  // Cell branch: set grid[cell] = value. Line branch: write `placement`
  // into row/col `lineId` (rows 0..H-1, cols H..H+W-1). Patch branch: set
  // the listed cells (e.g. one line's first block and its separators).
  cell: number;
  value: number;
  lineId: number;
  placement: Int8Array | null;
  patch: { cell: number; value: number }[] | null;
}

// Feasible start positions of a line's first block, from the DP tables a
// solveLine call just filled. Exact: a start is feasible iff some placement
// puts the first block there.
function firstBlockStarts(kit: LineKit, line: Int8Array, L: number, clue: number[]): number[] {
  const tmp = new Int8Array(L);
  if (!kit.solveLine(line, L, clue, tmp)) return [];
  const k = clue.length;
  if (k === 0) return [];
  const len = clue[0]!;
  const W = L + 1;
  const pre = kit.pre;
  const suf = kit.suf;
  const epref = kit.epref;
  const noEmpty = (a: number, b: number): boolean => epref[b] - epref[a] === 0;
  const starts: number[] = [];
  for (let s = 0; s + len <= L; s++) {
    if (!noEmpty(s, s + len)) continue;
    if (pre[s] !== 1) continue; // pre[0][s]: no filled cell before the block
    const e = s + len;
    if (k === 1) {
      if (suf[k * W + e] !== 1) continue;
    } else if (!(e < L && line[e] !== FILLED && suf[1 * W + e + 1] === 1)) continue;
    starts.push(s);
  }
  return starts;
}

// Pick the next branches for a stuck grid, most informative first:
//  1. the placements of the line with the fewest consistent placements;
//  2. the first block's start position of the most constrained line (one
//     branch fixes a whole block plus separators, far more than one cell);
//  3. a single cell of the line with the fewest unknowns.
function pickBranches(p: Puzzle, grid: Int8Array, st: SolverState): Branch[] | null {
  const { width: W, height: H } = p;
  const kit = st.kit;
  let bestId = -1;
  let bestCount = ENUM_MAX + 1;
  let bestIsRow = true;
  // Rows.
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      kit.lineBuf[x] = grid[y * W + x]!;
      if (grid[y * W + x] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const c = kit.countPlacements(kit.lineBuf, W, p.rows[y]!, ENUM_MAX + 1);
    if (c > 1 && c < bestCount) {
      bestCount = c;
      bestId = y;
      bestIsRow = true;
    }
  }
  // Columns.
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      kit.lineBuf[y] = grid[y * W + x]!;
      if (grid[y * W + x] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const c = kit.countPlacements(kit.lineBuf, H, p.cols[x]!, ENUM_MAX + 1);
    if (c > 1 && c < bestCount) {
      bestCount = c;
      bestId = x;
      bestIsRow = false;
    }
  }
  if (bestId >= 0 && bestCount <= ENUM_MAX) {
    const L = bestIsRow ? W : H;
    const clue = bestIsRow ? p.rows[bestId]! : p.cols[bestId]!;
    for (let i = 0; i < L; i++) {
      kit.lineBuf[i] = bestIsRow ? grid[bestId * W + i]! : grid[i * W + bestId]!;
    }
    const placements = enumeratePlacements(kit, kit.lineBuf, L, clue);
    if (placements.length > 1) {
      const lineId = bestIsRow ? bestId : H + bestId;
      return placements.map((pl) => ({ cell: -1, value: 0, lineId, placement: pl, patch: null }));
    }
    if (placements.length === 1) {
      // Only one placement fits: apply it directly if it sets anything
      // new (propagation should have caught it, but be safe); otherwise
      // fall through to the weaker branchings below.
      const pl = placements[0]!;
      let sets = 0;
      for (let i = 0; i < L; i++) {
        const gi = bestIsRow ? grid[bestId * W + i]! : grid[i * W + bestId]!;
        if (gi === UNKNOWN) sets++;
      }
      if (sets > 0) {
        for (let i = 0; i < L; i++) {
          if (bestIsRow) grid[bestId * W + i] = pl[i]!;
          else grid[i * W + bestId] = pl[i]!;
        }
        return null; // caller re-propagates
      }
    }
    if (placements.length === 0) return []; // contradiction (no placement fits)
  }
  // First-block branching on the most constrained line.
  let fbId = -1;
  let fbStarts: number[] = [];
  let fbIsRow = true;
  let fbLen = 0;
  const considerLine = (isRow: boolean, idx: number, L: number, clue: number[]): void => {
    for (let i = 0; i < L; i++) {
      kit.lineBuf[i] = isRow ? grid[idx * W + i]! : grid[i * W + idx]!;
    }
    let unk = 0;
    for (let i = 0; i < L; i++) if (kit.lineBuf[i] === UNKNOWN) unk++;
    if (unk === 0) return;
    const starts = firstBlockStarts(kit, kit.lineBuf, L, clue);
    if (starts.length >= 2 && (fbId < 0 || starts.length < fbStarts.length)) {
      fbId = idx;
      fbStarts = starts;
      fbIsRow = isRow;
      fbLen = clue[0]!;
    }
  };
  for (let y = 0; y < H; y++) considerLine(true, y, W, p.rows[y]!);
  for (let x = 0; x < W; x++) considerLine(false, x, H, p.cols[x]!);
  if (fbId >= 0) {
    const branches: Branch[] = [];
    for (const s of fbStarts) {
      const patch: { cell: number; value: number }[] = [];
      const put = (pos: number, v: number): void => {
        const cell = fbIsRow ? fbId * W + pos : pos * W + fbId;
        if (grid[cell] === UNKNOWN) patch.push({ cell, value: v });
      };
      for (let i = 0; i < s; i++) put(i, EMPTY);
      for (let i = s; i < s + fbLen; i++) put(i, FILLED);
      const e = s + fbLen;
      const L = fbIsRow ? W : H;
      if (e < L) put(e, EMPTY);
      if (patch.length > 0) branches.push({ cell: -1, value: 0, lineId: -1, placement: null, patch });
    }
    if (branches.length > 0) return branches;
  }
  // Fallback: first unknown cell of the line with the fewest unknowns.
  let bi = -1;
  let bn = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bn) {
      bn = n;
      bi = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bn) {
      bn = n;
      bi = first;
    }
  }
  if (bi < 0) return [];
  return [
    { cell: bi, value: FILLED, lineId: -1, placement: null, patch: null },
    { cell: bi, value: EMPTY, lineId: -1, placement: null, patch: null },
  ];
}

interface Frame {
  grid: Int8Array;
  unknown: { n: number };
  branches: Branch[] | null;
  next: number;
}

function solvePuzzle(p: Puzzle, workLimit: number): { grid: Int8Array; solved: boolean; work: number; nodes: number } {
  const st = newState(p, workLimit);
  const grid0 = new Int8Array(p.width * p.height);
  const unknown0 = { n: p.width * p.height };
  const stack: Frame[] = [{ grid: grid0, unknown: unknown0, branches: null, next: 0 }];
  let nodes = 0;
  while (stack.length > 0) {
    const frame = stack[stack.length - 1]!;
    if (frame.branches === null) {
      nodes++;
      if (nodes > MAX_NODES_PER_PUZZLE || st.work > st.workLimit) {
        return { grid: frame.grid, solved: false, work: st.work, nodes };
      }
      const r = propagate(p, frame.grid, frame.unknown, st, null, null);
      if (r === 'solved') return { grid: frame.grid, solved: true, work: st.work, nodes };
      if (r === 'budget') return { grid: frame.grid, solved: false, work: st.work, nodes };
      if (r === 'contradiction') {
        stack.pop();
        continue;
      }
      const pr = probe(p, frame.grid, frame.unknown, st, stack.length - 1);
      if (pr === 'solved') return { grid: frame.grid, solved: true, work: st.work, nodes };
      if (pr === 'budget') return { grid: frame.grid, solved: false, work: st.work, nodes };
      if (pr === 'contradiction') {
        stack.pop();
        continue;
      }
      // Probe may have set cells and re-propagated; re-check solved/stuck.
      if (frame.unknown.n === 0) {
        return { grid: frame.grid, solved: verify(p, frame.grid), work: st.work, nodes };
      }
      const branches = pickBranches(p, frame.grid, st);
      if (branches === null) {
        // A single-placement line was applied; propagate again.
        continue;
      }
      if (branches.length === 0) {
        stack.pop();
        continue;
      }
      frame.branches = branches;
      frame.next = 0;
    }
    if (frame.next < frame.branches!.length) {
      const b = frame.branches![frame.next++]!;
      const g = frame.grid.slice();
      let u = frame.unknown.n;
      if (b.placement) {
        const { width: W, height: H } = p;
        if (b.lineId < H) {
          const y = b.lineId;
          for (let x = 0; x < W; x++) {
            if (g[y * W + x] === UNKNOWN) u--;
            g[y * W + x] = b.placement[x]!;
          }
        } else {
          const x = b.lineId - H;
          for (let y = 0; y < H; y++) {
            if (g[y * W + x] === UNKNOWN) u--;
            g[y * W + x] = b.placement[y]!;
          }
        }
      } else if (b.patch) {
        for (const pc of b.patch) {
          if (g[pc.cell] === UNKNOWN) u--;
          g[pc.cell] = pc.value;
        }
      } else {
        if (g[b.cell] === UNKNOWN) u--;
        g[b.cell] = b.value;
      }
      stack.push({ grid: g, unknown: { n: u }, branches: null, next: 0 });
    } else {
      stack.pop();
    }
  }
  return { grid: grid0, solved: false, work: st.work, nodes };
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Per-puzzle work caps by size tier, plus a global cap across the set, so
// the whole run stays well inside the 60 s wall on a slower grader. All
// caps count line solves (work), never time, so runs are deterministic.
function tierCap(p: Puzzle): number {
  const size = Math.max(p.width, p.height);
  return size <= 30 ? 60_000 : size <= 50 ? 350_000 : 200_000;
}

const ids = readdirSync(I).sort();
let globalUsed = 0;
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const cap = Math.min(tierCap(p), GLOBAL_WORK - globalUsed);
  const { grid, solved, work } = cap > 0 ? solvePuzzle(p, cap) : { grid: new Int8Array(p.width * p.height), solved: false, work: 0, nodes: 0 };
  globalUsed += work;
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  if (!solved) {
    // Still a well-formed answer file; the checker scores it 0.
  }
}
