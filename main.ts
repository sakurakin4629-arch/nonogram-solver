// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Method (written from scratch for this competition): exact line solving via
// forward/backward dynamic programming to a fixed point, single-cell probing
// (each unknown cell tried both ways; a contradicting value is ruled out,
// cells both trials agree on are set), then depth-first search branching on
// whole-line placements of the line with the fewest completions. Deterministic:
// fixed orders everywhere, work-count budgets only, no clock reads, no
// randomness, no environment reads except the two input/output directories
// the kit's starter reads. Output folders are 0755 and files 0644
// (process.umask) so the grader can read them.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

process.umask(0o22);

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total work budget for the whole set (one work unit is one line solve or one
// placement count). Calibrated so the slowest execution stays well inside the
// 60 s wall: the six smaller practice puzzles use ~90k units in ~1.5 s, and
// each 60-70 puzzle is capped separately below.
const TOTAL_WORK = 3000000;
// A puzzle larger than this (cells) gets at most BIG_WORK units: the 60-70
// tier has tens of thousands of placements per line at the root, so a full
// search cannot finish in budget; the cap buys a bounded scan of its most
// constrained line's first placements without starving the rest.
const BIG_CELLS = 2500;
const BIG_WORK = 60000;
// Per-puzzle share caps by tier, so a harder scored draw cannot make the
// total work (and wall time) blow up: the 15-30 tier needs only hundreds of
// units in practice, the 40-50 tier up to ~76k, and the large tier is capped
// separately. The caps bind before TOTAL_WORK, which is only a backstop.
function shareCap(puz: Puzzle): number {
  const cells = puz.W * puz.H;
  if (cells <= 800) return 20000;
  if (cells <= BIG_CELLS) return 300000;
  return BIG_WORK;
}
// Probing (cell trials) only runs on the smaller tiers (at most BIG_CELLS
// cells): on a near-blank 60-70 grid it determines almost nothing for tens
// of thousands of work units, while on the smaller tiers it is what cracks
// the puzzle. The guard is on puzzle size, not on the unknown count: after
// propagation alone a medium puzzle still shows most cells unknown, yet
// probing it resolves nearly all of them.
const PROBE_MAX_CELLS = BIG_CELLS;
// Line branching enumerates at most this many placements of the chosen line
// when the puzzle is large (a bounded scan of its most constrained line's
// first placements); small puzzles always stay complete because their
// counts are far below this.
const PLACEMENT_CAP = 2000;
// Branch on a whole line only while its placement count is at most this:
// a small branching factor is what cracks the small and medium tiers (a
// larger one explodes the tree, since every placement spawns a subtree
// that probes). Above it, small puzzles branch on one cell instead.
const LINE_CAP = 16;
// Recursion depth guard (a branch sets a whole line, so real depths are far
// below this; it only guards against a pathological stack overflow).
const MAX_DEPTH = 1000;

interface Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);

function verify(puz: Puzzle, grid: Int8Array): boolean {
  const { W, H } = puz;
  for (let y = 0; y < H; y++) if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), puz.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), puz.cols[x])) return false;
  }
  return true;
}

// Scratch tables for one puzzle's line DP. fwd/bwd are flat arrays indexed
// [j * stride + i]; cnt is the placement-count table.
class Tables {
  maxL: number;
  maxK: number;
  W1: number;
  W2: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Uint32Array;
  filledBefore: Int32Array;
  emptyBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.W1 = maxL + 1;
    this.W2 = maxL + 2;
    this.fwd = new Uint8Array((maxK + 1) * this.W1);
    this.bwd = new Uint8Array((maxK + 1) * this.W2);
    this.cnt = new Uint32Array((maxK + 1) * this.W1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.emptyBefore = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
  }

  prefixes(line: Int8Array, L: number): void {
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    fb[0] = 0;
    eb[0] = 0;
    for (let i = 0; i < L; i++) {
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    }
  }

  // Compute fwd/bwd feasibility tables for `line` against `clue`.
  // fwd[j][i]: the first j blocks fit in [0, i). bwd[j][i]: blocks j.. fit
  // in [i, L). Returns false when no placement fits (contradiction).
  compute(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = this.W1;
    const W2 = this.W2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    this.prefixes(line, L);
    const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
    const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    // Boundary cells the loops below never write but do read: fwd[j][0] is 0
    // for j >= 1 (no block fits in an empty range) and bwd[j][L] is 0 for
    // j < k (blocks remain but no cells remain). They must be set explicitly:
    // a shared Tables instance would otherwise keep a stale 1 from an
    // earlier call, which the bwd "cell empty" step then propagates left.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // One line solved exactly: writes every cell all placements agree on into
  // `out`, returns false on contradiction. Requires compute() first.
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = this.W1;
    const W2 = this.W2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eb = this.emptyBefore;
    const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
    if (!this.compute(line, clue)) return false;
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      if (line[c] === EMPTY) {
        out[c] = EMPTY;
        continue;
      }
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of placements of `clue` on `line`, capped at cap+1 (cap+1 means "> cap").
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W1 = this.W1;
    const cnt = this.cnt;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    this.prefixes(line, L);
    const lim = cap + 1;
    for (let i = 0; i <= L; i++) cnt[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) cnt[j * W1] = 0; // no block fits in an empty range
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > lim ? lim : v;
      }
    }
    return cnt[k * W1 + L];
  }

  // Placements (up to `limit`) of `clue` on `line`, each a full line
  // assignment (Int8Array of FILLED/EMPTY), in deterministic order.
  // Requires compute() first.
  enumeratePlacements(line: Int8Array, clue: number[], limit: number, outList: Int8Array[]): void {
    const L = line.length;
    const k = clue.length;
    const W1 = this.W1;
    const W2 = this.W2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    const assign = new Int8Array(L);
    const rec = (j: number, pos: number): void => {
      if (outList.length >= limit) return;
      if (j === k) {
        if (fb[L] - fb[pos] === 0) {
          for (let c = pos; c < L; c++) assign[c] = EMPTY;
          outList.push(assign.slice());
        }
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (fb[s] - fb[pos] > 0) break; // a FILLED cell in the empty gap: larger s only worse
        if (eb[s + len] - eb[s] > 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let c = pos; c < s; c++) assign[c] = EMPTY;
        for (let c = s; c < e; c++) assign[c] = FILLED;
        if (j === k - 1) {
          if (fb[L] - fb[e] === 0) {
            for (let c = e; c < L; c++) assign[c] = EMPTY;
            outList.push(assign.slice());
          }
        } else {
          assign[e] = EMPTY;
          rec(j + 1, e + 1);
        }
        if (outList.length >= limit) return;
      }
    };
    rec(0, 0);
  }
}

interface Work {
  used: number;
  budget: number;
  out: boolean;
}

// Line solving to a fixed point on `grid` (in place). dr/dc: initial dirty
// rows/cols (null = all dirty). Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(puz: Puzzle, grid: Int8Array, T: Tables, st: Work, dr: Uint8Array | null = null, dc: Uint8Array | null = null): string {
  const { W, H } = puz;
  const rowDirty = dr ?? new Uint8Array(H).fill(1);
  const colDirty = dc ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++st.used > st.budget) {
        st.out = true;
        return 'stuck';
      }
      if (!T.solveLine(rowBuf, puz.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++st.used > st.budget) {
        st.out = true;
        return 'stuck';
      }
      if (!T.solveLine(colBuf, puz.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

// Single-cell probing: each unknown cell tried both ways; a contradicting
// value is ruled out, cells both trials agree on are set. Repeats until no
// movement. Skipped (plain propagation) while the grid is near-blank, where
// it determines almost nothing for its cost.
function probe(puz: Puzzle, grid: Int8Array, T: Tables, st: Work): string {
  let r = propagate(puz, grid, T, st);
  if (r !== 'stuck') return r;
  if (puz.W * puz.H > PROBE_MAX_CELLS) return 'stuck';
  const { W, H } = puz;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (st.out) return 'stuck';
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const dr = new Uint8Array(H);
      dr[y] = 1;
      const dc = new Uint8Array(W);
      dc[x] = 1;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const rA = propagate(puz, gA, T, st, dr.slice(), dc.slice());
      if (st.out) return 'stuck';
      if (rA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const rB = propagate(puz, gB, T, st, dr.slice(), dc.slice());
      if (st.out) return 'stuck';
      if (rB === 'solved' && rA === 'contradiction') {
        grid.set(gB);
        return 'solved';
      }
      if (rA === 'contradiction' && rB === 'contradiction') return 'contradiction';
      if (rA === 'contradiction') {
        grid.set(gB);
        moved = true;
      } else if (rB === 'contradiction') {
        grid.set(gA);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const rr = propagate(puz, grid, T, st);
          if (rr !== 'stuck') return rr;
        }
      }
    }
  }
  return 'stuck';
}

interface Branch {
  kind: 'line' | 'cell';
  isRow: boolean;
  index: number;
  placements: Int8Array[];
  cell: number;
}

// The branch for a stuck grid: the line (row/col) with the fewest
// placements. A small count branches on the whole line; a large count
// branches on one cell of the most constrained line (small puzzles) or
// scans the line's first placements (large puzzles, where a single cell
// gives propagation no grip at all).
function chooseBranch(puz: Puzzle, grid: Int8Array, T: Tables, st: Work): Branch | null {
  const { W, H } = puz;
  const COUNT_CAP = 200000;
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIndex = -1;
  let bestUnk = Infinity;
  let bestFirstCell = -1;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    let unk = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      rowBuf[x] = grid[y * W + x];
      if (rowBuf[x] === UNKNOWN) {
        unk++;
        if (first < 0) first = y * W + x;
      }
    }
    if (unk === 0) continue;
    if (unk < bestUnk) {
      bestUnk = unk;
      bestFirstCell = first;
    }
    const c = T.countPlacements(rowBuf, puz.rows[y], COUNT_CAP);
    if (++st.used > st.budget) {
      st.out = true;
      return null;
    }
    if (c >= 2 && c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIndex = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      colBuf[y] = grid[y * W + x];
      if (colBuf[y] === UNKNOWN) {
        unk++;
        if (first < 0) first = y * W + x;
      }
    }
    if (unk === 0) continue;
    if (unk < bestUnk) {
      bestUnk = unk;
      bestFirstCell = first;
    }
    const c = T.countPlacements(colBuf, puz.cols[x], COUNT_CAP);
    if (++st.used > st.budget) {
      st.out = true;
      return null;
    }
    if (c >= 2 && c < bestCount) {
      bestCount = c;
      bestIsRow = false;
      bestIndex = x;
    }
  }
  if (bestIndex < 0) return null;
  const big = W * H > BIG_CELLS;
  if (bestCount > LINE_CAP && !big) {
    return { kind: 'cell', isRow: false, index: -1, placements: [], cell: bestFirstCell };
  }
  const len = bestIsRow ? W : H;
  const line = new Int8Array(len);
  if (bestIsRow) for (let x = 0; x < W; x++) line[x] = grid[bestIndex * W + x];
  else for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIndex];
  const clue = bestIsRow ? puz.rows[bestIndex] : puz.cols[bestIndex];
  if (!T.compute(line, clue)) return null; // cannot happen after propagation
  if (++st.used > st.budget) {
    st.out = true;
    return null;
  }
  const placements: Int8Array[] = [];
  T.enumeratePlacements(line, clue, Math.min(bestCount, PLACEMENT_CAP), placements);
  return { kind: 'line', isRow: bestIsRow, index: bestIndex, placements, cell: -1 };
}

function writeLine(grid: Int8Array, puz: Puzzle, isRow: boolean, index: number, placement: Int8Array): void {
  const { W, H } = puz;
  if (isRow) for (let x = 0; x < W; x++) grid[index * W + x] = placement[x];
  else for (let y = 0; y < H; y++) grid[y * W + index] = placement[y];
}

// Depth-first search for one solution. Returns the solved grid, or the
// root-propagated partial grid when the budget runs out or no solution was
// found within it (a partial grid scores 0, like a blank one, but is the
// most complete answer available).
function search(puz: Puzzle, T: Tables, budget: number): { grid: Int8Array; solved: boolean } {
  const st: Work = { used: 0, budget, out: false };
  const start = new Int8Array(puz.W * puz.H);
  let solution: Int8Array | null = null;
  const visit = (g: Int8Array, depth: number): void => {
    if (solution || st.out || depth > MAX_DEPTH) return;
    const r = probe(puz, g, T, st);
    if (st.out) return;
    if (r === 'contradiction') return;
    if (r === 'solved') {
      solution = g;
      return;
    }
    const br = chooseBranch(puz, g, T, st);
    if (st.out || !br) return;
    if (br.kind === 'cell') {
      for (const v of [FILLED, EMPTY]) {
        const g2 = g.slice();
        g2[br.cell] = v;
        visit(g2, depth + 1);
        if (solution || st.out) return;
      }
      return;
    }
    for (const p of br.placements) {
      const g2 = g.slice();
      writeLine(g2, puz, br.isRow, br.index, p);
      visit(g2, depth + 1);
      if (solution || st.out) return;
    }
  };
  // Root propagation first, so an unsolved puzzle still answers with its
  // line-solved cells rather than a blank grid.
  const root = start.slice();
  propagate(puz, root, T, st);
  visit(root, 0);
  return { grid: solution ?? root, solved: solution !== null };
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puz.H; y++) {
    let row = '';
    for (let x = 0; x < puz.W; x++) row += grid[y * puz.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
// Solve smallest first so the reliably solvable puzzles bank their points
// before the large tier spends the remaining budget.
const puzzles = ids.map((id) => ({ id, puz: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.puz.W * a.puz.H - b.puz.W * b.puz.H || (a.id < b.id ? -1 : 1));
let workLeft = TOTAL_WORK;
for (let n = 0; n < puzzles.length; n++) {
  const { id, puz } = puzzles[n];
  const remaining = puzzles.length - n;
  let share = Math.floor(workLeft / remaining);
  const cap = shareCap(puz);
  if (share > cap) share = cap;
  const maxK = Math.max(...puz.rows.map((c) => c.length), ...puz.cols.map((c) => c.length));
  const T = new Tables(Math.max(puz.W, puz.H), maxK);
  const { grid } = search(puz, T, share);
  // Re-count the work this puzzle actually spent by re-running is impossible
  // without a clock; instead the budget is enforced inside search, and the
  // share handed out here is an upper bound on what it could spend. Track
  // the bound, not the spend, so the split stays deterministic.
  workLeft -= share;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
