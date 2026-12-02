// Nonogram solver: exact line DP to a fixed point, a probing round over every unknown cell
// (a value whose propagation contradicts is ruled out), then deterministic depth-first search.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;
const CAP = 1073741824;

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Line solves done so far: the work unit the search is budgeted in.
let work = 0;
let workCap = Infinity;

// Scratch for the line DP, sized for the longest line of the current puzzle.
let stride = 1, G, H, C, canFill, canEmpty;

function reserve(maxN) {
  const s = maxN + 1;
  if (s === stride) return;
  stride = s;
  const cap = (maxN + 1) * s;
  G = new Uint8Array(cap);
  H = new Uint8Array(cap);
  C = new Int32Array(cap);
  canFill = new Uint8Array(maxN);
  canEmpty = new Uint8Array(maxN);
}

/**
 * Solve one line in place: `st` holds UNK/FIL/EMP per cell, forced cells are written back.
 * Returns the number of consistent packings (capped), or -1 when no packing fits the state.
 */
function lineSolve(n, clue, st) {
  work++;
  const s = stride, m = clue.length;
  const total = (m + 1) * s;
  G.fill(0, 0, total);
  H.fill(0, 0, total);
  C.fill(0, 0, total);
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);

  // H[j][i]: blocks j.. fit in cells i.. ; C counts those packings.
  H[m * s + n] = 1;
  C[m * s + n] = 1;
  let seen = 0;
  for (let i = n - 1; i >= 0; i--) {
    if (st[i] === FIL) seen = 1;
    if (!seen) { H[m * s + i] = 1; C[m * s + i] = 1; }
  }
  for (let j = m - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n; i >= 0; i--) {
      let h = 0, c = 0;
      if (i < n && st[i] !== FIL && H[j * s + i + 1]) { h = 1; c = C[j * s + i + 1]; }
      if (i + len <= n) {
        let ok = true;
        for (let k = i; k < i + len; k++) if (st[k] === EMP) { ok = false; break; }
        if (ok && (i + len === n || st[i + len] !== FIL)) {
          const idx = i + len === n ? n : i + len + 1;
          if (H[(j + 1) * s + idx]) { h = 1; c += C[(j + 1) * s + idx]; }
        }
      }
      if (h) { H[j * s + i] = 1; C[j * s + i] = c > CAP ? CAP : c; }
    }
  }
  if (!H[0]) return -1;

  // G[j][i]: blocks 0..j-1 are placed and cell i is the next free one.
  G[0] = 1;
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let i = 0; i <= n; i++) {
      if (!G[j * s + i]) continue;
      if (i < n && st[i] !== FIL) G[j * s + i + 1] = 1;
      if (i + len <= n) {
        let ok = true;
        for (let k = i; k < i + len; k++) if (st[k] === EMP) { ok = false; break; }
        if (ok && (i + len === n || st[i + len] !== FIL)) {
          G[(j + 1) * s + (i + len === n ? n : i + len + 1)] = 1;
        }
      }
    }
  }

  // A block placement counts only if the prefix reaches it, it fits here, and the suffix can finish.
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let i = 0; i + len <= n; i++) {
      if (!G[j * s + i]) continue;
      let ok = true;
      for (let k = i; k < i + len; k++) if (st[k] === EMP) { ok = false; break; }
      if (!ok || (i + len < n && st[i + len] === FIL)) continue;
      if (!H[(j + 1) * s + (i + len === n ? n : i + len + 1)]) continue;
      for (let k = i; k < i + len; k++) canFill[k] = 1;
      if (i + len < n) canEmpty[i + len] = 1; // the separator after the block
    }
  }
  // All blocks placed: everything still to the right can be empty.
  for (let i = 0; i < n; i++) if (G[m * s + i] && st[i] !== FIL) G[m * s + i + 1] = 1;
  for (let j = 0; j <= m; j++) {
    for (let i = 0; i < n; i++) {
      if (G[j * s + i] && st[i] !== FIL && H[j * s + i + 1]) canEmpty[i] = 1;
    }
  }

  for (let i = 0; i < n; i++) {
    if (canFill[i]) {
      if (!canEmpty[i]) st[i] = FIL;
    } else if (canEmpty[i]) {
      st[i] = EMP;
    } else return -1;
  }
  return Math.min(C[0], CAP);
}

function makeCtx(grid, W, HT, rows, cols) {
  return {
    grid, W, HT, rows, cols,
    buf: new Uint8Array(Math.max(W, HT)),
    queue: [], inQueue: new Uint8Array(HT + W),
    rowCnt: new Int32Array(HT), colCnt: new Int32Array(W),
    rowUnk: new Int32Array(HT), colUnk: new Int32Array(W),
    dirty: [], unknown: 0,
  };
}

/** Solve line `id` (0..HT-1 rows, HT..HT+W-1 columns). Returns cells changed, or -1. */
function solveAt(ctx, id) {
  const { grid, W, HT, rows, cols, buf } = ctx;
  const isRow = id < HT;
  const clue = isRow ? rows[id] : cols[id - HT];
  const n = isRow ? W : HT;
  const base = isRow ? id * W : id - HT;
  const step = isRow ? 1 : W;
  let off = base;
  for (let i = 0; i < n; i++, off += step) buf[i] = grid[off];
  const r = lineSolve(n, clue, buf);
  if (r < 0) return -1;
  if (isRow) ctx.rowCnt[id] = r; else ctx.colCnt[id - HT] = r;
  ctx.dirty.length = 0;
  let changed = 0;
  off = base;
  for (let i = 0; i < n; i++, off += step) {
    if (buf[i] !== grid[off]) {
      grid[off] = buf[i];
      changed++;
      ctx.dirty.push(isRow ? HT + i : i);
    }
  }
  return changed;
}

/** Propagate to a fixed point, starting from `seed` lines (all of them when seed is null). */
function propagate(ctx, seed, count = true) {
  const { HT, W, queue, inQueue } = ctx;
  const total = HT + W;
  queue.length = 0;
  if (seed) {
    for (let k = 0; k < seed.length; k++) {
      const id = seed[k];
      if (!inQueue[id]) { inQueue[id] = 1; queue.push(id); }
    }
  } else {
    for (let id = 0; id < total; id++) { queue.push(id); inQueue[id] = 1; }
  }
  while (queue.length) {
    const id = queue.pop();
    inQueue[id] = 0;
    const changed = solveAt(ctx, id);
    if (changed === -1) { inQueue.fill(0); return false; }
    if (changed === 0) continue;
    for (let k = 0; k < ctx.dirty.length; k++) {
      const o = ctx.dirty[k];
      if (!inQueue[o]) { inQueue[o] = 1; queue.push(o); }
    }
  }
  if (!count) return true;
  ctx.rowUnk.fill(0, 0, HT);
  ctx.colUnk.fill(0, 0, W);
  let unknown = 0;
  for (let y = 0; y < HT; y++) {
    for (let x = 0; x < W; x++) {
      if (ctx.grid[y * W + x] === UNK) { ctx.rowUnk[y]++; ctx.colUnk[x]++; unknown++; }
    }
  }
  ctx.unknown = unknown;
  return true;
}

/** All consistent packings of line `id`, at most `limit` of them. */
function placementsOf(ctx, id, limit) {
  const { grid, W, HT, rows, cols } = ctx;
  const isRow = id < HT;
  const clue = isRow ? rows[id] : cols[id - HT];
  const n = isRow ? W : HT;
  const st = new Uint8Array(n);
  let off = isRow ? id * W : id - HT;
  const step = isRow ? 1 : W;
  for (let i = 0; i < n; i++, off += step) st[i] = grid[off];
  const out = [];
  const cur = new Uint8Array(n);
  const rec = (j, i, need) => {
    if (out.length >= limit) return;
    if (j === clue.length) {
      for (let k = i; k < n; k++) if (st[k] === FIL) return;
      for (let k = i; k < n; k++) cur[k] = EMP;
      out.push(cur.slice());
      for (let k = i; k < n; k++) cur[k] = UNK;
      return;
    }
    if (n - i < need) return;
    const len = clue[j];
    if (i + len <= n) {
      let ok = true;
      for (let k = i; k < i + len; k++) if (st[k] === EMP) { ok = false; break; }
      if (ok && (i + len === n || st[i + len] !== FIL)) {
        for (let k = i; k < i + len; k++) cur[k] = FIL;
        if (i + len < n) cur[i + len] = EMP;
        rec(j + 1, i + len === n ? n : i + len + 1, need - len - (j + 1 < clue.length ? 1 : 0));
        for (let k = i; k < i + len; k++) cur[k] = UNK;
        if (i + len < n) cur[i + len] = UNK;
      }
    }
    if (i < n && st[i] !== FIL) { cur[i] = EMP; rec(j, i + 1, need); cur[i] = UNK; }
  };
  rec(0, 0, clue.reduce((a, b) => a + b, 0));
  return out;
}

const MAX_ENUMERATE = 64;
const KIDS = 4;

/**
 * Probe every unknown cell: a value whose propagation contradicts cannot hold. Each probe
 * propagates only from the two lines through the cell, so a deduction is cheap.
 */
function probe(ctx, scratch) {
  const { W, HT } = ctx;
  let deduced = 0;
  for (let y = 0; y < HT; y++) {
    for (let x = 0; x < W; x++) {
      const at = y * W + x;
      if (ctx.grid[at] !== UNK) continue;
      if (work > workCap) return deduced;
      const lines = [y, HT + x];
      scratch.grid.set(ctx.grid);
      scratch.grid[at] = FIL;
      if (!propagate(scratch, lines, false)) {
        ctx.grid[at] = EMP;
        if (!propagate(ctx, lines, false)) return -1;
        deduced++;
        continue;
      }
      scratch.grid.set(ctx.grid);
      scratch.grid[at] = EMP;
      if (!propagate(scratch, lines, false)) {
        ctx.grid[at] = FIL;
        if (!propagate(ctx, lines, false)) return -1;
        deduced++;
      }
    }
  }
  return deduced;
}

/** Branch candidates: the line with the fewest packings, and its packs (or a two-way cell split). */
function branchSpecs(ctx) {
  const { W, HT } = ctx;
  let pick = -1, best = Infinity;
  for (let y = 0; y < HT; y++) if (ctx.rowUnk[y] > 0 && ctx.rowCnt[y] < best) { best = ctx.rowCnt[y]; pick = y; }
  for (let x = 0; x < W; x++) if (ctx.colUnk[x] > 0 && ctx.colCnt[x] < best) { best = ctx.colCnt[x]; pick = HT + x; }
  if (pick < 0) return null;

  const isRow = pick < HT;
  const n = isRow ? W : HT;
  const base = isRow ? pick * W : pick - HT;
  const step = isRow ? 1 : W;

  let list;
  if (best <= MAX_ENUMERATE) {
    list = placementsOf(ctx, pick, best);
  } else {
    // Cheap alternative: split the first unknown cell of that line in two.
    let pos = -1, off = base;
    for (let i = 0; i < n; i++, off += step) if (ctx.grid[off] === UNK) { pos = i; break; }
    if (pos < 0) return null;
    const a = new Uint8Array(n).fill(UNK), b = new Uint8Array(n).fill(UNK);
    a[pos] = FIL;
    b[pos] = EMP;
    list = [a, b];
  }
  return { base, step, n, list };
}

/** Apply one branch packing to a copy of the grid. */
function childGrid(ctx, specs, p) {
  const g = ctx.grid.slice();
  let off = specs.base;
  for (let i = 0; i < specs.n; i++, off += specs.step) if (p[i] !== UNK) g[off] = p[i];
  return g;
}

/**
 * Depth-first search over the packings of the most constrained line. Every candidate is probed
 * with one propagation before it is entered, so a dead branch costs one propagation and only
 * survivors become children.
 */
function search(root, cap) {
  const stack = [{ ctx: root, kids: null, next: 0 }];
  let nodes = 0;
  while (stack.length) {
    if (work > workCap) return null;
    const f = stack[stack.length - 1];
    if (!f.kids) {
      if (!propagate(f.ctx, null)) { stack.pop(); continue; }
      if (f.ctx.unknown === 0) return f.ctx.grid;
      const specs = branchSpecs(f.ctx);
      if (!specs || specs.list.length === 0) { stack.pop(); continue; }
      f.kids = [];
      for (let i = 0; i < specs.list.length; i++) {
        if (nodes >= cap) return null;
        nodes++;
        const child = makeCtx(childGrid(f.ctx, specs, specs.list[i]), f.ctx.W, f.ctx.HT, f.ctx.rows, f.ctx.cols);
        if (propagate(child, null)) f.kids.push(child);
        if (f.kids.length >= KIDS) break; // shortcut: at most KIDS survivors kept per node
      }
      f.next = 0;
      if (f.kids.length === 0) { stack.pop(); continue; }
    }
    if (f.next >= f.kids.length) { stack.pop(); continue; }
    stack.push({ ctx: f.kids[f.next++], kids: null, next: 0 });
  }
  return null;
}

/** True when every row and column clue is satisfied. */
function check(grid, W, HT, rows, cols) {
  const runs = (get, n, clue) => {
    const got = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FIL) run++;
      else if (run) { got.push(run); run = 0; }
    }
    if (run) got.push(run);
    return got.length === clue.length && got.every((v, i) => v === clue[i]);
  };
  for (let y = 0; y < HT; y++) if (!runs((x) => grid[y * W + x], W, rows[y])) return false;
  for (let x = 0; x < W; x++) if (!runs((y) => grid[y * W + x], HT, cols[x])) return false;
  return true;
}

function parse(text) {
  const lines = text.split('\n');
  const [W, HT] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    W, HT,
    rows: lines.slice(1, 1 + HT).map(clue),
    cols: lines.slice(1 + HT, 1 + HT + W).map(clue),
  };
}

function render(grid, W, HT) {
  const out = [];
  for (let y = 0; y < HT; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FIL ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const all = readdirSync(IN).sort();
let budget = 900000; // line solves for the whole set: the run is bounded by work, not by the clock
for (let index = 0; index < all.length; index++) {
  const id = all[index];
  const workStart = work;
  const allowance = Math.max(80000, Math.floor(budget / (all.length - index)));
  workCap = work + allowance;
  let text;
  try {
    text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const { W, HT, rows, cols } = parse(text);
  reserve(Math.max(W, HT));

  const ctx = makeCtx(new Int8Array(W * HT), W, HT, rows, cols);
  const scratch = makeCtx(new Int8Array(W * HT), W, HT, rows, cols);
  let best = null;
  if (propagate(ctx, null)) {
    for (let round = 0; round < 8 && ctx.unknown > 0; round++) {
      const d = probe(ctx, scratch);
      if (d <= 0) break;
      propagate(ctx, null);
      if (ctx.unknown === 0) break;
    }
    if (ctx.unknown === 0 && check(ctx.grid, W, HT, rows, cols)) best = ctx.grid;
    else {
      const found = search(makeCtx(ctx.grid.slice(), W, HT, rows, cols), 4000);
      if (found && check(found, W, HT, rows, cols)) best = found;
    }
  }
  if (!best) best = ctx.grid; // out of budget: unresolved cells stay empty
  budget = Math.max(0, budget - (work - workStart));
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), render(best, W, HT));
}
