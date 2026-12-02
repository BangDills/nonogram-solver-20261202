// Nonogram solver: exact line DP to a fixed point, probing ordered by the fewest line
// completions, then a lazy depth-first search over the completions of the most constrained line.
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
  const rowUnk = new Int32Array(HT), colUnk = new Int32Array(W);
  let unknown = 0;
  for (let y = 0; y < HT; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNK) { rowUnk[y]++; colUnk[x]++; unknown++; }
    }
  }
  return {
    grid, W, HT, rows, cols,
    buf: new Uint8Array(Math.max(W, HT)),
    queue: [], inQueue: new Uint8Array(HT + W),
    rowCnt: new Int32Array(HT).fill(1), colCnt: new Int32Array(W).fill(1),
    rowUnk, colUnk, dirty: [], unknown,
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
      if (grid[off] === UNK) {
        ctx.unknown--;
        if (isRow) { ctx.rowUnk[id]--; ctx.colUnk[i]--; }
        else { ctx.colUnk[id - HT]--; ctx.rowUnk[i]--; }
      }
      grid[off] = buf[i];
      changed++;
      ctx.dirty.push(isRow ? HT + i : i);
    }
  }
  return changed;
}

/** Propagate to a fixed point, starting from `seed` lines (all of them when seed is null). */
function propagate(ctx, seed) {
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
  return true;
}

/**
 * Probe unknown cells, the ones whose two lines have the fewest completions first: a value
 * whose propagation contradicts cannot hold, so the other one is fixed for good.
 */
function probe(ctx, scratch) {
  const { W, HT } = ctx;
  const cand = [];
  for (let y = 0; y < HT; y++) {
    if (!ctx.rowUnk[y]) continue;
    for (let x = 0; x < W; x++) {
      if (ctx.grid[y * W + x] !== UNK) continue;
      const c = Math.min(ctx.rowCnt[y], ctx.colCnt[x]);
      cand.push([c, y * W + x]);
    }
  }
  cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let deduced = 0;
  for (let k = 0; k < cand.length; k++) {
    if (work > workCap) break;
    const at = cand[k][1];
    if (ctx.grid[at] !== UNK) continue;
    const y = (at / W) | 0, x = at - y * W;
    const lines = [y, HT + x];
    scratch.grid.set(ctx.grid);
    scratch.grid[at] = FIL;
    if (!propagate(scratch, lines)) {
      ctx.grid[at] = EMP;
      if (!propagate(ctx, lines)) return -1;
      deduced++;
      continue;
    }
    scratch.grid.set(ctx.grid);
    scratch.grid[at] = EMP;
    if (!propagate(scratch, lines)) {
      ctx.grid[at] = FIL;
      if (!propagate(ctx, lines)) return -1;
      deduced++;
    }
  }
  return deduced;
}

/**
 * Call `apply` with every completion of line `id` that fits the current state, in a fixed
 * order (blocks leftmost first), until `apply` returns true or the work budget ends.
 */
function eachCompletion(ctx, id, apply) {
  const { grid, W, HT, rows, cols } = ctx;
  const isRow = id < HT;
  const n = isRow ? W : HT;
  const clue = isRow ? rows[id] : cols[id - HT];
  const base = isRow ? id * W : id - HT;
  const step = isRow ? 1 : W;
  const st = new Uint8Array(n), cur = new Uint8Array(n);
  let off = base;
  for (let i = 0; i < n; i++, off += step) st[i] = grid[off];
  let stop = false;
  const rec = (j, i, need) => {
    if (stop || work > workCap) return;
    if (j === clue.length) {
      for (let k = i; k < n; k++) { if (st[k] === FIL) return; cur[k] = EMP; }
      stop = apply(cur, base, step, n);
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
        if (stop) return;
      }
    }
    if (i < n && st[i] !== FIL) { cur[i] = EMP; rec(j, i + 1, need); cur[i] = UNK; }
  };
  rec(0, 0, clue.reduce((a, b) => a + b, 0));
  return stop;
}

/** Depth-first search: branch on the line with the fewest completions, one completion at a time. */
function search(grid, W, HT, rows, cols, seed) {
  const ctx = makeCtx(grid, W, HT, rows, cols);
  if (!propagate(ctx, seed)) return null;
  if (ctx.unknown === 0) return ctx.grid;
  let pick = -1, best = Infinity;
  for (let y = 0; y < HT; y++) if (ctx.rowUnk[y] > 0 && ctx.rowCnt[y] < best) { best = ctx.rowCnt[y]; pick = y; }
  for (let x = 0; x < W; x++) if (ctx.colUnk[x] > 0 && ctx.colCnt[x] < best) { best = ctx.colCnt[x]; pick = HT + x; }
  if (pick < 0) return null;
  let found = null;
  eachCompletion(ctx, pick, (p, base, step, n) => {
    const g = ctx.grid.slice();
    for (let i = 0, off = base; i < n; i++, off += step) g[off] = p[i];
    found = search(g, W, HT, rows, cols, null);
    return found !== null || work > workCap;
  });
  return found;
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
let budget = 700000; // line solves for the whole set: the run is bounded by work, not by the clock
for (let index = 0; index < all.length; index++) {
  const id = all[index];
  const workStart = work;
  const allowance = Math.max(50000, Math.floor(budget / (all.length - index)));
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
  const scratch = makeCtx(ctx.grid.slice(), W, HT, rows, cols);
  let best = null;
  if (propagate(ctx, null)) {
    for (let round = 0; round < 6 && ctx.unknown > 0; round++) {
      const d = probe(ctx, scratch);
      if (d <= 0) break;
      propagate(ctx, null);
    }
    if (ctx.unknown === 0) {
      if (check(ctx.grid, W, HT, rows, cols)) best = ctx.grid;
    } else {
      const found = search(ctx.grid.slice(), W, HT, rows, cols, null);
      if (found && check(found, W, HT, rows, cols)) best = found;
    }
  }
  if (!best) best = ctx.grid; // out of budget: unresolved cells stay empty
  budget = Math.max(0, budget - (work - workStart));
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), render(best, W, HT));
}
