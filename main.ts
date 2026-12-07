// main.ts — Rubik's cube solver: Kociemba two-phase search, written from scratch.
// One run answers all 10 instances in /input/<id>/cube.txt (54-letter facelet
// strings, Kociemba order U,R,F,D,L,B) and writes /output/<id>/solution.txt.
//
// Method (first principles):
//  * Cubie model (corner/edge permutation + orientation) with the 18 face moves.
//  * Phase 1 reaches the subgroup G1 = <U,D,R2,L2,F2,B2>: coordinates are corner
//    orientation (2187), edge orientation (2048) and UD-slice edge positions (495).
//    The phase-1 heuristic is the max over three pairwise pruning tables
//    (twist,flip), (twist,slice), (flip,slice), each built by deterministic BFS.
//  * Phase 2 works inside G1: coordinates are corner permutation (40320), edge
//    permutation of the 8 non-slice edges (40320) and slice permutation (24),
//    with BFS pruning tables.
//  * Search: phase-1 solutions are enumerated depth by depth, split by first
//    move for diversity; for each, the G1 state's phase-2 distance is bounded
//    by the pruning tables, and candidates are tried in order of increasing
//    (phase-1 length + phase-2 lower bound) with a phase-2 IDA*.
//  * All budgets are fixed node counts, never the wall clock, so two runs are
//    byte-identical. Move tables are built at runtime from the cube geometry;
//    no tables are committed, so the repository stays tiny.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
const FACES = 'URFDLB';
// The six quarter turns, as cubie permutations and orientation deltas.
// Applying a turn: the cubie now at position `to` came from position cp[to],
// with orientation delta co[to] (corners) / eo[to] (edges).
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];
// Facelet indices (0..53) of each corner / edge position, in Kociemba order.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const OPP = [3, 4, 5, 0, 1, 2]; // opposite face: U<->D, R<->L, F<->B
// Phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2 (move numbers face*3+power).
const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
// Index of the inverse of each phase-2 move (quarter turns invert, halves stay).
const P2INV = [2, 1, 0, 5, 4, 3, 6, 7, 8, 9];
const P2FACE = [0, 0, 0, 3, 3, 3, 1, 4, 2, 5];
const MOVE_NAME = [];
for (let f = 0; f < 6; f++) for (let p = 0; p < 3; p++) MOVE_NAME.push(FACES[f] + ['', '2', "'"][p]);

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK = Array.from({ length: 13 }, () => new Array(13).fill(0));
for (let n = 0; n <= 12; n++) {
  CNK[n][0] = 1;
  CNK[n][n] = 1;
  for (let k = 1; k < n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
}

// Parse a 54-letter facelet string into cubie form.
function parseCube(s) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3 && s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    const c0 = s[fl[ori]];
    const c1 = s[fl[(ori + 1) % 3]];
    const c2 = s[fl[(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      const cc = CORNER_COLOR[k];
      if (cc[0] === c0 && cc[1] === c1 && cc[2] === c2) { j = k; break; }
    }
    cp[i] = j;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const a = s[fl[0]];
    const b = s[fl[1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      const ec = EDGE_COLOR[k];
      if (ec[0] === a && ec[1] === b) { j = k; o = 0; break; }
      if (ec[0] === b && ec[1] === a) { j = k; o = 1; break; }
    }
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ------------------------------------------------------------- coordinates
// twist: corner orientation as a base-3 number over co[0..6] (co[7] is implied).
function twistOf(co) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
}
// flip: edge orientation as a base-2 number over eo[0..10] (eo[11] is implied).
function flipOf(eo) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
}
// slice: combinadic rank of the 4 positions holding UD-slice edges (8..11).
// Solved = 494 (slice edges at positions 8,9,10,11).
function sliceOf(ep) {
  let r = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { r += CNK[i][k + 1]; k++; }
  return r;
}
const SLICE_SOLVED = 494;
// factorial number system over a permutation of 0..n-1.
function permCoord(p, n) {
  let c = 0;
  for (let i = 0; i < n - 1; i++) {
    let s = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) s++;
    c += s * FACT[n - 1 - i];
  }
  return c;
}
function cpOf(cp) { return permCoord(cp, 8); }
function ep8Of(ep) {
  let c = 0;
  for (let i = 0; i < 7; i++) {
    let s = 0;
    for (let j = i + 1; j < 8; j++) if (ep[j] < ep[i]) s++;
    c += s * FACT[7 - i];
  }
  return c;
}
function slicePermOf(ep) {
  let c = 0;
  for (let i = 0; i < 3; i++) {
    let s = 0;
    for (let j = i + 1; j < 4; j++) if (ep[8 + j] < ep[8 + i]) s++;
    c += s * FACT[3 - i];
  }
  return c;
}
// Inverse coordinate maps (representative cubies, other coordinates identity).
function coFromTwist(t) {
  const co = new Array(8);
  let s = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; t = (t / 3) | 0; s += co[i]; }
  co[7] = (3 - (s % 3)) % 3;
  return co;
}
function eoFromFlip(f) {
  const eo = new Array(12);
  let s = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = f & 1; f >>= 1; s += eo[i]; }
  eo[11] = s & 1;
  return eo;
}
function epFromSlice(r) {
  const pos = [];
  let rem = r;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (CNK[p + 1][k] <= rem) p++;
    pos.push(p);
    rem -= CNK[p][k];
  }
  const inSlice = new Array(12).fill(false);
  for (const p of pos) inSlice[p] = true;
  const ep = new Array(12);
  let si = 0;
  let ni = 0;
  for (let i = 0; i < 12; i++) {
    if (inSlice[i]) ep[i] = 8 + (si++);
    else ep[i] = ni++;
  }
  return ep;
}
function permFromCoord(c, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (c / f) | 0;
    c -= idx * f;
    p[i] = avail.splice(idx, 1)[0];
  }
  return p;
}

// ------------------------------------------------------- move application
// Each helper applies one move (face*3+power) to a single cubie array.
const _t8 = new Array(8);
const _t12 = new Array(12);
function applyCp(cp, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  const b = BASIC_CP[f];
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < 8; i++) _t8[i] = cp[b[i]];
    for (let i = 0; i < 8; i++) cp[i] = _t8[i];
  }
}
function applyCo(co, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  const bp = BASIC_CP[f];
  const b = BASIC_CO[f];
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < 8; i++) _t8[i] = (co[bp[i]] + b[i]) % 3;
    for (let i = 0; i < 8; i++) co[i] = _t8[i];
  }
}
function applyEp(ep, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  const b = BASIC_EP[f];
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < 12; i++) _t12[i] = ep[b[i]];
    for (let i = 0; i < 12; i++) ep[i] = _t12[i];
  }
}
function applyEo(eo, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  const bp = BASIC_EP[f];
  const b = BASIC_EO[f];
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < 12; i++) _t12[i] = (eo[bp[i]] + b[i]) & 1;
    for (let i = 0; i < 12; i++) eo[i] = _t12[i];
  }
}
function applyMoveAll(cp, co, ep, eo, m) {
  applyCp(cp, m);
  applyCo(co, m);
  applyEp(ep, m);
  applyEo(eo, m);
}
function replayMoves(cube, moves) {
  const cp = cube.cp.slice();
  const co = cube.co.slice();
  const ep = cube.ep.slice();
  const eo = cube.eo.slice();
  for (const m of moves) applyMoveAll(cp, co, ep, eo, m);
  return { cp, co, ep, eo };
}

// ------------------------------------------------------------- move tables
// twM/flM/slM: how each phase-1 coordinate changes under each of the 18 moves.
// cpM2/epM2/spM2: how each phase-2 coordinate changes under the 10 G1 moves.
const TW_N = 2187;
const FL_N = 2048;
const SL_N = 495;
const CP_N = 40320;
const EP_N = 40320;
const SP_N = 24;
const twM = new Int32Array(TW_N * 18);
const flM = new Int32Array(FL_N * 18);
const slM = new Int32Array(SL_N * 18);
const cpM2 = new Int32Array(CP_N * 10);
const epM2 = new Int32Array(EP_N * 10);
const spM2 = new Int32Array(SP_N * 10);

function buildTables() {
  for (let v = 0; v < TW_N; v++) {
    const co = coFromTwist(v);
    for (let m = 0; m < 18; m++) {
      const c2 = co.slice();
      applyCo(c2, m);
      twM[v * 18 + m] = twistOf(c2);
    }
  }
  for (let v = 0; v < FL_N; v++) {
    const eo = eoFromFlip(v);
    for (let m = 0; m < 18; m++) {
      const e2 = eo.slice();
      applyEo(e2, m);
      flM[v * 18 + m] = flipOf(e2);
    }
  }
  for (let v = 0; v < SL_N; v++) {
    const ep = epFromSlice(v);
    for (let m = 0; m < 18; m++) {
      const e2 = ep.slice();
      applyEp(e2, m);
      slM[v * 18 + m] = sliceOf(e2);
    }
  }
  for (let v = 0; v < CP_N; v++) {
    const cp = permFromCoord(v, 8);
    for (let j = 0; j < 10; j++) {
      const c2 = cp.slice();
      applyCp(c2, P2[j]);
      cpM2[v * 10 + j] = cpOf(c2);
    }
  }
  for (let v = 0; v < EP_N; v++) {
    const ep = permFromCoord(v, 8).concat([8, 9, 10, 11]);
    for (let j = 0; j < 10; j++) {
      const e2 = ep.slice();
      applyEp(e2, P2[j]);
      epM2[v * 10 + j] = ep8Of(e2);
    }
  }
  for (let v = 0; v < SP_N; v++) {
    const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permFromCoord(v, 4).map((x) => x + 8));
    for (let j = 0; j < 10; j++) {
      const e2 = ep.slice();
      applyEp(e2, P2[j]);
      spM2[v * 10 + j] = slicePermOf(e2);
    }
  }
}

// ---------------------------------------------------------- pruning tables
// BFS distances from the solved coordinate, over the move table given.
function bfsPrune(size, start, table, nMoves) {
  const prun = new Int8Array(size).fill(-1);
  const q = new Int32Array(size);
  let qh = 0;
  let qt = 0;
  prun[start] = 0;
  q[qt++] = start;
  while (qh < qt) {
    const s = q[qh++];
    const d = prun[s] + 1;
    const base = s * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = table[base + m];
      if (prun[ns] < 0) {
        prun[ns] = d;
        q[qt++] = ns;
      }
    }
  }
  return prun;
}

// Pairwise phase-1 pruning table over two coordinates at once (BFS on the
// product space). Much stronger than either coordinate alone.
function buildPair(nA, nB, moveA, moveB, startA, startB) {
  const N = nA * nB;
  const prun = new Uint8Array(N).fill(255);
  const q = new Int32Array(N);
  let qh = 0;
  let qt = 0;
  prun[startA * nB + startB] = 0;
  q[qt++] = startA * nB + startB;
  while (qh < qt) {
    const s = q[qh++];
    const d = prun[s] + 1;
    const a = (s / nB) | 0;
    const b = s % nB;
    const ab = a * 18;
    const bb = b * 18;
    for (let m = 0; m < 18; m++) {
      const ni = moveA[ab + m] * nB + moveB[bb + m];
      if (prun[ni] === 255) {
        prun[ni] = d;
        q[qt++] = ni;
      }
    }
  }
  return prun;
}

// Pairwise phase-2 pruning table over two coordinates at once (BFS on the
// product space, using the 10 G1 moves). Much stronger than either alone.
function buildPair2(nA, nB, moveA, moveB, startA, startB) {
  const N = nA * nB;
  const prun = new Uint8Array(N).fill(255);
  const q = new Int32Array(N);
  let qh = 0;
  let qt = 0;
  prun[startA * nB + startB] = 0;
  q[qt++] = startA * nB + startB;
  while (qh < qt) {
    const s = q[qh++];
    const d = prun[s] + 1;
    const a = (s / nB) | 0;
    const b = s % nB;
    const ab = a * 10;
    const bb = b * 10;
    for (let m = 0; m < 10; m++) {
      const ni = moveA[ab + m] * nB + moveB[bb + m];
      if (prun[ni] === 255) {
        prun[ni] = d;
        q[qt++] = ni;
      }
    }
  }
  return prun;
}

let twP;
let flP;
let slP;
let cpP;
let epP;
let spP;
let tfP; // (twist, flip)
let tsP; // (twist, slice)
let fsP; // (flip, slice)
let cpsP; // phase-2 (corner perm, slice perm)
let epsP; // phase-2 (edge perm, slice perm)
// Strong phase-2 lower bound: max over single and pairwise tables.
function h2of(cp, ep, sp) {
  let h = cpP[cp];
  if (epP[ep] > h) h = epP[ep];
  if (spP[sp] > h) h = spP[sp];
  const a = cpsP[cp * 24 + sp];
  if (a > h) h = a;
  const b = epsP[ep * 24 + sp];
  if (b > h) h = b;
  return h;
}

// Phase-1 heuristic: max over the three pairwise tables.
function h1of(tw, fl, sl) {
  const a = tfP[tw * 2048 + fl];
  const b = tsP[tw * 495 + sl];
  const c = fsP[fl * 495 + sl];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

// ------------------------------------------- phase-2 pattern database
// Every G1 state within P2D phase-2 moves of solved, in a hash table keyed by
// (cp, ep, sp). Value: distance in the top bits, shortest move sequence below
// (4 bits per move index, 0..9). A meet-in-the-middle search then only has to
// walk L-P2D moves forward and look the rest up.
const P2D = 7;
const P2CAP = 1 << 21;
const p2keys = new Float64Array(P2CAP).fill(-1);
const p2vals = new Int32Array(P2CAP);
function p2hash(cp, ep, sp) {
  let h = Math.imul(cp + 1, 2654435761);
  h ^= Math.imul(ep + 1, 1597334677);
  h ^= Math.imul(sp + 1, 668265263);
  h ^= h >>> 15;
  h = Math.imul(h, 2246822519);
  h ^= h >>> 13;
  return (h >>> 0) & (P2CAP - 1);
}
function p2key(cp, ep, sp) {
  return (cp * 40320 + ep) * 24 + sp;
}
function p2get(cp, ep, sp) {
  const key = p2key(cp, ep, sp);
  let i = p2hash(cp, ep, sp);
  for (;;) {
    const k = p2keys[i];
    if (k < 0) return -1;
    if (k === key) return p2vals[i];
    i = (i + 1) & (P2CAP - 1);
  }
}
// Insert; returns true when the state was new.
function p2put(cp, ep, sp, val) {
  const key = p2key(cp, ep, sp);
  let i = p2hash(cp, ep, sp);
  for (;;) {
    const k = p2keys[i];
    if (k < 0) {
      p2keys[i] = key;
      p2vals[i] = val;
      return true;
    }
    if (k === key) return false;
    i = (i + 1) & (P2CAP - 1);
  }
}
const P2Q = 1200000;
const qCp = new Int32Array(P2Q);
const qEp = new Int32Array(P2Q);
const qSp = new Int32Array(P2Q);
const qSeq = new Int32Array(P2Q);
const qD = new Uint8Array(P2Q);
function buildP2DB() {
  let qh = 0;
  let qt = 0;
  qCp[qt] = 0;
  qEp[qt] = 0;
  qSp[qt] = 0;
  qSeq[qt] = 0;
  qD[qt] = 0;
  qt++;
  p2put(0, 0, 0, 0);
  while (qh < qt) {
    const cp = qCp[qh];
    const ep = qEp[qh];
    const sp = qSp[qh];
    const seq = qSeq[qh];
    const d = qD[qh];
    qh++;
    if (d >= P2D) continue;
    for (let j = 0; j < 10; j++) {
      const ncp = cpM2[cp * 10 + j];
      const nep = epM2[ep * 10 + j];
      const nsp = spM2[sp * 10 + j];
      const nseq = seq | (j << (4 * d));
      if (p2put(ncp, nep, nsp, ((d + 1) << 28) | nseq)) {
        qCp[qt] = ncp;
        qEp[qt] = nep;
        qSp[qt] = nsp;
        qSeq[qt] = nseq;
        qD[qt] = d + 1;
        qt++;
      }
    }
  }
}

// ------------------------------------------------------------------ search
// Fixed, deterministic budgets (node counts, never the clock).
const ENUM_NODES = 10000000; // phase-1 enumeration budget per cube
const PER_CUBE_NODES = 12000000; // total search budget per cube
const ATTEMPT_NODES = 200000; // node cap for one phase-2 attempt
const FALLBACK_ATTEMPT_NODES = 5000000; // node cap for one fallback attempt
const FALLBACK_NODES = 20000000; // extra budget for the guaranteed fallback
const PER_FIRST = 2000; // phase-1 solutions kept per (depth, first move)
const START_BEST = 22; // only totals below this are improvements
const DBG = !!process.env.SOLVER_DEBUG;

let nodes = 0;
let nodeLimit = 0;
let aborted = false;

// Enumerate phase-1 solutions of exactly `depth` moves (DFS with pruning).
// Skips a move on the same face as the previous one, and skips a move on the
// opposite face when the previous face is the "second" of its pair (D, L, B):
// opposite-face moves commute, so every minimal sequence has a canonical
// representative obeying both rules.
function dfs1(tw, fl, sl, depth, lastFace, path, sols, maxSols) {
  if (sols.length >= maxSols || aborted) return;
  if (depth === 0) {
    if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) sols.push(path.slice());
    return;
  }
  if (h1of(tw, fl, sl) > depth) return;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP[lastFace] && lastFace >= 3) continue;
    if (++nodes >= nodeLimit) { aborted = true; return; }
    path.push(m);
    dfs1(twM[tw * 18 + m], flM[fl * 18 + m], slM[sl * 18 + m], depth - 1, f, path, sols, maxSols);
    path.pop();
    if (sols.length >= maxSols || aborted) return;
  }
}

// Phase-2 search with the pattern database: a forward DFS of at most
// L-P2D moves, with the table supplying the rest. Returns true and appends
// the tail moves to `path` when a solution of length <= L is found.
function dfs2m(cp, ep, sp, depthLeft, L, used, lastFace, path) {
  const v = p2get(cp, ep, sp);
  if (v >= 0) {
    const d = v >>> 28;
    if (used + d <= L) {
      // The table stores the forward sequence (solved -> state); the tail that
      // solves the state is its inverse, in reverse order.
      const seq = v & 0x0fffffff;
      for (let k = d - 1; k >= 0; k--) path.push(P2[P2INV[(seq >>> (4 * k)) & 15]]);
      return true;
    }
    return false; // exact distance known and too long: prune
  }
  if (depthLeft === 0) return false;
  // Not in the table: distance >= P2D+1. Prune with the heuristic too.
  const h = h2of(cp, ep, sp);
  const lb = h > P2D + 1 ? h : P2D + 1;
  if (used + lb > L) return false;
  for (let j = 0; j < 10; j++) {
    const f = P2FACE[j];
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP[lastFace] && lastFace >= 3) continue;
    if (++nodes >= nodeLimit) { aborted = true; return false; }
    path.push(P2[j]);
    if (dfs2m(cpM2[cp * 10 + j], epM2[ep * 10 + j], spM2[sp * 10 + j], depthLeft - 1, L, used + 1, f, path)) return true;
    path.pop();
    if (aborted) return false;
  }
  return false;
}

// One phase-2 attempt (iterative deepening on the total length up to `limit`),
// capped so a single hard state cannot eat the whole budget.
function tryPhase2(cp, ep, sp, h2, limit, cap) {
  const savedLimit = nodeLimit;
  nodeLimit = Math.min(savedLimit, nodes + cap);
  aborted = false;
  let result = null;
  for (let L = h2; L <= limit; L++) {
    const p2 = [];
    if (dfs2m(cp, ep, sp, Math.max(0, L - P2D), L, 0, -1, p2)) { result = p2; break; }
    if (aborted) break;
  }
  nodeLimit = savedLimit;
  aborted = nodes >= nodeLimit;
  return result;
}

// Merge consecutive moves on the same face (e.g. U followed by U2 becomes U').
function simplify(moves) {
  const out = [];
  for (const m of moves) {
    const f = (m / 3) | 0;
    if (out.length > 0 && ((out[out.length - 1] / 3) | 0) === f) {
      const a = (out[out.length - 1] % 3) + 1;
      const b = (m % 3) + 1;
      const t = (a + b) % 4;
      out.pop();
      if (t === 1) out.push(f * 3);
      else if (t === 2) out.push(f * 3 + 1);
      else if (t === 3) out.push(f * 3 + 2);
    } else {
      out.push(m);
    }
  }
  return out;
}

function solveCube(cube) {
  nodes = 0;
  aborted = false;
  nodeLimit = ENUM_NODES;
  const tw0 = twistOf(cube.co);
  const fl0 = flipOf(cube.eo);
  const sl0 = sliceOf(cube.ep);
  const h = h1of(tw0, fl0, sl0);
  // Enumerate phase-1 solutions, split by first move for diversity.
  const cands = [];
  for (let d1 = h; d1 <= 12 && !aborted; d1++) {
    for (let fm = 0; fm < 18 && !aborted; fm++) {
      const sols = [];
      dfs1(twM[tw0 * 18 + fm], flM[fl0 * 18 + fm], slM[sl0 * 18 + fm], d1 - 1, (fm / 3) | 0, [fm], sols, PER_FIRST);
      for (const mv of sols) {
        const g = replayMoves(cube, mv);
        const cp = cpOf(g.cp);
        const ep = ep8Of(g.ep);
        const sp = slicePermOf(g.ep);
        const h2 = h2of(cp, ep, sp);
        cands.push({ mv, d1, cp, ep, sp, h2 });
      }
    }
  }
  // If the enumeration found nothing (budget ran out at the minimal depth),
  // fall back to finding a single phase-1 solution with the full budget.
  if (cands.length === 0) {
    nodeLimit = PER_CUBE_NODES;
    aborted = false;
    for (let d1 = h; d1 <= 12; d1++) {
      const sols = [];
      dfs1(tw0, fl0, sl0, d1, -1, [], sols, 1);
      if (sols.length > 0) {
        const g = replayMoves(cube, sols[0]);
        cands.push({
          mv: sols[0], d1,
          cp: cpOf(g.cp), ep: ep8Of(g.ep), sp: slicePermOf(g.ep),
          h2: h2of(cpOf(g.cp), ep8Of(g.ep), slicePermOf(g.ep)),
        });
        break;
      }
      if (aborted) break;
    }
  }
  if (DBG) {
    const lbs = cands.map(c => c.d1 + c.h2).sort((a, b) => a - b);
    const buckets = {};
    for (const lb of lbs) buckets[lb] = (buckets[lb] || 0) + 1;
    console.error(`enum: nodes=${nodes} cands=${cands.length} lbDist=${JSON.stringify(buckets)}`);
  }
  nodeLimit = PER_CUBE_NODES;
  aborted = nodes >= nodeLimit;
  // Most promising candidates first: smallest lower bound on the total.
  cands.sort((a, b) => (a.d1 + a.h2) - (b.d1 + b.h2) || a.h2 - b.h2 || a.d1 - b.d1);
  let best = null;
  let bestLen = START_BEST;
  for (const c of cands) {
    if (aborted) break;
    if (c.d1 + c.h2 >= bestLen) break; // sorted: nothing later can improve
    const limit = Math.min(18, bestLen - c.d1 - 1);
    if (c.h2 > limit) continue;
    const p2 = tryPhase2(c.cp, c.ep, c.sp, c.h2, limit, ATTEMPT_NODES);
    if (p2) {
      best = simplify(c.mv.concat(p2));
      bestLen = best.length;
    }
  }
  if (!best && cands.length > 0) {
    // Guaranteed fallback: phase-2 to depth 18 always solves a G1 state.
    nodeLimit = nodes + FALLBACK_NODES;
    aborted = false;
    for (const c of cands) {
      const p2 = tryPhase2(c.cp, c.ep, c.sp, c.h2, 18, FALLBACK_ATTEMPT_NODES);
      if (p2) {
        best = simplify(c.mv.concat(p2));
        break;
      }
      if (aborted) break;
    }
  }
  if (DBG) console.error(`solve: bestLen=${best ? best.length : 'NONE'} totalNodes=${nodes}`);
  return best;
}

// ---------------------------------------------------------------------- I/O
buildTables();
twP = bfsPrune(TW_N, 0, twM, 18);
flP = bfsPrune(FL_N, 0, flM, 18);
slP = bfsPrune(SL_N, SLICE_SOLVED, slM, 18);
cpP = bfsPrune(CP_N, 0, cpM2, 10);
epP = bfsPrune(EP_N, 0, epM2, 10);
spP = bfsPrune(SP_N, 0, spM2, 10);
tfP = buildPair(TW_N, FL_N, twM, flM, 0, 0);
tsP = buildPair(TW_N, SL_N, twM, slM, 0, SLICE_SOLVED);
fsP = buildPair(FL_N, SL_N, flM, slM, 0, SLICE_SOLVED);
cpsP = buildPair2(CP_N, SP_N, cpM2, spM2, 0, 0);
epsP = buildPair2(EP_N, SP_N, epM2, spM2, 0, 0);
buildP2DB();

// ---------------------------------------------------------------------- multi-axis
// Solve the same cube with three different phase-1 axes (UD, FB, RL) and keep
// the shortest solution. A change of axis is a whole-cube rotation: the 54
// facelets are permuted by P and the colours are renamed by C, so the
// relabelled cube keeps the standard centres (U,R,F,D,L,B) and stays solvable
// to the solver's standard target state. A plain position-only rotation would
// permute the centres and make the cube unsolvable to that target. Moves found
// in a relabelled frame map back through FM (new face -> original face);
// the turn direction and power are unchanged (a rotation preserves orientation).
// P/C/FM were derived from 3D cube geometry and verified: the solved cube maps
// to itself, and mapped-back solutions were verified to solve the original
// practice cubes with an independent facelet simulator.
const P_FB = [53, 52, 51, 50, 49, 48, 47, 46, 45, 11, 14, 17, 10, 13, 16, 9, 12, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23, 24, 25, 26, 42, 39, 36, 43, 40, 37, 44, 41, 38, 35, 34, 33, 32, 31, 30, 29, 28, 27];
const C_FB = 'BRUFLD'; // new colour for old colour, indexed by U,R,F,D,L,B
const FM_FB = [2, 1, 3, 5, 4, 0];
const P_RL = [42, 39, 36, 43, 40, 37, 44, 41, 38, 6, 3, 0, 7, 4, 1, 8, 5, 2, 24, 21, 18, 25, 22, 19, 26, 23, 20, 15, 12, 9, 16, 13, 10, 17, 14, 11, 33, 30, 27, 34, 31, 28, 35, 32, 29, 47, 50, 53, 46, 49, 52, 45, 48, 51];
const C_RL = 'LUFRDB';
const FM_RL = [1, 3, 2, 4, 0, 5];
function relabelCube(s, P, C) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[P[i]] = C[FACES.indexOf(s[i])];
  return out.join('');
}
function mapMovesBack(moves, FM) {
  return simplify(moves.map((m) => FM[(m / 3) | 0] * 3 + (m % 3)));
}
function solveAllAxes(s) {
  let best = solveCube(parseCube(s)) || [];
  for (const [P, C, FM] of [[P_FB, C_FB, FM_FB], [P_RL, C_RL, FM_RL]]) {
    const m2 = solveCube(parseCube(relabelCube(s, P, C)));
    if (m2) {
      const mapped = mapMovesBack(m2, FM);
      if (!best.length || mapped.length < best.length) best = mapped;
    }
  }
  return best;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const s = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const moves = solveAllAxes(s);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map((m) => MOVE_NAME[m]).join(' ') + '\n');
}
