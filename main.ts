// Rubik's cube solver: self-written Kociemba-style two-phase search.
//
// Facelet order is U,R,F,D,L,B, nine stickers per face, row-major as seen
// looking at each face (U with B at the top, D with F at the top, R with F
// on the left, L with B on the left, B with R on the left).
//
// Move permutations are derived geometrically: every sticker is a point
// (x,y,z) in {-1,0,1}^3 plus an outward normal; a face turn rotates the
// layer next to that face by a quarter turn clockwise seen from outside.
//
// Phase 1 drives corner twist, edge flip and the slice-edge positions into
// the subgroup <U,D,R2,L2,F2,B2>; phase 2 solves inside that subgroup.
// Both phases are IDA* searches guided by BFS pruning tables built at
// startup. After a first solution, the search keeps enumerating phase-1
// sequences (on three conjugate axes) and re-solving phase 2 with a
// shrinking length bound, until a fixed node budget is spent. The budget
// counts search nodes, never the clock, so two runs write identical bytes.

import fs from "node:fs";
import path from "node:path";

const FACES = "URFDLB";

// ---------- geometry: stickers, face turns, whole-cube rotations ----------

// sticker index -> [x,y,z,nx,ny,nz]
const STICKERS = [];
for (let face = 0; face < 6; face++) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let p;
      if (face === 0) p = [c - 1, 1, r - 1, 0, 1, 0];        // U
      else if (face === 1) p = [1, 1 - r, 1 - c, 1, 0, 0];   // R
      else if (face === 2) p = [c - 1, 1 - r, 1, 0, 0, 1];   // F
      else if (face === 3) p = [c - 1, -1, 1 - r, 0, -1, 0]; // D
      else if (face === 4) p = [-1, 1 - r, c - 1, -1, 0, 0]; // L
      else p = [1 - c, 1 - r, -1, 0, 0, -1];                 // B
      STICKERS.push(p);
    }
  }
}
const stickerAt = new Map();
STICKERS.forEach((p, i) => stickerAt.set(p.join(","), i));

// Quarter turn clockwise seen from outside each face, as a vector map.
function rotFace(face, v) {
  const [x, y, z] = v;
  if (face === 0) return [-z, y, x];  // U
  if (face === 3) return [z, y, -x];  // D
  if (face === 1) return [x, z, -y];  // R
  if (face === 4) return [x, -z, y];  // L
  if (face === 2) return [y, -x, z];  // F
  return [-y, x, z];                  // B
}
function inLayer(face, p) {
  if (face === 0) return p[1] === 1;
  if (face === 3) return p[1] === -1;
  if (face === 1) return p[0] === 1;
  if (face === 4) return p[0] === -1;
  if (face === 2) return p[2] === 1;
  return p[2] === -1;
}

// perm[i] = index the sticker now at i moves to.
function facePerm(face, power) {
  const perm = new Int32Array(54);
  for (let i = 0; i < 54; i++) {
    let p = STICKERS[i].slice(0, 3);
    let n = STICKERS[i].slice(3, 6);
    if (inLayer(face, p)) {
      for (let k = 0; k < power; k++) {
        p = rotFace(face, p);
        n = rotFace(face, n);
      }
    }
    perm[i] = stickerAt.get([...p, ...n].join(","));
  }
  return perm;
}

// 18 moves: index = face*3 + (power-1), power 1,2,3 = quarter, half, ccw.
const MOVE_PERM = [];
const MOVE_NAME = [];
for (let face = 0; face < 6; face++) {
  for (let power = 1; power <= 3; power++) {
    MOVE_PERM.push(facePerm(face, power));
    MOVE_NAME.push(FACES[face] + ["", "2", "'"][power - 1]);
  }
}
const SOLVED = FACES.split("").map((f) => f.repeat(9)).join("");

function applyPermToString(s, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join("");
}

// ---------- cubie model ----------

// Corner positions: URF UFL ULB UBR DFR DLF DBL DRB
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const CORNER_COLORS = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];
// Edge positions: UR UF UL UB DR DF DL DB FR FL BL BR
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const EDGE_COLORS = [
  [0, 1], [0, 2], [0, 4], [0, 5],
  [3, 1], [3, 2], [3, 4], [3, 5],
  [2, 1], [2, 4], [5, 4], [5, 1],
];

function parseCube(s) {
  const col = [];
  for (let i = 0; i < 54; i++) col.push(FACES.indexOf(s[i]));
  const cp = new Array(8), co = new Array(8);
  const ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const cols = CORNER_FACELET[i].map((j) => col[j]);
    let found = -1;
    for (let j = 0; j < 8; j++) {
      const cc = CORNER_COLORS[j];
      if (cc.includes(cols[0]) && cc.includes(cols[1]) && cc.includes(cols[2])) { found = j; break; }
    }
    if (found < 0) return null;
    cp[i] = found;
    const primary = CORNER_COLORS[found][0]; // U or D color
    co[i] = cols.indexOf(primary);
  }
  for (let i = 0; i < 12; i++) {
    const cols = EDGE_FACELET[i].map((j) => col[j]);
    let found = -1;
    for (let j = 0; j < 12; j++) {
      const cc = EDGE_COLORS[j];
      if ((cc[0] === cols[0] && cc[1] === cols[1]) || (cc[0] === cols[1] && cc[1] === cols[0])) { found = j; break; }
    }
    if (found < 0) return null;
    ep[i] = found;
    const primary = EDGE_COLORS[found][0]; // U/D for UD edges, F/B for slice edges
    eo[i] = cols[0] === primary ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

// Cubie move tables, read off the geometric permutations of a solved cube.
// Applying move m: newcp[i] = cp[MCP[m][i]], newco[i] = co[MCP[m][i]] + MCO[m][i], etc.
const MCP = [], MCO = [], MEP = [], MEO = [];
for (let m = 0; m < 18; m++) {
  const st = parseCube(applyPermToString(SOLVED, MOVE_PERM[m]));
  MCP.push(st.cp); MCO.push(st.co); MEP.push(st.ep); MEO.push(st.eo);
}

function applyMove(state, m) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = MCP[m][i]; cp[i] = state.cp[j]; co[i] = (state.co[j] + MCO[m][i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = MEP[m][i]; ep[i] = state.ep[j]; eo[i] = state.eo[j] ^ MEO[m][i]; }
  return { cp, co, ep, eo };
}

// ---------- coordinates ----------

function twistCoord(co) {
  let v = 0;
  for (let i = 6; i >= 0; i--) v = v * 3 + co[i];
  return v;
}
function flipCoord(eo) {
  let v = 0;
  for (let i = 10; i >= 0; i--) v = v * 2 + eo[i];
  return v;
}
const CHOOSE = [];
for (let n = 0; n <= 12; n++) {
  CHOOSE.push(new Array(13).fill(0));
  CHOOSE[n][0] = 1;
  for (let k = 1; k <= n; k++) CHOOSE[n][k] = CHOOSE[n - 1][k - 1] + CHOOSE[n - 1][k];
}
// Positions of the four slice edges (cubies 8..11), colex rank 0..494.
function sliceCoord(ep) {
  let rank = 0, seen = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) { seen++; rank += CHOOSE[i][seen]; }
  }
  return rank;
}
const SLICE_GOAL = 494; // slice edges home at positions 8,9,10,11

function permRank(p) {
  // Lehmer code rank of a permutation of 0..n-1
  const n = p.length;
  let rank = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    rank = rank * (n - i) + smaller;
  }
  return rank;
}
function permUnrank(rank, n) {
  const elems = [];
  for (let i = 0; i < n; i++) elems.push(i);
  const p = new Array(n);
  const fact = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
  for (let i = 0; i < n; i++) {
    const f = fact[n - 1 - i];
    const idx = Math.floor(rank / f);
    rank -= idx * f;
    p[i] = elems.splice(idx, 1)[0];
  }
  return p;
}

// ---------- coordinate move tables ----------

const twistMove = new Int16Array(2187 * 18);
const flipMove = new Int16Array(2048 * 18);
const sliceMove = new Int16Array(495 * 18);

for (let coord = 0; coord < 2187; coord++) {
  const co = new Array(8).fill(0);
  let v = coord, sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = v % 3; sum += co[i]; v = Math.floor(v / 3); }
  co[7] = (3 - (sum % 3)) % 3;
  for (let m = 0; m < 18; m++) {
    const nco = new Array(8);
    for (let i = 0; i < 8; i++) nco[i] = (co[MCP[m][i]] + MCO[m][i]) % 3;
    twistMove[coord * 18 + m] = twistCoord(nco);
  }
}
for (let coord = 0; coord < 2048; coord++) {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (coord >> i) & 1; sum += eo[i]; }
  eo[11] = sum & 1;
  for (let m = 0; m < 18; m++) {
    const neo = new Array(12);
    for (let i = 0; i < 12; i++) neo[i] = eo[MEP[m][i]] ^ MEO[m][i];
    flipMove[coord * 18 + m] = flipCoord(neo);
  }
}
for (let coord = 0; coord < 495; coord++) {
  // unrank colex: positions p1<p2<p3<p4 with rank = C(p1,1)+C(p2,2)+C(p3,3)+C(p4,4)
  const pos = [];
  let rest = coord;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (CHOOSE[p + 1][k] <= rest) p++;
    pos.unshift(p);
    rest -= CHOOSE[p][k];
  }
  const ep = new Array(12).fill(-1);
  pos.forEach((p, i) => { ep[p] = 8 + i; });
  let next = 0;
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = next++;
  for (let m = 0; m < 18; m++) {
    const nep = new Array(12);
    for (let i = 0; i < 12; i++) nep[i] = ep[MEP[m][i]];
    sliceMove[coord * 18 + m] = sliceCoord(nep);
  }
}

// Phase-2 moves: U/D any power, R2 L2 F2 B2.
const P2 = [];
for (let m = 0; m < 18; m++) {
  const face = Math.floor(m / 3), power = (m % 3) + 1;
  if (face === 0 || face === 3 || power === 2) P2.push(m);
}
const cornerMove = new Int32Array(40320 * 10);
const udEdgeMove = new Int32Array(40320 * 10);
const slicePermMove = new Int16Array(24 * 10);
for (let coord = 0; coord < 40320; coord++) {
  const cp = permUnrank(coord, 8);
  const ep = [...permUnrank(coord, 8), 8, 9, 10, 11];
  for (let k = 0; k < 10; k++) {
    const m = P2[k];
    const ncp = new Array(8), nep = new Array(12);
    for (let i = 0; i < 8; i++) ncp[i] = cp[MCP[m][i]];
    for (let i = 0; i < 12; i++) nep[i] = ep[MEP[m][i]];
    cornerMove[coord * 10 + k] = permRank(ncp);
    udEdgeMove[coord * 10 + k] = permRank(nep.slice(0, 8));
  }
}
for (let coord = 0; coord < 24; coord++) {
  const ep = [0, 1, 2, 3, 4, 5, 6, 7, ...permUnrank(coord, 4).map((x) => x + 8)];
  for (let k = 0; k < 10; k++) {
    const m = P2[k];
    const nep = new Array(12);
    for (let i = 0; i < 12; i++) nep[i] = ep[MEP[m][i]];
    slicePermMove[coord * 10 + k] = permRank(nep.slice(8).map((x) => x - 8));
  }
}

// ---------- pruning tables (BFS distances) ----------

function bfsPair(sizeA, sizeB, moveA, moveB, nMoves, startA, startB) {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  const start = startA * sizeB + startB;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const a = Math.floor(cur / sizeB), b = cur % sizeB;
    const d = dist[cur] + 1;
    const aBase = a * nMoves, bBase = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const idx = moveA[aBase + m] * sizeB + moveB[bBase + m];
      if (dist[idx] === 255) { dist[idx] = d; queue[tail++] = idx; }
    }
  }
  return dist;
}

const pruneTwist = bfsPair(2187, 495, twistMove, sliceMove, 18, 0, SLICE_GOAL);
const pruneFlip = bfsPair(2048, 495, flipMove, sliceMove, 18, 0, SLICE_GOAL);
const pruneTwistFlip = bfsPair(2187, 2048, twistMove, flipMove, 18, 0, 0);
const pruneCorner = bfsPair(40320, 24, cornerMove, slicePermMove, 10, 0, 0);
const pruneUDEdge = bfsPair(40320, 24, udEdgeMove, slicePermMove, 10, 0, 0);

// ---------- search ----------

// Move-order pruning: never turn the same face twice in a row, and turn
// opposite faces in increasing face order only (they commute).
function moveAllowed(face, prevFace) {
  if (prevFace < 0) return true;
  if (face === prevFace) return false;
  if (face % 3 === prevFace % 3) return face > prevFace;
  return true;
}

const budget = { nodes: 0, limit: 0 };

// Phase 2 IDA*: exact solution of length <= limit, or null.
function phase2(corner, udEdge, slicePerm, limit) {
  const lb = Math.max(pruneCorner[corner * 24 + slicePerm], pruneUDEdge[udEdge * 24 + slicePerm]);
  for (let depth = lb; depth <= limit; depth++) {
    const path = [];
    if (phase2Dfs(corner, udEdge, slicePerm, depth, -1, path)) return path;
    if (budget.nodes > budget.limit) return null;
  }
  return null;
}
function phase2Dfs(corner, udEdge, slicePerm, rem, prevFace, path) {
  if (rem === 0) return corner === 0 && udEdge === 0 && slicePerm === 0;
  if (++budget.nodes > budget.limit) return false;
  const lb = Math.max(pruneCorner[corner * 24 + slicePerm], pruneUDEdge[udEdge * 24 + slicePerm]);
  if (lb > rem) return false;
  for (let k = 0; k < 10; k++) {
    const m = P2[k];
    const face = Math.floor(m / 3);
    if (!moveAllowed(face, prevFace)) continue;
    path.push(m);
    if (phase2Dfs(cornerMove[corner * 10 + k], udEdgeMove[udEdge * 10 + k],
                  slicePermMove[slicePerm * 10 + k], rem - 1, face, path)) return true;
    path.pop();
    if (budget.nodes > budget.limit) return false;
  }
  return false;
}

function phase2Coords(state) {
  return [
    permRank(state.cp),
    permRank(state.ep.slice(0, 8)),
    permRank(state.ep.slice(8).map((x) => x - 8)),
  ];
}

// Resumable enumeration of phase-1 sequences of exactly `depth` moves
// reaching the subgroup. run(cap) visits candidates until the node count
// passes cap, then pauses; the next run() resumes where it stopped, so
// budget can be shared round-robin across depths and axes with no
// repeated work. visit(path) is called for each candidate.
class Phase1Enumerator {
  constructor(twist, flip, slice, depth, visit) {
    this.visit = visit;
    this.done = false;
    this.stop = false;
    const n = depth + 1;
    this.tw = new Int32Array(n); this.fl = new Int32Array(n); this.sl = new Int32Array(n);
    this.rem = new Int32Array(n); this.prevFace = new Int32Array(n);
    this.nextM = new Int32Array(n); this.move = new Int32Array(n);
    this.entered = new Uint8Array(n);
    this.tw[0] = twist; this.fl[0] = flip; this.sl[0] = slice;
    this.rem[0] = depth; this.prevFace[0] = -1; this.move[0] = -1;
    this.sp = 1;
  }
  run(cap) {
    const tw = this.tw, fl = this.fl, sl = this.sl, rem = this.rem;
    const prevFace = this.prevFace, nextM = this.nextM, move = this.move, entered = this.entered;
    while (this.sp > 0) {
      if (this.stop || budget.nodes > cap) return false;
      const i = this.sp - 1;
      if (rem[i] === 0) {
        if (tw[i] === 0 && fl[i] === 0 && sl[i] === SLICE_GOAL) {
          const path = [];
          for (let j = 1; j < this.sp; j++) path.push(move[j]);
          this.visit(path);
        }
        this.sp--;
        continue;
      }
      if (!entered[i]) {
        entered[i] = 1;
        if (++budget.nodes > cap) return false;
        const lb = Math.max(pruneTwist[tw[i] * 495 + sl[i]],
                            pruneFlip[fl[i] * 495 + sl[i]],
                            pruneTwistFlip[tw[i] * 2048 + fl[i]]);
        if (lb > rem[i]) { this.sp--; continue; }
      }
      if (nextM[i] < 18) {
        const m = nextM[i]++;
        const face = Math.floor(m / 3);
        if (!moveAllowed(face, prevFace[i])) continue;
        const j = this.sp++;
        tw[j] = twistMove[tw[i] * 18 + m];
        fl[j] = flipMove[fl[i] * 18 + m];
        sl[j] = sliceMove[sl[i] * 18 + m];
        rem[j] = rem[i] - 1;
        prevFace[j] = face;
        nextM[j] = 0;
        move[j] = m;
        entered[j] = 0;
      } else {
        this.sp--;
      }
    }
    this.done = true;
    return true;
  }
}

// One conjugate axis: quick first solution, then improvement enumerators
// over phase-1 depths. onSolution(movesInAxisFrame) records a solution
// and returns the best length known so far across all axes.
class AxisSolver {
  constructor(state, onSolution) {
    this.state = state;
    this.onSolution = onSolution;
    this.twist = twistCoord(state.co);
    this.flip = flipCoord(state.eo);
    this.slice = sliceCoord(state.ep);
    this.lb1 = Math.max(pruneTwist[this.twist * 495 + this.slice],
                        pruneFlip[this.flip * 495 + this.slice],
                        pruneTwistFlip[this.twist * 2048 + this.flip]);
    this.enumerators = [];
  }
  tryCandidate(p1, cap) {
    let st = this.state;
    for (const m of p1) st = applyMove(st, m);
    const [corner, udEdge, slicePerm] = phase2Coords(st);
    const lb2 = Math.max(pruneCorner[corner * 24 + slicePerm],
                         pruneUDEdge[udEdge * 24 + slicePerm]);
    const bestLen = this.onSolution(null);
    const limit = bestLen === Infinity ? 14 : bestLen - 1 - p1.length;
    if (lb2 > limit) return;
    const savedLimit = budget.limit;
    budget.limit = Math.min(cap, budget.nodes + PHASE2_NODE_CAP);
    const p2 = phase2(corner, udEdge, slicePerm, limit);
    budget.limit = savedLimit;
    if (p2 !== null) this.onSolution([...p1, ...p2]);
  }
  // First solution: shortest phase 1, then optimal phase 2 for it.
  quick(cap) {
    for (let d1 = this.lb1; d1 <= 12; d1++) {
      if (this.onSolution(null) !== Infinity) return;
      const en = new Phase1Enumerator(this.twist, this.flip, this.slice, d1, (p1) => {
        this.tryCandidate(p1, cap);
        if (this.onSolution(null) !== Infinity) en.stop = true;
      });
      en.run(cap);
      if (budget.nodes > cap) return;
    }
  }
  prepareImprovement() {
    for (let d1 = this.lb1; d1 <= 12; d1++) {
      const weight = d1 === 10 || d1 === 11 ? 3 : d1 === 9 || d1 === 12 ? 2 : 1;
      const en = new Phase1Enumerator(this.twist, this.flip, this.slice, d1,
        (p1) => this.tryCandidate(p1, this.currentCap));
      en.depth = d1;
      en.weight = weight;
      this.enumerators.push(en);
    }
  }
}

const PHASE2_NODE_CAP = 300000;

function invertState(st) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[st.cp[i]] = i; co[st.cp[i]] = (3 - st.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[st.ep[i]] = i; eo[st.ep[i]] = st.eo[i]; }
  return { cp, co, ep, eo };
}

// ---------- conjugate axes ----------

// Whole-cube rotations as vector maps: identity, and ones carrying the
// U/D axis onto R/L and F/B. Solving the rotated, colour-renamed cube
// searches a different phase-1 axis; moves map back through the renaming.
const ROTATIONS = [
  (v) => v,
  (v) => [v[1], -v[0], v[2]],   // U axis -> R axis
  (v) => [v[0], -v[2], v[1]],   // U axis -> F axis
];

function rotateCube(s, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = STICKERS[i];
    const rp = rot(p.slice(0, 3));
    const rn = rot(p.slice(3, 6));
    out[stickerAt.get([...rp, ...rn].join(","))] = s[i];
  }
  // Rename colours so centres are standard again: the colour sitting on
  // face Y's centre becomes Y.
  const rename = {};
  for (let face = 0; face < 6; face++) rename[out[face * 9 + 4]] = FACES[face];
  const renamed = out.map((ch) => rename[ch]).join("");
  // A move on face Y of the renamed cube is the original move on the face
  // whose centre colour was renamed to Y.
  const faceBack = [];
  for (let face = 0; face < 6; face++) faceBack[face] = FACES.indexOf(out[face * 9 + 4]);
  return { cube: renamed, faceBack };
}

function verify(facelets, moves) {
  let s = facelets;
  for (const m of moves) s = applyPermToString(s, MOVE_PERM[m]);
  return s === SOLVED;
}

const NODE_BUDGET_PER_CUBE = 18000000;

export function solveCube(facelets, nodeBudget = NODE_BUDGET_PER_CUBE) {
  const s = facelets.trim().toUpperCase();
  if (s === SOLVED) return [];
  budget.nodes = 0;
  budget.limit = nodeBudget;
  let best = null;
  const solvers = [];
  for (let axis = 0; axis < ROTATIONS.length; axis++) {
    const { cube, faceBack } = rotateCube(s, ROTATIONS[axis]);
    const state = parseCube(cube);
    if (state === null) continue;
    // Each axis is searched as-is and on the inverse cube (whose
    // solutions, reversed and inverted, solve the original).
    for (const inverse of [false, true]) {
      const onSolution = (moves) => {
        if (moves !== null) {
          let seq = moves;
          if (inverse) {
            seq = moves.slice().reverse().map((m) => Math.floor(m / 3) * 3 + (2 - (m % 3)));
          }
          const mapped = seq.map((m) => faceBack[Math.floor(m / 3)] * 3 + (m % 3));
          if (verify(s, mapped) && (best === null || mapped.length < best.length)) best = mapped;
        }
        return best === null ? Infinity : best.length;
      };
      solvers.push(new AxisSolver(inverse ? invertState(state) : state, onSolution));
    }
  }
  // A first solution on every axis, then round-robin improvement slices
  // across axes and phase-1 depths until the node budget is spent.
  for (const solver of solvers) {
    solver.quick(Math.min(nodeBudget, budget.nodes + Math.max(2000000, nodeBudget / 10)));
    solver.prepareImprovement();
  }
  const SLICE = 150000;
  while (budget.nodes < nodeBudget && (best === null || best.length > 15)) {
    let active = false;
    for (const solver of solvers) {
      for (const en of solver.enumerators) {
        if (en.done || (best !== null && en.depth >= best.length)) continue;
        if (budget.nodes >= nodeBudget || (best !== null && best.length <= 15)) break;
        active = true;
        solver.currentCap = Math.min(nodeBudget, budget.nodes + SLICE * en.weight);
        en.run(solver.currentCap);
      }
    }
    if (!active) break;
  }
  return best;
}

export { MOVE_NAME, verify, parseCube, applyMove, SOLVED, MOVE_PERM, applyPermToString };

// ---------- entry point ----------

function main() {
  const inputDir = "/input";
  const outputDir = "/output";
  let ids = [];
  try {
    ids = fs.readdirSync(inputDir).sort();
  } catch {
    ids = [];
  }
  for (const id of ids) {
    const cubePath = path.join(inputDir, id, "cube.txt");
    if (!fs.existsSync(cubePath)) continue;
    const facelets = fs.readFileSync(cubePath, "utf8").trim();
    let answer = "U U'";
    try {
      const sol = solveCube(facelets);
      if (sol !== null) answer = sol.map((m) => MOVE_NAME[m]).join(" ");
    } catch {
      // keep the format-valid fallback
    }
    const dir = path.join(outputDir, id);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, "solution.txt"), answer + "\n");
  }
}

if (process.argv[1] && process.argv[1].endsWith("main.ts")) {
  main();
}
