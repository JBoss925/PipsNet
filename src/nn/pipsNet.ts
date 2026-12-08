import {
  BoardState,
  PipsPuzzle,
  Placement,
  dominoTypeIndex,
} from '../pips/types';
import { createRng } from '../pips/generator';

export const F_CELL = 48;
export const F_POOL = 28;
export const H_DIM = 32;
export const MP_STEPS = 4;
export const H_PIP = 24;
export const H_EDGE = 24;
export const EDGE_IN = 2 * H_DIM + 1;

interface ParamSpec {
  name: string;
  size: number;
  fanIn: number;
  isBias?: boolean;
}

const PARAM_SPECS: ParamSpec[] = [
  { name: 'W_pool', size: H_DIM * F_POOL, fanIn: F_POOL },
  { name: 'b_pool', size: H_DIM, fanIn: 1, isBias: true },
  { name: 'W_in', size: H_DIM * F_CELL, fanIn: F_CELL },
  { name: 'b_in', size: H_DIM, fanIn: 1, isBias: true },
  { name: 'W_self', size: H_DIM * H_DIM, fanIn: H_DIM },
  { name: 'W_gs', size: H_DIM * H_DIM, fanIn: H_DIM },
  { name: 'W_gd', size: H_DIM * H_DIM, fanIn: H_DIM },
  { name: 'W_reg', size: H_DIM * H_DIM, fanIn: H_DIM },
  { name: 'W_glob', size: H_DIM * H_DIM, fanIn: H_DIM },
  { name: 'W_x0', size: H_DIM * H_DIM, fanIn: H_DIM },
  { name: 'b_msg', size: H_DIM, fanIn: 1, isBias: true },
  { name: 'W_z', size: H_DIM * (2 * H_DIM), fanIn: 2 * H_DIM },
  { name: 'b_z', size: H_DIM, fanIn: 1, isBias: true },
  { name: 'W_h', size: H_DIM * (2 * H_DIM), fanIn: 2 * H_DIM },
  { name: 'b_h', size: H_DIM, fanIn: 1, isBias: true },
  { name: 'W_p1', size: H_PIP * H_DIM, fanIn: H_DIM },
  { name: 'b_p1', size: H_PIP, fanIn: 1, isBias: true },
  { name: 'W_p2', size: 7 * H_PIP, fanIn: H_PIP },
  { name: 'b_p2', size: 7, fanIn: 1, isBias: true },
  { name: 'W_e1', size: H_EDGE * EDGE_IN, fanIn: EDGE_IN },
  { name: 'b_e1', size: H_EDGE, fanIn: 1, isBias: true },
  { name: 'W_e2', size: H_EDGE, fanIn: H_EDGE },
  { name: 'b_e2', size: 1, fanIn: 1, isBias: true },
];

export const TOTAL_PARAMS = PARAM_SPECS.reduce((acc, s) => acc + s.size, 0);

interface Offsets {
  [key: string]: number;
}

const OFFSETS: Offsets = {};
{
  let off = 0;
  for (const spec of PARAM_SPECS) {
    OFFSETS[spec.name] = off;
    off += spec.size;
  }
}

export interface ExtractedFeatures {
  numCells: number;
  numEdges: number;
  cellFeatures: Float32Array; // numCells * F_CELL
  poolFeatures: Float32Array; // F_POOL
  unplacedMask: Uint8Array; // numCells (1 if unplaced)
  unplacedCount: number;
  edgeSameRegion: Uint8Array; // numEdges
}

export interface ForwardResult {
  pipLogits: Float32Array; // numCells * 7
  pipProbs: Float32Array; // numCells * 7
  edgeLogits: Float32Array; // numEdges
  edgeProbs: Float32Array; // numEdges
  /** Per-iteration pip probs for visualizing recurrent message passing (optional) */
  iterPipProbs?: Float32Array[];
}

interface ForwardCache {
  feats: ExtractedFeatures;
  pCtx: Float32Array;
  h0: Float32Array; // C * H
  hStates: Float32Array[]; // [T+1] each C * H
  gVecs: Float32Array[]; // [T] each H
  mSelf: Float32Array[]; // [T] each C * H
  mGs: Float32Array[]; // [T] each C * H
  mGd: Float32Array[]; // [T] each C * H
  mReg: Float32Array[]; // [T] each C * H
  mX0: Float32Array; // C * H
  agg: Float32Array[]; // [T] each C * H
  zGate: Float32Array[]; // [T] each C * H
  cand: Float32Array[]; // [T] each C * H
  p1: Float32Array; // C * H_PIP
  pipLogits: Float32Array; // C * 7
  ef: Float32Array; // E * EDGE_IN
  efDiff: Float32Array; // E * H (h_u - h_v)
  e1: Float32Array; // E * H_EDGE
  edgeLogits: Float32Array; // E
}

export interface LossMetrics {
  totalLoss: number;
  pipLoss: number;
  edgeLoss: number;
  moveLoss: number;
  pipCorrect: number;
  pipTotal: number;
  edgeCorrect: number;
  edgeTotal: number;
  moveTop1Hit: number;
  moveEvaluated: number;
}

export interface SerializedWeights {
  version: number;
  arch: {
    fCell: number;
    fPool: number;
    hDim: number;
    mpSteps: number;
    hPip: number;
    hEdge: number;
    totalParams: number;
  };
  stepsTrained: number;
  /** Base64-encoded Int16 quantized or Float32 raw weights */
  encoding: 'float32-b64' | 'int16-b64';
  scale?: number;
  data: string;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

/** Extract clean, raw state features for every board cell and the domino pool. */
export function extractFeatures(puzzle: PipsPuzzle, state: BoardState): ExtractedFeatures {
  const numCells = puzzle.cells.length;
  const numEdges = puzzle.edges.length;
  const cellFeatures = new Float32Array(numCells * F_CELL);
  const poolFeatures = new Float32Array(F_POOL);
  const unplacedMask = new Uint8Array(numCells);
  const edgeSameRegion = new Uint8Array(numEdges);

  // Domino pool counts
  const poolPipCounts = new Float32Array(7);
  let remainingDominoes = 0;
  for (let i = 0; i < puzzle.dominoes.length; i++) {
    if (state.usedDominoes[i]) continue;
    remainingDominoes++;
    const d = puzzle.dominoes[i];
    poolFeatures[dominoTypeIndex(d.a, d.b)] += 1;
    poolPipCounts[d.a] += 1;
    poolPipCounts[d.b] += 1;
  }
  const pipNorm = Math.max(1, 2 * remainingDominoes);

  // Region stats
  const numRegions = puzzle.regions.length;
  const regUnplaced = new Int32Array(numRegions);
  const regPlacedSum = new Int32Array(numRegions);
  const regHasPlaced = new Uint8Array(numRegions);
  const regPlacedPips = new Uint8Array(numRegions * 7);

  for (let r = 0; r < numRegions; r++) {
    const reg = puzzle.regions[r];
    for (let i = 0; i < reg.cells.length; i++) {
      const pip = state.cellPips[reg.cells[i]];
      if (pip < 0) {
        regUnplaced[r]++;
      } else {
        regPlacedSum[r] += pip;
        regHasPlaced[r] = 1;
        regPlacedPips[r * 7 + pip] = 1;
      }
    }
  }

  let unplacedCount = 0;
  for (let c = 0; c < numCells; c++) {
    const cell = puzzle.cells[c];
    const base = c * F_CELL;
    const pip = state.cellPips[c];
    if (pip >= 0) {
      cellFeatures[base + 0] = 1;
      cellFeatures[base + 1 + pip] = 1;
    } else {
      unplacedMask[c] = 1;
      unplacedCount++;
      let deg = 0;
      const nbrs = puzzle.neighbors[c];
      for (let i = 0; i < nbrs.length; i++) {
        if (state.cellPips[nbrs[i]] < 0) deg++;
      }
      if (deg >= 1 && deg <= 4) {
        cellFeatures[base + 8 + (deg - 1)] = 1;
      }
    }

    cellFeatures[base + 12] = (cell.r + cell.c) & 1;

    const rId = cell.regionId;
    if (rId < 0) {
      cellFeatures[base + 13] = 1; // 'none'
    } else {
      const reg = puzzle.regions[rId];
      const ctype = reg.constraint.type;
      const typeIdx =
        ctype === 'none'
          ? 0
          : ctype === 'sum'
            ? 1
            : ctype === 'eq'
              ? 2
              : ctype === 'neq'
                ? 3
                : ctype === 'lt'
                  ? 4
                  : 5;
      cellFeatures[base + 13 + typeIdx] = 1;

      const uCnt = regUnplaced[rId];
      if (uCnt >= 1) {
        cellFeatures[base + 19 + Math.min(uCnt, 4) - 1] = 1;
      }
      cellFeatures[base + 23] = uCnt / 6;

      const isNumeric = ctype === 'sum' || ctype === 'lt' || ctype === 'gt';
      if (isNumeric) {
        const remTarget = (reg.constraint.value ?? 0) - regPlacedSum[rId];
        cellFeatures[base + 24] = Math.max(-1, Math.min(2, remTarget / 24));
        const denom = Math.max(1, uCnt);
        const meanNeeded = remTarget / denom;
        cellFeatures[base + 25] = Math.max(-1, Math.min(2, meanNeeded / 6));

        // Continuous RBF encoding of the region's implied target value over pips 0..6
        const center =
          ctype === 'lt' ? meanNeeded - 0.75 : ctype === 'gt' ? meanNeeded + 0.75 : meanNeeded;
        const sigmaSq = ctype === 'sum' && uCnt === 1 ? 0.45 : 1.15;
        for (let v = 0; v < 7; v++) {
          const diff = center - v;
          cellFeatures[base + 41 + v] = Math.exp((-0.5 * diff * diff) / sigmaSq);
        }
      }

      cellFeatures[base + 26] = regHasPlaced[rId];
      for (let v = 0; v < 7; v++) {
        cellFeatures[base + 27 + v] = regPlacedPips[rId * 7 + v];
      }
    }

    for (let v = 0; v < 7; v++) {
      cellFeatures[base + 34 + v] = poolPipCounts[v] / pipNorm;
    }
  }

  for (let e = 0; e < numEdges; e++) {
    const edge = puzzle.edges[e];
    const ru = puzzle.cells[edge.u].regionId;
    const rv = puzzle.cells[edge.v].regionId;
    edgeSameRegion[e] = ru >= 0 && ru === rv ? 1 : 0;
  }

  return {
    numCells,
    numEdges,
    cellFeatures,
    poolFeatures,
    unplacedMask,
    unplacedCount,
    edgeSameRegion,
  };
}

/**
 * Lightweight Recurrent Constraint-Graph Neural Network (~15.4K parameters)
 * with exact analytical backpropagation and Adam optimizer.
 */
export class PipsNet {
  public params: Float32Array;
  public grads: Float32Array;
  public m: Float32Array;
  public v: Float32Array;
  public stepsTrained: number;

  constructor(seed?: number) {
    this.params = new Float32Array(TOTAL_PARAMS);
    this.grads = new Float32Array(TOTAL_PARAMS);
    this.m = new Float32Array(TOTAL_PARAMS);
    this.v = new Float32Array(TOTAL_PARAMS);
    this.stepsTrained = 0;
    this.resetWeights(seed);
  }

  public resetWeights(seed?: number): void {
    const rng = createRng(seed ?? (Date.now() ^ 0x51a9c3));
    for (const spec of PARAM_SPECS) {
      const off = OFFSETS[spec.name];
      if (spec.isBias) {
        this.params.fill(0, off, off + spec.size);
        // Slightly negative initial forget/update gate bias so initial GRU keeps stable memory
        if (spec.name === 'b_z') {
          this.params.fill(-0.5, off, off + spec.size);
        }
      } else {
        const limit = Math.sqrt(3 / spec.fanIn) * 0.7;
        for (let i = 0; i < spec.size; i++) {
          this.params[off + i] = (rng.next() * 2 - 1) * limit;
        }
      }
    }
    this.grads.fill(0);
    this.m.fill(0);
    this.v.fill(0);
    this.stepsTrained = 0;
  }

  public clone(): PipsNet {
    const copy = new PipsNet(1);
    copy.params.set(this.params);
    copy.m.set(this.m);
    copy.v.set(this.v);
    copy.stepsTrained = this.stepsTrained;
    return copy;
  }

  public zeroGrad(): void {
    this.grads.fill(0);
  }

  private forwardInternal(puzzle: PipsPuzzle, state: BoardState): ForwardCache {
    const feats = extractFeatures(puzzle, state);
    const C = feats.numCells;
    const E = feats.numEdges;
    const P = this.params;

    const wPoolOff = OFFSETS.W_pool;
    const bPoolOff = OFFSETS.b_pool;
    const wInOff = OFFSETS.W_in;
    const bInOff = OFFSETS.b_in;
    const wSelfOff = OFFSETS.W_self;
    const wGsOff = OFFSETS.W_gs;
    const wGdOff = OFFSETS.W_gd;
    const wRegOff = OFFSETS.W_reg;
    const wGlobOff = OFFSETS.W_glob;
    const wX0Off = OFFSETS.W_x0;
    const bMsgOff = OFFSETS.b_msg;
    const wZOff = OFFSETS.W_z;
    const bZOff = OFFSETS.b_z;
    const wHOff = OFFSETS.W_h;
    const bHOff = OFFSETS.b_h;
    const wP1Off = OFFSETS.W_p1;
    const bP1Off = OFFSETS.b_p1;
    const wP2Off = OFFSETS.W_p2;
    const bP2Off = OFFSETS.b_p2;
    const wE1Off = OFFSETS.W_e1;
    const bE1Off = OFFSETS.b_e1;
    const wE2Off = OFFSETS.W_e2;
    const bE2Off = OFFSETS.b_e2;

    // 1. Domino pool embedding
    const pCtx = new Float32Array(H_DIM);
    for (let o = 0; o < H_DIM; o++) {
      let s = P[bPoolOff + o];
      const row = wPoolOff + o * F_POOL;
      for (let i = 0; i < F_POOL; i++) {
        const pv = feats.poolFeatures[i];
        if (pv !== 0) s += P[row + i] * pv;
      }
      pCtx[o] = s;
    }

    // 2. Initial cell encoding h0 = tanh(W_in x_c + b_in + pCtx)
    const h0 = new Float32Array(C * H_DIM);
    for (let c = 0; c < C; c++) {
      const xBase = c * F_CELL;
      const hBase = c * H_DIM;
      for (let o = 0; o < H_DIM; o++) {
        let s = P[bInOff + o] + pCtx[o];
        const row = wInOff + o * F_CELL;
        for (let i = 0; i < F_CELL; i++) {
          const xv = feats.cellFeatures[xBase + i];
          if (xv !== 0) s += P[row + i] * xv;
        }
        h0[hBase + o] = Math.tanh(s);
      }
    }

    // Precompute W_x0 * h0 once (reused at every recurrent step)
    const mX0 = new Float32Array(C * H_DIM);
    for (let c = 0; c < C; c++) {
      const hBase = c * H_DIM;
      for (let o = 0; o < H_DIM; o++) {
        let s = 0;
        const row = wX0Off + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) {
          s += P[row + i] * h0[hBase + i];
        }
        mX0[hBase + o] = s;
      }
    }

    const hStates: Float32Array[] = new Array(MP_STEPS + 1);
    hStates[0] = new Float32Array(h0);

    const gVecs: Float32Array[] = new Array(MP_STEPS);
    const mSelfArr: Float32Array[] = new Array(MP_STEPS);
    const mGsArr: Float32Array[] = new Array(MP_STEPS);
    const mGdArr: Float32Array[] = new Array(MP_STEPS);
    const mRegArr: Float32Array[] = new Array(MP_STEPS);
    const aggArr: Float32Array[] = new Array(MP_STEPS);
    const zGateArr: Float32Array[] = new Array(MP_STEPS);
    const candArr: Float32Array[] = new Array(MP_STEPS);

    // 3. Recurrent Message Passing iterations
    for (let t = 0; t < MP_STEPS; t++) {
      const hCur = hStates[t];
      const hNext = new Float32Array(C * H_DIM);
      const gVec = new Float32Array(H_DIM);

      if (feats.unplacedCount > 0) {
        const invU = 1 / feats.unplacedCount;
        for (let c = 0; c < C; c++) {
          if (!feats.unplacedMask[c]) continue;
          const hBase = c * H_DIM;
          for (let i = 0; i < H_DIM; i++) gVec[i] += hCur[hBase + i] * invU;
        }
      }
      gVecs[t] = gVec;

      // Global projection
      const mGlob = new Float32Array(H_DIM);
      for (let o = 0; o < H_DIM; o++) {
        let s = 0;
        const row = wGlobOff + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) s += P[row + i] * gVec[i];
        mGlob[o] = s;
      }

      // Per-node linear projections for messages
      const mSelf = new Float32Array(C * H_DIM);
      const mGs = new Float32Array(C * H_DIM);
      const mGd = new Float32Array(C * H_DIM);
      const mReg = new Float32Array(C * H_DIM);

      for (let c = 0; c < C; c++) {
        const base = c * H_DIM;
        for (let o = 0; o < H_DIM; o++) {
          let sSelf = 0;
          let sGs = 0;
          let sGd = 0;
          let sReg = 0;
          const rOff = o * H_DIM;
          for (let i = 0; i < H_DIM; i++) {
            const hv = hCur[base + i];
            sSelf += P[wSelfOff + rOff + i] * hv;
            sGs += P[wGsOff + rOff + i] * hv;
            sGd += P[wGdOff + rOff + i] * hv;
            sReg += P[wRegOff + rOff + i] * hv;
          }
          mSelf[base + o] = sSelf;
          mGs[base + o] = sGs;
          mGd[base + o] = sGd;
          mReg[base + o] = sReg;
        }
      }
      mSelfArr[t] = mSelf;
      mGsArr[t] = mGs;
      mGdArr[t] = mGd;
      mRegArr[t] = mReg;

      // Precompute region sums of mReg for O(C * H) region aggregation
      const numRegions = puzzle.regions.length;
      const regSum = new Float32Array(numRegions * H_DIM);
      for (let r = 0; r < numRegions; r++) {
        const reg = puzzle.regions[r];
        const rBase = r * H_DIM;
        for (let k = 0; k < reg.cells.length; k++) {
          const cBase = reg.cells[k] * H_DIM;
          for (let o = 0; o < H_DIM; o++) {
            regSum[rBase + o] += mReg[cBase + o];
          }
        }
      }

      const agg = new Float32Array(C * H_DIM);
      const zGate = new Float32Array(C * H_DIM);
      const cand = new Float32Array(C * H_DIM);

      // Aggregate messages into each cell
      for (let c = 0; c < C; c++) {
        const base = c * H_DIM;
        const rId = puzzle.cells[c].regionId;
        const rBase = rId * H_DIM;

        for (let o = 0; o < H_DIM; o++) {
          let s = P[bMsgOff + o] + mSelf[base + o] + mX0[base + o] + mGlob[o];
          if (rId >= 0) {
            s += 0.25 * (regSum[rBase + o] - mReg[base + o]);
          }
          agg[base + o] = s;
        }

        const nbrs = puzzle.neighbors[c];
        for (let k = 0; k < nbrs.length; k++) {
          const nb = nbrs[k];
          const nbBase = nb * H_DIM;
          const sameR = rId >= 0 && rId === puzzle.cells[nb].regionId;
          const src = sameR ? mGs : mGd;
          for (let o = 0; o < H_DIM; o++) {
            agg[base + o] += 0.25 * src[nbBase + o];
          }
        }

        // GRU-style gated residual update on [hCur[c], agg[c]]
        for (let o = 0; o < H_DIM; o++) {
          let sz = P[bZOff + o];
          let sh = P[bHOff + o];
          const rowZ = wZOff + o * (2 * H_DIM);
          const rowH = wHOff + o * (2 * H_DIM);
          for (let i = 0; i < H_DIM; i++) {
            const hv = hCur[base + i];
            const av = agg[base + i];
            sz += P[rowZ + i] * hv + P[rowZ + H_DIM + i] * av;
            sh += P[rowH + i] * hv + P[rowH + H_DIM + i] * av;
          }
          const z = sigmoid(sz);
          const ch = Math.tanh(sh);
          zGate[base + o] = z;
          cand[base + o] = ch;
          hNext[base + o] = (1 - z) * hCur[base + o] + z * ch;
        }
      }

      aggArr[t] = agg;
      zGateArr[t] = zGate;
      candArr[t] = cand;
      hStates[t + 1] = hNext;
    }

    const hFinal = hStates[MP_STEPS];

    // 4. Pip Value Head: C -> H_PIP -> 7
    const p1 = new Float32Array(C * H_PIP);
    const pipLogits = new Float32Array(C * 7);
    for (let c = 0; c < C; c++) {
      const hBase = c * H_DIM;
      const p1Base = c * H_PIP;
      for (let o = 0; o < H_PIP; o++) {
        let s = P[bP1Off + o];
        const row = wP1Off + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) s += P[row + i] * hFinal[hBase + i];
        p1[p1Base + o] = Math.tanh(s);
      }
      const outBase = c * 7;
      for (let k = 0; k < 7; k++) {
        let s = P[bP2Off + k];
        const row = wP2Off + k * H_PIP;
        for (let i = 0; i < H_PIP; i++) s += P[row + i] * p1[p1Base + i];
        pipLogits[outBase + k] = s;
      }
    }

    // 5. Edge Pairing Head: [h_u + h_v, |h_u - h_v|, sameReg] -> H_EDGE -> 1
    const ef = new Float32Array(E * EDGE_IN);
    const efDiff = new Float32Array(E * H_DIM);
    const e1 = new Float32Array(E * H_EDGE);
    const edgeLogits = new Float32Array(E);

    for (let e = 0; e < E; e++) {
      const edge = puzzle.edges[e];
      const uBase = edge.u * H_DIM;
      const vBase = edge.v * H_DIM;
      const efBase = e * EDGE_IN;
      const diffBase = e * H_DIM;
      for (let i = 0; i < H_DIM; i++) {
        const hu = hFinal[uBase + i];
        const hv = hFinal[vBase + i];
        const d = hu - hv;
        ef[efBase + i] = hu + hv;
        efDiff[diffBase + i] = d;
        ef[efBase + H_DIM + i] = Math.abs(d);
      }
      ef[efBase + 2 * H_DIM] = feats.edgeSameRegion[e];

      const e1Base = e * H_EDGE;
      for (let o = 0; o < H_EDGE; o++) {
        let s = P[bE1Off + o];
        const row = wE1Off + o * EDGE_IN;
        for (let i = 0; i < EDGE_IN; i++) s += P[row + i] * ef[efBase + i];
        e1[e1Base + o] = Math.tanh(s);
      }
      let sOut = P[bE2Off];
      for (let i = 0; i < H_EDGE; i++) sOut += P[wE2Off + i] * e1[e1Base + i];
      edgeLogits[e] = sOut;
    }

    return {
      feats,
      pCtx,
      h0,
      hStates,
      gVecs,
      mSelf: mSelfArr,
      mGs: mGsArr,
      mGd: mGdArr,
      mReg: mRegArr,
      mX0,
      agg: aggArr,
      zGate: zGateArr,
      cand: candArr,
      p1,
      pipLogits,
      ef,
      efDiff,
      e1,
      edgeLogits,
    };
  }

  private computePipProbsFromHidden(h: Float32Array, numCells: number): Float32Array {
    const P = this.params;
    const wP1Off = OFFSETS.W_p1;
    const bP1Off = OFFSETS.b_p1;
    const wP2Off = OFFSETS.W_p2;
    const bP2Off = OFFSETS.b_p2;
    const probs = new Float32Array(numCells * 7);
    const p1 = new Float32Array(H_PIP);
    const logits = new Float32Array(7);

    for (let c = 0; c < numCells; c++) {
      const hBase = c * H_DIM;
      for (let o = 0; o < H_PIP; o++) {
        let s = P[bP1Off + o];
        const row = wP1Off + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) s += P[row + i] * h[hBase + i];
        p1[o] = Math.tanh(s);
      }
      let maxL = -Infinity;
      for (let k = 0; k < 7; k++) {
        let s = P[bP2Off + k];
        const row = wP2Off + k * H_PIP;
        for (let i = 0; i < H_PIP; i++) s += P[row + i] * p1[i];
        logits[k] = s;
        if (s > maxL) maxL = s;
      }
      let sumE = 0;
      const outBase = c * 7;
      for (let k = 0; k < 7; k++) {
        const e = Math.exp(logits[k] - maxL);
        probs[outBase + k] = e;
        sumE += e;
      }
      for (let k = 0; k < 7; k++) probs[outBase + k] /= sumE;
    }
    return probs;
  }

  public forward(puzzle: PipsPuzzle, state: BoardState, includeIterProbs = false): ForwardResult {
    const cache = this.forwardInternal(puzzle, state);
    const C = cache.feats.numCells;
    const E = cache.feats.numEdges;

    const pipProbs = new Float32Array(C * 7);
    for (let c = 0; c < C; c++) {
      const base = c * 7;
      let maxL = -Infinity;
      for (let k = 0; k < 7; k++) {
        if (cache.pipLogits[base + k] > maxL) maxL = cache.pipLogits[base + k];
      }
      let sumE = 0;
      for (let k = 0; k < 7; k++) {
        const ex = Math.exp(cache.pipLogits[base + k] - maxL);
        pipProbs[base + k] = ex;
        sumE += ex;
      }
      for (let k = 0; k < 7; k++) pipProbs[base + k] /= sumE;
    }

    const edgeProbs = new Float32Array(E);
    for (let e = 0; e < E; e++) {
      edgeProbs[e] = sigmoid(cache.edgeLogits[e]);
    }

    let iterPipProbs: Float32Array[] | undefined;
    if (includeIterProbs) {
      iterPipProbs = [];
      for (let t = 0; t < MP_STEPS; t++) {
        iterPipProbs.push(this.computePipProbsFromHidden(cache.hStates[t], C));
      }
      iterPipProbs.push(pipProbs);
    }

    return {
      pipLogits: cache.pipLogits,
      pipProbs,
      edgeLogits: cache.edgeLogits,
      edgeProbs,
      iterPipProbs,
    };
  }

  /**
   * Forward + exact analytical backward pass on a single (puzzle, partialState, groundTruth) example.
   * Accumulates gradients into `this.grads` scaled by `lossScale`.
   */
  public backwardExample(
    puzzle: PipsPuzzle,
    state: BoardState,
    solution: Placement[],
    lossScale = 1.0,
  ): LossMetrics {
    const cache = this.forwardInternal(puzzle, state);
    const C = cache.feats.numCells;
    const E = cache.feats.numEdges;
    const P = this.params;
    const G = this.grads;

    // Build ground-truth lookup from solution
    const truePip = new Int8Array(C).fill(-1);
    const trueEdgeMask = new Uint8Array(E);
    const trueIncidentEdge = new Int32Array(C).fill(-1);
    const truePlacementKeys = new Set<string>();

    for (const pl of solution) {
      truePip[pl.u] = pl.pipU;
      truePip[pl.v] = pl.pipV;
      trueEdgeMask[pl.edgeId] = 1;
      trueIncidentEdge[pl.u] = pl.edgeId;
      trueIncidentEdge[pl.v] = pl.edgeId;
      if (state.cellPips[pl.u] < 0 && state.cellPips[pl.v] < 0) {
        truePlacementKeys.add(`${pl.edgeId}:${pl.pipU}:${pl.pipV}`);
      }
    }

    const dPipLogits = new Float32Array(C * 7);
    const dEdgeLogits = new Float32Array(E);

    // ---- 1. Cell Pip Cross-Entropy Loss ----
    let pipLoss = 0;
    let pipCorrect = 0;
    let pipTotal = 0;
    const unplacedCells: number[] = [];
    for (let c = 0; c < C; c++) {
      if (cache.feats.unplacedMask[c] && truePip[c] >= 0) unplacedCells.push(c);
    }
    pipTotal = unplacedCells.length;
    if (pipTotal > 0) {
      const w = (1.0 / pipTotal) * lossScale;
      for (const c of unplacedCells) {
        const base = c * 7;
        const target = truePip[c];
        let maxL = -Infinity;
        let bestK = 0;
        for (let k = 0; k < 7; k++) {
          const lv = cache.pipLogits[base + k];
          if (lv > maxL) {
            maxL = lv;
            bestK = k;
          }
        }
        if (bestK === target) pipCorrect++;
        let sumE = 0;
        for (let k = 0; k < 7; k++) sumE += Math.exp(cache.pipLogits[base + k] - maxL);
        const lse = maxL + Math.log(sumE);
        pipLoss += (lse - cache.pipLogits[base + target]) / pipTotal;

        for (let k = 0; k < 7; k++) {
          const prob = Math.exp(cache.pipLogits[base + k] - lse);
          dPipLogits[base + k] += (prob - (k === target ? 1 : 0)) * w;
        }
      }
    }

    // ---- 2. Edge Binary Cross-Entropy + Per-Cell Incident Edge Softmax Loss ----
    let edgeBceLoss = 0;
    let edgeCellLoss = 0;
    let edgeCorrect = 0;
    let edgeTotal = 0;

    const unplacedEdges: number[] = [];
    for (let e = 0; e < E; e++) {
      const ed = puzzle.edges[e];
      if (cache.feats.unplacedMask[ed.u] && cache.feats.unplacedMask[ed.v]) {
        unplacedEdges.push(e);
      }
    }
    if (unplacedEdges.length > 0) {
      const wBce = (0.7 / unplacedEdges.length) * lossScale;
      for (const e of unplacedEdges) {
        const y = trueEdgeMask[e];
        const x = cache.edgeLogits[e];
        const p = sigmoid(x);
        // Stable BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
        edgeBceLoss += (Math.max(x, 0) - x * y + Math.log1p(Math.exp(-Math.abs(x)))) / unplacedEdges.length;
        dEdgeLogits[e] += (p - y) * wBce;
      }
    }

    // Per-cell incident edge softmax (only for unplaced cells with >=2 unplaced incident edges)
    const multiCells: Array<{ c: number; inc: number[]; targetIdx: number }> = [];
    for (const c of unplacedCells) {
      const inc: number[] = [];
      const targetEdge = trueIncidentEdge[c];
      let targetIdx = -1;
      for (const eid of puzzle.incidentEdges[c]) {
        const ed = puzzle.edges[eid];
        const other = ed.u === c ? ed.v : ed.u;
        if (cache.feats.unplacedMask[other]) {
          if (eid === targetEdge) targetIdx = inc.length;
          inc.push(eid);
        }
      }
      if (inc.length >= 2 && targetIdx >= 0) {
        multiCells.push({ c, inc, targetIdx });
      }
    }
    edgeTotal = multiCells.length;
    if (multiCells.length > 0) {
      const wCellEdge = (0.7 / multiCells.length) * lossScale;
      for (const item of multiCells) {
        let maxL = -Infinity;
        let bestI = 0;
        for (let i = 0; i < item.inc.length; i++) {
          const lv = cache.edgeLogits[item.inc[i]];
          if (lv > maxL) {
            maxL = lv;
            bestI = i;
          }
        }
        if (bestI === item.targetIdx) edgeCorrect++;
        let sumE = 0;
        for (let i = 0; i < item.inc.length; i++) {
          sumE += Math.exp(cache.edgeLogits[item.inc[i]] - maxL);
        }
        const lse = maxL + Math.log(sumE);
        edgeCellLoss += (lse - cache.edgeLogits[item.inc[item.targetIdx]]) / multiCells.length;
        for (let i = 0; i < item.inc.length; i++) {
          const prob = Math.exp(cache.edgeLogits[item.inc[i]] - lse);
          dEdgeLogits[item.inc[i]] += (prob - (i === item.targetIdx ? 1 : 0)) * wCellEdge;
        }
      }
    }

    // ---- 3. Multi-Positive Candidate Move Ranking Loss ----
    // Deduplicate identical remaining domino values (a, b) so moves aren't double-counted
    let moveLoss = 0;
    let moveTop1Hit = 0;
    let moveEvaluated = 0;

    if (unplacedEdges.length > 0 && truePlacementKeys.size > 0) {
      const uniquePairs: Array<[number, number]> = [];
      const seenPair = new Uint8Array(F_POOL);
      for (let i = 0; i < puzzle.dominoes.length; i++) {
        if (state.usedDominoes[i]) continue;
        const d = puzzle.dominoes[i];
        const idx = dominoTypeIndex(d.a, d.b);
        if (!seenPair[idx]) {
          seenPair[idx] = 1;
          uniquePairs.push([d.a, d.b]);
        }
      }

      interface MoveCand {
        e: number;
        u: number;
        v: number;
        pu: number;
        pv: number;
        score: number;
        isPos: boolean;
      }

      const moves: MoveCand[] = [];
      let maxAll = -Infinity;
      let maxPos = -Infinity;
      let bestMoveIsPos = false;
      let posCount = 0;

      for (const e of unplacedEdges) {
        const ed = puzzle.edges[e];
        const u = ed.u;
        const v = ed.v;
        const eL = cache.edgeLogits[e];
        for (let i = 0; i < uniquePairs.length; i++) {
          const [a, b] = uniquePairs[i];
          // Orientation 1: (a @ u, b @ v)
          {
            const score = eL + cache.pipLogits[u * 7 + a] + cache.pipLogits[v * 7 + b];
            const isPos = truePlacementKeys.has(`${e}:${a}:${b}`);
            moves.push({ e, u, v, pu: a, pv: b, score, isPos });
            if (score > maxAll) {
              maxAll = score;
              bestMoveIsPos = isPos;
            }
            if (isPos) {
              posCount++;
              if (score > maxPos) maxPos = score;
            }
          }
          if (a !== b) {
            // Orientation 2: (b @ u, a @ v)
            const score = eL + cache.pipLogits[u * 7 + b] + cache.pipLogits[v * 7 + a];
            const isPos = truePlacementKeys.has(`${e}:${b}:${a}`);
            moves.push({ e, u, v, pu: b, pv: a, score, isPos });
            if (score > maxAll) {
              maxAll = score;
              bestMoveIsPos = isPos;
            }
            if (isPos) {
              posCount++;
              if (score > maxPos) maxPos = score;
            }
          }
        }
      }

      if (posCount > 0 && moves.length > posCount) {
        moveEvaluated = 1;
        if (bestMoveIsPos) moveTop1Hit = 1;

        let sumAll = 0;
        let sumPos = 0;
        for (let i = 0; i < moves.length; i++) {
          const m = moves[i];
          sumAll += Math.exp(m.score - maxAll);
          if (m.isPos) sumPos += Math.exp(m.score - maxPos);
        }
        const lseAll = maxAll + Math.log(sumAll);
        const lsePos = maxPos + Math.log(sumPos);
        moveLoss = lseAll - lsePos;

        const wMove = 0.8 * lossScale;
        for (let i = 0; i < moves.length; i++) {
          const m = moves[i];
          const pAll = Math.exp(m.score - lseAll);
          const pPos = m.isPos ? Math.exp(m.score - lsePos) : 0;
          const ds = (pAll - pPos) * wMove;
          dEdgeLogits[m.e] += ds;
          dPipLogits[m.u * 7 + m.pu] += ds;
          dPipLogits[m.v * 7 + m.pv] += ds;
        }
      }
    }

    // ======================== BACKPROPAGATION ========================
    const dHNext = new Float32Array(C * H_DIM);
    const wP1Off = OFFSETS.W_p1;
    const bP1Off = OFFSETS.b_p1;
    const wP2Off = OFFSETS.W_p2;
    const bP2Off = OFFSETS.b_p2;
    const wE1Off = OFFSETS.W_e1;
    const bE1Off = OFFSETS.b_e1;
    const wE2Off = OFFSETS.W_e2;
    const bE2Off = OFFSETS.b_e2;

    // Backprop Pip Head -> dHNext (which is dL/dhFinal)
    const dP1 = new Float32Array(H_PIP);
    for (let c = 0; c < C; c++) {
      const outBase = c * 7;
      const p1Base = c * H_PIP;
      const hBase = c * H_DIM;
      dP1.fill(0);
      for (let k = 0; k < 7; k++) {
        const dL = dPipLogits[outBase + k];
        if (dL === 0) continue;
        G[bP2Off + k] += dL;
        const row = wP2Off + k * H_PIP;
        for (let i = 0; i < H_PIP; i++) {
          G[row + i] += dL * cache.p1[p1Base + i];
          dP1[i] += dL * P[row + i];
        }
      }
      for (let o = 0; o < H_PIP; o++) {
        const p1v = cache.p1[p1Base + o];
        const dPre = dP1[o] * (1 - p1v * p1v);
        if (dPre === 0) continue;
        G[bP1Off + o] += dPre;
        const row = wP1Off + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) {
          G[row + i] += dPre * cache.hStates[MP_STEPS][hBase + i];
          dHNext[hBase + i] += dPre * P[row + i];
        }
      }
    }

    // Backprop Edge Head -> dHNext
    const dEf = new Float32Array(EDGE_IN);
    for (let e = 0; e < E; e++) {
      const dOut = dEdgeLogits[e];
      if (dOut === 0) continue;
      G[bE2Off] += dOut;
      const e1Base = e * H_EDGE;
      const efBase = e * EDGE_IN;
      const diffBase = e * H_DIM;
      dEf.fill(0);
      for (let o = 0; o < H_EDGE; o++) {
        const e1v = cache.e1[e1Base + o];
        G[wE2Off + o] += dOut * e1v;
        const dPre = dOut * P[wE2Off + o] * (1 - e1v * e1v);
        G[bE1Off + o] += dPre;
        const row = wE1Off + o * EDGE_IN;
        for (let i = 0; i < EDGE_IN; i++) {
          G[row + i] += dPre * cache.ef[efBase + i];
          dEf[i] += dPre * P[row + i];
        }
      }
      const edge = puzzle.edges[e];
      const uBase = edge.u * H_DIM;
      const vBase = edge.v * H_DIM;
      for (let i = 0; i < H_DIM; i++) {
        const dSum = dEf[i];
        const diff = cache.efDiff[diffBase + i];
        const sgn = diff > 0 ? 1 : diff < 0 ? -1 : 0;
        const dDiff = dEf[H_DIM + i] * sgn;
        dHNext[uBase + i] += dSum + dDiff;
        dHNext[vBase + i] += dSum - dDiff;
      }
    }

    // Backprop through T recurrent message-passing iterations
    const wSelfOff = OFFSETS.W_self;
    const wGsOff = OFFSETS.W_gs;
    const wGdOff = OFFSETS.W_gd;
    const wRegOff = OFFSETS.W_reg;
    const wGlobOff = OFFSETS.W_glob;
    const wX0Off = OFFSETS.W_x0;
    const bMsgOff = OFFSETS.b_msg;
    const wZOff = OFFSETS.W_z;
    const bZOff = OFFSETS.b_z;
    const wHOff = OFFSETS.W_h;
    const bHOff = OFFSETS.b_h;

    const dMX0 = new Float32Array(C * H_DIM);
    let dH = dHNext;

    for (let t = MP_STEPS - 1; t >= 0; t--) {
      const hCur = cache.hStates[t];
      const agg = cache.agg[t];
      const zGate = cache.zGate[t];
      const cand = cache.cand[t];
      const gVec = cache.gVecs[t];

      const dHPrev = new Float32Array(C * H_DIM);
      const dAgg = new Float32Array(C * H_DIM);

      // GRU-style residual backprop
      for (let c = 0; c < C; c++) {
        const base = c * H_DIM;
        for (let o = 0; o < H_DIM; o++) {
          const dh = dH[base + o];
          const z = zGate[base + o];
          const ch = cand[base + o];
          const hvCur = hCur[base + o];

          dHPrev[base + o] += dh * (1 - z);
          const dPreZ = dh * (ch - hvCur) * z * (1 - z);
          const dPreH = dh * z * (1 - ch * ch);

          G[bZOff + o] += dPreZ;
          G[bHOff + o] += dPreH;

          const rowZ = wZOff + o * (2 * H_DIM);
          const rowH = wHOff + o * (2 * H_DIM);
          for (let i = 0; i < H_DIM; i++) {
            const hi = hCur[base + i];
            const ai = agg[base + i];
            G[rowZ + i] += dPreZ * hi;
            G[rowZ + H_DIM + i] += dPreZ * ai;
            G[rowH + i] += dPreH * hi;
            G[rowH + H_DIM + i] += dPreH * ai;

            dHPrev[base + i] += dPreZ * P[rowZ + i] + dPreH * P[rowH + i];
            dAgg[base + i] += dPreZ * P[rowZ + H_DIM + i] + dPreH * P[rowH + H_DIM + i];
          }
        }
      }

      // Aggregation backprop -> dMSelf, dMGs, dMGd, dMReg, dMGlob, dMX0, db_msg
      const dMSelf = new Float32Array(C * H_DIM);
      const dMGs = new Float32Array(C * H_DIM);
      const dMGd = new Float32Array(C * H_DIM);
      const dMReg = new Float32Array(C * H_DIM);
      const dMGlob = new Float32Array(H_DIM);

      // Sum dAgg per region for O(C * H) region sibling backprop
      const numRegions = puzzle.regions.length;
      const dRegSum = new Float32Array(numRegions * H_DIM);
      for (let r = 0; r < numRegions; r++) {
        const reg = puzzle.regions[r];
        const rBase = r * H_DIM;
        for (let k = 0; k < reg.cells.length; k++) {
          const cBase = reg.cells[k] * H_DIM;
          for (let o = 0; o < H_DIM; o++) {
            dRegSum[rBase + o] += dAgg[cBase + o];
          }
        }
      }

      for (let c = 0; c < C; c++) {
        const base = c * H_DIM;
        const rId = puzzle.cells[c].regionId;
        const rBase = rId * H_DIM;

        for (let o = 0; o < H_DIM; o++) {
          const da = dAgg[base + o];
          G[bMsgOff + o] += da;
          dMSelf[base + o] += da;
          dMX0[base + o] += da;
          dMGlob[o] += da;
          if (rId >= 0) {
            dMReg[base + o] += 0.25 * (dRegSum[rBase + o] - da);
          }
        }

        // Neighbor adjacency is symmetric, so cell c's mGs/mGd contributed 0.25 to each neighbor nb's agg
        const nbrs = puzzle.neighbors[c];
        for (let k = 0; k < nbrs.length; k++) {
          const nb = nbrs[k];
          const nbBase = nb * H_DIM;
          const sameR = rId >= 0 && rId === puzzle.cells[nb].regionId;
          const dst = sameR ? dMGs : dMGd;
          for (let o = 0; o < H_DIM; o++) {
            dst[base + o] += 0.25 * dAgg[nbBase + o];
          }
        }
      }

      // Linear message projections backprop
      const dGVec = new Float32Array(H_DIM);
      for (let o = 0; o < H_DIM; o++) {
        const dmg = dMGlob[o];
        const row = wGlobOff + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) {
          G[row + i] += dmg * gVec[i];
          dGVec[i] += dmg * P[row + i];
        }
      }
      if (cache.feats.unplacedCount > 0) {
        const invU = 1 / cache.feats.unplacedCount;
        for (let c = 0; c < C; c++) {
          if (!cache.feats.unplacedMask[c]) continue;
          const base = c * H_DIM;
          for (let i = 0; i < H_DIM; i++) {
            dHPrev[base + i] += dGVec[i] * invU;
          }
        }
      }

      for (let c = 0; c < C; c++) {
        const base = c * H_DIM;
        for (let o = 0; o < H_DIM; o++) {
          const ds = dMSelf[base + o];
          const dgs = dMGs[base + o];
          const dgd = dMGd[base + o];
          const dr = dMReg[base + o];
          const rOff = o * H_DIM;
          for (let i = 0; i < H_DIM; i++) {
            const hv = hCur[base + i];
            G[wSelfOff + rOff + i] += ds * hv;
            G[wGsOff + rOff + i] += dgs * hv;
            G[wGdOff + rOff + i] += dgd * hv;
            G[wRegOff + rOff + i] += dr * hv;
            dHPrev[base + i] +=
              ds * P[wSelfOff + rOff + i] +
              dgs * P[wGsOff + rOff + i] +
              dgd * P[wGdOff + rOff + i] +
              dr * P[wRegOff + rOff + i];
          }
        }
      }

      dH = dHPrev;
    }

    // Combine dH (= dL/dh0 via hStates[0]) + dMX0 (= dL/d(W_x0 h0))
    const dH0 = dH;
    for (let c = 0; c < C; c++) {
      const base = c * H_DIM;
      for (let o = 0; o < H_DIM; o++) {
        const dm = dMX0[base + o];
        const row = wX0Off + o * H_DIM;
        for (let i = 0; i < H_DIM; i++) {
          G[row + i] += dm * cache.h0[base + i];
          dH0[base + i] += dm * P[row + i];
        }
      }
    }

    // Backprop initial cell encoding h0 = tanh(W_in x_c + b_in + pCtx)
    const wInOff = OFFSETS.W_in;
    const bInOff = OFFSETS.b_in;
    const wPoolOff = OFFSETS.W_pool;
    const bPoolOff = OFFSETS.b_pool;
    const dPCtx = new Float32Array(H_DIM);

    for (let c = 0; c < C; c++) {
      const hBase = c * H_DIM;
      const xBase = c * F_CELL;
      for (let o = 0; o < H_DIM; o++) {
        const hv = cache.h0[hBase + o];
        const dPre = dH0[hBase + o] * (1 - hv * hv);
        G[bInOff + o] += dPre;
        dPCtx[o] += dPre;
        const row = wInOff + o * F_CELL;
        for (let i = 0; i < F_CELL; i++) {
          const xv = cache.feats.cellFeatures[xBase + i];
          if (xv !== 0) G[row + i] += dPre * xv;
        }
      }
    }

    // Backprop domino pool embedding pCtx = W_pool pool + b_pool
    for (let o = 0; o < H_DIM; o++) {
      const dp = dPCtx[o];
      G[bPoolOff + o] += dp;
      const row = wPoolOff + o * F_POOL;
      for (let i = 0; i < F_POOL; i++) {
        const pv = cache.feats.poolFeatures[i];
        if (pv !== 0) G[row + i] += dp * pv;
      }
    }

    const edgeLoss = 0.7 * edgeBceLoss + 0.7 * edgeCellLoss;
    const totalLoss = pipLoss + edgeLoss + 0.8 * moveLoss;

    return {
      totalLoss,
      pipLoss,
      edgeLoss,
      moveLoss,
      pipCorrect,
      pipTotal,
      edgeCorrect,
      edgeTotal,
      moveTop1Hit,
      moveEvaluated,
    };
  }

  /** Apply one AdamW optimizer step with gradient norm clipping. */
  public stepAdam(lr = 0.003, weightDecay = 1e-4, clipNorm = 2.0): void {
    this.stepsTrained++;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.stepsTrained);
    const bc2 = 1 - Math.pow(beta2, this.stepsTrained);

    // Global L2 gradient clipping
    let normSq = 0;
    for (let i = 0; i < TOTAL_PARAMS; i++) {
      const g = this.grads[i];
      normSq += g * g;
    }
    const norm = Math.sqrt(normSq);
    const scale = norm > clipNorm ? clipNorm / norm : 1.0;

    for (let i = 0; i < TOTAL_PARAMS; i++) {
      const g = this.grads[i] * scale;
      const mVal = beta1 * this.m[i] + (1 - beta1) * g;
      const vVal = beta2 * this.v[i] + (1 - beta2) * g * g;
      this.m[i] = mVal;
      this.v[i] = vVal;
      const mHat = mVal / bc1;
      const vHat = vVal / bc2;
      this.params[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + weightDecay * this.params[i]);
    }
    this.grads.fill(0);
  }

  /** Serialize weights compactly as int16-quantized base64 (~30KB!). */
  public serialize(quantized = true): SerializedWeights {
    let data: string;
    let scale: number | undefined;
    if (quantized) {
      let maxAbs = 1e-6;
      for (let i = 0; i < TOTAL_PARAMS; i++) {
        const a = Math.abs(this.params[i]);
        if (a > maxAbs) maxAbs = a;
      }
      scale = maxAbs / 32767;
      const q = new Int16Array(TOTAL_PARAMS);
      for (let i = 0; i < TOTAL_PARAMS; i++) {
        q[i] = Math.max(-32767, Math.min(32767, Math.round(this.params[i] / scale)));
      }
      data = bytesToBase64(new Uint8Array(q.buffer));
    } else {
      data = bytesToBase64(new Uint8Array(this.params.buffer));
    }

    return {
      version: 1,
      arch: {
        fCell: F_CELL,
        fPool: F_POOL,
        hDim: H_DIM,
        mpSteps: MP_STEPS,
        hPip: H_PIP,
        hEdge: H_EDGE,
        totalParams: TOTAL_PARAMS,
      },
      stepsTrained: this.stepsTrained,
      encoding: quantized ? 'int16-b64' : 'float32-b64',
      scale,
      data,
    };
  }

  public loadSerialized(weights: SerializedWeights): void {
    if (weights.arch.totalParams !== TOTAL_PARAMS) {
      throw new Error(
        `Weight architecture mismatch: expected ${TOTAL_PARAMS} params, got ${weights.arch.totalParams}`,
      );
    }
    const bytes = base64ToBytes(weights.data);
    if (weights.encoding === 'int16-b64') {
      const q = new Int16Array(bytes.buffer, bytes.byteOffset, TOTAL_PARAMS);
      const scale = weights.scale ?? 1 / 32767;
      for (let i = 0; i < TOTAL_PARAMS; i++) {
        this.params[i] = q[i] * scale;
      }
    } else {
      const f = new Float32Array(bytes.buffer, bytes.byteOffset, TOTAL_PARAMS);
      this.params.set(f);
    }
    this.m.fill(0);
    this.v.fill(0);
    this.grads.fill(0);
    this.stepsTrained = weights.stepsTrained ?? 0;
  }
}

function bytesToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToBytes(b64: string): Uint8Array {
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}
