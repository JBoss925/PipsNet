import {
  BoardCell,
  BoardEdge,
  Difficulty,
  Domino,
  PipsPuzzle,
  Placement,
  Region,
  RegionConstraint,
  RuleMode,
} from './types';

export interface Rng {
  next(): number; // [0, 1)
  int(min: number, maxInclusive: number): number;
  pick<T>(arr: readonly T[]): T;
  shuffle<T>(arr: T[]): T[];
}

export function createRng(seed?: number): Rng {
  let s = (seed ?? (Date.now() ^ (Math.random() * 0x7fffffff))) >>> 0;
  if (s === 0) s = 0x6d2b79f5;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    int(min: number, maxInclusive: number) {
      return min + Math.floor(next() * (maxInclusive - min + 1));
    },
    pick<T>(arr: readonly T[]): T {
      return arr[Math.floor(next() * arr.length)];
    },
    shuffle<T>(arr: T[]): T[] {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        const tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
      }
      return arr;
    },
  };
}

export interface GenerateOptions {
  difficulty?: Difficulty;
  ruleMode?: RuleMode;
  dominoCount?: number;
  seed?: number;
}

const DIRS = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
] as const;

function buildAllDoubleSixDominoes(): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  for (let a = 0; a <= 6; a++) {
    for (let b = a; b <= 6; b++) {
      out.push([a, b]);
    }
  }
  return out;
}

const ALL_DOMINOES = buildAllDoubleSixDominoes();

function dominoRangeForDifficulty(diff: Difficulty): [number, number] {
  switch (diff) {
    case 'easy':
      return [4, 5];
    case 'medium':
      return [6, 7];
    case 'hard':
      return [8, 10];
  }
}

/**
 * Procedurally generate a solved Pips puzzle:
 * 1. Create a connected domino arrangement (polyomino tiled by N dominoes)
 * 2. Assign random double-6 dominoes to each pair of cells
 * 3. Partition the board into arbitrary connected boundaries (regions)
 * 4. Compute exact pip counts / NYT Pips constraints for each boundary
 */
export function generatePuzzle(opts: GenerateOptions = {}): PipsPuzzle {
  const difficulty: Difficulty = opts.difficulty ?? 'medium';
  const ruleMode: RuleMode = opts.ruleMode ?? 'full';
  const rng = createRng(opts.seed);

  const [minN, maxN] = dominoRangeForDifficulty(difficulty);
  const numDominoes = opts.dominoCount ?? rng.int(minN, maxN);
  const maxSpan = numDominoes <= 5 ? 5 : numDominoes <= 7 ? 6 : 7;

  // Step 1: Grow connected domino arrangement on an integer lattice
  interface RawDominoSpot {
    r1: number;
    c1: number;
    r2: number;
    c2: number;
  }

  let spots: RawDominoSpot[] = [];
  for (let attempt = 0; attempt < 20; attempt++) {
    const occupied = new Set<string>();
    const key = (r: number, c: number) => `${r},${c}`;
    const list: Array<[number, number]> = [];
    spots = [];

    const horiz0 = rng.next() < 0.5;
    const d0: RawDominoSpot = horiz0
      ? { r1: 0, c1: 0, r2: 0, c2: 1 }
      : { r1: 0, c1: 0, r2: 1, c2: 0 };
    spots.push(d0);
    occupied.add(key(d0.r1, d0.c1));
    occupied.add(key(d0.r2, d0.c2));
    list.push([d0.r1, d0.c1], [d0.r2, d0.c2]);

    let minR = Math.min(d0.r1, d0.r2);
    let maxR = Math.max(d0.r1, d0.r2);
    let minC = Math.min(d0.c1, d0.c2);
    let maxC = Math.max(d0.c1, d0.c2);

    while (spots.length < numDominoes) {
      // Collect candidate domino placements touching current shape
      const candidates: Array<{ spot: RawDominoSpot; weight: number }> = [];
      const seenCandidate = new Set<string>();

      for (const [r, c] of list) {
        for (const [dr, dc] of DIRS) {
          const r1 = r + dr;
          const c1 = c + dc;
          if (occupied.has(key(r1, c1))) continue;

          for (const [dr2, dc2] of DIRS) {
            const r2 = r1 + dr2;
            const c2 = c1 + dc2;
            if (occupied.has(key(r2, c2))) continue;

            const nMinR = Math.min(minR, r1, r2);
            const nMaxR = Math.max(maxR, r1, r2);
            const nMinC = Math.min(minC, c1, c2);
            const nMaxC = Math.max(maxC, c1, c2);
            if (nMaxR - nMinR + 1 > maxSpan || nMaxC - nMinC + 1 > maxSpan) continue;

            // Canonicalize spot key
            const aFirst = r1 < r2 || (r1 === r2 && c1 < c2);
            const sKey = aFirst
              ? `${r1},${c1}|${r2},${c2}`
              : `${r2},${c2}|${r1},${c1}`;
            if (seenCandidate.has(sKey)) continue;
            seenCandidate.add(sKey);

            // Count how many occupied neighbors the new domino touches (encourages compact NYT Pips shapes)
            let touches = 0;
            for (const [tr, tc] of DIRS) {
              if (occupied.has(key(r1 + tr, c1 + tc))) touches++;
              if (occupied.has(key(r2 + tr, c2 + tc))) touches++;
            }
            // Balance between organic compactness and interesting cutouts
            const weight = touches === 2 ? 4.0 : touches === 3 ? 3.5 : touches === 1 ? 1.4 : 2.2;
            candidates.push({
              spot: aFirst ? { r1, c1, r2, c2 } : { r1: r2, c1: c2, r2: r1, c2: c1 },
              weight,
            });
          }
        }
      }

      if (candidates.length === 0) break;

      // Weighted sample
      let totalW = 0;
      for (const cand of candidates) totalW += cand.weight;
      let pickVal = rng.next() * totalW;
      let chosen = candidates[candidates.length - 1].spot;
      for (const cand of candidates) {
        pickVal -= cand.weight;
        if (pickVal <= 0) {
          chosen = cand.spot;
          break;
        }
      }

      spots.push(chosen);
      occupied.add(key(chosen.r1, chosen.c1));
      occupied.add(key(chosen.r2, chosen.c2));
      list.push([chosen.r1, chosen.c1], [chosen.r2, chosen.c2]);
      minR = Math.min(minR, chosen.r1, chosen.r2);
      maxR = Math.max(maxR, chosen.r1, chosen.r2);
      minC = Math.min(minC, chosen.c1, chosen.c2);
      maxC = Math.max(maxC, chosen.c1, chosen.c2);
    }

    if (spots.length === numDominoes) break;
  }

  // Normalize coordinates
  let minR = Infinity;
  let maxR = -Infinity;
  let minC = Infinity;
  let maxC = -Infinity;
  for (const s of spots) {
    minR = Math.min(minR, s.r1, s.r2);
    maxR = Math.max(maxR, s.r1, s.r2);
    minC = Math.min(minC, s.c1, s.c2);
    maxC = Math.max(maxC, s.c1, s.c2);
  }
  const rows = maxR - minR + 1;
  const cols = maxC - minC + 1;

  const cellGrid: number[][] = Array.from({ length: rows }, () =>
    Array<number>(cols).fill(-1),
  );
  const coordSet: Array<[number, number]> = [];
  for (const s of spots) {
    coordSet.push([s.r1 - minR, s.c1 - minC], [s.r2 - minR, s.c2 - minC]);
  }
  // Sort cells in row-major order for clean deterministic IDs
  coordSet.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));

  const cells: BoardCell[] = coordSet.map(([r, c], idx) => {
    cellGrid[r][c] = idx;
    return { id: idx, r, c, regionId: -1 };
  });

  // Build adjacency graph and edges
  const edges: BoardEdge[] = [];
  const neighbors: number[][] = Array.from({ length: cells.length }, () => []);
  const incidentEdges: number[][] = Array.from({ length: cells.length }, () => []);
  const edgeLookup = new Map<string, number>();

  for (const cell of cells) {
    // Check right neighbor
    if (cell.c + 1 < cols && cellGrid[cell.r][cell.c + 1] >= 0) {
      const v = cellGrid[cell.r][cell.c + 1];
      const eid = edges.length;
      edges.push({ id: eid, u: cell.id, v, orientation: 'h' });
      neighbors[cell.id].push(v);
      neighbors[v].push(cell.id);
      incidentEdges[cell.id].push(eid);
      incidentEdges[v].push(eid);
      edgeLookup.set(`${cell.id},${v}`, eid);
    }
    // Check bottom neighbor
    if (cell.r + 1 < rows && cellGrid[cell.r + 1][cell.c] >= 0) {
      const v = cellGrid[cell.r + 1][cell.c];
      const eid = edges.length;
      edges.push({ id: eid, u: cell.id, v, orientation: 'v' });
      neighbors[cell.id].push(v);
      neighbors[v].push(cell.id);
      incidentEdges[cell.id].push(eid);
      incidentEdges[v].push(eid);
      edgeLookup.set(`${cell.id},${v}`, eid);
    }
  }

  // Step 2: Assign random unique double-6 dominoes to spots
  const deck = rng.shuffle(ALL_DOMINOES.slice());
  const chosenPairs = deck.slice(0, spots.length);

  // Shuffle tray indices so dominoId reveals nothing about board position
  const trayOrder = rng.shuffle(Array.from({ length: spots.length }, (_, i) => i));
  const dominoes: Domino[] = new Array(spots.length);
  const solution: Placement[] = [];
  const groundPips = new Int8Array(cells.length);
  const dominoPartner = new Int32Array(cells.length).fill(-1);

  for (let i = 0; i < spots.length; i++) {
    const s = spots[i];
    const cA = cellGrid[s.r1 - minR][s.c1 - minC];
    const cB = cellGrid[s.r2 - minR][s.c2 - minC];
    const u = Math.min(cA, cB);
    const v = Math.max(cA, cB);
    const eid = edgeLookup.get(`${u},${v}`)!;

    const [a, b] = chosenPairs[i];
    const dominoId = trayOrder[i];
    dominoes[dominoId] = { id: dominoId, a, b };

    const flip = rng.next() < 0.5;
    const pipU = flip ? b : a;
    const pipV = flip ? a : b;
    groundPips[u] = pipU;
    groundPips[v] = pipV;
    dominoPartner[u] = v;
    dominoPartner[v] = u;

    solution.push({ dominoId, edgeId: eid, u, v, pipU, pipV });
  }

  // Step 3: Draw arbitrary contiguous boundaries (regions) on the domino arrangement
  const unassigned = new Set<number>(cells.map((c) => c.id));
  const rawRegions: number[][] = [];

  while (unassigned.size > 0) {
    // Pick a random unassigned seed cell
    const pool = Array.from(unassigned);
    const seed = rng.pick(pool);
    unassigned.delete(seed);

    // Choose target region size: 1..4 (favor 2-3 cells for rich sum/constraint clues)
    const roll = rng.next();
    let targetSize = roll < 0.16 ? 1 : roll < 0.56 ? 2 : roll < 0.86 ? 3 : 4;
    targetSize = Math.min(targetSize, unassigned.size + 1);

    const group = [seed];
    while (group.length < targetSize) {
      // Collect unassigned neighbors of the current region
      const frontier: Array<{ id: number; weight: number }> = [];
      const seenF = new Set<number>();
      for (const cid of group) {
        for (const nb of neighbors[cid]) {
          if (!unassigned.has(nb) || seenF.has(nb)) continue;
          seenF.add(nb);
          // Slightly prefer crossing domino boundaries so regions tie multiple dominoes together
          const sameDominoAsMember = group.includes(dominoPartner[nb]);
          const weight = sameDominoAsMember ? 0.55 : 1.8;
          frontier.push({ id: nb, weight });
        }
      }
      if (frontier.length === 0) break;

      let tot = 0;
      for (const f of frontier) tot += f.weight;
      let rVal = rng.next() * tot;
      let picked = frontier[frontier.length - 1].id;
      for (const f of frontier) {
        rVal -= f.weight;
        if (rVal <= 0) {
          picked = f.id;
          break;
        }
      }
      group.push(picked);
      unassigned.delete(picked);
    }

    rawRegions.push(group);
  }

  // Optionally leave ~1 small region unconstrained in 'full' mode (like real NYT Pips blank cells)
  const regions: Region[] = [];
  const allowBlanks = ruleMode === 'full' && rawRegions.length >= 4;
  let blankBudget = allowBlanks ? (rng.next() < 0.55 ? 1 : 0) : 0;

  for (const group of rawRegions) {
    if (blankBudget > 0 && group.length <= 2 && rng.next() < 0.45) {
      blankBudget--;
      // Leave cells with regionId = -1 (unconstrained)
      continue;
    }

    const regionId = regions.length;
    for (const cid of group) {
      cells[cid].regionId = regionId;
    }

    // Determine constraint from ground-truth pips
    const pips = group.map((cid) => groundPips[cid]);
    const sum = pips.reduce((acc, v) => acc + v, 0);
    const allEqual = pips.length >= 2 && pips.every((p) => p === pips[0]);
    const allDistinct = pips.length >= 2 && new Set(pips).size === pips.length;

    let constraint: RegionConstraint;
    if (ruleMode === 'sum-only') {
      constraint = { type: 'sum', value: sum };
    } else {
      const r = rng.next();
      if (allEqual && r < 0.78) {
        constraint = { type: 'eq' };
      } else if (allDistinct && pips.length >= 2 && pips.length <= 4 && r < 0.24) {
        constraint = { type: 'neq' };
      } else if (r < 0.80) {
        constraint = { type: 'sum', value: sum };
      } else if (sum <= 6 * pips.length - 3 && rng.next() < 0.5) {
        const delta = rng.int(1, Math.min(2, 6 * pips.length - 1 - sum));
        constraint = { type: 'lt', value: sum + delta };
      } else if (sum >= 3) {
        const delta = rng.int(1, Math.min(2, sum - 1));
        constraint = { type: 'gt', value: sum - delta };
      } else {
        constraint = { type: 'sum', value: sum };
      }
    }

    // Badge sits on the bottom-right-most cell of the region
    let badgeCellId = group[0];
    for (const cid of group) {
      const a = cells[cid];
      const b = cells[badgeCellId];
      if (a.r > b.r || (a.r === b.r && a.c > b.c)) {
        badgeCellId = cid;
      }
    }

    regions.push({
      id: regionId,
      colorIndex: 0,
      cells: group.slice().sort((a, b) => a - b),
      constraint,
      badgeCellId,
    });
  }

  // Greedy graph coloring so adjacent colored regions never share a color
  const NUM_COLORS = 6;
  const regAdj: Set<number>[] = Array.from({ length: regions.length }, () => new Set<number>());
  for (const edge of edges) {
    const ru = cells[edge.u].regionId;
    const rv = cells[edge.v].regionId;
    if (ru >= 0 && rv >= 0 && ru !== rv) {
      regAdj[ru].add(rv);
      regAdj[rv].add(ru);
    }
  }
  const colorOffset = rng.int(0, NUM_COLORS - 1);
  for (let rId = 0; rId < regions.length; rId++) {
    const used = new Set<number>();
    for (const nb of regAdj[rId]) {
      if (nb < rId) used.add(regions[nb].colorIndex);
    }
    let chosenColor = (rId + colorOffset) % NUM_COLORS;
    for (let k = 0; k < NUM_COLORS; k++) {
      const c = (colorOffset + rId + k) % NUM_COLORS;
      if (!used.has(c)) {
        chosenColor = c;
        break;
      }
    }
    regions[rId].colorIndex = chosenColor;
  }

  return {
    id: `pips-${Date.now().toString(36)}-${Math.floor(rng.next() * 1e6).toString(36)}`,
    rows,
    cols,
    cells,
    cellGrid,
    edges,
    neighbors,
    incidentEdges,
    regions,
    dominoes,
    solution,
    difficulty,
    ruleMode,
  };
}
