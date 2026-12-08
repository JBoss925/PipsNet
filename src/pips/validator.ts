import { BoardState, PipsPuzzle, Placement, Region, RegionStatus } from './types';

export function evaluateRegion(region: Region, cellPips: Int8Array): RegionStatus {
  const { type, value = 0 } = region.constraint;
  let sum = 0;
  let unplaced = 0;
  let seenMask = 0;
  let distinctCount = 0;
  let duplicateFound = false;

  for (let i = 0; i < region.cells.length; i++) {
    const pip = cellPips[region.cells[i]];
    if (pip < 0) {
      unplaced++;
    } else {
      sum += pip;
      const bit = 1 << pip;
      if ((seenMask & bit) !== 0) {
        duplicateFound = true;
      } else {
        seenMask |= bit;
        distinctCount++;
      }
    }
  }

  switch (type) {
    case 'none':
      return unplaced === 0 ? 'satisfied' : 'open';
    case 'sum':
      if (unplaced === 0) return sum === value ? 'satisfied' : 'violated';
      if (sum > value || sum + 6 * unplaced < value) return 'violated';
      return 'open';
    case 'lt':
      if (unplaced === 0) return sum < value ? 'satisfied' : 'violated';
      if (sum >= value) return 'violated';
      return 'open';
    case 'gt':
      if (unplaced === 0) return sum > value ? 'satisfied' : 'violated';
      if (sum + 6 * unplaced <= value) return 'violated';
      return 'open';
    case 'eq':
      if (distinctCount > 1) return 'violated';
      return unplaced === 0 ? 'satisfied' : 'open';
    case 'neq':
      if (duplicateFound || region.cells.length > 7) return 'violated';
      return unplaced === 0 ? 'satisfied' : 'open';
  }
}

export function evaluateAllRegions(puzzle: PipsPuzzle, cellPips: Int8Array): RegionStatus[] {
  return puzzle.regions.map((r) => evaluateRegion(r, cellPips));
}

export function isPuzzleSolved(puzzle: PipsPuzzle, state: BoardState): boolean {
  if (state.placements.length !== puzzle.dominoes.length) return false;
  for (let i = 0; i < puzzle.cells.length; i++) {
    if (state.cellPips[i] < 0) return false;
  }
  for (let i = 0; i < puzzle.regions.length; i++) {
    if (evaluateRegion(puzzle.regions[i], state.cellPips) !== 'satisfied') {
      return false;
    }
  }
  return true;
}

/**
 * Check whether placing p is locally legal (regions touched remain non-violated,
 * and remaining unplaced cells do not split into an odd-sized connected component).
 */
export function isPlacementConsistent(
  puzzle: PipsPuzzle,
  state: BoardState,
  p: Placement,
  checkParityComponents = true,
): boolean {
  if (state.cellPips[p.u] >= 0 || state.cellPips[p.v] >= 0) return false;
  if (state.usedDominoes[p.dominoId]) return false;

  // Temporarily apply pips
  state.cellPips[p.u] = p.pipU;
  state.cellPips[p.v] = p.pipV;

  let ok = true;
  const regU = puzzle.cells[p.u].regionId;
  const regV = puzzle.cells[p.v].regionId;
  if (regU >= 0 && evaluateRegion(puzzle.regions[regU], state.cellPips) === 'violated') {
    ok = false;
  }
  if (ok && regV >= 0 && regV !== regU && evaluateRegion(puzzle.regions[regV], state.cellPips) === 'violated') {
    ok = false;
  }

  if (ok && checkParityComponents) {
    ok = hasOnlyEvenUnplacedComponents(puzzle, state.cellPips);
  }

  // Revert
  state.cellPips[p.u] = -1;
  state.cellPips[p.v] = -1;
  return ok;
}

/**
 * Every connected component of unplaced cells must have even size AND equal
 * checkerboard black/white counts to admit a domino tiling.
 */
export function hasOnlyEvenUnplacedComponents(puzzle: PipsPuzzle, cellPips: Int8Array): boolean {
  const n = puzzle.cells.length;
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);

  for (let start = 0; start < n; start++) {
    if (cellPips[start] >= 0 || visited[start]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    visited[start] = 1;
    let count = 0;
    let parityBalance = 0;

    while (head < tail) {
      const cur = queue[head++];
      count++;
      const cell = puzzle.cells[cur];
      parityBalance += ((cell.r + cell.c) & 1) === 0 ? 1 : -1;
      const nbrs = puzzle.neighbors[cur];
      for (let i = 0; i < nbrs.length; i++) {
        const nb = nbrs[i];
        if (cellPips[nb] < 0 && !visited[nb]) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }

    if ((count & 1) !== 0 || parityBalance !== 0) {
      return false;
    }
  }
  return true;
}

/** Return violated region IDs if placement were made (for visual feedback). */
export function getViolatedRegionsForPlacement(
  puzzle: PipsPuzzle,
  state: BoardState,
  p: Placement,
): number[] {
  const prevU = state.cellPips[p.u];
  const prevV = state.cellPips[p.v];
  state.cellPips[p.u] = p.pipU;
  state.cellPips[p.v] = p.pipV;

  const violated: number[] = [];
  const regU = puzzle.cells[p.u].regionId;
  const regV = puzzle.cells[p.v].regionId;
  if (regU >= 0 && evaluateRegion(puzzle.regions[regU], state.cellPips) === 'violated') {
    violated.push(regU);
  }
  if (regV >= 0 && regV !== regU && evaluateRegion(puzzle.regions[regV], state.cellPips) === 'violated') {
    violated.push(regV);
  }

  state.cellPips[p.u] = prevU;
  state.cellPips[p.v] = prevV;
  return violated;
}
