export type ConstraintType = 'none' | 'sum' | 'eq' | 'neq' | 'lt' | 'gt';

export type Difficulty = 'easy' | 'medium' | 'hard';
export type RuleMode = 'full' | 'sum-only';

export interface RegionConstraint {
  type: ConstraintType;
  value?: number;
}

export interface BoardCell {
  id: number;
  r: number;
  c: number;
  regionId: number; // -1 if unconstrained
}

export interface BoardEdge {
  id: number;
  u: number; // u < v
  v: number;
  orientation: 'h' | 'v';
}

export interface Region {
  id: number;
  colorIndex: number;
  cells: number[];
  constraint: RegionConstraint;
  badgeCellId: number;
}

export interface Domino {
  id: number;
  a: number; // 0..6, canonically a <= b
  b: number; // 0..6
}

export interface Placement {
  dominoId: number;
  edgeId: number;
  u: number;
  v: number;
  pipU: number;
  pipV: number;
}

export interface PipsPuzzle {
  id: string;
  rows: number;
  cols: number;
  cells: BoardCell[];
  cellGrid: number[][]; // [r][c] => cellId or -1
  edges: BoardEdge[];
  neighbors: number[][]; // cellId => adjacent cellIds
  incidentEdges: number[][]; // cellId => incident edgeIds
  regions: Region[];
  dominoes: Domino[];
  solution?: Placement[];
  difficulty: Difficulty;
  ruleMode: RuleMode;
}

export interface BoardState {
  cellPips: Int8Array; // -1 if empty, else 0..6
  cellDomino: Int16Array; // -1 if empty, else dominoId
  usedDominoes: Uint8Array; // 0 or 1 per dominoId
  placements: Placement[];
}

export type RegionStatus = 'open' | 'satisfied' | 'violated';

export function createEmptyState(puzzle: PipsPuzzle): BoardState {
  const cellPips = new Int8Array(puzzle.cells.length).fill(-1);
  const cellDomino = new Int16Array(puzzle.cells.length).fill(-1);
  const usedDominoes = new Uint8Array(puzzle.dominoes.length);
  return {
    cellPips,
    cellDomino,
    usedDominoes,
    placements: [],
  };
}

export function cloneState(state: BoardState): BoardState {
  return {
    cellPips: new Int8Array(state.cellPips),
    cellDomino: new Int16Array(state.cellDomino),
    usedDominoes: new Uint8Array(state.usedDominoes),
    placements: state.placements.slice(),
  };
}

export function applyPlacement(state: BoardState, p: Placement): void {
  state.cellPips[p.u] = p.pipU;
  state.cellPips[p.v] = p.pipV;
  state.cellDomino[p.u] = p.dominoId;
  state.cellDomino[p.v] = p.dominoId;
  state.usedDominoes[p.dominoId] = 1;
  state.placements.push(p);
}

export function undoPlacement(state: BoardState): Placement | undefined {
  const p = state.placements.pop();
  if (!p) return undefined;
  state.cellPips[p.u] = -1;
  state.cellPips[p.v] = -1;
  state.cellDomino[p.u] = -1;
  state.cellDomino[p.v] = -1;
  state.usedDominoes[p.dominoId] = 0;
  return p;
}

export function formatConstraintLabel(c: RegionConstraint): string {
  switch (c.type) {
    case 'sum':
      return `${c.value ?? 0}`;
    case 'eq':
      return '=';
    case 'neq':
      return '≠';
    case 'lt':
      return `<${c.value ?? 0}`;
    case 'gt':
      return `>${c.value ?? 0}`;
    case 'none':
    default:
      return '';
  }
}

/** Map unordered domino (a, b) with 0<=a<=b<=6 to unique index 0..27 */
export function dominoTypeIndex(a: number, b: number): number {
  const lo = a <= b ? a : b;
  const hi = a <= b ? b : a;
  // sum_{i=0}^{lo-1} (7 - i) + (hi - lo)
  return (lo * (15 - lo)) / 2 + (hi - lo);
}
