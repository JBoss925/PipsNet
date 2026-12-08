import {
  BoardState,
  PipsPuzzle,
  Placement,
  applyPlacement,
  createEmptyState,
  dominoTypeIndex,
  undoPlacement,
} from './types';
import { isPlacementConsistent, isPuzzleSolved } from './validator';
import { SolveOptions, SolveReport, SolveStep } from '../nn/solver';

/**
 * Simple local greedy heuristic score for a candidate placement (no neural network,
 * no message passing, no global domino-pool lookahead). Scores a placement slightly
 * higher if its pips sit near each touched region's remaining average target.
 */
function naiveLocalGreedyScore(
  puzzle: PipsPuzzle,
  state: BoardState,
  p: Placement,
): number {
  let score = 0;
  const checkCell = (cellId: number, pip: number) => {
    const rId = puzzle.cells[cellId].regionId;
    if (rId < 0) return;
    const reg = puzzle.regions[rId];
    const ctype = reg.constraint.type;
    if (ctype === 'sum' || ctype === 'lt' || ctype === 'gt') {
      let placedSum = 0;
      let unplaced = 0;
      for (let i = 0; i < reg.cells.length; i++) {
        const v = state.cellPips[reg.cells[i]];
        if (v < 0) unplaced++;
        else placedSum += v;
      }
      const rem = (reg.constraint.value ?? 0) - placedSum;
      const avg = rem / Math.max(1, unplaced);
      score -= Math.abs(pip - avg);
    }
  };
  checkCell(p.u, p.pipU);
  checkCell(p.v, p.pipV);
  return score;
}

/**
 * Standard non-neural greedy backtracking solver for Pips.
 * Picks the next empty cell in board order (prioritizing forced degree-1 cells only),
 * ranks locally valid placements using a simple local greedy proximity rule,
 * and backtracks on dead ends.
 */
export function solveClassical(
  puzzle: PipsPuzzle,
  opts: SolveOptions = {},
): SolveReport {
  const t0 = performance.now();
  const maxNodes = opts.maxNodes ?? 1500;
  const greedyOnly = opts.greedyOnly ?? false;
  const recordTrace = opts.recordTrace ?? true;

  const state = createEmptyState(puzzle);
  const steps: SolveStep[] = [];
  let nodesExplored = 0;
  let backtracks = 0;
  let firstChoiceHits = 0;
  let totalDecisions = 0;
  let foundSolution = false;
  let aborted = false;

  const pushStep = (step: Omit<SolveStep, 'stepIndex'>) => {
    if (!recordTrace) return;
    if (steps.length > 600 && step.kind !== 'solved' && step.kind !== 'failed') return;
    steps.push({ ...step, stepIndex: steps.length });
  };

  function pickNextCell(): number {
    let firstEmpty = -1;
    for (let c = 0; c < puzzle.cells.length; c++) {
      if (state.cellPips[c] >= 0) continue;
      if (firstEmpty < 0) firstEmpty = c;
      // Only take an obvious dead-end degree-1 cell early, otherwise scan order
      let deg = 0;
      const nbrs = puzzle.neighbors[c];
      for (let i = 0; i < nbrs.length; i++) {
        if (state.cellPips[nbrs[i]] < 0) deg++;
      }
      if (deg <= 1) return c;
    }
    return firstEmpty;
  }

  function getConsistentCandidates(cellId: number): Placement[] {
    const availByType = new Map<number, number>();
    for (let d = 0; d < puzzle.dominoes.length; d++) {
      if (state.usedDominoes[d]) continue;
      const dom = puzzle.dominoes[d];
      const tIdx = dominoTypeIndex(dom.a, dom.b);
      if (!availByType.has(tIdx)) availByType.set(tIdx, d);
    }

    const scored: Array<{ p: Placement; s: number }> = [];
    const inc = puzzle.incidentEdges[cellId];
    for (let i = 0; i < inc.length; i++) {
      const eid = inc[i];
      const ed = puzzle.edges[eid];
      const other = ed.u === cellId ? ed.v : ed.u;
      if (state.cellPips[other] >= 0) continue;

      for (const dominoId of availByType.values()) {
        const dom = puzzle.dominoes[dominoId];
        const p1: Placement = {
          dominoId,
          edgeId: eid,
          u: ed.u,
          v: ed.v,
          pipU: dom.a,
          pipV: dom.b,
        };
        if (isPlacementConsistent(puzzle, state, p1, true)) {
          scored.push({ p: p1, s: naiveLocalGreedyScore(puzzle, state, p1) });
        }
        if (dom.a !== dom.b) {
          const p2: Placement = {
            dominoId,
            edgeId: eid,
            u: ed.u,
            v: ed.v,
            pipU: dom.b,
            pipV: dom.a,
          };
          if (isPlacementConsistent(puzzle, state, p2, true)) {
            scored.push({ p: p2, s: naiveLocalGreedyScore(puzzle, state, p2) });
          }
        }
      }
    }

    scored.sort((a, b) => b.s - a.s);
    return scored.map((item) => item.p);
  }

  function dfs(): boolean {
    if (isPuzzleSolved(puzzle, state)) {
      foundSolution = true;
      pushStep({
        kind: 'solved',
        placements: state.placements.slice(),
        focusCellId: null,
        nodesExplored,
        backtracks,
        firstChoiceHits,
        totalDecisions,
        message: `Solved in ${nodesExplored} steps with ${backtracks} backtrack${backtracks === 1 ? '' : 's'}.`,
      });
      return true;
    }

    if (nodesExplored >= maxNodes) {
      aborted = true;
      return false;
    }

    nodesExplored++;
    const cellId = pickNextCell();
    if (cellId < 0) return false;

    const candidates = getConsistentCandidates(cellId);
    if (candidates.length === 0) return false;

    pushStep({
      kind: 'think',
      placements: state.placements.slice(),
      focusCellId: cellId,
      nodesExplored,
      backtracks,
      firstChoiceHits,
      totalDecisions,
      message: `Scanning cell #${cellId + 1} (${candidates.length} legal placements)`,
    });

    const maxTries = greedyOnly ? 1 : candidates.length;
    for (let i = 0; i < maxTries; i++) {
      const p = candidates[i];
      const isTop1 = i === 0;
      totalDecisions++;
      if (isTop1) firstChoiceHits++;

      applyPlacement(state, p);

      pushStep({
        kind: 'place',
        placements: state.placements.slice(),
        focusCellId: cellId,
        activePlacement: p,
        wasTop1Choice: isTop1,
        nodesExplored,
        backtracks,
        firstChoiceHits,
        totalDecisions,
        message: `Trying [${p.pipU}|${p.pipV}] on (${p.u + 1},${p.v + 1})`,
      });

      if (dfs()) return true;
      if (aborted) return false;

      undoPlacement(state);
      backtracks++;

      pushStep({
        kind: 'backtrack',
        placements: state.placements.slice(),
        focusCellId: cellId,
        activePlacement: p,
        nodesExplored,
        backtracks,
        firstChoiceHits,
        totalDecisions,
        message: `Dead end — backtracking [${p.pipU}|${p.pipV}]`,
      });
    }

    return false;
  }

  dfs();

  if (!foundSolution) {
    pushStep({
      kind: 'failed',
      placements: state.placements.slice(),
      focusCellId: null,
      nodesExplored,
      backtracks,
      firstChoiceHits,
      totalDecisions,
      message: greedyOnly
        ? `Classical greedy hit a dead end at ${state.placements.length}/${puzzle.dominoes.length} dominoes.`
        : `Hit search cap (${maxNodes} nodes) after ${backtracks} backtracks.`,
    });
  }

  return {
    solved: foundSolution,
    solution: state.placements.slice(),
    steps,
    nodesExplored,
    backtracks,
    firstChoiceHits,
    totalDecisions,
    elapsedMs: performance.now() - t0,
  };
}
