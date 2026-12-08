import {
  BoardState,
  PipsPuzzle,
  Placement,
  applyPlacement,
  createEmptyState,
  dominoTypeIndex,
  undoPlacement,
} from '../pips/types';
import { isPlacementConsistent, isPuzzleSolved } from '../pips/validator';
import { ForwardResult, PipsNet } from './pipsNet';

export interface CandidateScore {
  placement: Placement;
  score: number;
  probability: number;
}

export type SolveStepKind = 'think' | 'place' | 'backtrack' | 'solved' | 'failed';

export interface SolveStep {
  stepIndex: number;
  kind: SolveStepKind;
  placements: Placement[];
  focusCellId: number | null;
  activePlacement?: Placement;
  wasTop1Choice?: boolean;
  pipProbs?: number[]; // C * 7 flattened (rounded/copied for UI)
  edgeProbs?: number[]; // E
  topCandidates?: CandidateScore[];
  nodesExplored: number;
  backtracks: number;
  firstChoiceHits: number;
  totalDecisions: number;
  message: string;
}

export interface SolveOptions {
  maxNodes?: number;
  greedyOnly?: boolean;
  recordTrace?: boolean;
}

export interface SolveReport {
  solved: boolean;
  solution: Placement[];
  steps: SolveStep[];
  nodesExplored: number;
  backtracks: number;
  firstChoiceHits: number;
  totalDecisions: number;
  elapsedMs: number;
}

interface CellDecision {
  cellId: number;
  candidates: CandidateScore[];
  confidence: number;
}

/**
 * Given neural forward output, find the best focus cell to branch on and rank
 * all locally consistent domino placements covering that cell strictly by PipsNet score.
 */
function pickNeuralCellDecision(
  puzzle: PipsPuzzle,
  state: BoardState,
  fwd: ForwardResult,
): CellDecision | null {
  const numCells = puzzle.cells.length;

  // Group available dominoes by unordered type so duplicate dominoes aren't tried twice
  const availByType = new Map<number, number>();
  for (let d = 0; d < puzzle.dominoes.length; d++) {
    if (state.usedDominoes[d]) continue;
    const dom = puzzle.dominoes[d];
    const tIdx = dominoTypeIndex(dom.a, dom.b);
    if (!availByType.has(tIdx)) availByType.set(tIdx, d);
  }
  const availDomIds = Array.from(availByType.values());

  let bestDecision: CellDecision | null = null;
  let bestPriority = -Infinity;

  for (let c = 0; c < numCells; c++) {
    if (state.cellPips[c] >= 0) continue;

    // Collect all consistent placements covering cell c
    const rawCands: Array<{ placement: Placement; score: number }> = [];
    const inc = puzzle.incidentEdges[c];

    for (let i = 0; i < inc.length; i++) {
      const eid = inc[i];
      const ed = puzzle.edges[eid];
      const other = ed.u === c ? ed.v : ed.u;
      if (state.cellPips[other] >= 0) continue;

      const eLogit = fwd.edgeLogits[eid];
      const u = ed.u;
      const v = ed.v;

      for (let j = 0; j < availDomIds.length; j++) {
        const dominoId = availDomIds[j];
        const dom = puzzle.dominoes[dominoId];
        // Orientation 1: (a @ u, b @ v)
        const p1: Placement = {
          dominoId,
          edgeId: eid,
          u,
          v,
          pipU: dom.a,
          pipV: dom.b,
        };
        if (isPlacementConsistent(puzzle, state, p1, true)) {
          const score =
            eLogit + fwd.pipLogits[u * 7 + dom.a] + fwd.pipLogits[v * 7 + dom.b];
          rawCands.push({ placement: p1, score });
        }
        if (dom.a !== dom.b) {
          const p2: Placement = {
            dominoId,
            edgeId: eid,
            u,
            v,
            pipU: dom.b,
            pipV: dom.a,
          };
          if (isPlacementConsistent(puzzle, state, p2, true)) {
            const score =
              eLogit + fwd.pipLogits[u * 7 + dom.b] + fwd.pipLogits[v * 7 + dom.a];
            rawCands.push({ placement: p2, score });
          }
        }
      }
    }

    // Immediate dead end: this unplaced cell has 0 consistent placements!
    if (rawCands.length === 0) {
      return { cellId: c, candidates: [], confidence: 0 };
    }

    // Sort strictly by PipsNet neural score descending
    rawCands.sort((a, b) => b.score - a.score);

    // Softmax probabilities over this cell's candidate moves
    const maxS = rawCands[0].score;
    let sumE = 0;
    for (let i = 0; i < rawCands.length; i++) {
      sumE += Math.exp(rawCands[i].score - maxS);
    }
    const candidates: CandidateScore[] = rawCands.map((rc) => ({
      placement: rc.placement,
      score: rc.score,
      probability: Math.exp(rc.score - maxS) / sumE,
    }));

    const topScore = candidates[0].score;
    const topProb = candidates[0].probability;
    // Pure MRV cell selection (-candidates.length) tie-broken by PipsNet confidence,
    // with ALL candidate move ordering driven strictly by PipsNet's neural move score
    const priority = -candidates.length * 100 + topProb;

    if (priority > bestPriority) {
      bestPriority = priority;
      bestDecision = { cellId: c, candidates, confidence: topProb };
    }
  }

  return bestDecision;
}

/**
 * Solve a Pips puzzle guided by PipsNet, optionally recording a full animated trace.
 */
export function solveWithNeuralNet(
  puzzle: PipsPuzzle,
  net: PipsNet,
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
    // Cap trace length so huge untrained searches never blow browser memory
    if (steps.length > 600 && step.kind !== 'solved' && step.kind !== 'failed') return;
    steps.push({ ...step, stepIndex: steps.length });
  };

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
        message: `Solved in ${nodesExplored} neural evaluations with ${backtracks} backtrack${backtracks === 1 ? '' : 's'}!`,
      });
      return true;
    }

    if (nodesExplored >= maxNodes) {
      aborted = true;
      return false;
    }

    nodesExplored++;
    const fwd = net.forward(puzzle, state, false);
    const decision = pickNeuralCellDecision(puzzle, state, fwd);

    if (!decision || decision.candidates.length === 0) {
      return false;
    }

    const pipProbsArr = recordTrace ? Array.from(fwd.pipProbs) : undefined;
    const edgeProbsArr = recordTrace ? Array.from(fwd.edgeProbs) : undefined;
    const topCands = decision.candidates.slice(0, 4);

    pushStep({
      kind: 'think',
      placements: state.placements.slice(),
      focusCellId: decision.cellId,
      pipProbs: pipProbsArr,
      edgeProbs: edgeProbsArr,
      topCandidates: topCands,
      nodesExplored,
      backtracks,
      firstChoiceHits,
      totalDecisions,
      message: `Evaluating cell #${decision.cellId + 1} — top move [${topCands[0].placement.pipU}|${topCands[0].placement.pipV}] (${Math.round(topCands[0].probability * 100)}% conf)`,
    });

    const maxTries = greedyOnly ? 1 : decision.candidates.length;

    for (let i = 0; i < maxTries; i++) {
      const cand = decision.candidates[i];
      const isTop1 = i === 0;
      totalDecisions++;
      if (isTop1) firstChoiceHits++;

      applyPlacement(state, cand.placement);

      pushStep({
        kind: 'place',
        placements: state.placements.slice(),
        focusCellId: decision.cellId,
        activePlacement: cand.placement,
        wasTop1Choice: isTop1,
        pipProbs: pipProbsArr,
        edgeProbs: edgeProbsArr,
        topCandidates: topCands,
        nodesExplored,
        backtracks,
        firstChoiceHits,
        totalDecisions,
        message: isTop1
          ? `Placed #1 neural choice [${cand.placement.pipU}|${cand.placement.pipV}] (${Math.round(cand.probability * 100)}%)`
          : `Trying #${i + 1} alternative [${cand.placement.pipU}|${cand.placement.pipV}] (${Math.round(cand.probability * 100)}%)`,
      });

      if (dfs()) return true;
      if (aborted) return false;

      // Backtrack!
      undoPlacement(state);
      backtracks++;

      pushStep({
        kind: 'backtrack',
        placements: state.placements.slice(),
        focusCellId: decision.cellId,
        activePlacement: cand.placement,
        pipProbs: pipProbsArr,
        edgeProbs: edgeProbsArr,
        topCandidates: topCands,
        nodesExplored,
        backtracks,
        firstChoiceHits,
        totalDecisions,
        message: `Constraint dead-end — backtracking [${cand.placement.pipU}|${cand.placement.pipV}]`,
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
        ? `Pure greedy neural pass hit a dead end after ${state.placements.length}/${puzzle.dominoes.length} dominoes.`
        : `Reached node limit (${maxNodes}) without finding a solution.`,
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
