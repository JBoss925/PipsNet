import {
  Difficulty,
  PipsPuzzle,
  RuleMode,
  applyPlacement,
  createEmptyState,
} from '../pips/types';
import { createRng, generatePuzzle } from '../pips/generator';
import { LossMetrics, PipsNet } from './pipsNet';

export interface TrainBatchConfig {
  batchSize: number;
  lr: number;
  ruleMode: RuleMode | 'mixed';
  difficulty: Difficulty | 'mixed';
  seed?: number;
}

export interface TrainBatchResult {
  stepsTrained: number;
  totalLoss: number;
  pipLoss: number;
  edgeLoss: number;
  moveLoss: number;
  pipAcc: number;
  edgeAcc: number;
  moveTop1Acc: number;
  samplePuzzle: PipsPuzzle;
  samplePlacedCount: number;
  durationMs: number;
}

/**
 * Procedurally generate a batch of solved puzzles (domino tiling + random boundaries + counted pips),
 * sample empty & partial board states from their solutions, and perform one AdamW update step.
 */
export function trainOneBatch(net: PipsNet, config: TrainBatchConfig): TrainBatchResult {
  const t0 = performance.now();
  const rng = createRng(config.seed);
  const { batchSize, lr } = config;

  net.zeroGrad();

  let sumTotalLoss = 0;
  let sumPipLoss = 0;
  let sumEdgeLoss = 0;
  let sumMoveLoss = 0;
  let pipCorrect = 0;
  let pipTotal = 0;
  let edgeCorrect = 0;
  let edgeTotal = 0;
  let moveTop1Hit = 0;
  let moveEvaluated = 0;

  let samplePuzzle!: PipsPuzzle;
  let samplePlacedCount = 0;
  const invBatch = 1 / batchSize;

  for (let b = 0; b < batchSize; b++) {
    let diff: Difficulty;
    if (config.difficulty === 'mixed') {
      const r = rng.next();
      diff = r < 0.35 ? 'easy' : r < 0.78 ? 'medium' : 'hard';
    } else {
      diff = config.difficulty;
    }

    let rMode: RuleMode;
    if (config.ruleMode === 'mixed') {
      rMode = rng.next() < 0.7 ? 'full' : 'sum-only';
    } else {
      rMode = config.ruleMode;
    }

    const puzzle = generatePuzzle({
      difficulty: diff,
      ruleMode: rMode,
      seed: Math.floor(rng.next() * 0x7fffffff),
    });
    const sol = puzzle.solution!;
    const state = createEmptyState(puzzle);

    // Exposure curriculum: ~35% empty board, ~65% random partial ground-truth progress (1 .. N-1 dominoes placed)
    let kPlaced = 0;
    if (sol.length > 1 && rng.next() < 0.65) {
      kPlaced = rng.int(1, sol.length - 1);
      const order = rng.shuffle(sol.slice());
      for (let i = 0; i < kPlaced; i++) {
        applyPlacement(state, order[i]);
      }
    }

    const m: LossMetrics = net.backwardExample(puzzle, state, sol, invBatch);
    sumTotalLoss += m.totalLoss;
    sumPipLoss += m.pipLoss;
    sumEdgeLoss += m.edgeLoss;
    sumMoveLoss += m.moveLoss;
    pipCorrect += m.pipCorrect;
    pipTotal += m.pipTotal;
    edgeCorrect += m.edgeCorrect;
    edgeTotal += m.edgeTotal;
    moveTop1Hit += m.moveTop1Hit;
    moveEvaluated += m.moveEvaluated;

    if (b === batchSize - 1) {
      samplePuzzle = puzzle;
      samplePlacedCount = kPlaced;
    }
  }

  net.stepAdam(lr);

  return {
    stepsTrained: net.stepsTrained,
    totalLoss: sumTotalLoss * invBatch,
    pipLoss: sumPipLoss * invBatch,
    edgeLoss: sumEdgeLoss * invBatch,
    moveLoss: sumMoveLoss * invBatch,
    pipAcc: pipTotal > 0 ? pipCorrect / pipTotal : 0,
    edgeAcc: edgeTotal > 0 ? edgeCorrect / edgeTotal : 0,
    moveTop1Acc: moveEvaluated > 0 ? moveTop1Hit / moveEvaluated : 0,
    samplePuzzle,
    samplePlacedCount,
    durationMs: performance.now() - t0,
  };
}
