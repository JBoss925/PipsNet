import { PipsNet } from '../src/nn/pipsNet';
import { PRETRAINED_WEIGHTS } from '../src/nn/pretrainedWeights';
import { solveWithNeuralNet } from '../src/nn/solver';
import { solveClassical } from '../src/pips/classicalSolver';
import { generatePuzzle } from '../src/pips/generator';
import { Difficulty, PipsPuzzle } from '../src/pips/types';

const evalSet: Record<Difficulty, PipsPuzzle[]> = { easy: [], medium: [], hard: [] };
let seed = 700001;
for (const diff of ['easy', 'medium', 'hard'] as const) {
  for (let i = 0; i < 30; i++) {
    evalSet[diff].push(
      generatePuzzle({
        difficulty: diff,
        ruleMode: i < 21 ? 'full' : 'sum-only',
        seed: seed++,
      }),
    );
  }
}

function bench(label: string, net: PipsNet) {
  console.log(`\n=== ${label} (steps=${net.stepsTrained}) ===`);
  for (const diff of ['easy', 'medium', 'hard'] as const) {
    let g = 0;
    let s = 0;
    let z = 0;
    let bt = 0;
    let nd = 0;
    let f = 0;
    let d = 0;
    let ms = 0;
    for (const p of evalSet[diff]) {
      if (solveWithNeuralNet(p, net, { greedyOnly: true, recordTrace: false }).solved) g++;
      const r = solveWithNeuralNet(p, net, {
        maxNodes: 600,
        greedyOnly: false,
        recordTrace: false,
      });
      if (r.solved) {
        s++;
        if (r.backtracks === 0) z++;
      }
      bt += r.backtracks;
      nd += r.nodesExplored;
      f += r.firstChoiceHits;
      d += r.totalDecisions;
      ms += r.elapsedMs;
    }
    const n = evalSet[diff].length;
    console.log(
      `  ${diff.padEnd(6)} | Greedy: ${((g / n) * 100).toFixed(0).padStart(3)}%` +
        ` | Solved: ${((s / n) * 100).toFixed(0).padStart(3)}%` +
        ` | ZeroBT: ${((z / n) * 100).toFixed(0).padStart(3)}%` +
        ` | AvgBT: ${(bt / n).toFixed(2).padStart(6)}` +
        ` | AvgNodes: ${(nd / n).toFixed(1).padStart(5)}` +
        ` | Top1: ${((f / Math.max(1, d)) * 100).toFixed(1).padStart(5)}%` +
        ` | AvgMs: ${(ms / n).toFixed(1)}ms`,
    );
  }
}

function benchClassical() {
  console.log(`\n=== Classical Non-Neural Greedy Solver ===`);
  for (const diff of ['easy', 'medium', 'hard'] as const) {
    let g = 0;
    let s = 0;
    let z = 0;
    let bt = 0;
    let nd = 0;
    let ms = 0;
    for (const p of evalSet[diff]) {
      if (solveClassical(p, { greedyOnly: true, recordTrace: false }).solved) g++;
      const r = solveClassical(p, { maxNodes: 800, greedyOnly: false, recordTrace: false });
      if (r.solved) {
        s++;
        if (r.backtracks === 0) z++;
      }
      bt += r.backtracks;
      nd += r.nodesExplored;
      ms += r.elapsedMs;
    }
    const n = evalSet[diff].length;
    console.log(
      `  ${diff.padEnd(6)} | Greedy: ${((g / n) * 100).toFixed(0).padStart(3)}%` +
        ` | Solved: ${((s / n) * 100).toFixed(0).padStart(3)}%` +
        ` | ZeroBT: ${((z / n) * 100).toFixed(0).padStart(3)}%` +
        ` | AvgBT: ${(bt / n).toFixed(2).padStart(6)}` +
        ` | AvgNodes: ${(nd / n).toFixed(1).padStart(5)}` +
        ` | AvgMs: ${(ms / n).toFixed(2)}ms`,
    );
  }
}

benchClassical();
const u = new PipsNet(20261208);
bench('Untrained (Random)', u);
const t = new PipsNet(1);
t.loadSerialized(PRETRAINED_WEIGHTS);
bench('Trained PipsNet', t);
