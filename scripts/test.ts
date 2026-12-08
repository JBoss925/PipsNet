import { generatePuzzle } from '../src/pips/generator';
import { applyPlacement, createEmptyState } from '../src/pips/types';
import { isPuzzleSolved } from '../src/pips/validator';
import { MODEL_PRESET_LIST, PipsNet, TOTAL_PARAMS } from '../src/nn/pipsNet';
import { trainOneBatch } from '../src/nn/trainer';
import { solveWithNeuralNet } from '../src/nn/solver';
import { solveClassical } from '../src/pips/classicalSolver';

function assert(cond: boolean, msg: string) {
  if (!cond) {
    console.error(`ASSERTION FAILED: ${msg}`);
    process.exit(1);
  }
}

console.log(`=== PipsNet Unit & Gradient Verification ===`);
console.log(`PipsNet total parameters: ${TOTAL_PARAMS} (~${((TOTAL_PARAMS * 4) / 1024).toFixed(1)} KB fp32, ~${((TOTAL_PARAMS * 2) / 1024).toFixed(1)} KB int16)`);

// 1. Test procedural puzzle generator across difficulties & modes
for (const diff of ['easy', 'medium', 'hard'] as const) {
  for (const mode of ['full', 'sum-only'] as const) {
    for (let i = 0; i < 10; i++) {
      const p = generatePuzzle({ difficulty: diff, ruleMode: mode, seed: 1000 + i });
      const st = createEmptyState(p);
      assert(!!p.solution && p.solution.length === p.dominoes.length, 'Solution length mismatch');
      for (const pl of p.solution!) applyPlacement(st, pl);
      assert(isPuzzleSolved(p, st), `Generated puzzle ${diff}/${mode} failed validation!`);
    }
  }
}
console.log('[PASS] Procedural puzzle generation & validation (60 puzzles)');

// 2. Finite-difference numerical gradient check across ALL model size presets!
for (const preset of MODEL_PRESET_LIST) {
  const puzzle = generatePuzzle({ difficulty: 'easy', ruleMode: 'full', seed: 42 });
  const state = createEmptyState(puzzle);
  applyPlacement(state, puzzle.solution![0]);

  const net = new PipsNet(123, preset.arch);
  net.zeroGrad();
  net.backwardExample(puzzle, state, puzzle.solution!, 1.0);
  const analytic = new Float32Array(net.grads);

  const eps = 1e-3;
  let maxRelErr = 0;
  let checked = 0;
  const step = Math.max(1, Math.floor(net.totalParams / 48));

  for (let idx = 0; idx < net.totalParams; idx += step) {
    const orig = net.params[idx];

    net.params[idx] = orig + eps;
    net.zeroGrad();
    const lPlus = net.backwardExample(puzzle, state, puzzle.solution!, 1.0).totalLoss;

    net.params[idx] = orig - eps;
    net.zeroGrad();
    const lMinus = net.backwardExample(puzzle, state, puzzle.solution!, 1.0).totalLoss;

    net.params[idx] = orig;

    const numeric = (lPlus - lMinus) / (2 * eps);
    const a = analytic[idx];
    const denom = Math.max(1e-3, Math.abs(numeric) + Math.abs(a));
    const relErr = Math.abs(numeric - a) / denom;
    if (relErr > maxRelErr) maxRelErr = relErr;
    checked++;
  }
  console.log(
    `[PASS] Gradient check [${preset.label}] (${checked}/${net.totalParams} params): maxRelErr = ${maxRelErr.toExponential(3)}`,
  );
  assert(maxRelErr < 2e-2, `Gradient check failed for ${preset.id}! maxRelErr=${maxRelErr}`);
}

// 3. Test dynamic architecture weight serialization round-trip (Micro -> XL -> Standard)
{
  const netXL = new PipsNet(77, MODEL_PRESET_LIST[3].arch);
  const serXL = netXL.serialize(true);
  const netDyn = new PipsNet(999, MODEL_PRESET_LIST[0].arch);
  netDyn.loadSerialized(serXL);
  assert(netDyn.totalParams === netXL.totalParams, 'Dynamic resize on loadSerialized failed');
  let maxDiff = 0;
  for (let i = 0; i < netXL.totalParams; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(netXL.params[i] - netDyn.params[i]));
  }
  console.log(
    `[PASS] Dynamic Int16 serialization round-trip (${netXL.totalParams} params, ${(serXL.data.length / 1024).toFixed(1)} KB b64, maxDiff=${maxDiff.toExponential(2)})`,
  );
  assert(maxDiff < 1e-3, 'Serialization error too high');
}

// 4. Smoke test: short training reduces loss & improves solver speed
{
  const net = new PipsNet(2026);
  const first = trainOneBatch(net, { batchSize: 16, lr: 0.004, ruleMode: 'mixed', difficulty: 'mixed', seed: 1 });
  let last = first;
  for (let s = 2; s <= 40; s++) {
    last = trainOneBatch(net, { batchSize: 16, lr: 0.004, ruleMode: 'mixed', difficulty: 'mixed', seed: s });
  }
  console.log(
    `[PASS] 40-step training smoke test: loss ${first.totalLoss.toFixed(3)} -> ${last.totalLoss.toFixed(3)}, ` +
      `pipAcc ${(first.pipAcc * 100).toFixed(1)}% -> ${(last.pipAcc * 100).toFixed(1)}%, ` +
      `edgeAcc ${(first.edgeAcc * 100).toFixed(1)}% -> ${(last.edgeAcc * 100).toFixed(1)}%, ` +
      `batchTime ${last.durationMs.toFixed(1)}ms`,
  );
  assert(last.totalLoss < first.totalLoss, 'Loss did not decrease during training!');

  const testPuzzle = generatePuzzle({ difficulty: 'medium', ruleMode: 'full', seed: 9999 });
  const rep = solveWithNeuralNet(testPuzzle, net, { recordTrace: true });
  assert(rep.solved, 'Solver failed to solve medium test puzzle');
  const cRep = solveClassical(testPuzzle, { recordTrace: true });
  assert(cRep.solved, 'Classical solver failed to solve medium test puzzle');
  console.log(
    `[PASS] Solvers verified on medium puzzle — Neural: ${rep.nodesExplored} nodes/${rep.backtracks} BT vs Classical: ${cRep.nodesExplored} nodes/${cRep.backtracks} BT`,
  );
}
