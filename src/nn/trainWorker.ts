/// <reference lib="webworker" />
import { Difficulty, RuleMode } from '../pips/types';
import { generatePuzzle } from '../pips/generator';
import { solveClassical } from '../pips/classicalSolver';
import { PipsNet, PipsNetArch, SerializedWeights } from './pipsNet';
import { TrainBatchResult, trainOneBatch } from './trainer';
import { solveWithNeuralNet } from './solver';

export interface WorkerTrainConfig {
  lr: number;
  batchSize: number;
  difficulty: Difficulty | 'mixed';
  ruleMode: RuleMode | 'mixed';
}

export interface BenchmarkSummary {
  difficulty: Difficulty;
  ruleMode: RuleMode;
  count: number;
  stepsTrained: number;
  greedySolveRate: number;
  searchSolveRate: number;
  zeroBacktrackRate: number;
  avgBacktracks: number;
  avgNodes: number;
  top1ChoiceRate: number;
  avgMs: number;
}

export interface SuitePuzzlePoint {
  index: number; // 1..total
  dominoes: number;
  neuralSolved: boolean;
  classicalSolved: boolean;
  neuralSteps: number;
  classicalSteps: number;
  neuralBacktracks: number;
  classicalBacktracks: number;
  neuralWrongMoves: number;
  classicalWrongMoves: number;
  neuralZeroBt: boolean;
  classicalZeroBt: boolean;
  neuralMs: number;
  classicalMs: number;
  winner: 'neural' | 'classical' | 'tie';
}

export type WorkerInMessage =
  | { type: 'loadWeights'; weights: SerializedWeights }
  | { type: 'resetWeights'; seed?: number }
  | { type: 'setArch'; arch: PipsNetArch; seed?: number }
  | { type: 'start'; config: WorkerTrainConfig }
  | { type: 'updateConfig'; config: WorkerTrainConfig }
  | { type: 'pause' }
  | { type: 'requestWeights' }
  | { type: 'benchmark'; difficulty: Difficulty; ruleMode: RuleMode; count: number }
  | { type: 'startSuite'; difficulty: Difficulty; ruleMode: RuleMode; count: number }
  | { type: 'stopSuite' };

export type WorkerOutMessage =
  | { type: 'batch'; result: TrainBatchResult; weights?: SerializedWeights }
  | { type: 'weights'; weights: SerializedWeights }
  | { type: 'status'; running: boolean; stepsTrained: number }
  | { type: 'benchmarkResult'; summary: BenchmarkSummary }
  | {
      type: 'suiteProgress';
      point: SuitePuzzlePoint;
      completed: number;
      total: number;
      difficulty: Difficulty;
      ruleMode: RuleMode;
      stepsTrained: number;
      done: boolean;
    }
  | { type: 'suiteStopped' };

const net = new PipsNet(1337);
let running = false;
let config: WorkerTrainConfig = {
  lr: 0.003,
  batchSize: 12,
  difficulty: 'mixed',
  ruleMode: 'mixed',
};
let batchesSinceSync = 0;

interface ActiveSuite {
  difficulty: Difficulty;
  ruleMode: RuleMode;
  total: number;
  completed: number;
  baseSeed: number;
  resumeTrainingAfter: boolean;
}
let activeSuite: ActiveSuite | null = null;

function post(msg: WorkerOutMessage) {
  self.postMessage(msg);
}

function tickTrain() {
  if (!running || activeSuite) return;
  const result = trainOneBatch(net, {
    batchSize: config.batchSize,
    lr: config.lr,
    difficulty: config.difficulty,
    ruleMode: config.ruleMode,
  });
  batchesSinceSync++;
  const includeWeights = batchesSinceSync >= 4;
  if (includeWeights) batchesSinceSync = 0;

  post({
    type: 'batch',
    result,
    weights: includeWeights ? net.serialize(true) : undefined,
  });

  if (running && !activeSuite) {
    setTimeout(tickTrain, 0);
  }
}

function tickSuite() {
  if (!activeSuite) return;
  const s = activeSuite;
  const idx = s.completed + 1;
  const puzzle = generatePuzzle({
    difficulty: s.difficulty,
    ruleMode: s.ruleMode,
    seed: s.baseSeed + idx * 1013,
  });

  const nRep = solveWithNeuralNet(puzzle, net, {
    maxNodes: 800,
    greedyOnly: false,
    recordTrace: false,
  });
  const cRep = solveClassical(puzzle, {
    maxNodes: 800,
    greedyOnly: false,
    recordTrace: false,
  });

  let winner: 'neural' | 'classical' | 'tie' = 'tie';
  if (nRep.solved && !cRep.solved) {
    winner = 'neural';
  } else if (cRep.solved && !nRep.solved) {
    winner = 'classical';
  } else if (nRep.nodesExplored < cRep.nodesExplored) {
    winner = 'neural';
  } else if (cRep.nodesExplored < nRep.nodesExplored) {
    winner = 'classical';
  } else if (nRep.backtracks < cRep.backtracks) {
    winner = 'neural';
  } else if (cRep.backtracks < nRep.backtracks) {
    winner = 'classical';
  }

  s.completed = idx;
  const done = idx >= s.total;

  const point: SuitePuzzlePoint = {
    index: idx,
    dominoes: puzzle.dominoes.length,
    neuralSolved: nRep.solved,
    classicalSolved: cRep.solved,
    neuralSteps: nRep.nodesExplored,
    classicalSteps: cRep.nodesExplored,
    neuralBacktracks: nRep.backtracks,
    classicalBacktracks: cRep.backtracks,
    neuralWrongMoves: Math.max(0, nRep.totalDecisions - (nRep.solved ? puzzle.dominoes.length : 0)),
    classicalWrongMoves: Math.max(
      0,
      cRep.totalDecisions - (cRep.solved ? puzzle.dominoes.length : 0),
    ),
    neuralZeroBt: nRep.solved && nRep.backtracks === 0,
    classicalZeroBt: cRep.solved && cRep.backtracks === 0,
    neuralMs: nRep.elapsedMs,
    classicalMs: cRep.elapsedMs,
    winner,
  };

  post({
    type: 'suiteProgress',
    point,
    completed: idx,
    total: s.total,
    difficulty: s.difficulty,
    ruleMode: s.ruleMode,
    stepsTrained: net.stepsTrained,
    done,
  });

  if (done) {
    const resume = s.resumeTrainingAfter;
    activeSuite = null;
    if (resume && running) {
      setTimeout(tickTrain, 0);
    }
  } else {
    setTimeout(tickSuite, 0);
  }
}

self.onmessage = (ev: MessageEvent<WorkerInMessage>) => {
  const msg = ev.data;
  switch (msg.type) {
    case 'loadWeights': {
      net.loadSerialized(msg.weights);
      post({ type: 'status', running, stepsTrained: net.stepsTrained });
      break;
    }
    case 'resetWeights': {
      net.resetWeights(msg.seed);
      post({ type: 'weights', weights: net.serialize(true) });
      post({ type: 'status', running, stepsTrained: net.stepsTrained });
      break;
    }
    case 'setArch': {
      running = false;
      activeSuite = null;
      net.setArch(msg.arch, msg.seed);
      post({ type: 'weights', weights: net.serialize(true) });
      post({ type: 'status', running: false, stepsTrained: net.stepsTrained });
      break;
    }
    case 'updateConfig': {
      config = { ...msg.config };
      break;
    }
    case 'start': {
      config = { ...msg.config };
      if (!running) {
        running = true;
        batchesSinceSync = 0;
        post({ type: 'status', running: true, stepsTrained: net.stepsTrained });
        if (!activeSuite) tickTrain();
      }
      break;
    }
    case 'pause': {
      running = false;
      post({ type: 'weights', weights: net.serialize(true) });
      post({ type: 'status', running: false, stepsTrained: net.stepsTrained });
      break;
    }
    case 'requestWeights': {
      post({ type: 'weights', weights: net.serialize(true) });
      break;
    }
    case 'startSuite': {
      activeSuite = {
        difficulty: msg.difficulty,
        ruleMode: msg.ruleMode,
        total: msg.count,
        completed: 0,
        baseSeed: (Date.now() ^ Math.floor(Math.random() * 0x7fffffff)) >>> 0,
        resumeTrainingAfter: running,
      };
      tickSuite();
      break;
    }
    case 'stopSuite': {
      if (activeSuite) {
        const resume = activeSuite.resumeTrainingAfter;
        activeSuite = null;
        post({ type: 'suiteStopped' });
        if (resume && running) setTimeout(tickTrain, 0);
      }
      break;
    }
    case 'benchmark': {
      const wasRunning = running;
      running = false;
      const count = msg.count;
      let greedySolved = 0;
      let searchSolved = 0;
      let zeroBt = 0;
      let totalBt = 0;
      let totalNodes = 0;
      let totalFirstHits = 0;
      let totalDecs = 0;
      let totalMs = 0;

      for (let i = 0; i < count; i++) {
        const puzzle = generatePuzzle({
          difficulty: msg.difficulty,
          ruleMode: msg.ruleMode,
          seed: 910000 + i * 37 + Math.floor(Math.random() * 1000),
        });
        const gRep = solveWithNeuralNet(puzzle, net, { greedyOnly: true, recordTrace: false });
        if (gRep.solved) greedySolved++;

        const sRep = solveWithNeuralNet(puzzle, net, {
          maxNodes: 600,
          greedyOnly: false,
          recordTrace: false,
        });
        if (sRep.solved) {
          searchSolved++;
          if (sRep.backtracks === 0) zeroBt++;
        }
        totalBt += sRep.backtracks;
        totalNodes += sRep.nodesExplored;
        totalFirstHits += sRep.firstChoiceHits;
        totalDecs += sRep.totalDecisions;
        totalMs += sRep.elapsedMs;
      }

      post({
        type: 'benchmarkResult',
        summary: {
          difficulty: msg.difficulty,
          ruleMode: msg.ruleMode,
          count,
          stepsTrained: net.stepsTrained,
          greedySolveRate: greedySolved / count,
          searchSolveRate: searchSolved / count,
          zeroBacktrackRate: zeroBt / count,
          avgBacktracks: totalBt / count,
          avgNodes: totalNodes / count,
          top1ChoiceRate: totalFirstHits / Math.max(1, totalDecs),
          avgMs: totalMs / count,
        },
      });

      if (wasRunning) {
        running = true;
        tickTrain();
      }
      break;
    }
  }
};
