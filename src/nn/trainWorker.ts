/// <reference lib="webworker" />
import { Difficulty, RuleMode } from '../pips/types';
import { generatePuzzle } from '../pips/generator';
import { PipsNet, SerializedWeights } from './pipsNet';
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

export type WorkerInMessage =
  | { type: 'loadWeights'; weights: SerializedWeights }
  | { type: 'resetWeights'; seed?: number }
  | { type: 'start'; config: WorkerTrainConfig }
  | { type: 'updateConfig'; config: WorkerTrainConfig }
  | { type: 'pause' }
  | { type: 'requestWeights' }
  | { type: 'benchmark'; difficulty: Difficulty; ruleMode: RuleMode; count: number };

export type WorkerOutMessage =
  | { type: 'batch'; result: TrainBatchResult; weights?: SerializedWeights }
  | { type: 'weights'; weights: SerializedWeights }
  | { type: 'status'; running: boolean; stepsTrained: number }
  | { type: 'benchmarkResult'; summary: BenchmarkSummary };

const net = new PipsNet(1337);
let running = false;
let config: WorkerTrainConfig = {
  lr: 0.003,
  batchSize: 12,
  difficulty: 'mixed',
  ruleMode: 'mixed',
};
let batchesSinceSync = 0;

function post(msg: WorkerOutMessage) {
  self.postMessage(msg);
}

function tick() {
  if (!running) return;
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

  if (running) {
    setTimeout(tick, 0);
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
        tick();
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
        tick();
      }
      break;
    }
  }
};
