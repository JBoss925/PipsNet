import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Brain,
  CheckCircle2,
  Cpu,
  Eye,
  EyeOff,
  FastForward,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  SkipForward,
  Sparkles,
  Trophy,
  Zap,
} from 'lucide-react';
import {
  Difficulty,
  PipsPuzzle,
  Placement,
  RuleMode,
  applyPlacement,
  createEmptyState,
} from './pips/types';
import { generatePuzzle } from './pips/generator';
import { isPuzzleSolved } from './pips/validator';
import { solveClassical } from './pips/classicalSolver';
import {
  DEFAULT_ARCH,
  MODEL_PRESETS,
  ModelSizeId,
  PipsNet,
  PipsNetArch,
  SerializedWeights,
  formatParamCount,
} from './nn/pipsNet';
import { PRETRAINED_WEIGHTS } from './nn/pretrainedWeights';
import { SolveReport, SolveStep, solveWithNeuralNet } from './nn/solver';
import {
  BenchmarkSummary,
  SuitePuzzlePoint,
  WorkerInMessage,
  WorkerOutMessage,
  WorkerTrainConfig,
} from './nn/trainWorker';
import { PipsBoard } from './components/PipsBoard';
import { DominoTile } from './components/DominoTile';
import { TrainingLab } from './components/TrainingLab';
import { TrainPoint } from './components/TrainingCharts';
import { PuzzleSuite } from './components/PuzzleSuite';

const INITIAL_TRAIN_CONFIG: WorkerTrainConfig = {
  lr: 0.003,
  batchSize: 12,
  difficulty: 'mixed',
  ruleMode: 'mixed',
};

export const App: React.FC = () => {
  // Default difficulty is Hard so watching the neural solver vs classical solver is maximally interesting
  const [difficulty, setDifficulty] = useState<Difficulty>('hard');
  const [ruleMode, setRuleMode] = useState<RuleMode>('full');
  const [puzzle, setPuzzle] = useState<PipsPuzzle>(() =>
    generatePuzzle({ difficulty: 'hard', ruleMode: 'full', seed: 202612 }),
  );

  // Main-thread PipsNet instance (synced with Web Worker weights)
  const netRef = useRef<PipsNet | null>(null);
  if (!netRef.current) {
    const n = new PipsNet(1);
    n.loadSerialized(PRETRAINED_WEIGHTS);
    netRef.current = n;
  }

  const [weightsVersion, setWeightsVersion] = useState(0);
  const [stepsTrained, setStepsTrained] = useState<number>(PRETRAINED_WEIGHTS.stepsTrained);
  const [isPretrained, setIsPretrained] = useState<boolean>(true);
  const [activeArch, setActiveArch] = useState<PipsNetArch>(DEFAULT_ARCH);
  const [totalParams, setTotalParams] = useState<number>(PRETRAINED_WEIGHTS.arch.totalParams);

  // View mode: Simultaneous Side-by-Side Race (PipsNet vs Classical) or Single Large Board
  const [raceMode, setRaceMode] = useState<boolean>(true);

  // Manual play placements (used in Single Board mode when no solve animation is active)
  const [manualPlacements, setManualPlacements] = useState<Placement[]>([]);
  const [selectedDominoId, setSelectedDominoId] = useState<number | null>(null);
  const [selectedCellId, setSelectedCellId] = useState<number | null>(null);
  const [manualFlipped, setManualFlipped] = useState<boolean>(false);

  // Animated solve traces (Neural + Classical running simultaneously!)
  const [neuralReport, setNeuralReport] = useState<SolveReport | null>(null);
  const [classicalReport, setClassicalReport] = useState<SolveReport | null>(null);
  const [traceIndex, setTraceIndex] = useState<number>(-1);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speedMs, setSpeedMs] = useState<number>(180);
  const [showNeuralVision, setShowNeuralVision] = useState<boolean>(true);
  const [greedyOnly, setGreedyOnly] = useState<boolean>(false);

  // In-browser training Web Worker state
  const workerRef = useRef<Worker | null>(null);
  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [trainConfig, setTrainConfig] = useState<WorkerTrainConfig>(INITIAL_TRAIN_CONFIG);
  const [trainHistory, setTrainHistory] = useState<TrainPoint[]>([]);
  const [puzzlesSeen, setPuzzlesSeen] = useState<number>(0);
  const [batchesPerSec, setBatchesPerSec] = useState<number>(0);
  const [samplePuzzle, setSamplePuzzle] = useState<PipsPuzzle>(() =>
    generatePuzzle({ difficulty: 'easy', ruleMode: 'full', seed: 901 }),
  );
  const [samplePlacedCount, setSamplePlacedCount] = useState<number>(0);
  const [benchmarking, setBenchmarking] = useState<boolean>(false);
  const [benchmark, setBenchmark] = useState<BenchmarkSummary | null>(null);

  // Head-to-head Random Puzzle Suite state (PipsNet vs Classical)
  const [suiteRunning, setSuiteRunning] = useState<boolean>(false);
  const [suiteTotal, setSuiteTotal] = useState<number>(50);
  const [suitePoints, setSuitePoints] = useState<SuitePuzzlePoint[]>([]);
  const [suiteMeta, setSuiteMeta] = useState<{
    difficulty: Difficulty;
    ruleMode: RuleMode;
    stepsTrained: number;
  } | null>(null);

  const smoothRef = useRef({ loss: 0, pip: 0, edge: 0, move: 0, init: false });
  const batchTimestampsRef = useRef<number[]>([]);
  const batchSizeRef = useRef<number>(INITIAL_TRAIN_CONFIG.batchSize);
  const lastPreviewUpdateRef = useRef<number>(0);

  // Initialize training Web Worker
  useEffect(() => {
    const worker = new Worker(new URL('./nn/trainWorker.ts', import.meta.url), {
      type: 'module',
    });
    workerRef.current = worker;

    const initMsg: WorkerInMessage = {
      type: 'loadWeights',
      weights: PRETRAINED_WEIGHTS,
    };
    worker.postMessage(initMsg);

    worker.onmessage = (ev: MessageEvent<WorkerOutMessage>) => {
      const msg = ev.data;
      switch (msg.type) {
        case 'batch': {
          const r = msg.result;
          setStepsTrained(r.stepsTrained);
          setIsPretrained(false);
          setPuzzlesSeen((prev) => prev + batchSizeRef.current);

          // Throttle procedural board preview redraws (~320ms) so it stays crisp and calm
          const now = performance.now();
          if (now - lastPreviewUpdateRef.current >= 320) {
            lastPreviewUpdateRef.current = now;
            setSamplePuzzle(r.samplePuzzle);
            setSamplePlacedCount(r.samplePlacedCount);
          }

          // Rolling throughput
          const ts = batchTimestampsRef.current;
          ts.push(now);
          while (ts.length > 0 && now - ts[0] > 2000) ts.shift();
          setBatchesPerSec(ts.length / 2);

          // Exponential moving average for smooth charts
          const sm = smoothRef.current;
          const a = sm.init ? 0.18 : 1;
          sm.loss = (1 - a) * sm.loss + a * r.totalLoss;
          sm.pip = (1 - a) * sm.pip + a * r.pipAcc;
          sm.edge = (1 - a) * sm.edge + a * r.edgeAcc;
          sm.move = (1 - a) * sm.move + a * r.moveTop1Acc;
          sm.init = true;

          setTrainHistory((prev) => {
            const next = [
              ...prev,
              {
                step: r.stepsTrained,
                loss: sm.loss,
                pipAcc: sm.pip,
                edgeAcc: sm.edge,
                moveTop1: sm.move,
              },
            ];
            return next.length > 180 ? next.slice(next.length - 180) : next;
          });

          if (msg.weights && netRef.current) {
            netRef.current.loadSerialized(msg.weights);
            setWeightsVersion((v) => v + 1);
          }
          break;
        }
        case 'weights': {
          if (netRef.current) {
            netRef.current.loadSerialized(msg.weights);
            setActiveArch(netRef.current.arch);
            setTotalParams(netRef.current.totalParams);
            setStepsTrained(msg.weights.stepsTrained);
            setWeightsVersion((v) => v + 1);
          }
          break;
        }
        case 'status': {
          setIsTraining(msg.running);
          setStepsTrained(msg.stepsTrained);
          break;
        }
        case 'benchmarkResult': {
          setBenchmarking(false);
          setBenchmark(msg.summary);
          break;
        }
        case 'suiteProgress': {
          setSuitePoints((prev) => [...prev, msg.point]);
          setSuiteMeta({
            difficulty: msg.difficulty,
            ruleMode: msg.ruleMode,
            stepsTrained: msg.stepsTrained,
          });
          if (msg.done) {
            setSuiteRunning(false);
          }
          break;
        }
        case 'suiteStopped': {
          setSuiteRunning(false);
          break;
        }
      }
    };

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  // Total trace length across active solver(s)
  const totalTraceFrames = useMemo(() => {
    const nLen = neuralReport?.steps.length ?? 0;
    const cLen = raceMode ? (classicalReport?.steps.length ?? 0) : 0;
    return Math.max(nLen, cLen);
  }, [neuralReport, classicalReport, raceMode]);

  // Live neural beliefs on idle board so Neural Vision works immediately before clicking Solve
  const liveIdleBeliefs = useMemo(() => {
    if (neuralReport && traceIndex >= 0) return null;
    if (!showNeuralVision || !netRef.current) return null;
    const st = createEmptyState(puzzle);
    if (!raceMode) {
      for (const pl of manualPlacements) applyPlacement(st, pl);
    }
    const fwd = netRef.current.forward(puzzle, st, false);
    return {
      pipProbs: Array.from(fwd.pipProbs),
      edgeProbs: Array.from(fwd.edgeProbs),
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [puzzle, manualPlacements, raceMode, showNeuralVision, neuralReport, traceIndex, weightsVersion]);

  // Current trace step for Neural solver (clamped at its final frame once finished!)
  const neuralStep: SolveStep | null = useMemo(() => {
    if (!neuralReport || traceIndex < 0 || neuralReport.steps.length === 0) return null;
    const idx = Math.min(traceIndex, neuralReport.steps.length - 1);
    return neuralReport.steps[idx];
  }, [neuralReport, traceIndex]);

  // Current trace step for Classical solver (clamped at its final frame once finished!)
  const classicalStep: SolveStep | null = useMemo(() => {
    if (!classicalReport || traceIndex < 0 || classicalReport.steps.length === 0) return null;
    const idx = Math.min(traceIndex, classicalReport.steps.length - 1);
    return classicalReport.steps[idx];
  }, [classicalReport, traceIndex]);

  const neuralPlacements = neuralStep
    ? neuralStep.placements
    : raceMode
      ? []
      : manualPlacements;
  const neuralBacktracking =
    neuralStep?.kind === 'backtrack' &&
    neuralReport &&
    traceIndex < neuralReport.steps.length
      ? (neuralStep.activePlacement ?? null)
      : null;

  const classicalPlacements = classicalStep ? classicalStep.placements : [];
  const classicalBacktracking =
    classicalStep?.kind === 'backtrack' &&
    classicalReport &&
    traceIndex < classicalReport.steps.length
      ? (classicalStep.activePlacement ?? null)
      : null;

  const activePipProbs = neuralStep
    ? (neuralStep.pipProbs ?? null)
    : (liveIdleBeliefs?.pipProbs ?? null);
  const activeEdgeProbs = neuralStep
    ? (neuralStep.edgeProbs ?? null)
    : (liveIdleBeliefs?.edgeProbs ?? null);

  const isNeuralSolved = useMemo(() => {
    const st = createEmptyState(puzzle);
    for (const pl of neuralPlacements) applyPlacement(st, pl);
    return isPuzzleSolved(puzzle, st);
  }, [puzzle, neuralPlacements]);

  const isClassicalSolved = useMemo(() => {
    if (!raceMode) return false;
    const st = createEmptyState(puzzle);
    for (const pl of classicalPlacements) applyPlacement(st, pl);
    return isPuzzleSolved(puzzle, st);
  }, [puzzle, raceMode, classicalPlacements]);

  // Determine race winner as soon as either solver finishes
  const raceWinner: 'neural' | 'classical' | 'tie' | null = useMemo(() => {
    if (!raceMode || !neuralReport || !classicalReport || traceIndex < 0) return null;
    const nDone = isNeuralSolved;
    const cDone = isClassicalSolved;
    if (!nDone && !cDone) return null;
    if (nDone && !cDone) return 'neural';
    if (cDone && !nDone) return 'classical';
    // Both solved at or before current frame: compare step counts (or nodes)
    if (neuralReport.steps.length < classicalReport.steps.length) return 'neural';
    if (classicalReport.steps.length < neuralReport.steps.length) return 'classical';
    return 'tie';
  }, [raceMode, neuralReport, classicalReport, traceIndex, isNeuralSolved, isClassicalSolved]);

  const usedDominoIds = useMemo(() => {
    const set = new Set<number>();
    for (const pl of neuralPlacements) set.add(pl.dominoId);
    return set;
  }, [neuralPlacements]);

  // Lockstep animation timer advancing both solvers simultaneously
  useEffect(() => {
    if (!isPlaying || totalTraceFrames === 0) return;
    if (traceIndex >= totalTraceFrames - 1) {
      setIsPlaying(false);
      return;
    }
    const activeKind =
      neuralReport && traceIndex < neuralReport.steps.length
        ? neuralReport.steps[traceIndex]?.kind
        : classicalReport?.steps[traceIndex]?.kind;
    const delay =
      activeKind === 'backtrack'
        ? Math.max(45, speedMs * 1.1)
        : activeKind === 'think'
          ? Math.max(30, speedMs * 0.65)
          : speedMs;

    const timer = window.setTimeout(() => {
      setTraceIndex((idx) => Math.min(totalTraceFrames - 1, idx + 1));
    }, delay);
    return () => window.clearTimeout(timer);
  }, [isPlaying, totalTraceFrames, traceIndex, speedMs, neuralReport, classicalReport]);

  const clearTrace = useCallback(() => {
    setIsPlaying(false);
    setNeuralReport(null);
    setClassicalReport(null);
    setTraceIndex(-1);
  }, []);

  const handleNewPuzzle = useCallback(
    (nextDiff: Difficulty = difficulty, nextRule: RuleMode = ruleMode) => {
      clearTrace();
      setManualPlacements([]);
      setSelectedDominoId(null);
      setSelectedCellId(null);
      setPuzzle(generatePuzzle({ difficulty: nextDiff, ruleMode: nextRule }));
    },
    [difficulty, ruleMode, clearTrace],
  );

  const runSolvers = useCallback(() => {
    if (!netRef.current) return null;
    const nRep = solveWithNeuralNet(puzzle, netRef.current, {
      maxNodes: 800,
      greedyOnly,
      recordTrace: true,
    });
    const cRep = solveClassical(puzzle, {
      maxNodes: 800,
      greedyOnly,
      recordTrace: true,
    });
    return { nRep, cRep };
  }, [puzzle, greedyOnly]);

  const handleStartSolve = useCallback(
    (instant = false) => {
      const res = runSolvers();
      if (!res) return;
      setSelectedDominoId(null);
      setSelectedCellId(null);
      setNeuralReport(res.nRep);
      setClassicalReport(res.cRep);
      const maxLen = Math.max(
        res.nRep.steps.length,
        raceMode ? res.cRep.steps.length : 0,
      );
      if (instant || maxLen <= 1) {
        setTraceIndex(Math.max(0, maxLen - 1));
        setIsPlaying(false);
      } else {
        setTraceIndex(0);
        setIsPlaying(true);
      }
    },
    [runSolvers, raceMode],
  );

  const handleStepForward = useCallback(() => {
    if (!neuralReport) {
      const res = runSolvers();
      if (!res) return;
      setNeuralReport(res.nRep);
      setClassicalReport(res.cRep);
      setTraceIndex(0);
      setIsPlaying(false);
      return;
    }
    setIsPlaying(false);
    setTraceIndex((idx) => Math.min(totalTraceFrames - 1, idx + 1));
  }, [neuralReport, runSolvers, totalTraceFrames]);

  const handleResetBoard = useCallback(() => {
    clearTrace();
    setManualPlacements([]);
    setSelectedDominoId(null);
    setSelectedCellId(null);
  }, [clearTrace]);

  // Manual play (Single Board mode only)
  const handleManualCellClick = useCallback(
    (cellId: number) => {
      if (neuralReport || raceMode) return;
      if (selectedDominoId === null) {
        const firstUnused = puzzle.dominoes.find((d) => !usedDominoIds.has(d.id));
        if (!firstUnused) return;
        setSelectedDominoId(firstUnused.id);
        setSelectedCellId(cellId);
        return;
      }

      if (selectedCellId === null) {
        setSelectedCellId(cellId);
        return;
      }

      if (selectedCellId === cellId) {
        setSelectedCellId(null);
        return;
      }

      const u = Math.min(selectedCellId, cellId);
      const v = Math.max(selectedCellId, cellId);
      const edge = puzzle.edges.find((e) => e.u === u && e.v === v);
      if (!edge) {
        setSelectedCellId(cellId);
        return;
      }

      const dom = puzzle.dominoes[selectedDominoId];
      const firstIsU = selectedCellId === u;
      const a = manualFlipped ? dom.b : dom.a;
      const b = manualFlipped ? dom.a : dom.b;
      const pipU = firstIsU ? a : b;
      const pipV = firstIsU ? b : a;

      setManualPlacements((prev) => [
        ...prev,
        { dominoId: dom.id, edgeId: edge.id, u, v, pipU, pipV },
      ]);
      setSelectedCellId(null);
      setSelectedDominoId(null);
    },
    [neuralReport, raceMode, selectedDominoId, selectedCellId, puzzle, usedDominoIds, manualFlipped],
  );

  const handleRemoveManualDomino = useCallback(
    (dominoId: number) => {
      if (neuralReport || raceMode) return;
      setManualPlacements((prev) => prev.filter((p) => p.dominoId !== dominoId));
    },
    [neuralReport, raceMode],
  );

  // Worker training controls
  const handleToggleTrain = useCallback(() => {
    const w = workerRef.current;
    if (!w) return;
    if (isTraining) {
      w.postMessage({ type: 'pause' } satisfies WorkerInMessage);
    } else {
      batchTimestampsRef.current = [];
      w.postMessage({ type: 'start', config: trainConfig } satisfies WorkerInMessage);
    }
  }, [isTraining, trainConfig]);

  const handleChangeConfig = useCallback((nextCfg: WorkerTrainConfig) => {
    batchSizeRef.current = nextCfg.batchSize;
    setTrainConfig(nextCfg);
    workerRef.current?.postMessage({
      type: 'updateConfig',
      config: nextCfg,
    } satisfies WorkerInMessage);
  }, []);

  const handleResetRandom = useCallback(() => {
    clearTrace();
    setTrainHistory([]);
    setPuzzlesSeen(0);
    setBenchmark(null);
    setIsPretrained(false);
    smoothRef.current = { loss: 0, pip: 0, edge: 0, move: 0, init: false };
    workerRef.current?.postMessage({ type: 'resetWeights' } satisfies WorkerInMessage);
  }, [clearTrace]);

  const handleSelectModelSize = useCallback(
    (sizeId: ModelSizeId) => {
      const preset = MODEL_PRESETS[sizeId];
      clearTrace();
      setIsTraining(false);
      setSuiteRunning(false);
      setTrainHistory([]);
      setPuzzlesSeen(0);
      setBenchmark(null);
      smoothRef.current = { loss: 0, pip: 0, edge: 0, move: 0, init: false };

      if (netRef.current) {
        netRef.current.setArch(preset.arch);
        setActiveArch(netRef.current.arch);
        setTotalParams(netRef.current.totalParams);
        setWeightsVersion((v) => v + 1);
      }
      setStepsTrained(0);
      setIsPretrained(false);
      workerRef.current?.postMessage({
        type: 'setArch',
        arch: preset.arch,
      } satisfies WorkerInMessage);
    },
    [clearTrace],
  );

  const handleLoadPretrained = useCallback(() => {
    clearTrace();
    if (netRef.current) {
      netRef.current.loadSerialized(PRETRAINED_WEIGHTS);
      setActiveArch(netRef.current.arch);
      setTotalParams(netRef.current.totalParams);
      setWeightsVersion((v) => v + 1);
    }
    setStepsTrained(PRETRAINED_WEIGHTS.stepsTrained);
    setIsPretrained(true);
    setBenchmark(null);
    workerRef.current?.postMessage({
      type: 'loadWeights',
      weights: PRETRAINED_WEIGHTS,
    } satisfies WorkerInMessage);
  }, [clearTrace]);

  const handleRunBenchmark = useCallback(() => {
    setBenchmarking(true);
    workerRef.current?.postMessage({
      type: 'benchmark',
      difficulty,
      ruleMode,
      count: 20,
    } satisfies WorkerInMessage);
  }, [difficulty, ruleMode]);

  const handleStartSuite = useCallback(
    (count: number) => {
      setSuitePoints([]);
      setSuiteTotal(count);
      setSuiteRunning(true);
      setSuiteMeta({ difficulty, ruleMode, stepsTrained });
      workerRef.current?.postMessage({
        type: 'startSuite',
        difficulty,
        ruleMode,
        count,
      } satisfies WorkerInMessage);
    },
    [difficulty, ruleMode, stepsTrained],
  );

  const handleStopSuite = useCallback(() => {
    workerRef.current?.postMessage({ type: 'stopSuite' } satisfies WorkerInMessage);
  }, []);

  const handleExportWeights = useCallback(() => {
    if (!netRef.current) return;
    const ser = netRef.current.serialize(true);
    const blob = new Blob([JSON.stringify(ser, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pipsnet-weights-${ser.stepsTrained}steps.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, []);

  const handleImportWeights = useCallback(
    (weights: SerializedWeights) => {
      clearTrace();
      if (netRef.current) {
        netRef.current.loadSerialized(weights);
        setActiveArch(netRef.current.arch);
        setTotalParams(netRef.current.totalParams);
        setWeightsVersion((v) => v + 1);
      }
      setStepsTrained(weights.stepsTrained ?? 0);
      setIsPretrained(false);
      setBenchmark(null);
      workerRef.current?.postMessage({
        type: 'loadWeights',
        weights,
      } satisfies WorkerInMessage);
    },
    [clearTrace],
  );

  const hasRemainingFrames = totalTraceFrames > 0 && traceIndex < totalTraceFrames - 1;
  const primarySolveLabel = isPlaying
    ? 'Pause'
    : hasRemainingFrames
      ? 'Resume'
      : raceMode
        ? 'Solve Race'
        : 'Solve (Animated)';

  // Compute live comparison headline when racing
  const thoughtHeadline = useMemo(() => {
    if (raceMode && neuralReport && classicalReport && traceIndex >= 0) {
      if (isNeuralSolved && !isClassicalSolved) {
        return `PipsNet finished in ${neuralReport.nodesExplored} steps (${neuralReport.backtracks} BT) — Classical still searching (${classicalStep?.backtracks ?? 0} BT)...`;
      }
      if (isNeuralSolved && isClassicalSolved) {
        const ratio = classicalReport.nodesExplored / Math.max(1, neuralReport.nodesExplored);
        return `Race finished — PipsNet: ${neuralReport.nodesExplored} steps (${neuralReport.backtracks} BT) vs Classical: ${classicalReport.nodesExplored} steps (${classicalReport.backtracks} BT) · ${ratio.toFixed(1)}× fewer steps`;
      }
      if (neuralStep) return `PipsNet: ${neuralStep.message}`;
    }
    if (neuralStep) return neuralStep.message;
    if (isNeuralSolved) return 'Puzzle solved! Click New Puzzle to test another board.';
    return raceMode
      ? 'Click "Solve Race" to watch PipsNet (Neural Vision) race the Classical Greedy solver live.'
      : 'Hover any empty cell to inspect PipsNet’s pip beliefs, play manually, or click "Solve (Animated)".';
  }, [
    raceMode,
    neuralReport,
    classicalReport,
    traceIndex,
    isNeuralSolved,
    isClassicalSolved,
    classicalStep,
    neuralStep,
  ]);

  return (
    <div className="app-shell">
      {/* Top Editorial Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 64 64" style={{ display: 'block' }}>
              <circle cx="20" cy="14" r="6.2" fill="#ffffff" />
              <circle cx="44" cy="14" r="6.2" fill="#ffffff" />
              <circle cx="20" cy="32" r="6.2" fill="#ffffff" />
              <circle cx="44" cy="32" r="6.2" fill="#ffffff" />
              <circle cx="20" cy="50" r="6.2" fill="#ffffff" />
              <circle cx="44" cy="50" r="6.2" fill="#ffffff" />
            </svg>
          </div>
          <div>
            <h1 className="brand-title">PipsNet</h1>
            <div className="brand-sub">
              {formatParamCount(totalParams)}-param Graph Neural Network Solver &amp; In-Browser Trainer for NYT Pips
            </div>
          </div>
        </div>

        <div className="topbar-controls">
          <div className="segmented" role="group" aria-label="Puzzle difficulty">
            {(['easy', 'medium', 'hard'] as const).map((d) => (
              <button
                key={d}
                type="button"
                className={difficulty === d ? 'active' : ''}
                onClick={() => {
                  setDifficulty(d);
                  handleNewPuzzle(d, ruleMode);
                }}
              >
                {d === 'easy' ? 'Easy' : d === 'medium' ? 'Medium' : 'Hard'}
              </button>
            ))}
          </div>

          <div className="segmented" role="group" aria-label="Rule mode">
            <button
              type="button"
              className={ruleMode === 'full' ? 'active' : ''}
              onClick={() => {
                setRuleMode('full');
                handleNewPuzzle(difficulty, 'full');
              }}
              title="All NYT Pips constraints: Sum, =, ≠, <, >"
            >
              NYT Rules
            </button>
            <button
              type="button"
              className={ruleMode === 'sum-only' ? 'active' : ''}
              onClick={() => {
                setRuleMode('sum-only');
                handleNewPuzzle(difficulty, 'sum-only');
              }}
              title="Pure sum boundaries only"
            >
              Sum Only
            </button>
          </div>

          <button className="btn btn-accent" onClick={() => handleNewPuzzle()}>
            <RefreshCw size={14} />
            New Puzzle
          </button>
        </div>
      </header>

      {/* Main Split Workspace */}
      <main className="workspace">
        {/* LEFT COLUMN: Interactive Puzzle Stage + Random Puzzle Suite underneath */}
        <div className="main-column">
        <section className="card">
          {/* Fixed 2-Row Toolbar — NEVER jumps or wraps when clicking Solve/Pause */}
          <div className="stage-top-bar">
            <div className="stage-toolbar-row">
              <div className="transport-group">
                <button
                  className={`btn btn-solve-primary ${isPlaying ? 'btn-danger' : 'btn-accent'}`}
                  onClick={() => {
                    if (isPlaying) {
                      setIsPlaying(false);
                    } else if (hasRemainingFrames) {
                      setIsPlaying(true);
                    } else {
                      handleStartSolve(false);
                    }
                  }}
                >
                  {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                  {primarySolveLabel}
                </button>

                <button
                  className="btn btn-sm"
                  onClick={handleStepForward}
                  disabled={totalTraceFrames > 0 && traceIndex >= totalTraceFrames - 1}
                  title="Advance one decision tick"
                >
                  <SkipForward size={14} />
                  Step
                </button>

                <button
                  className="btn btn-sm"
                  onClick={() => handleStartSolve(true)}
                  title="Finish immediately"
                >
                  <FastForward size={14} />
                  Instant
                </button>

                <button className="btn btn-sm" onClick={handleResetBoard} title="Clear board">
                  <RotateCcw size={13} />
                  Reset
                </button>
              </div>

              <div className="segmented" role="group" aria-label="Solver view mode">
                <button
                  type="button"
                  className={raceMode ? 'active' : ''}
                  onClick={() => {
                    setRaceMode(true);
                    setSelectedDominoId(null);
                    setSelectedCellId(null);
                  }}
                  title="Race PipsNet Neural Solver side-by-side against a Classical Greedy solver"
                >
                  Race vs Classical
                </button>
                <button
                  type="button"
                  className={!raceMode ? 'active' : ''}
                  onClick={() => setRaceMode(false)}
                  title="Single large board with manual domino placement"
                >
                  Single Board
                </button>
              </div>
            </div>

            <div className="stage-toolbar-row">
              <div className="transport-group">
                <div className="speed-control">
                  <span>Speed</span>
                  <input
                    type="range"
                    min={30}
                    max={550}
                    step={20}
                    value={580 - speedMs}
                    onChange={(e) => setSpeedMs(580 - Number(e.target.value))}
                    aria-label="Animation speed"
                  />
                </div>

                <button
                  type="button"
                  className={`toggle-chip${showNeuralVision ? ' on' : ''}`}
                  onClick={() => setShowNeuralVision((v) => !v)}
                  title="Overlay live PipsNet pip beliefs and edge-pairing field on empty cells"
                >
                  {showNeuralVision ? <Eye size={13} /> : <EyeOff size={13} />}
                  Neural Vision
                </button>

                <button
                  type="button"
                  className={`toggle-chip${greedyOnly ? ' on' : ''}`}
                  onClick={() => {
                    clearTrace();
                    setGreedyOnly((v) => !v);
                  }}
                  title="Disable backtracking to compare pure greedy first-pass success"
                >
                  <Zap size={13} />
                  Greedy Only
                </button>
              </div>

              <span className="pill">
                {puzzle.dominoes.length} dominoes · {puzzle.regions.length} regions
              </span>
            </div>
          </div>

          {/* Board Stage: Side-by-Side Simultaneous Race OR Single Board */}
          {raceMode ? (
            <div className="race-stage">
              {/* Lane 1: PipsNet Neural Vision Solver */}
              <div className={`race-lane${raceWinner === 'neural' ? ' winner' : ''}`}>
                <div className="race-lane-header">
                  <span className="race-lane-title">
                    <Brain size={14} color="var(--accent)" />
                    PipsNet (Neural Vision)
                  </span>
                  {raceWinner === 'neural' ? (
                    <span className="pill success">
                      <Trophy size={11} />
                      Winner
                    </span>
                  ) : isNeuralSolved ? (
                    <span className="pill success">Solved</span>
                  ) : neuralStep?.kind === 'failed' ? (
                    <span className="pill danger">Dead End</span>
                  ) : neuralStep ? (
                    <span className="pill accent">Solving…</span>
                  ) : (
                    <span className="pill">Ready</span>
                  )}
                </div>

                <PipsBoard
                  puzzle={puzzle}
                  placements={neuralPlacements}
                  backtrackingPlacement={neuralBacktracking}
                  focusCellId={
                    neuralReport && traceIndex < neuralReport.steps.length
                      ? (neuralStep?.focusCellId ?? null)
                      : null
                  }
                  focusVariant="neural"
                  pipProbs={activePipProbs}
                  edgeProbs={activeEdgeProbs}
                  showNeuralVision={showNeuralVision}
                  isSolved={isNeuralSolved}
                  interactive={false}
                  selectedManualCellId={null}
                  compact
                />

                <div className="race-lane-footer">
                  <span>
                    Steps: <strong>{neuralStep?.nodesExplored ?? 0}</strong>
                  </span>
                  <span>
                    Backtracks:{' '}
                    <strong
                      style={{
                        color:
                          (neuralStep?.backtracks ?? 0) === 0 ? 'var(--success)' : 'var(--warn)',
                      }}
                    >
                      {neuralStep?.backtracks ?? 0}
                    </strong>
                  </span>
                  <span>
                    {neuralPlacements.length}/{puzzle.dominoes.length}
                  </span>
                </div>
              </div>

              {/* Lane 2: Standard Non-Neural Classical Greedy Solver */}
              <div className={`race-lane${raceWinner === 'classical' ? ' winner' : ''}`}>
                <div className="race-lane-header">
                  <span className="race-lane-title">
                    <Cpu size={14} color="var(--warn)" />
                    Classical Greedy (Non-Neural)
                  </span>
                  {raceWinner === 'classical' ? (
                    <span className="pill success">
                      <Trophy size={11} />
                      Winner
                    </span>
                  ) : isClassicalSolved ? (
                    <span className="pill success">Solved</span>
                  ) : classicalStep?.kind === 'failed' ? (
                    <span className="pill danger">Dead End</span>
                  ) : classicalStep ? (
                    <span className="pill warn">Searching…</span>
                  ) : (
                    <span className="pill">Ready</span>
                  )}
                </div>

                <PipsBoard
                  puzzle={puzzle}
                  placements={classicalPlacements}
                  backtrackingPlacement={classicalBacktracking}
                  focusCellId={
                    classicalReport && traceIndex < classicalReport.steps.length
                      ? (classicalStep?.focusCellId ?? null)
                      : null
                  }
                  focusVariant="classical"
                  pipProbs={null}
                  edgeProbs={null}
                  showNeuralVision={false}
                  isSolved={isClassicalSolved}
                  interactive={false}
                  selectedManualCellId={null}
                  compact
                />

                <div className="race-lane-footer">
                  <span>
                    Steps: <strong>{classicalStep?.nodesExplored ?? 0}</strong>
                  </span>
                  <span>
                    Backtracks:{' '}
                    <strong
                      style={{
                        color:
                          (classicalStep?.backtracks ?? 0) > 10
                            ? 'var(--danger)'
                            : (classicalStep?.backtracks ?? 0) === 0
                              ? 'var(--success)'
                              : 'var(--warn)',
                      }}
                    >
                      {classicalStep?.backtracks ?? 0}
                    </strong>
                  </span>
                  <span>
                    {classicalPlacements.length}/{puzzle.dominoes.length}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <PipsBoard
              puzzle={puzzle}
              placements={neuralPlacements}
              backtrackingPlacement={neuralBacktracking}
              focusCellId={neuralStep?.focusCellId ?? null}
              focusVariant="neural"
              pipProbs={activePipProbs}
              edgeProbs={activeEdgeProbs}
              showNeuralVision={showNeuralVision}
              isSolved={isNeuralSolved}
              interactive={!neuralReport}
              selectedManualCellId={selectedCellId}
              onCellClick={handleManualCellClick}
              onPlacedDominoClick={handleRemoveManualDomino}
            />
          )}

          {/* Fixed-Height Live Thought & Candidate Panel — NEVER shifts the Domino Tray */}
          <div className="thought-panel">
            <div className="thought-header">
              <div className="thought-msg" title={thoughtHeadline}>
                {isNeuralSolved ? (
                  <CheckCircle2 size={15} color="var(--success)" style={{ flexShrink: 0 }} />
                ) : (
                  <Brain size={15} color="var(--accent)" style={{ flexShrink: 0 }} />
                )}
                <span className="thought-msg-text">{thoughtHeadline}</span>
              </div>

              <div className="metrics-row">
                <span className="pill accent">
                  Tick {totalTraceFrames > 0 ? Math.max(1, traceIndex + 1) : 0}/{totalTraceFrames}
                </span>
                {!raceMode && neuralReport && (
                  <span
                    className={`pill ${(neuralStep?.backtracks ?? 0) === 0 ? 'success' : 'warn'}`}
                  >
                    BT: {neuralStep?.backtracks ?? 0}
                  </span>
                )}
              </div>
            </div>

            <div className="candidates-slot">
              {neuralStep?.topCandidates &&
              neuralStep.topCandidates.length > 0 &&
              (!neuralReport || traceIndex < neuralReport.steps.length - 1) ? (
                <div className="candidates-bar">
                  {neuralStep.topCandidates.slice(0, 4).map((cand, i) => (
                    <div key={i} className={`cand-chip${i === 0 ? ' top' : ''}`}>
                      <div className="cand-row">
                        <span className="cand-label">
                          #{i + 1} [{cand.placement.pipU}|{cand.placement.pipV}] → (
                          {cand.placement.u + 1},{cand.placement.v + 1})
                        </span>
                        <span>{Math.round(cand.probability * 100)}%</span>
                      </div>
                      <div className="prob-bar-track">
                        <div
                          className="prob-bar-fill"
                          style={{
                            width: `${Math.max(4, Math.round(cand.probability * 100))}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="candidates-placeholder">
                  <span>
                    {isNeuralSolved && raceMode && neuralReport && classicalReport
                      ? `Neural Vision pruned ${Math.max(0, classicalReport.backtracks - neuralReport.backtracks)} backtracks compared to Classical Greedy on this ${difficulty} board.`
                      : 'PipsNet top-4 ranked candidate domino moves appear here during solving.'}
                  </span>
                  {neuralReport && (
                    <span className="pill">
                      Neural: {neuralReport.elapsedMs.toFixed(1)} ms
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Tactile Domino Tray */}
          <div className="tray-section">
            <div className="tray-header">
              <span>
                Domino Tray ({puzzle.dominoes.length - usedDominoIds.size} of{' '}
                {puzzle.dominoes.length} remaining for PipsNet)
              </span>

              <div className="tray-actions">
                {!raceMode && !neuralReport && selectedDominoId !== null && (
                  <button
                    className="btn btn-sm"
                    onClick={() => setManualFlipped((f) => !f)}
                  >
                    <Sparkles size={12} />
                    Flip ({manualFlipped ? 'B|A' : 'A|B'})
                  </button>
                )}
              </div>
            </div>

            <div className="tray-grid">
              {puzzle.dominoes.map((d) => {
                const isUsed = usedDominoIds.has(d.id);
                const isSelected = !raceMode && selectedDominoId === d.id && !neuralReport;
                return (
                  <DominoTile
                    key={d.id}
                    a={isSelected && manualFlipped ? d.b : d.a}
                    b={isSelected && manualFlipped ? d.a : d.b}
                    orientation="h"
                    variant="tray"
                    used={isUsed}
                    selected={isSelected}
                    onClick={() => {
                      if (raceMode || neuralReport || isUsed) return;
                      if (selectedDominoId === d.id) {
                        setManualFlipped((f) => !f);
                      } else {
                        setSelectedDominoId(d.id);
                        setManualFlipped(false);
                      }
                    }}
                    title={
                      raceMode
                        ? 'Switch to Single Board to place dominoes manually'
                        : isUsed
                          ? 'Placed on board'
                          : 'Click to select (click again to flip orientation)'
                    }
                  />
                );
              })}
            </div>
          </div>
        </section>

        {/* Multi-Puzzle Head-to-Head Suite underneath the Domino Tray */}
        <PuzzleSuite
          difficulty={difficulty}
          ruleMode={ruleMode}
          running={suiteRunning}
          totalTarget={suiteTotal}
          points={suitePoints}
          suiteMeta={suiteMeta}
          onStart={handleStartSuite}
          onStop={handleStopSuite}
        />
        </div>

        {/* RIGHT: In-Browser Training Lab */}
        <aside>
          <TrainingLab
            isTraining={isTraining}
            stepsTrained={stepsTrained}
            isPretrained={isPretrained}
            activeArch={activeArch}
            totalParams={totalParams}
            puzzlesSeen={puzzlesSeen}
            batchesPerSec={batchesPerSec}
            config={trainConfig}
            history={trainHistory}
            samplePuzzle={samplePuzzle}
            samplePlacedCount={samplePlacedCount}
            benchmarking={benchmarking}
            benchmark={benchmark}
            activeDifficulty={difficulty}
            activeRuleMode={ruleMode}
            onSelectModelSize={handleSelectModelSize}
            onChangeConfig={handleChangeConfig}
            onToggleTrain={handleToggleTrain}
            onResetRandom={handleResetRandom}
            onLoadPretrained={handleLoadPretrained}
            onRunBenchmark={handleRunBenchmark}
            onExportWeights={handleExportWeights}
            onImportWeights={handleImportWeights}
          />
        </aside>
      </main>
    </div>
  );
};
