import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Brain,
  CheckCircle2,
  Eye,
  EyeOff,
  FastForward,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  SkipForward,
  Sparkles,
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
import { PipsNet, SerializedWeights } from './nn/pipsNet';
import { PRETRAINED_WEIGHTS } from './nn/pretrainedWeights';
import { SolveReport, SolveStep, solveWithNeuralNet } from './nn/solver';
import {
  BenchmarkSummary,
  WorkerInMessage,
  WorkerOutMessage,
  WorkerTrainConfig,
} from './nn/trainWorker';
import { PipsBoard } from './components/PipsBoard';
import { DominoTile } from './components/DominoTile';
import { TrainingLab } from './components/TrainingLab';
import { TrainPoint } from './components/TrainingCharts';

const INITIAL_TRAIN_CONFIG: WorkerTrainConfig = {
  lr: 0.003,
  batchSize: 12,
  difficulty: 'mixed',
  ruleMode: 'mixed',
};

export const App: React.FC = () => {
  // Core puzzle state
  const [difficulty, setDifficulty] = useState<Difficulty>('medium');
  const [ruleMode, setRuleMode] = useState<RuleMode>('full');
  const [puzzle, setPuzzle] = useState<PipsPuzzle>(() =>
    generatePuzzle({ difficulty: 'medium', ruleMode: 'full', seed: 202608 }),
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

  // Manual play placements (used when no solve animation is active)
  const [manualPlacements, setManualPlacements] = useState<Placement[]>([]);
  const [selectedDominoId, setSelectedDominoId] = useState<number | null>(null);
  const [selectedCellId, setSelectedCellId] = useState<number | null>(null);
  const [manualFlipped, setManualFlipped] = useState<boolean>(false);

  // Animated solve trace state
  const [solveReport, setSolveReport] = useState<SolveReport | null>(null);
  const [traceIndex, setTraceIndex] = useState<number>(-1);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speedMs, setSpeedMs] = useState<number>(280);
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

  const smoothRef = useRef({ loss: 0, pip: 0, edge: 0, move: 0, init: false });
  const batchTimestampsRef = useRef<number[]>([]);
  const batchSizeRef = useRef<number>(INITIAL_TRAIN_CONFIG.batchSize);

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
          setSamplePuzzle(r.samplePuzzle);
          setSamplePlacedCount(r.samplePlacedCount);

          // Rolling throughput
          const now = performance.now();
          const ts = batchTimestampsRef.current;
          ts.push(now);
          while (ts.length > 0 && now - ts[0] > 2000) ts.shift();
          setBatchesPerSec(ts.length / 2);

          // Exponential moving average for crisp chart curves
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
      }
    };

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  // Compute live neural beliefs on the current manual board state (so Neural Vision works even before pressing Solve!)
  const liveManualBeliefs = useMemo(() => {
    if (solveReport && traceIndex >= 0) return null;
    if (!showNeuralVision || !netRef.current) return null;
    const st = createEmptyState(puzzle);
    for (const pl of manualPlacements) applyPlacement(st, pl);
    const fwd = netRef.current.forward(puzzle, st, false);
    return {
      pipProbs: Array.from(fwd.pipProbs),
      edgeProbs: Array.from(fwd.edgeProbs),
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [puzzle, manualPlacements, showNeuralVision, solveReport, traceIndex, weightsVersion]);

  // Current active trace step (if animating / stepping)
  const currentStep: SolveStep | null = useMemo(() => {
    if (!solveReport || traceIndex < 0 || traceIndex >= solveReport.steps.length) return null;
    return solveReport.steps[traceIndex];
  }, [solveReport, traceIndex]);

  const activePlacements = currentStep ? currentStep.placements : manualPlacements;
  const backtrackingPlacement =
    currentStep?.kind === 'backtrack' ? (currentStep.activePlacement ?? null) : null;
  const activePipProbs = currentStep
    ? (currentStep.pipProbs ?? null)
    : (liveManualBeliefs?.pipProbs ?? null);
  const activeEdgeProbs = currentStep
    ? (currentStep.edgeProbs ?? null)
    : (liveManualBeliefs?.edgeProbs ?? null);

  const isBoardSolved = useMemo(() => {
    const st = createEmptyState(puzzle);
    for (const pl of activePlacements) applyPlacement(st, pl);
    return isPuzzleSolved(puzzle, st);
  }, [puzzle, activePlacements]);

  const usedDominoIds = useMemo(() => {
    const set = new Set<number>();
    for (const pl of activePlacements) set.add(pl.dominoId);
    return set;
  }, [activePlacements]);

  // Animation playback timer
  useEffect(() => {
    if (!isPlaying || !solveReport) return;
    if (traceIndex >= solveReport.steps.length - 1) {
      setIsPlaying(false);
      return;
    }
    const step = solveReport.steps[traceIndex];
    // Pause slightly longer on backtrack or think frames so they read clearly
    const delay =
      step?.kind === 'backtrack'
        ? Math.max(120, speedMs * 1.25)
        : step?.kind === 'think'
          ? Math.max(60, speedMs * 0.72)
          : speedMs;

    const timer = window.setTimeout(() => {
      setTraceIndex((idx) => Math.min(solveReport.steps.length - 1, idx + 1));
    }, delay);
    return () => window.clearTimeout(timer);
  }, [isPlaying, solveReport, traceIndex, speedMs]);

  const clearTrace = useCallback(() => {
    setIsPlaying(false);
    setSolveReport(null);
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

  const handleStartSolve = useCallback(
    (instant = false) => {
      if (!netRef.current) return;
      setSelectedDominoId(null);
      setSelectedCellId(null);
      const report = solveWithNeuralNet(puzzle, netRef.current, {
        maxNodes: 800,
        greedyOnly,
        recordTrace: true,
      });
      setSolveReport(report);
      if (instant || report.steps.length <= 1) {
        setTraceIndex(report.steps.length - 1);
        setIsPlaying(false);
      } else {
        setTraceIndex(0);
        setIsPlaying(true);
      }
    },
    [puzzle, greedyOnly],
  );

  const handleStepForward = useCallback(() => {
    if (!solveReport) {
      if (!netRef.current) return;
      const report = solveWithNeuralNet(puzzle, netRef.current, {
        maxNodes: 800,
        greedyOnly,
        recordTrace: true,
      });
      setSolveReport(report);
      setTraceIndex(0);
      setIsPlaying(false);
      return;
    }
    setIsPlaying(false);
    setTraceIndex((idx) => Math.min(solveReport.steps.length - 1, idx + 1));
  }, [solveReport, puzzle, greedyOnly]);

  const handleResetBoard = useCallback(() => {
    clearTrace();
    setManualPlacements([]);
    setSelectedDominoId(null);
    setSelectedCellId(null);
  }, [clearTrace]);

  // Manual play: select domino from tray, click two adjacent cells on board
  const handleManualCellClick = useCallback(
    (cellId: number) => {
      if (solveReport) return;
      if (selectedDominoId === null) {
        // Auto-select first unused domino if none selected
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

      // Check if cellId is adjacent to selectedCellId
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
    [solveReport, selectedDominoId, selectedCellId, puzzle, usedDominoIds, manualFlipped],
  );

  const handleRemoveManualDomino = useCallback(
    (dominoId: number) => {
      if (solveReport) return;
      setManualPlacements((prev) => prev.filter((p) => p.dominoId !== dominoId));
    },
    [solveReport],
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

  const handleChangeConfig = useCallback(
    (nextCfg: WorkerTrainConfig) => {
      batchSizeRef.current = nextCfg.batchSize;
      setTrainConfig(nextCfg);
      workerRef.current?.postMessage({
        type: 'updateConfig',
        config: nextCfg,
      } satisfies WorkerInMessage);
    },
    [],
  );

  const handleResetRandom = useCallback(() => {
    clearTrace();
    setTrainHistory([]);
    setPuzzlesSeen(0);
    setBenchmark(null);
    setIsPretrained(false);
    smoothRef.current = { loss: 0, pip: 0, edge: 0, move: 0, init: false };
    workerRef.current?.postMessage({ type: 'resetWeights' } satisfies WorkerInMessage);
  }, [clearTrace]);

  const handleLoadPretrained = useCallback(() => {
    clearTrace();
    if (netRef.current) {
      netRef.current.loadSerialized(PRETRAINED_WEIGHTS);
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

  return (
    <div className="app-shell">
      {/* Top Editorial Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            ⋮⋮
          </div>
          <div>
            <h1 className="brand-title">PipsAI</h1>
            <div className="brand-sub">
              Tiny 15K-param Graph Neural Network Solver &amp; In-Browser Trainer for NYT Pips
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

          <button className="btn btn-primary" onClick={() => handleNewPuzzle()}>
            <RefreshCw size={14} />
            New Puzzle
          </button>
        </div>
      </header>

      {/* Main Split Workspace */}
      <main className="workspace">
        {/* LEFT: Interactive Puzzle Board + Animated Neural Solver */}
        <section className="card">
          <div className="stage-top-bar">
            <div className="transport-group">
              {!isPlaying ? (
                <button
                  className="btn btn-accent"
                  onClick={() => {
                    if (solveReport && traceIndex < solveReport.steps.length - 1) {
                      setIsPlaying(true);
                    } else {
                      handleStartSolve(false);
                    }
                  }}
                >
                  <Play size={14} />
                  {solveReport && traceIndex < solveReport.steps.length - 1
                    ? 'Resume Solve'
                    : 'Solve (Animated)'}
                </button>
              ) : (
                <button className="btn btn-danger" onClick={() => setIsPlaying(false)}>
                  <Pause size={14} />
                  Pause
                </button>
              )}

              <button
                className="btn btn-sm"
                onClick={handleStepForward}
                disabled={!!solveReport && traceIndex >= solveReport.steps.length - 1}
                title="Advance one neural decision step"
              >
                <SkipForward size={14} />
                Step
              </button>

              <button
                className="btn btn-sm"
                onClick={() => handleStartSolve(true)}
                title="Run PipsNet immediately to completion"
              >
                <FastForward size={14} />
                Instant
              </button>

              <button className="btn btn-sm" onClick={handleResetBoard} title="Clear board">
                <RotateCcw size={13} />
                Reset
              </button>
            </div>

            <div className="transport-group">
              <div className="speed-control">
                <span>Speed</span>
                <input
                  type="range"
                  min={40}
                  max={700}
                  step={20}
                  value={740 - speedMs}
                  onChange={(e) => setSpeedMs(740 - Number(e.target.value))}
                  aria-label="Animation speed"
                />
              </div>

              <button
                type="button"
                className={`toggle-chip${showNeuralVision ? ' on' : ''}`}
                onClick={() => setShowNeuralVision((v) => !v)}
                title="Overlay live PipsNet pip probabilities and edge-pairing field on empty cells"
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
                title="Pure neural greedy pass with zero backtracking"
              >
                <Zap size={13} />
                Greedy Only
              </button>
            </div>
          </div>

          {/* Interactive Pips Board */}
          <PipsBoard
            puzzle={puzzle}
            placements={activePlacements}
            backtrackingPlacement={backtrackingPlacement}
            focusCellId={currentStep?.focusCellId ?? null}
            pipProbs={activePipProbs}
            edgeProbs={activeEdgeProbs}
            showNeuralVision={showNeuralVision}
            isSolved={isBoardSolved}
            interactive={!solveReport}
            selectedManualCellId={selectedCellId}
            onCellClick={handleManualCellClick}
            onPlacedDominoClick={handleRemoveManualDomino}
          />

          {/* Live Neural Thought Strip */}
          <div className="thought-panel">
            <div className="thought-header">
              <div className="thought-msg">
                {isBoardSolved ? (
                  <CheckCircle2 size={16} color="var(--success)" />
                ) : (
                  <Brain size={16} color="var(--accent)" />
                )}
                <span>
                  {currentStep
                    ? currentStep.message
                    : isBoardSolved
                      ? 'Puzzle solved manually! Generate a new puzzle or watch PipsNet solve.'
                      : 'Hover any empty cell to inspect PipsNet’s live pip probability distribution, or click "Solve (Animated)".'}
                </span>
              </div>

              <div className="metrics-row">
                {solveReport && (
                  <>
                    <span className="pill accent">
                      Frame {Math.max(1, traceIndex + 1)}/{solveReport.steps.length}
                    </span>
                    <span className="pill">
                      Nodes: {currentStep?.nodesExplored ?? solveReport.nodesExplored}
                    </span>
                    <span
                      className={`pill ${(currentStep?.backtracks ?? 0) === 0 ? 'success' : 'warn'}`}
                    >
                      Backtracks: {currentStep?.backtracks ?? solveReport.backtracks}
                    </span>
                    <span className="pill">
                      {solveReport.elapsedMs.toFixed(1)} ms
                    </span>
                  </>
                )}
                {!solveReport && (
                  <span className="pill">
                    {puzzle.dominoes.length} dominoes · {puzzle.regions.length} regions
                  </span>
                )}
              </div>
            </div>

            {currentStep?.topCandidates && currentStep.topCandidates.length > 0 && (
              <div className="candidates-bar">
                {currentStep.topCandidates.map((cand, i) => (
                  <div key={i} className={`cand-chip${i === 0 ? ' top' : ''}`}>
                    <div className="cand-row">
                      <span>
                        #{i + 1} [{cand.placement.pipU}|{cand.placement.pipV}] → ({cand.placement.u + 1},
                        {cand.placement.v + 1})
                      </span>
                      <span>{Math.round(cand.probability * 100)}%</span>
                    </div>
                    <div className="prob-bar-track">
                      <div
                        className="prob-bar-fill"
                        style={{ width: `${Math.max(4, Math.round(cand.probability * 100))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Tactile Domino Tray */}
          <div className="tray-section">
            <div className="tray-header">
              <span>
                Domino Tray ({puzzle.dominoes.length - usedDominoIds.size} of{' '}
                {puzzle.dominoes.length} remaining)
              </span>
              {!solveReport && selectedDominoId !== null && (
                <button
                  className="btn btn-sm"
                  onClick={() => setManualFlipped((f) => !f)}
                >
                  <Sparkles size={12} />
                  Flip Orientation ({manualFlipped ? 'B|A' : 'A|B'})
                </button>
              )}
              {!solveReport && selectedDominoId === null && (
                <span>Tip: Click a domino, then click 2 adjacent board cells to play manually</span>
              )}
            </div>

            <div className="tray-grid">
              {puzzle.dominoes.map((d) => {
                const isUsed = usedDominoIds.has(d.id);
                const isSelected = selectedDominoId === d.id && !solveReport;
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
                      if (solveReport || isUsed) return;
                      if (selectedDominoId === d.id) {
                        setManualFlipped((f) => !f);
                      } else {
                        setSelectedDominoId(d.id);
                        setManualFlipped(false);
                      }
                    }}
                    title={
                      isUsed
                        ? 'Placed on board'
                        : 'Click to select (click again to flip orientation)'
                    }
                  />
                );
              })}
            </div>
          </div>
        </section>

        {/* RIGHT: In-Browser Training Lab */}
        <aside>
          <TrainingLab
            isTraining={isTraining}
            stepsTrained={stepsTrained}
            isPretrained={isPretrained}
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
