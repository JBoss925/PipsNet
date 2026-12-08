import React, { useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  Download,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Upload,
} from 'lucide-react';
import { Difficulty, PipsPuzzle, RuleMode } from '../pips/types';
import {
  MODEL_PRESET_LIST,
  ModelSizeId,
  PipsNetArch,
  SerializedWeights,
  matchPresetId,
} from '../nn/pipsNet';
import { BenchmarkSummary, WorkerTrainConfig } from '../nn/trainWorker';
import { ProceduralPreview } from './ProceduralPreview';
import { TrainPoint, TrainingCharts } from './TrainingCharts';

export interface TrainingLabProps {
  isTraining: boolean;
  stepsTrained: number;
  isPretrained: boolean;
  activeArch: PipsNetArch;
  totalParams: number;
  puzzlesSeen: number;
  batchesPerSec: number;
  config: WorkerTrainConfig;
  history: TrainPoint[];
  samplePuzzle: PipsPuzzle;
  samplePlacedCount: number;
  benchmarking: boolean;
  benchmark: BenchmarkSummary | null;
  activeDifficulty: Difficulty;
  activeRuleMode: RuleMode;
  onSelectModelSize: (sizeId: ModelSizeId) => void;
  onChangeConfig: (cfg: WorkerTrainConfig) => void;
  onToggleTrain: () => void;
  onResetRandom: () => void;
  onLoadPretrained: () => void;
  onRunBenchmark: () => void;
  onExportWeights: () => void;
  onImportWeights: (weights: SerializedWeights) => void;
}

export const TrainingLab: React.FC<TrainingLabProps> = ({
  isTraining,
  stepsTrained,
  isPretrained,
  activeArch,
  totalParams,
  puzzlesSeen,
  batchesPerSec,
  config,
  history,
  samplePuzzle,
  samplePlacedCount,
  benchmarking,
  benchmark,
  activeDifficulty,
  activeRuleMode,
  onSelectModelSize,
  onChangeConfig,
  onToggleTrain,
  onResetRandom,
  onLoadPretrained,
  onRunBenchmark,
  onExportWeights,
  onImportWeights,
}) => {
  const [previewLayer, setPreviewLayer] = useState<'both' | 'dominoes' | 'regions'>('both');
  const [importError, setImportError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const activePresetId = matchPresetId(activeArch);
  const sizeKb = Math.max(1, Math.round((totalParams * 2) / 1024));

  const statusPill = isTraining
    ? { cls: 'accent', text: 'Training Live (Web Worker)' }
    : stepsTrained === 0
      ? { cls: 'warn', text: 'Untrained (Random Weights)' }
      : isPretrained
        ? { cls: 'success', text: `Pretrained · ${stepsTrained.toLocaleString()} steps` }
        : { cls: 'success', text: `Browser-Trained · ${stepsTrained.toLocaleString()} steps` };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as SerializedWeights;
        if (!parsed?.data || !parsed?.arch?.totalParams) {
          throw new Error('Invalid weight JSON format');
        }
        setImportError(null);
        onImportWeights(parsed);
      } catch (err) {
        setImportError(err instanceof Error ? err.message : 'Failed to parse JSON');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <Cpu size={16} />
          In-Browser Neural Training Lab
        </h2>
        <span className={`pill ${statusPill.cls}`}>{statusPill.text}</span>
      </div>

      <div className="card-body studio-stack">
        {/* Architecture Specs */}
        <div className="stat-grid">
          <div className="stat-box">
            <div className="stat-label">Parameters</div>
            <div className="stat-value">{totalParams.toLocaleString()}</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Model Size</div>
            <div className="stat-value">~{sizeKb} KB</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Steps / Speed</div>
            <div className="stat-value">
              {isTraining
                ? `${batchesPerSec.toFixed(0)}/s`
                : stepsTrained.toLocaleString()}
            </div>
          </div>
        </div>

        {/* Model Parameter Size Selector */}
        <div className="field">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <label>Model Parameter Size</label>
            <span style={{ fontSize: 11, color: 'var(--ink-subtle)', fontFamily: 'var(--font-mono)' }}>
              H={activeArch.hDim} · {activeArch.mpSteps} MP steps
            </span>
          </div>
          <div className="size-preset-grid" role="group" aria-label="Model parameter size">
            {MODEL_PRESET_LIST.map((preset) => {
              const active = activePresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`size-preset-btn${active ? ' active' : ''}`}
                  onClick={() => onSelectModelSize(preset.id)}
                  title={`${preset.label} — ${preset.totalParams.toLocaleString()} parameters${preset.hasPretrained ? ' (bundled pretrained checkpoint available)' : ' (initializes random weights for browser training)'}`}
                >
                  <span className="size-preset-count">{preset.shortLabel}</span>
                  <span className="size-preset-name">
                    {preset.id === 'micro'
                      ? 'Micro'
                      : preset.id === 'standard'
                        ? 'Std ★'
                        : preset.id === 'large'
                          ? 'Large'
                          : 'XL'}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <p className="hint-text">
          <strong>PipsNet</strong> is a {activeArch.mpSteps}-step recurrent Graph Neural Network
          (H={activeArch.hDim}) running pure Float32 backpropagation + AdamW in a Web Worker.
          Switch sizes to train smaller or larger models from scratch, or click{' '}
          <strong>Pretrained</strong> for the bundled 15.4K checkpoint.
        </p>

        {/* Primary Training Controls */}
        <div className="btn-row">
          <button
            className={`btn ${isTraining ? 'btn-danger' : 'btn-accent'}`}
            style={{ flex: 1 }}
            onClick={onToggleTrain}
          >
            {isTraining ? <Pause size={15} /> : <Play size={15} />}
            {isTraining ? 'Pause Training' : 'Train in Browser'}
          </button>
          <button
            className="btn"
            onClick={onResetRandom}
            title={`Re-initialize all ${totalParams.toLocaleString()} weights randomly so you can watch training from scratch`}
          >
            <RotateCcw size={14} />
            Random Init
          </button>
          <button
            className="btn"
            onClick={onLoadPretrained}
            title="Restore bundled 15.4K 1,800-step pretrained checkpoint"
          >
            <Sparkles size={14} />
            Pretrained
          </button>
        </div>

        {/* Hyperparameters */}
        <div className="form-grid">
          <div className="field">
            <label htmlFor="lr-select">Learning Rate (AdamW)</label>
            <select
              id="lr-select"
              value={config.lr}
              onChange={(e) => onChangeConfig({ ...config, lr: Number(e.target.value) })}
            >
              <option value={0.005}>0.005 (Fast)</option>
              <option value={0.003}>0.003 (Balanced)</option>
              <option value={0.0015}>0.0015 (Fine-tune)</option>
              <option value={0.0005}>0.0005 (Polish)</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="batch-select">Batch Size</label>
            <select
              id="batch-select"
              value={config.batchSize}
              onChange={(e) =>
                onChangeConfig({ ...config, batchSize: Number(e.target.value) })
              }
            >
              <option value={8}>8 puzzles / step</option>
              <option value={12}>12 puzzles / step</option>
              <option value={16}>16 puzzles / step</option>
              <option value={24}>24 puzzles / step</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="diff-curriculum">Training Curriculum</label>
            <select
              id="diff-curriculum"
              value={config.difficulty}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  difficulty: e.target.value as WorkerTrainConfig['difficulty'],
                })
              }
            >
              <option value="mixed">Mixed (Easy → Hard)</option>
              <option value="easy">Easy (4–5 dominoes)</option>
              <option value="medium">Medium (6–7 dominoes)</option>
              <option value="hard">Hard (8–10 dominoes)</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="rule-curriculum">Boundary Rules</label>
            <select
              id="rule-curriculum"
              value={config.ruleMode}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  ruleMode: e.target.value as WorkerTrainConfig['ruleMode'],
                })
              }
            >
              <option value="mixed">Mixed (NYT + Sum-only)</option>
              <option value="full">Full NYT Pips (=, ≠, &lt;, &gt;, Sum)</option>
              <option value="sum-only">Sum Boundaries Only</option>
            </select>
          </div>
        </div>

        {/* Live Procedural Data Generator Preview */}
        <div className="proc-preview-box">
          <ProceduralPreview
            puzzle={samplePuzzle}
            placedCount={samplePlacedCount}
            showDominoes={previewLayer !== 'regions'}
            showRegions={previewLayer !== 'dominoes'}
          />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, minWidth: 0 }}>
            <div style={{ fontSize: 12, fontWeight: 700, display: 'flex', alignItems: 'center', gap: 6, whiteSpace: 'nowrap' }}>
              <Activity size={13} color="var(--accent)" />
              Procedural Training Generator
            </div>
            <p className="proc-desc-fixed">
              {isTraining
                ? `Streaming synthetic puzzles (${puzzlesSeen.toLocaleString()} trained this session) — tiling dominoes & drawing random boundaries.`
                : 'Generates a domino tiling, draws arbitrary boundaries, counts region pips, and trains PipsNet.'}
            </p>
            <div className="segmented" style={{ alignSelf: 'flex-start' }}>
              <button
                type="button"
                className={previewLayer === 'dominoes' ? 'active' : ''}
                onClick={() => setPreviewLayer('dominoes')}
              >
                1. Tiling
              </button>
              <button
                type="button"
                className={previewLayer === 'both' ? 'active' : ''}
                onClick={() => setPreviewLayer('both')}
              >
                2. +Bounds
              </button>
              <button
                type="button"
                className={previewLayer === 'regions' ? 'active' : ''}
                onClick={() => setPreviewLayer('regions')}
              >
                3. Puzzle
              </button>
            </div>
          </div>
        </div>

        {/* Live Training Charts */}
        <TrainingCharts history={history} />

        {/* Benchmark & Weights I/O */}
        <div className="bench-box">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 700, display: 'flex', alignItems: 'center', gap: 6 }}>
              <Gauge size={14} />
              Evaluate Current Weights
            </span>
            <button
              className="btn btn-sm"
              onClick={onRunBenchmark}
              disabled={benchmarking}
            >
              {benchmarking ? 'Running 20 puzzles...' : `Test 20 ${activeDifficulty} puzzles`}
            </button>
          </div>

          {benchmark && (
            <div className="bench-grid">
              <div className="bench-item">
                <span>Zero-Backtrack (Greedy)</span>
                <strong>{Math.round(benchmark.greedySolveRate * 100)}%</strong>
              </div>
              <div className="bench-item">
                <span>Solved (w/ Search)</span>
                <strong>{Math.round(benchmark.searchSolveRate * 100)}%</strong>
              </div>
              <div className="bench-item">
                <span>Avg Backtracks</span>
                <strong>{benchmark.avgBacktracks.toFixed(1)}</strong>
              </div>
              <div className="bench-item">
                <span>Top-1 Choice Rate</span>
                <strong>{(benchmark.top1ChoiceRate * 100).toFixed(1)}%</strong>
              </div>
              <div className="bench-item">
                <span>Avg Solve Time</span>
                <strong>{benchmark.avgMs.toFixed(1)} ms</strong>
              </div>
              <div className="bench-item">
                <span>Rule / Steps</span>
                <strong>
                  {benchmark.ruleMode === 'sum-only' ? 'Sum' : 'NYT'} · {benchmark.stepsTrained}
                </strong>
              </div>
            </div>
          )}
          {!benchmark && (
            <p className="hint-text" style={{ fontSize: 11.5 }}>
              Compare <strong>Random Init</strong> vs <strong>Trained</strong> weights on 20
              fresh unseen {activeDifficulty} ({activeRuleMode === 'sum-only' ? 'sum-only' : 'full NYT'}) puzzles.
            </p>
          )}
        </div>

        <div className="btn-row" style={{ justifyContent: 'space-between' }}>
          <button className="btn btn-sm" onClick={onExportWeights}>
            <Download size={13} />
            Export Weights (.json)
          </button>
          <button className="btn btn-sm" onClick={() => fileInputRef.current?.click()}>
            <Upload size={13} />
            Import Weights
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json,.json"
            style={{ display: 'none' }}
            onChange={handleFileChange}
          />
        </div>
        {importError && (
          <p className="hint-text" style={{ color: 'var(--danger)' }}>
            {importError}
          </p>
        )}
      </div>
    </div>
  );
};
