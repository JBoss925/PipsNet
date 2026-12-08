import React, { useMemo, useState } from 'react';
import { BarChart3, Play, Square, Trophy } from 'lucide-react';
import { Difficulty, RuleMode } from '../pips/types';
import { SuitePuzzlePoint } from '../nn/trainWorker';

export interface PuzzleSuiteProps {
  difficulty: Difficulty;
  ruleMode: RuleMode;
  running: boolean;
  totalTarget: number;
  points: SuitePuzzlePoint[];
  suiteMeta: { difficulty: Difficulty; ruleMode: RuleMode; stepsTrained: number } | null;
  onStart: (count: number) => void;
  onStop: () => void;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function mapY(val: number, maxVal: number, height: number, padTop: number, padBottom: number, logScale: boolean): number {
  const usable = height - padTop - padBottom;
  const norm = logScale
    ? Math.log1p(Math.max(0, val)) / Math.max(1e-6, Math.log1p(Math.max(1, maxVal)))
    : Math.max(0, val) / Math.max(1e-6, maxVal);
  return padTop + usable * (1 - Math.min(1, norm));
}

function buildLinePath(
  values: number[],
  totalSlots: number,
  width: number,
  height: number,
  padLeft: number,
  padRight: number,
  padTop: number,
  padBottom: number,
  maxVal: number,
  logScale: boolean,
): string {
  if (values.length === 0) return '';
  const usableW = width - padLeft - padRight;
  const denom = Math.max(1, totalSlots - 1);
  return values
    .map((v, i) => {
      const x = padLeft + (values.length === 1 ? usableW / 2 : (i / denom) * usableW);
      const y = mapY(v, maxVal, height, padTop, padBottom, logScale);
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
}

export const PuzzleSuite: React.FC<PuzzleSuiteProps> = ({
  difficulty,
  ruleMode,
  running,
  totalTarget,
  points,
  suiteMeta,
  onStart,
  onStop,
}) => {
  const [suiteCount, setSuiteCount] = useState<number>(50);
  const [logScale, setLogScale] = useState<boolean>(false);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const stats = useMemo(() => {
    const n = points.length;
    if (n === 0) return null;

    let nSteps = 0;
    let cSteps = 0;
    let nBt = 0;
    let cBt = 0;
    let nWrong = 0;
    let cWrong = 0;
    let nZero = 0;
    let cZero = 0;
    let nSolved = 0;
    let cSolved = 0;
    let nWins = 0;
    let cWins = 0;
    let ties = 0;
    let nMaxSteps = 0;
    let cMaxSteps = 0;

    const nStepArr: number[] = [];
    const cStepArr: number[] = [];

    for (const p of points) {
      nSteps += p.neuralSteps;
      cSteps += p.classicalSteps;
      nBt += p.neuralBacktracks;
      cBt += p.classicalBacktracks;
      nWrong += p.neuralWrongMoves;
      cWrong += p.classicalWrongMoves;
      if (p.neuralZeroBt) nZero++;
      if (p.classicalZeroBt) cZero++;
      if (p.neuralSolved) nSolved++;
      if (p.classicalSolved) cSolved++;
      if (p.winner === 'neural') nWins++;
      else if (p.winner === 'classical') cWins++;
      else ties++;
      if (p.neuralSteps > nMaxSteps) nMaxSteps = p.neuralSteps;
      if (p.classicalSteps > cMaxSteps) cMaxSteps = p.classicalSteps;
      nStepArr.push(p.neuralSteps);
      cStepArr.push(p.classicalSteps);
    }

    const avgNSteps = nSteps / n;
    const avgCSteps = cSteps / n;
    const avgNBt = nBt / n;
    const avgCBt = cBt / n;

    return {
      n,
      avgNSteps,
      avgCSteps,
      medNSteps: median(nStepArr),
      medCSteps: median(cStepArr),
      nMaxSteps,
      cMaxSteps,
      avgNBt,
      avgCBt,
      totalNWrong: nWrong,
      totalCWrong: cWrong,
      nZeroRate: nZero / n,
      cZeroRate: cZero / n,
      nSolveRate: nSolved / n,
      cSolveRate: cSolved / n,
      nWins,
      cWins,
      ties,
      stepRatio: avgCSteps / Math.max(0.1, avgNSteps),
      btRatio: avgCBt / Math.max(0.1, avgNBt),
    };
  }, [points]);

  const W = 560;
  const H = 132;
  const padLeft = 36;
  const padRight = 10;
  const padTop = 10;
  const padBottom = 18;
  const slotCount = Math.max(points.length, totalTarget || suiteCount);

  const maxSteps = useMemo(() => {
    let m = 20;
    for (const p of points) {
      if (p.neuralSteps > m) m = p.neuralSteps;
      if (p.classicalSteps > m) m = p.classicalSteps;
    }
    return Math.ceil(m * 1.08);
  }, [points]);

  const maxBt = useMemo(() => {
    let m = 10;
    for (const p of points) {
      if (p.neuralBacktracks > m) m = p.neuralBacktracks;
      if (p.classicalBacktracks > m) m = p.classicalBacktracks;
    }
    return Math.ceil(m * 1.08);
  }, [points]);

  const classicalStepsPath = useMemo(
    () =>
      buildLinePath(
        points.map((p) => p.classicalSteps),
        slotCount,
        W,
        H,
        padLeft,
        padRight,
        padTop,
        padBottom,
        maxSteps,
        logScale,
      ),
    [points, slotCount, maxSteps, logScale],
  );

  const neuralStepsPath = useMemo(
    () =>
      buildLinePath(
        points.map((p) => p.neuralSteps),
        slotCount,
        W,
        H,
        padLeft,
        padRight,
        padTop,
        padBottom,
        maxSteps,
        logScale,
      ),
    [points, slotCount, maxSteps, logScale],
  );

  const hoveredPoint =
    hoveredIdx !== null && hoveredIdx >= 0 && hoveredIdx < points.length
      ? points[hoveredIdx]
      : null;

  const progressPct =
    totalTarget > 0 ? Math.min(100, Math.round((points.length / totalTarget) * 100)) : 0;

  const activeDiffLabel = difficulty.charAt(0).toUpperCase() + difficulty.slice(1);
  const activeRuleLabel = ruleMode === 'sum-only' ? 'Sum Only' : 'NYT Rules';

  const handleChartMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const usableW = W - padLeft - padRight;
    const frac = Math.max(0, Math.min(1, (relX - padLeft) / usableW));
    const idx = Math.round(frac * Math.max(1, slotCount - 1));
    if (idx >= 0 && idx < points.length) {
      setHoveredIdx(idx);
    } else {
      setHoveredIdx(null);
    }
  };

  return (
    <section className="card suite-card">
      <div className="card-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <h2 className="card-title">
            <BarChart3 size={16} color="var(--accent)" />
            Random Puzzle Suite (PipsNet vs. Classical)
          </h2>
          <span className="pill">
            {activeDiffLabel} · {activeRuleLabel}
          </span>
        </div>

        <div className="suite-controls">
          <div className="segmented" role="group" aria-label="Puzzle suite size">
            {[25, 50, 100].map((cnt) => (
              <button
                key={cnt}
                type="button"
                className={suiteCount === cnt ? 'active' : ''}
                disabled={running}
                onClick={() => setSuiteCount(cnt)}
              >
                {cnt}
              </button>
            ))}
          </div>

          <button
            className={`btn btn-suite-run ${running ? 'btn-danger' : 'btn-accent'}`}
            onClick={() => (running ? onStop() : onStart(suiteCount))}
          >
            {running ? <Square size={13} /> : <Play size={13} />}
            {running ? `Stop (${points.length}/${totalTarget})` : `Run ${suiteCount} Puzzles`}
          </button>
        </div>
      </div>

      {/* Smooth fixed-height progress bar */}
      <div className="suite-progress-track">
        <div
          className="suite-progress-fill"
          style={{
            width: `${running ? progressPct : points.length > 0 ? 100 : 0}%`,
            opacity: points.length > 0 || running ? 1 : 0,
          }}
        />
      </div>

      <div className="card-body suite-body">
        {/* Hover Readout Strip (fixed height so zero jitter) */}
        <div className="suite-readout-bar">
          {hoveredPoint ? (
            <>
              <span style={{ fontWeight: 700, color: 'var(--ink)' }}>
                Puzzle #{hoveredPoint.index} ({hoveredPoint.dominoes} dominoes):
              </span>
              <span style={{ color: 'var(--accent)', fontWeight: 700 }}>
                PipsNet {hoveredPoint.neuralSteps} steps ({hoveredPoint.neuralBacktracks} BT)
              </span>
              <span>vs</span>
              <span style={{ color: 'var(--warn)', fontWeight: 700 }}>
                Classical {hoveredPoint.classicalSteps} steps ({hoveredPoint.classicalBacktracks} BT)
              </span>
            </>
          ) : stats ? (
            <>
              <span>
                Tested <strong>{stats.n}</strong> fresh{' '}
                <strong>
                  {suiteMeta ? `${suiteMeta.difficulty} · ${suiteMeta.ruleMode === 'sum-only' ? 'Sum Only' : 'NYT Rules'}` : `${difficulty} · ${activeRuleLabel}`}
                </strong>{' '}
                puzzles (weights: {suiteMeta?.stepsTrained.toLocaleString() ?? 0} steps). Hover any point on the charts to inspect individual puzzles.
              </span>
            </>
          ) : (
            <span>
              Run a batch of fresh random <strong>{activeDiffLabel}</strong> ({activeRuleLabel}) puzzles to compare <strong>PipsNet</strong> against <strong>Classical Greedy</strong> across steps, backtracks, and wrong moves.
            </span>
          )}
        </div>

        {/* Dual Charts Grid */}
        <div className="suite-charts-grid">
          {/* Chart 1: Search Steps per Puzzle */}
          <div className="chart-card">
            <div className="chart-head">
              <span>Search Steps per Puzzle</span>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <div className="legend-inline">
                  <span style={{ color: '#a81f66' }}>
                    <i className="legend-dot" style={{ background: '#a81f66' }} />
                    PipsNet
                  </span>
                  <span style={{ color: '#d48216' }}>
                    <i className="legend-dot" style={{ background: '#d48216' }} />
                    Classical
                  </span>
                </div>
                <button
                  type="button"
                  className={`mini-toggle${logScale ? ' on' : ''}`}
                  onClick={() => setLogScale((v) => !v)}
                  title="Toggle logarithmic Y-axis"
                >
                  Log
                </button>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="suite-svg"
              onMouseMove={handleChartMouseMove}
              onMouseLeave={() => setHoveredIdx(null)}
            >
              {[0, 0.33, 0.66, 1].map((f) => {
                const y = padTop + (H - padTop - padBottom) * f;
                const val = logScale
                  ? Math.round(Math.expm1((1 - f) * Math.log1p(maxSteps)))
                  : Math.round((1 - f) * maxSteps);
                return (
                  <g key={f}>
                    <line
                      x1={padLeft}
                      x2={W - padRight}
                      y1={y}
                      y2={y}
                      stroke="#e5dfd5"
                      strokeDasharray={f === 1 ? undefined : '3 3'}
                      strokeWidth={1}
                    />
                    <text
                      x={padLeft - 5}
                      y={y + 3.5}
                      textAnchor="end"
                      fontSize={9}
                      fill="#8c857b"
                      fontFamily="monospace"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {points.length === 0 ? (
                <text
                  x={(W + padLeft) / 2}
                  y={H / 2 + 2}
                  textAnchor="middle"
                  fontSize={11.5}
                  fill="#928b81"
                >
                  Click "Run {suiteCount} Puzzles" to plot live step variation
                </text>
              ) : (
                <>
                  {/* Classical series */}
                  <path
                    d={classicalStepsPath}
                    fill="none"
                    stroke="#d48216"
                    strokeWidth={2}
                    strokeLinejoin="round"
                    opacity={0.92}
                  />
                  {/* PipsNet series */}
                  <path
                    d={neuralStepsPath}
                    fill="none"
                    stroke="#a81f66"
                    strokeWidth={2.3}
                    strokeLinejoin="round"
                  />

                  {/* Hover crosshair */}
                  {hoveredIdx !== null && hoveredPoint && (() => {
                    const usableW = W - padLeft - padRight;
                    const x =
                      padLeft +
                      (points.length === 1
                        ? usableW / 2
                        : (hoveredIdx / Math.max(1, slotCount - 1)) * usableW);
                    const yN = mapY(
                      hoveredPoint.neuralSteps,
                      maxSteps,
                      H,
                      padTop,
                      padBottom,
                      logScale,
                    );
                    const yC = mapY(
                      hoveredPoint.classicalSteps,
                      maxSteps,
                      H,
                      padTop,
                      padBottom,
                      logScale,
                    );
                    return (
                      <g>
                        <line
                          x1={x}
                          x2={x}
                          y1={padTop}
                          y2={H - padBottom}
                          stroke="#1a1917"
                          strokeOpacity={0.25}
                          strokeWidth={1}
                        />
                        <circle cx={x} cy={yC} r={3.5} fill="#d48216" stroke="#fff" strokeWidth={1.2} />
                        <circle cx={x} cy={yN} r={4} fill="#a81f66" stroke="#fff" strokeWidth={1.2} />
                      </g>
                    );
                  })()}
                </>
              )}
            </svg>
          </div>

          {/* Chart 2: Backtracks (Wrong Moves) per Puzzle */}
          <div className="chart-card">
            <div className="chart-head">
              <span>Backtracks / Wrong Moves per Puzzle</span>
              <div className="legend-inline">
                <span style={{ color: '#a81f66' }}>
                  <i className="legend-dot" style={{ background: '#a81f66' }} />
                  PipsNet
                </span>
                <span style={{ color: '#d1453b' }}>
                  <i className="legend-dot" style={{ background: '#d1453b' }} />
                  Classical
                </span>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="suite-svg"
              onMouseMove={handleChartMouseMove}
              onMouseLeave={() => setHoveredIdx(null)}
            >
              {[0, 0.33, 0.66, 1].map((f) => {
                const y = padTop + (H - padTop - padBottom) * f;
                const val = logScale
                  ? Math.round(Math.expm1((1 - f) * Math.log1p(maxBt)))
                  : Math.round((1 - f) * maxBt);
                return (
                  <g key={f}>
                    <line
                      x1={padLeft}
                      x2={W - padRight}
                      y1={y}
                      y2={y}
                      stroke="#e5dfd5"
                      strokeDasharray={f === 1 ? undefined : '3 3'}
                      strokeWidth={1}
                    />
                    <text
                      x={padLeft - 5}
                      y={y + 3.5}
                      textAnchor="end"
                      fontSize={9}
                      fill="#8c857b"
                      fontFamily="monospace"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {points.length === 0 ? (
                <text
                  x={(W + padLeft) / 2}
                  y={H / 2 + 2}
                  textAnchor="middle"
                  fontSize={11.5}
                  fill="#928b81"
                >
                  Paired backtrack bars per puzzle appear here
                </text>
              ) : (
                points.map((p, i) => {
                  const usableW = W - padLeft - padRight;
                  const slotW = usableW / Math.max(1, slotCount);
                  const barW = Math.max(1.5, Math.min(8, slotW * 0.42));
                  const cx = padLeft + (i + 0.5) * slotW;
                  const baseY = H - padBottom;
                  const yC = mapY(p.classicalBacktracks, maxBt, H, padTop, padBottom, logScale);
                  const yN = mapY(p.neuralBacktracks, maxBt, H, padTop, padBottom, logScale);
                  const isHov = hoveredIdx === i;
                  return (
                    <g key={p.index} opacity={hoveredIdx === null || isHov ? 1 : 0.45}>
                      <rect
                        x={cx - barW}
                        y={yC}
                        width={barW}
                        height={Math.max(1, baseY - yC)}
                        fill="#d1453b"
                        rx={1}
                      />
                      <rect
                        x={cx}
                        y={yN}
                        width={barW}
                        height={Math.max(p.neuralBacktracks > 0 ? 1.5 : 0.5, baseY - yN)}
                        fill="#a81f66"
                        rx={1}
                      />
                    </g>
                  );
                })
              )}
            </svg>
          </div>
        </div>

        {/* Head-to-Head Win Bar + Aggregate Comparison Stats */}
        {stats && (
          <>
            <div className="suite-win-bar-wrap">
              <div className="suite-win-bar-labels">
                <span style={{ color: 'var(--accent)', fontWeight: 700, display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Trophy size={13} />
                  PipsNet Wins: {stats.nWins} ({Math.round((stats.nWins / stats.n) * 100)}%)
                </span>
                <span style={{ color: 'var(--ink-muted)' }}>
                  Ties: {stats.ties} ({Math.round((stats.ties / stats.n) * 100)}%)
                </span>
                <span style={{ color: 'var(--warn)', fontWeight: 700 }}>
                  Classical Wins: {stats.cWins} ({Math.round((stats.cWins / stats.n) * 100)}%)
                </span>
              </div>
              <div className="suite-win-track">
                <div
                  style={{
                    width: `${(stats.nWins / stats.n) * 100}%`,
                    background: 'var(--accent)',
                  }}
                />
                <div
                  style={{
                    width: `${(stats.ties / stats.n) * 100}%`,
                    background: '#cbc4b8',
                  }}
                />
                <div
                  style={{
                    width: `${(stats.cWins / stats.n) * 100}%`,
                    background: '#d48216',
                  }}
                />
              </div>
            </div>

            <div className="suite-agg-grid">
              <div className="suite-agg-card">
                <div className="stat-label">Avg Steps / Puzzle</div>
                <div className="suite-agg-pair">
                  <span className="val-neural">{stats.avgNSteps.toFixed(1)}</span>
                  <span className="val-vs">vs</span>
                  <span className="val-classical">{stats.avgCSteps.toFixed(1)}</span>
                </div>
                <div className="suite-agg-sub">
                  PipsNet uses <strong>{stats.stepRatio.toFixed(1)}× fewer</strong> steps
                </div>
              </div>

              <div className="suite-agg-card">
                <div className="stat-label">Avg Backtracks</div>
                <div className="suite-agg-pair">
                  <span className="val-neural">{stats.avgNBt.toFixed(1)}</span>
                  <span className="val-vs">vs</span>
                  <span className="val-classical">{stats.avgCBt.toFixed(1)}</span>
                </div>
                <div className="suite-agg-sub">
                  PipsNet makes <strong>{stats.btRatio.toFixed(1)}× fewer</strong> backtracks
                </div>
              </div>

              <div className="suite-agg-card">
                <div className="stat-label">Total Wrong Moves</div>
                <div className="suite-agg-pair">
                  <span className="val-neural">{stats.totalNWrong.toLocaleString()}</span>
                  <span className="val-vs">vs</span>
                  <span className="val-classical">{stats.totalCWrong.toLocaleString()}</span>
                </div>
                <div className="suite-agg-sub">
                  Across all {stats.n} puzzles in suite
                </div>
              </div>

              <div className="suite-agg-card">
                <div className="stat-label">Zero-Backtrack (Greedy)</div>
                <div className="suite-agg-pair">
                  <span className="val-neural">{Math.round(stats.nZeroRate * 100)}%</span>
                  <span className="val-vs">vs</span>
                  <span className="val-classical">{Math.round(stats.cZeroRate * 100)}%</span>
                </div>
                <div className="suite-agg-sub">
                  Solved on first pass with 0 mistakes
                </div>
              </div>

              <div className="suite-agg-card">
                <div className="stat-label">Median / Max Steps</div>
                <div className="suite-agg-pair">
                  <span className="val-neural">
                    {stats.medNSteps.toFixed(0)}/{stats.nMaxSteps}
                  </span>
                  <span className="val-vs">vs</span>
                  <span className="val-classical">
                    {stats.medCSteps.toFixed(0)}/{stats.cMaxSteps}
                  </span>
                </div>
                <div className="suite-agg-sub">
                  Lower tail variance &amp; worst case
                </div>
              </div>

              <div className="suite-agg-card">
                <div className="stat-label">Solved (&le;800 Steps)</div>
                <div className="suite-agg-pair">
                  <span className="val-neural">{Math.round(stats.nSolveRate * 100)}%</span>
                  <span className="val-vs">vs</span>
                  <span className="val-classical">{Math.round(stats.cSolveRate * 100)}%</span>
                </div>
                <div className="suite-agg-sub">
                  Within 800-node search budget
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
};
