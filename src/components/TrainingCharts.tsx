import React from 'react';

export interface TrainPoint {
  step: number;
  loss: number;
  pipAcc: number;
  edgeAcc: number;
  moveTop1: number;
}

interface TrainingChartsProps {
  history: TrainPoint[];
}

function buildPath(
  points: Array<{ x: number; y: number }>,
  width: number,
  height: number,
  minY: number,
  maxY: number,
): string {
  if (points.length === 0) return '';
  if (points.length === 1) {
    const py = height - ((points[0].y - minY) / Math.max(1e-6, maxY - minY)) * height;
    return `M 0 ${py.toFixed(1)} L ${width} ${py.toFixed(1)}`;
  }
  const minX = points[0].x;
  const maxX = Math.max(minX + 1, points[points.length - 1].x);
  return points
    .map((pt, idx) => {
      const px = ((pt.x - minX) / (maxX - minX)) * width;
      const clampedY = Math.max(minY, Math.min(maxY, pt.y));
      const py = height - ((clampedY - minY) / Math.max(1e-6, maxY - minY)) * height;
      return `${idx === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`;
    })
    .join(' ');
}

export const TrainingCharts: React.FC<TrainingChartsProps> = ({ history }) => {
  const W = 320;
  const H = 84;

  const latest = history[history.length - 1];
  const maxLoss = Math.max(
    4.5,
    ...history.map((p) => p.loss),
  );

  const lossPath = buildPath(
    history.map((p) => ({ x: p.step, y: p.loss })),
    W,
    H,
    0,
    maxLoss,
  );

  const pipPath = buildPath(
    history.map((p) => ({ x: p.step, y: p.pipAcc * 100 })),
    W,
    H,
    0,
    100,
  );
  const edgePath = buildPath(
    history.map((p) => ({ x: p.step, y: p.edgeAcc * 100 })),
    W,
    H,
    0,
    100,
  );
  const movePath = buildPath(
    history.map((p) => ({ x: p.step, y: p.moveTop1 * 100 })),
    W,
    H,
    0,
    100,
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {/* Loss Chart */}
      <div className="chart-card">
        <div className="chart-head">
          <span>Training Loss (Cross-Entropy)</span>
          <span style={{ fontFamily: 'var(--font-mono)', color: '#c44b28' }}>
            {latest ? latest.loss.toFixed(3) : '—'}
          </span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 78, display: 'block' }}>
          {[0.25, 0.5, 0.75].map((f) => (
            <line
              key={f}
              x1={0}
              x2={W}
              y1={H * f}
              y2={H * f}
              stroke="#e5dfd5"
              strokeDasharray="3 3"
              strokeWidth={1}
            />
          ))}
          {history.length === 0 ? (
            <text
              x={W / 2}
              y={H / 2 + 4}
              textAnchor="middle"
              fontSize={11}
              fill="#928b81"
            >
              Press "Train in Browser" to plot live loss
            </text>
          ) : (
            <>
              <path
                d={`${lossPath} L ${W} ${H} L 0 ${H} Z`}
                fill="rgba(196, 75, 40, 0.12)"
              />
              <path d={lossPath} fill="none" stroke="#c44b28" strokeWidth={2.2} strokeLinejoin="round" />
            </>
          )}
        </svg>
      </div>

      {/* Accuracy Chart */}
      <div className="chart-card">
        <div className="chart-head">
          <span>Live Accuracy (%)</span>
          <div className="legend-inline">
            <span style={{ color: '#6c2066' }}>
              <i className="legend-dot" style={{ background: '#6c2066' }} />
              Move {latest ? `${Math.round(latest.moveTop1 * 100)}%` : '—'}
            </span>
            <span style={{ color: '#247d52' }}>
              <i className="legend-dot" style={{ background: '#247d52' }} />
              Edge {latest ? `${Math.round(latest.edgeAcc * 100)}%` : '—'}
            </span>
            <span style={{ color: '#2467b0' }}>
              <i className="legend-dot" style={{ background: '#2467b0' }} />
              Pip {latest ? `${Math.round(latest.pipAcc * 100)}%` : '—'}
            </span>
          </div>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 78, display: 'block' }}>
          {[0.25, 0.5, 0.75].map((f) => (
            <line
              key={f}
              x1={0}
              x2={W}
              y1={H * f}
              y2={H * f}
              stroke="#e5dfd5"
              strokeDasharray="3 3"
              strokeWidth={1}
            />
          ))}
          {history.length === 0 ? (
            <text
              x={W / 2}
              y={H / 2 + 4}
              textAnchor="middle"
              fontSize={11}
              fill="#928b81"
            >
              Live Pip, Edge Pairing & Move Top-1 accuracy
            </text>
          ) : (
            <>
              <path d={pipPath} fill="none" stroke="#2467b0" strokeWidth={1.8} strokeLinejoin="round" />
              <path d={edgePath} fill="none" stroke="#247d52" strokeWidth={1.9} strokeLinejoin="round" />
              <path d={movePath} fill="none" stroke="#6c2066" strokeWidth={2.2} strokeLinejoin="round" />
            </>
          )}
        </svg>
      </div>
    </div>
  );
};
