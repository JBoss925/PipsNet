import React, { useMemo, useState } from 'react';
import {
  PipsPuzzle,
  Placement,
  RegionStatus,
  formatConstraintLabel,
} from '../pips/types';
import { evaluateAllRegions } from '../pips/validator';
import { DominoTile, PipFace } from './DominoTile';

const REG_BG_VARS = [
  'var(--reg-0-bg)',
  'var(--reg-1-bg)',
  'var(--reg-2-bg)',
  'var(--reg-3-bg)',
  'var(--reg-4-bg)',
  'var(--reg-5-bg)',
];
const REG_BORDER_VARS = [
  'var(--reg-0-border)',
  'var(--reg-1-border)',
  'var(--reg-2-border)',
  'var(--reg-3-border)',
  'var(--reg-4-border)',
  'var(--reg-5-border)',
];
const REG_BADGE_VARS = [
  'var(--reg-0-badge)',
  'var(--reg-1-badge)',
  'var(--reg-2-badge)',
  'var(--reg-3-badge)',
  'var(--reg-4-badge)',
  'var(--reg-5-badge)',
];

export interface PipsBoardProps {
  puzzle: PipsPuzzle;
  placements: Placement[];
  backtrackingPlacement?: Placement | null;
  focusCellId?: number | null;
  focusVariant?: 'neural' | 'classical';
  pipProbs?: number[] | null;
  edgeProbs?: number[] | null;
  showNeuralVision: boolean;
  isSolved: boolean;
  interactive: boolean;
  selectedManualCellId: number | null;
  compact?: boolean;
  onCellClick?: (cellId: number) => void;
  onPlacedDominoClick?: (dominoId: number) => void;
}

export const PipsBoard: React.FC<PipsBoardProps> = ({
  puzzle,
  placements,
  backtrackingPlacement = null,
  focusCellId = null,
  focusVariant = 'neural',
  pipProbs = null,
  edgeProbs = null,
  showNeuralVision,
  isSolved,
  interactive,
  selectedManualCellId,
  compact = false,
  onCellClick,
  onPlacedDominoClick,
}) => {
  const [hoveredCellId, setHoveredCellId] = useState<number | null>(null);

  const cellSize = useMemo(() => {
    const maxDim = Math.max(puzzle.rows, puzzle.cols);
    if (compact) {
      if (maxDim <= 4) return 54;
      if (maxDim <= 5) return 48;
      if (maxDim <= 6) return 42;
      return 38;
    }
    if (maxDim <= 4) return 72;
    if (maxDim <= 5) return 66;
    if (maxDim <= 6) return 58;
    return 52;
  }, [puzzle.rows, puzzle.cols, compact]);

  const cellPips = useMemo(() => {
    const arr = new Int8Array(puzzle.cells.length).fill(-1);
    for (const pl of placements) {
      arr[pl.u] = pl.pipU;
      arr[pl.v] = pl.pipV;
    }
    return arr;
  }, [puzzle.cells.length, placements]);

  const regionStatuses: RegionStatus[] = useMemo(
    () => evaluateAllRegions(puzzle, cellPips),
    [puzzle, cellPips],
  );

  const width = puzzle.cols * cellSize;
  const height = puzzle.rows * cellSize;

  const getNeighborReg = (r: number, c: number): number | null => {
    if (r < 0 || r >= puzzle.rows || c < 0 || c >= puzzle.cols) return null;
    const cid = puzzle.cellGrid[r][c];
    if (cid < 0) return null;
    return puzzle.cells[cid].regionId;
  };

  const hoveredProbs = useMemo(() => {
    if (hoveredCellId === null || !pipProbs || !showNeuralVision) return null;
    if (cellPips[hoveredCellId] >= 0) return null;
    const base = hoveredCellId * 7;
    if (base + 6 >= pipProbs.length) return null;
    return pipProbs.slice(base, base + 7);
  }, [hoveredCellId, pipProbs, showNeuralVision, cellPips]);

  const focusClass =
    focusVariant === 'classical' ? 'focus-cell-classical' : 'focus-cell';

  return (
    <div
      className={`board-canvas-wrap${compact ? ' compact' : ''}${isSolved ? ' solved-glow' : ''}`}
    >
      {hoveredProbs && hoveredCellId !== null && (
        <div className="hover-dist-card">
          <div className="hover-dist-title">
            <span>Cell #{hoveredCellId + 1} Beliefs</span>
            <span>P(pip)</span>
          </div>
          <div className="dist-bars">
            {hoveredProbs.map((p, v) => (
              <div key={v} className="dist-col">
                <div
                  className="dist-bar"
                  style={{
                    height: `${Math.max(3, Math.round(p * 38))}px`,
                    opacity: 0.25 + p * 0.75,
                  }}
                />
                <span className="dist-lbl">{v}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div
        className="board-grid-container"
        style={{ width, height }}
        onMouseLeave={() => setHoveredCellId(null)}
      >
        {/* 1. Colored Region Cells */}
        {puzzle.cells.map((cell) => {
          const reg = cell.regionId >= 0 ? puzzle.regions[cell.regionId] : null;
          const bg = reg
            ? REG_BG_VARS[reg.colorIndex % REG_BG_VARS.length]
            : 'var(--reg-none-bg)';
          const borderCol = reg
            ? REG_BORDER_VARS[reg.colorIndex % REG_BORDER_VARS.length]
            : 'var(--reg-none-border)';

          const sameTop = getNeighborReg(cell.r - 1, cell.c) === cell.regionId;
          const sameBottom = getNeighborReg(cell.r + 1, cell.c) === cell.regionId;
          const sameLeft = getNeighborReg(cell.r, cell.c - 1) === cell.regionId;
          const sameRight = getNeighborReg(cell.r, cell.c + 1) === cell.regionId;

          const solid = `${compact ? 1.8 : 2.2}px solid ${borderCol}`;
          const dashed = `1px dashed color-mix(in srgb, ${borderCol} 52%, transparent)`;

          const corner = compact ? 7 : 9;
          const radTL = !sameTop && !sameLeft ? corner : 0;
          const radTR = !sameTop && !sameRight ? corner : 0;
          const radBR = !sameBottom && !sameRight ? corner : 0;
          const radBL = !sameBottom && !sameLeft ? corner : 0;

          const isEmpty = cellPips[cell.id] < 0;
          const isFocus = focusCellId === cell.id && isEmpty;
          const isSelectedManual = selectedManualCellId === cell.id && isEmpty;

          let bestPip = -1;
          let bestProb = 0;
          if (showNeuralVision && isEmpty && pipProbs && cell.id * 7 + 6 < pipProbs.length) {
            const base = cell.id * 7;
            for (let v = 0; v < 7; v++) {
              if (pipProbs[base + v] > bestProb) {
                bestProb = pipProbs[base + v];
                bestPip = v;
              }
            }
          }

          return (
            <div
              key={cell.id}
              className={[
                'board-cell',
                interactive && isEmpty ? 'clickable' : '',
                isFocus ? focusClass : '',
                isSelectedManual ? 'selected-manual' : '',
              ]
                .filter(Boolean)
                .join(' ')}
              style={{
                left: cell.c * cellSize,
                top: cell.r * cellSize,
                width: cellSize,
                height: cellSize,
                backgroundColor: bg,
                borderTop: sameTop ? dashed : solid,
                borderBottom: sameBottom ? dashed : solid,
                borderLeft: sameLeft ? dashed : solid,
                borderRight: sameRight ? dashed : solid,
                borderRadius: `${radTL}px ${radTR}px ${radBR}px ${radBL}px`,
              }}
              onClick={() => {
                if (interactive && isEmpty && onCellClick) {
                  onCellClick(cell.id);
                }
              }}
              onMouseEnter={() => setHoveredCellId(cell.id)}
            >
              {showNeuralVision && isEmpty && bestPip >= 0 && (
                <div className="neural-pip-ghost">
                  <PipFace
                    value={bestPip}
                    size={Math.round(cellSize * 0.44)}
                    color="#6a3fb5"
                    opacity={Math.min(0.88, 0.22 + bestProb * 0.76)}
                  />
                  {!compact && (
                    <span className="neural-conf-tag">{Math.round(bestProb * 100)}%</span>
                  )}
                </div>
              )}
            </div>
          );
        })}

        {/* 2. Neural Edge Pairing Field */}
        {showNeuralVision &&
          edgeProbs &&
          puzzle.edges.map((edge) => {
            if (cellPips[edge.u] >= 0 || cellPips[edge.v] >= 0) return null;
            const p = edgeProbs[edge.id] ?? 0;
            if (p < 0.28) return null;

            const cu = puzzle.cells[edge.u];
            const cv = puzzle.cells[edge.v];
            const isH = edge.orientation === 'h';
            const cx = ((cu.c + cv.c + 1) / 2) * cellSize;
            const cy = ((cu.r + cv.r + 1) / 2) * cellSize;
            const len = Math.round(cellSize * 0.36);
            const thick = Math.max(2.5, Math.round((compact ? 2 : 3) + p * (compact ? 3.5 : 5)));

            return (
              <div
                key={`edge-${edge.id}`}
                className="neural-edge-link"
                style={{
                  left: isH ? cx - len / 2 : cx - thick / 2,
                  top: isH ? cy - thick / 2 : cy - len / 2,
                  width: isH ? len : thick,
                  height: isH ? thick : len,
                  background: `rgba(106, 63, 181, ${Math.min(0.85, (p - 0.15) * 0.95).toFixed(2)})`,
                  boxShadow: p > 0.65 ? '0 0 8px rgba(106, 63, 181, 0.4)' : 'none',
                }}
              />
            );
          })}

        {/* 3. Placed Dominoes */}
        {placements.map((pl) => {
          const cu = puzzle.cells[pl.u];
          const cv = puzzle.cells[pl.v];
          const isH = cu.r === cv.r;
          const minR = Math.min(cu.r, cv.r);
          const minC = Math.min(cu.c, cv.c);
          const firstIsU = isH ? cu.c < cv.c : cu.r < cv.r;
          const pipA = firstIsU ? pl.pipU : pl.pipV;
          const pipB = firstIsU ? pl.pipV : pl.pipU;

          return (
            <div
              key={`pl-${pl.dominoId}-${pl.edgeId}-${pl.pipU}-${pl.pipV}`}
              className={`placed-domino-wrap${compact ? ' compact' : ''}${interactive ? ' removable' : ''}`}
              style={{
                left: minC * cellSize,
                top: minR * cellSize,
                width: (isH ? 2 : 1) * cellSize,
                height: (isH ? 1 : 2) * cellSize,
              }}
              onClick={() => {
                if (interactive && onPlacedDominoClick) {
                  onPlacedDominoClick(pl.dominoId);
                }
              }}
              title={interactive ? 'Click to return domino to tray' : undefined}
            >
              <DominoTile
                a={pipA}
                b={pipB}
                orientation={isH ? 'h' : 'v'}
                variant="board"
                pipSize={Math.round(cellSize * 0.56)}
              />
            </div>
          );
        })}

        {/* 4. Backtracking Ghost Domino */}
        {backtrackingPlacement &&
          (() => {
            const pl = backtrackingPlacement;
            const cu = puzzle.cells[pl.u];
            const cv = puzzle.cells[pl.v];
            const isH = cu.r === cv.r;
            const minR = Math.min(cu.r, cv.r);
            const minC = Math.min(cu.c, cv.c);
            const firstIsU = isH ? cu.c < cv.c : cu.r < cv.r;
            const pipA = firstIsU ? pl.pipU : pl.pipV;
            const pipB = firstIsU ? pl.pipV : pl.pipU;
            return (
              <div
                key={`bt-${pl.dominoId}-${pl.edgeId}-${pl.pipU}-${pl.pipV}`}
                className={`placed-domino-wrap backtracking${compact ? ' compact' : ''}`}
                style={{
                  left: minC * cellSize,
                  top: minR * cellSize,
                  width: (isH ? 2 : 1) * cellSize,
                  height: (isH ? 1 : 2) * cellSize,
                }}
              >
                <DominoTile
                  a={pipA}
                  b={pipB}
                  orientation={isH ? 'h' : 'v'}
                  variant="board"
                  backtracking
                  pipSize={Math.round(cellSize * 0.56)}
                />
              </div>
            );
          })()}

        {/* 5. Region Constraint Badges */}
        {puzzle.regions.map((reg) => {
          const label = formatConstraintLabel(reg.constraint);
          if (!label) return null;
          const bc = puzzle.cells[reg.badgeCellId];
          const status = regionStatuses[reg.id];
          const badgeBg = REG_BADGE_VARS[reg.colorIndex % REG_BADGE_VARS.length];
          return (
            <div
              key={`badge-${reg.id}`}
              className={`region-badge ${status}${compact ? ' compact' : ''}`}
              style={{
                left: (bc.c + 1) * cellSize - (compact ? 13 : 17),
                top: (bc.r + 1) * cellSize - (compact ? 11 : 14),
                right: 'auto',
                bottom: 'auto',
                backgroundColor: badgeBg,
              }}
              title={`Region constraint: ${label} (${status})`}
            >
              {label}
            </div>
          );
        })}
      </div>
    </div>
  );
};
