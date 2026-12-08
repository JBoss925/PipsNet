import React from 'react';
import { PipsPuzzle, formatConstraintLabel } from '../pips/types';

const REG_BG = ['#ebe3fa', '#fde4da', '#daf2e5', '#dcecfb', '#fcf0cc', '#fadfe9'];
const REG_BORDER = ['#8d6de0', '#e07855', '#4aa879', '#4d91d9', '#d4a12a', '#d4658d'];
const REG_BADGE = ['#6845c4', '#c44b28', '#247d52', '#2467b0', '#9f730b', '#b03a66'];

const VIEWPORT = 128;
const PAD = 10;

interface ProceduralPreviewProps {
  puzzle: PipsPuzzle;
  placedCount?: number;
  showDominoes?: boolean;
  showRegions?: boolean;
}

/**
 * Fixed-dimension (128x128) SVG rendering of a procedurally generated solved domino
 * arrangement with arbitrary drawn region boundaries and counted pip labels.
 * Centered symmetrically inside a fixed viewport so the layout NEVER jitters.
 */
export const ProceduralPreview: React.FC<ProceduralPreviewProps> = ({
  puzzle,
  showDominoes = true,
  showRegions = true,
}) => {
  const maxDim = Math.max(puzzle.rows, puzzle.cols, 4);
  const inner = VIEWPORT - PAD * 2;
  const cellPx = Math.floor(inner / maxDim);
  const boardW = puzzle.cols * cellPx;
  const boardH = puzzle.rows * cellPx;
  const offsetX = Math.floor((VIEWPORT - boardW) / 2);
  const offsetY = Math.floor((VIEWPORT - boardH) / 2);

  return (
    <svg
      width={VIEWPORT}
      height={VIEWPORT}
      viewBox={`0 0 ${VIEWPORT} ${VIEWPORT}`}
      style={{
        display: 'block',
        flexShrink: 0,
        background: '#ffffff',
        borderRadius: 10,
        border: '1px solid var(--border)',
      }}
    >
      {/* Colored region cells */}
      {puzzle.cells.map((cell) => {
        const x = offsetX + cell.c * cellPx;
        const y = offsetY + cell.r * cellPx;
        const reg = cell.regionId >= 0 ? puzzle.regions[cell.regionId] : null;
        const fill =
          showRegions && reg ? REG_BG[reg.colorIndex % REG_BG.length] : '#ece8e0';
        const stroke =
          showRegions && reg ? REG_BORDER[reg.colorIndex % REG_BORDER.length] : '#c5beb2';

        return (
          <rect
            key={cell.id}
            x={x + 0.5}
            y={y + 0.5}
            width={cellPx - 1}
            height={cellPx - 1}
            rx={3}
            fill={fill}
            stroke={stroke}
            strokeWidth={showRegions ? 1.2 : 0.8}
          />
        );
      })}

      {/* Solved domino tiles overlaid */}
      {showDominoes &&
        puzzle.solution?.map((pl) => {
          const cu = puzzle.cells[pl.u];
          const cv = puzzle.cells[pl.v];
          const x = offsetX + Math.min(cu.c, cv.c) * cellPx + 2;
          const y = offsetY + Math.min(cu.r, cv.r) * cellPx + 2;
          const isH = cu.r === cv.r;
          const w = (isH ? 2 : 1) * cellPx - 4;
          const h = (isH ? 1 : 2) * cellPx - 4;
          return (
            <g key={pl.dominoId}>
              <rect
                x={x}
                y={y}
                width={w}
                height={h}
                rx={3.5}
                fill="rgba(255,254,251,0.88)"
                stroke="#2c2a27"
                strokeWidth={1}
              />
              <text
                x={offsetX + cu.c * cellPx + cellPx / 2}
                y={offsetY + cu.r * cellPx + cellPx / 2 + 3.2}
                textAnchor="middle"
                fontSize={Math.max(7.5, cellPx * 0.44)}
                fontWeight={800}
                fill="#1a1917"
                fontFamily="monospace"
              >
                {pl.pipU}
              </text>
              <text
                x={offsetX + cv.c * cellPx + cellPx / 2}
                y={offsetY + cv.r * cellPx + cellPx / 2 + 3.2}
                textAnchor="middle"
                fontSize={Math.max(7.5, cellPx * 0.44)}
                fontWeight={800}
                fill="#1a1917"
                fontFamily="monospace"
              >
                {pl.pipV}
              </text>
            </g>
          );
        })}

      {/* Region constraint badges */}
      {showRegions &&
        puzzle.regions.map((reg) => {
          const bc = puzzle.cells[reg.badgeCellId];
          const bx = offsetX + (bc.c + 1) * cellPx - 2;
          const by = offsetY + (bc.r + 1) * cellPx - 2;
          const label = formatConstraintLabel(reg.constraint);
          const badgeColor = REG_BADGE[reg.colorIndex % REG_BADGE.length];
          const badgeW = label.length > 2 ? 18 : 13;
          return (
            <g key={reg.id}>
              <rect
                x={bx - badgeW + 3}
                y={by - 9}
                width={badgeW}
                height={10.5}
                rx={3}
                fill={badgeColor}
                stroke="#fff"
                strokeWidth={0.85}
              />
              <text
                x={bx - badgeW + 3 + badgeW / 2}
                y={by - 1.3}
                textAnchor="middle"
                fontSize={7}
                fontWeight={800}
                fill="#fff"
                fontFamily="sans-serif"
              >
                {label}
              </text>
            </g>
          );
        })}
    </svg>
  );
};
