import React from 'react';
import { PipsPuzzle, formatConstraintLabel } from '../pips/types';

const REG_BG = ['#ebe3fa', '#fde4da', '#daf2e5', '#dcecfb', '#fcf0cc', '#fadfe9'];
const REG_BORDER = ['#8d6de0', '#e07855', '#4aa879', '#4d91d9', '#d4a12a', '#d4658d'];
const REG_BADGE = ['#6845c4', '#c44b28', '#247d52', '#2467b0', '#9f730b', '#b03a66'];

interface ProceduralPreviewProps {
  puzzle: PipsPuzzle;
  placedCount?: number;
  showDominoes?: boolean;
  showRegions?: boolean;
}

/**
 * Compact SVG rendering of a procedurally generated solved domino arrangement
 * with arbitrary drawn region boundaries and counted pip labels.
 */
export const ProceduralPreview: React.FC<ProceduralPreviewProps> = ({
  puzzle,
  showDominoes = true,
  showRegions = true,
}) => {
  const maxDim = Math.max(puzzle.rows, puzzle.cols, 4);
  const cellPx = Math.floor(116 / maxDim);
  const pad = 10;
  const width = puzzle.cols * cellPx + pad * 2;
  const height = puzzle.rows * cellPx + pad * 2;

  const cellPips = new Int8Array(puzzle.cells.length).fill(-1);
  if (puzzle.solution) {
    for (const pl of puzzle.solution) {
      cellPips[pl.u] = pl.pipU;
      cellPips[pl.v] = pl.pipV;
    }
  }

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      style={{
        display: 'block',
        background: '#ffffff',
        borderRadius: 10,
        border: '1px solid var(--border)',
      }}
    >
      {/* Colored region cells */}
      {puzzle.cells.map((cell) => {
        const x = pad + cell.c * cellPx;
        const y = pad + cell.r * cellPx;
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
          const x = pad + Math.min(cu.c, cv.c) * cellPx + 2;
          const y = pad + Math.min(cu.r, cv.r) * cellPx + 2;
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
                x={pad + cu.c * cellPx + cellPx / 2}
                y={pad + cu.r * cellPx + cellPx / 2 + 3.5}
                textAnchor="middle"
                fontSize={Math.max(8, cellPx * 0.44)}
                fontWeight={800}
                fill="#1a1917"
                fontFamily="monospace"
              >
                {pl.pipU}
              </text>
              <text
                x={pad + cv.c * cellPx + cellPx / 2}
                y={pad + cv.r * cellPx + cellPx / 2 + 3.5}
                textAnchor="middle"
                fontSize={Math.max(8, cellPx * 0.44)}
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
          const bx = pad + (bc.c + 1) * cellPx - 2;
          const by = pad + (bc.r + 1) * cellPx - 2;
          const label = formatConstraintLabel(reg.constraint);
          const badgeColor = REG_BADGE[reg.colorIndex % REG_BADGE.length];
          return (
            <g key={reg.id}>
              <rect
                x={bx - 10}
                y={by - 9}
                width={label.length > 2 ? 19 : 14}
                height={11}
                rx={3}
                fill={badgeColor}
                stroke="#fff"
                strokeWidth={0.9}
              />
              <text
                x={bx - 10 + (label.length > 2 ? 9.5 : 7)}
                y={by - 1}
                textAnchor="middle"
                fontSize={7.2}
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
