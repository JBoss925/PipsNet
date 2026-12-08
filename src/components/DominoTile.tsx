import React from 'react';

/** Standard die pip positions on a 0..100 SVG coordinate grid */
const PIP_COORDS: Record<number, Array<[number, number]>> = {
  0: [],
  1: [[50, 50]],
  2: [
    [27, 27],
    [73, 73],
  ],
  3: [
    [27, 27],
    [50, 50],
    [73, 73],
  ],
  4: [
    [27, 27],
    [73, 27],
    [27, 73],
    [73, 73],
  ],
  5: [
    [27, 27],
    [73, 27],
    [50, 50],
    [27, 73],
    [73, 73],
  ],
  6: [
    [27, 22],
    [73, 22],
    [27, 50],
    [73, 50],
    [27, 78],
    [73, 78],
  ],
};

export interface PipFaceProps {
  value: number;
  size?: number;
  color?: string;
  opacity?: number;
}

export const PipFace: React.FC<PipFaceProps> = ({
  value,
  size = 34,
  color = '#1b1a18',
  opacity = 1,
}) => {
  const dots = PIP_COORDS[value] ?? [];
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      style={{ display: 'block', opacity }}
      aria-label={`${value} pips`}
    >
      {dots.map(([cx, cy], idx) => (
        <circle key={idx} cx={cx} cy={cy} r={10.8} fill={color} />
      ))}
    </svg>
  );
};

export interface DominoTileProps {
  a: number;
  b: number;
  orientation?: 'h' | 'v';
  variant?: 'board' | 'tray';
  selected?: boolean;
  used?: boolean;
  backtracking?: boolean;
  isTop1?: boolean;
  pipSize?: number;
  onClick?: () => void;
  title?: string;
}

export const DominoTile: React.FC<DominoTileProps> = ({
  a,
  b,
  orientation = 'h',
  variant = 'board',
  selected = false,
  used = false,
  backtracking = false,
  isTop1 = false,
  pipSize,
  onClick,
  title,
}) => {
  const isHoriz = orientation === 'h';
  const resolvedPipSize = pipSize ?? (variant === 'tray' ? 28 : 42);
  const dotColor = backtracking ? '#b52b22' : '#1b1a18';

  const classes = [
    'domino-tile',
    isHoriz ? 'horizontal' : 'vertical',
    variant === 'tray' ? 'tray-tile' : '',
    selected ? 'selected' : '',
    used ? 'used' : '',
    backtracking ? 'backtracking-tile' : '',
    isTop1 ? 'top1-tile' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      className={classes}
      onClick={used ? undefined : onClick}
      role={onClick ? 'button' : undefined}
      tabIndex={onClick && !used ? 0 : undefined}
      title={title}
      onKeyDown={
        onClick && !used
          ? (e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onClick();
              }
            }
          : undefined
      }
    >
      <div className="domino-half">
        <PipFace value={a} size={resolvedPipSize} color={dotColor} />
      </div>
      <div className={isHoriz ? 'domino-divider-h' : 'domino-divider-v'} />
      <div className="domino-half">
        <PipFace value={b} size={resolvedPipSize} color={dotColor} />
      </div>
    </div>
  );
};
