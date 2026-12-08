<p align="center">
  <img src="assets/icon.svg" width="68" height="68" alt="PipsNet icon">
</p>

<h1 align="center">PipsNet</h1>

<p align="center">
  A lightweight <strong>15,408-parameter (~30 KB)</strong> Graph Neural Network solver, animated visualizer, and live in-browser trainer for the New York Times game <a href="https://www.nytimes.com/games/pips">Pips</a>.
</p>

<p align="center">
  <strong>Live Demo:</strong> <a href="https://pipsnet.jaggerbrulato.com">pipsnet.jaggerbrulato.com</a>
</p>

---

## Features

- **Ultra-Lightweight Neural Solver (`PipsNet`)**: Pure TypeScript + `Float32Array` 4-step recurrent GRU Constraint-Graph Neural Network (`15,408` params, `~30 KB` quantized int16 weights, zero ML runtime dependencies).
- **Simultaneous Side-by-Side Race**: Watch **PipsNet (Neural Vision)** race a **Classical Greedy** non-neural solver tick-by-tick on the exact same puzzle with live step counts, backtrack animations, and a winner badge.
- **Neural Vision Overlay**: Inspect live per-cell pip probability ghosts, hoverable 7-bar pip distributions `P(0..6)`, glowing edge-pairing predictions, and top-4 candidate move confidences at every step.
- **Random Puzzle Suite**: Run 25, 50, or 100 fresh puzzles matching your selected difficulty (`Easy`, `Medium`, `Hard`) and rule mode (`NYT Rules` or `Sum Only`), with live SVG charts for steps & backtracks per puzzle plus aggregate win rates and speedup statistics.
- **Live In-Browser Training Lab**: Reset weights to random initialization and train **PipsNet** live in a Web Worker using exact analytical backpropagation + AdamW on procedurally generated puzzles (random domino tilings + arbitrary colored boundaries + computed pip constraints). Export or import trained weights as JSON.

## Benchmark (30 Unseen Puzzles per Difficulty)

Comparing the bundled 1,800-step pretrained **PipsNet** checkpoint against the **Classical Greedy** baseline:

| Difficulty | Classical Greedy (0 BT) | PipsNet Greedy (0 BT) | Classical Avg BT | PipsNet Avg BT | Classical Avg Steps | PipsNet Avg Steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Easy (4–5 dominoes) | 43% | **57%** | 5.27 | **2.93** | 9.9 | **7.5** |
| Medium (6–7 dominoes) | 30% | **60%** | 51.80 | **5.87** | 58.3 | **12.4** |
| Hard (8–10 dominoes) | 3% | **50%** | 128.13 | **7.73** | 136.9 | **16.6** |

## Architecture (`src/nn/pipsNet.ts`)

1. **Procedural Self-Supervised Data (`src/pips/generator.ts`)**: Generates connected polyominoes tiled by `N` unique double-6 dominoes, partitions cells into contiguous colored regions crossing domino boundaries, and computes exact region constraints (`Sum`, `=`, `≠`, `<`, `>`, or unconstrained).
2. **Recurrent Constraint-Graph GNN**:
   - Encodes raw cell state + exact 28-domino remaining pool vector into `H = 32` node embeddings.
   - Runs `T = 4` weight-tied GRU message-passing steps across orthogonal board neighbors (split by same-region vs. cross-region boundary), region siblings (scaled sum-pooling), and global context.
   - Predicts per-cell pip logits (`0..6`) and per-edge pairing logits, trained jointly with cell cross-entropy, edge BCE/softmax, and multi-positive candidate-move ranking loss.
   - Analytical backprop verified via finite-difference gradient check (`npm test`).

## Development

```bash
npm install
npm run dev
```

### Scripts

- `npm run dev` — Start the Vite development server
- `npm run build` — Type-check (`tsc -b`) and build production bundle to `dist/`
- `npm test` — Run puzzle validation, finite-difference gradient check, serialization test, and solver checks
- `npm run train` — Retrain `PipsNet` in Node and regenerate `src/nn/pretrainedWeights.ts`
- `npx tsx scripts/bench.ts` — Run head-to-head benchmark across Easy, Medium, and Hard puzzles

## Deployment (Netlify)

Configured via [`netlify.toml`](netlify.toml):
- **Base directory**: *(leave blank / repo root)*
- **Build command**: `npm run build`
- **Publish directory**: `dist`
