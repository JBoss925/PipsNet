<img src="assets/icon.svg" width="64" height="64" alt="">

# PipsAI — Lightweight Neural Network Solver & Browser Trainer

An interactive browser demo featuring **PipsNet**, a tiny **15,408-parameter (~30 KB int16)** recurrent Graph Neural Network built from scratch in pure TypeScript that solves — and trains live in the browser on — puzzles for the New York Times game [Pips](https://www.nytimes.com/games/pips).

## Quick Start

```bash
npm install
npm run dev
```

Other scripts:
- `npm run build` — Type-check and build the production bundle (`dist/`)
- `npm test` — Run puzzle validation, finite-difference gradient check of `PipsNet`, serialization test, and solver smoke test
- `npm run train` — Retrain `PipsNet` in Node and regenerate `src/nn/pretrainedWeights.ts`
- `npx tsx scripts/bench.ts` — Benchmark untrained random weights vs. bundled pretrained weights across Easy, Medium, and Hard puzzles

## How It Works

1. **Procedural Self-Supervised Puzzle Generator (`src/pips/generator.ts`)**
   - Generates a connected polyomino tiled by `N` unique double-6 dominoes (4–10 dominoes across Easy, Medium, and Hard).
   - Partitions cells into arbitrary contiguous colored regions (boundaries) that cross dominoes.
   - Computes exact region constraints from the ground-truth pips — supporting both **Full NYT Pips** rules (`Sum`, `=`, `≠`, `<`, `>`, and unconstrained cells) and **Sum Boundaries Only** mode.

2. **PipsNet Architecture (`src/nn/pipsNet.ts`)**
   - **15,408 parameters** (~60 KB float32 / ~30 KB int16 quantized), zero ML framework dependencies.
   - **4-step recurrent GRU Constraint-Graph Neural Network** (`H = 32`) passing messages across:
     - Orthogonal board neighbors (split by same-region vs. cross-region boundary)
     - Sibling cells inside the same colored region (scaled sum-pooling for counting/summing constraints)
     - Global remaining board context + exact 28-type double-6 domino pool embedding
   - **Outputs**: Per-cell pip probabilities `P(pip ∈ 0..6)` and per-edge domino-pairing probabilities `P(edge)`, combined into a joint candidate-move score `edgeLogit(u,v) + pipLogit(u,a) + pipLogit(v,b)`.
   - **Exact Analytical Backpropagation + AdamW** verified against finite-difference numerical gradients, running off the main thread in a Web Worker (`src/nn/trainWorker.ts`).

3. **Animated Neural Solver & In-Browser Training Lab**
   - Watch **PipsNet** think with live **Neural Vision** overlays (ghost pip beliefs, hoverable 7-bar probability distributions, glowing edge-pairing connectors, top candidate move probabilities, domino placements, and backtrack animations).
   - Reset weights to random initialization and click **Train in Browser** to watch live loss drop, accuracy climb, and synthetic training puzzles stream by in real time.
