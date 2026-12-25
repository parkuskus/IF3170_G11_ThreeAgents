# ThreeAgents

## Overview

A 3D truck container loading optimization project implementing and comparing three local search families: **Hill-Climbing** (4 variants), **Simulated Annealing**, and **Genetic Algorithm**. It supports single-truck and multi-truck fleet benchmarks, configurable fixtures, GA operator ablation studies, a web visualizer server, and a LaTeX final report.

## Features

- **Hill-Climbing (HC)** with 4 variants (steepest-ascent, sideways, stochastic, random-restart).
- **Simulated Annealing (SA)** with acceptance probability tracking and alternative objective function.
- **Genetic Algorithm (GA)** with operator ablation runner (no mutation, no crossover, uniform selection vs. roulette-wheel).
- **Multi-truck fleet benchmarks** supporting 2 to 5 trucks with shared swap neighborhoods.
- Comprehensive valid, boundary, and invalid test fixtures under `tests/fixtures/`.
- JSON run summaries, initial/final state plots, objective history plots, and a web visualizer server.
- Full LaTeX final report (`docs/laporan-akhir/IF3170_G11_ThreeAgents.tex`).

## Project Structure

```text
src/
  experiments/          Cross-algorithm benchmark, GA ablation, and fleet runners
tests/
  fixtures/             Base, tight-space, tight-capacity, infeasible, boundary, invalid, and fleet fixtures
  experiments/          Fixture and experiment verification tests
output/                 Benchmark runs, fleet analyses, plots, and ablation results
docs/
  laporan-akhir/        LaTeX source, figures, bibliography, and compiled PDF report
README.md               Repository summary
```

## Dependencies & Prerequisites

- **Python 3** for running experiments, benchmarks, and tests.
- **LaTeX / `latexmk`** (optional) for compiling the final PDF report.

## How to Run

### Cross-algorithm benchmark

```bash
python -m src.experiments.run_benchmark --output output/benchmark
```

Runs all four HC variants, SA, and GA across all valid fixtures with seeds 11 to 15, validates each final state, verifies `invalid/` fixtures are rejected, and saves `runs.json`, `summary.json`, and `summary.png`.

### Multi-truck fleet benchmark

```bash
python -m src.experiments.fleet.run_benchmark
```

By default, evaluates 3, 4, and 5 trucks on `base`, `tight-space`, and `tight-capacity` (seed 11). Use `--instances`, `--seeds`, `--truck-counts`, and `--output` to customize scope.

### GA operator ablation study

```bash
python -m src.experiments.run_ga_ablation --input tests/fixtures/demo.json --output output/ga-ablation-demo
```

Compares baseline GA against no-mutation, no-crossover, and uniform-selection ablations across 5 seeds.

### Compile final report

```bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error docs/laporan-akhir/IF3170_G11_ThreeAgents.tex
```

Outputs `docs/laporan-akhir/IF3170_G11_ThreeAgents.pdf`.

## Contributor

| Name | Student ID | Contribution |
| --- | ---: | --- |
| Muhammad Aufar Rizqi Kusuma | 13524061 | Shared contracts and foundation, Genetic Algorithm, multi-truck bonus |
| Arina Azka | 13524049 | Hill-Climbing (mandatory and all bonus variants) |
| Michael James Liman | 13524106 | Simulated Annealing (mandatory and alternative objective bonus), web visualizer server |