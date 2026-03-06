[![Unittests and lint](https://github.com/AnonymousFrom57/ScriptioContinuaSegmenter/actions/workflows/ci_cd.yaml/badge.svg)](https://github.com/AnonymousFrom57/ScriptioContinuaSegmenter/actions/workflows/ci_cd.yaml)

<img src="https://raw.githubusercontent.com/AnonymousFrom57/ScriptioContinuaSegmenter/refs/heads/main/logo/logo.png" width="400">

# Hierarchical Transformers for the Segmentation of Greek and Latin Texts

This repository implements a two-stage text segmentation system that combines **character-level classification** with **linguistic validation** to segment texts written in Scriptio Continua.

## Overview

Segmenting texts written in Scriptio Continua, *i.e.* texts written without spaces between words, presents unique challenges. Traditional approaches rely solely on classification models or Bayesian language models, which can produce linguistically incoherent results. The **HierarchicalSegmenter** addresses this with a two-stage process:

1. **Character-Level Classification**: Uses beam search to identify the top-k most probable segmentation points.
2. **Linguistic Validation**: Employs transformer perplexity scoring to select the most coherent segmentation.

## Installation

After cloning the repository, run:
```bash
pip install .
```

## Quick Start

```python
from sc_segmenter.segmenters.hierarchical_segmenter import HierarchicalSegmenter

# Initialize with trained models
# Uses facebook/xglm-564M as the autoregressive model by default
# and a demo Latin character classifier (train your own while the paper is under review)
segmenter = HierarchicalSegmenter(
    autoregressive_model_path="facebook/xglm-564M",
    character_model_path="UNDER_REVIEW/demo_latin_character_segmenter",
    beam_width=3
)

# Segment text without spaces
text = "inprincipioeratverbum"
result = segmenter.segment(text)
print(f"Segmented: {result}")

# Output: Segmented: ['in', 'principio', 'erat', 'verbum']
```

## How It Works

### Stage 1: Beam Search Segmentation
- A character-level classification model analyzes the input text.
- Beam search explores multiple segmentation possibilities simultaneously.
- Returns the top-k most probable segmentation sequences based on classification confidence.

### Stage 2: Perplexity-Based Selection
- Each candidate segmentation is evaluated by a language model.
- The model computes perplexity scores (lower = more linguistically coherent).
- The segmentation with the lowest perplexity is selected as the final output.

## Publication

This work is currently under review.

### Benchmarking
All benchmarking scripts to reproduce the results of the paper are under `scripts/benchmark`.

### Datasets
The datasets used in the paper are fully available for reproducibility in `scripts/benchmark/test_datasets`.

## License

MIT License
