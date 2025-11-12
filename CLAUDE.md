# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an educational repository containing comprehensive guides and example implementations for building an object detection and tracking system for smart cooler applications. The codebase demonstrates how to integrate YOLO detection models with ByteTrack tracking algorithm for real-time inventory monitoring in smart retail coolers.

## Technology Stack

- **Python 3.12+**: Required runtime
- **YOLO (Ultralytics)**: Object detection (YOLOv8)
- **ByteTrack**: Multi-object tracking algorithm
- **OpenCV**: Video processing and camera handling
- **NumPy**: Numerical operations
- **SciPy/LAP**: Hungarian algorithm for tracking assignment
- **Optional**: motmetrics (evaluation), torch/torchreid (visual embeddings)

## Key Files and Architecture

### Core Implementation Files

- **`smart_cooler_tracking_guide.py`**: Complete implementation guide with core classes
  - `SmartCoolerDetector`: YOLO wrapper for object detection
  - `ByteTracker`: Full ByteTrack implementation with IoU-based matching
  - `Track`: Track state management class
  - `SmartCoolerPipeline`: End-to-end detection + tracking pipeline
  - `TrackingEvaluator`: Metrics computation for tracking quality

- **`quickstart_guide.py`**: Step-by-step tutorial for beginners
  - Installation instructions
  - Simple tracking examples
  - Integration checklist

- **`practical_tracking_examples.py`**: Production-ready examples
  - Real-time camera processing demos
  - Batch video processing
  - Benchmarking and performance measurement utilities
  - Model comparison framework

- **`main.py`**: Simple entry point placeholder

## Development Commands

### Running Examples

```bash
# Run any of the guide files directly
python smart_cooler_tracking_guide.py
python quickstart_guide.py
python practical_tracking_examples.py
```

### Installation

This project uses `uv` for dependency management:

```bash
# Create/activate virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies (when pyproject.toml is updated)
uv sync
```

Required dependencies to install:
```bash
pip install ultralytics opencv-python numpy scipy lap matplotlib
pip install motmetrics  # For tracking evaluation
pip install git+https://github.com/ifzhang/ByteTrack.git  # Official ByteTrack
```

## Architecture Notes

### Detection + Tracking Pipeline Flow

1. **Detection Phase**: YOLO model processes frame → bounding boxes + confidence scores
2. **Tracking Phase**: ByteTrack algorithm associates detections across frames
3. **State Management**: Tracks maintained in three states: tracked, lost, removed
4. **Evaluation**: IoU-based metrics for tracking quality assessment

### ByteTrack Implementation Details

The `ByteTracker` class implements the two-stage association strategy:
- **High-confidence matching**: Match high-score detections with tracked tracks
- **Low-confidence recovery**: Match low-score detections with lost tracks (reduces ID switches)
- Uses IoU (Intersection over Union) for similarity measurement
- Hungarian algorithm (via LAP library) for optimal assignment

Key parameters:
- `track_thresh`: Minimum detection confidence for high-confidence matching (default: 0.5)
- `match_thresh`: IoU threshold for matching tracks with detections (default: 0.8)
- `track_buffer`: Number of frames to keep lost tracks before removal (default: 30)

### Smart Cooler Transaction Flow

The guides demonstrate a typical smart cooler transaction:
1. **Initial State**: Door closed, capture baseline inventory
2. **Door Opens**: Begin tracking all objects continuously
3. **Customer Interaction**: Track product movements (removals/returns)
4. **Door Closes**: Compare final state with initial state
5. **Transaction Complete**: Determine which products were taken

## Code Style and Patterns

- **Spanish Comments**: Most documentation and comments are in Spanish
- **Type Hints**: Functions use type annotations (List, Dict, Tuple, Optional)
- **Dataclasses**: Used for structured data (e.g., BenchmarkResult)
- **NumPy Arrays**: Detection format is `[x1, y1, x2, y2, confidence, class_id]`
- **Configuration Objects**: Threshold values and parameters passed as init arguments

## Testing and Validation

The codebase includes:
- Simulated ground truth generation (`create_dummy_ground_truth`)
- Transaction simulation (`simulate_cooler_transaction`)
- Metric evaluation functions (MOTA, precision, recall, ID switches)
- Visualization utilities for benchmark results

## Important Implementation Details

### Track State Management

Tracks progress through states:
- `Tracked`: Recently matched with high-confidence detections
- `Lost`: No recent match but kept in buffer (recoverable)
- `Removed`: Exceeded buffer timeout or definitively lost

### IoU Calculation

The implementation uses vectorized NumPy operations for efficient IoU matrix computation between all tracks and detections. This is critical for real-time performance.

### Frame-by-Frame Processing

The pipeline is stateful - each `update()` call on ByteTracker maintains internal track history. Do not create new tracker instances for each frame.

## Educational Purpose

This repository is structured as a learning resource. Each file builds on concepts:
1. Start with `quickstart_guide.py` for basic concepts
2. Review `smart_cooler_tracking_guide.py` for complete implementation
3. Explore `practical_tracking_examples.py` for production patterns

When working with this code, maintain the educational structure and comprehensive comments, especially for Spanish-speaking developers.
