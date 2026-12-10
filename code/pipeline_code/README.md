# Molecular Optimization Pipeline

A modular, checkpointable pipeline for molecular discovery using Bayesian optimization.

## Architecture Overview

The pipeline is divided into four main modules:

```
┌─────────────────────────────────────────────────────────────────────┐
│                         run_pipeline.py                              │
│                    (Main Orchestrator)                               │
└────────────────────────────┬────────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   config.py     │ │ initialize_     │ │   stage1.py     │
│                 │ │ experiment.py   │ │                 │
│ • Arg parsing   │ │                 │ │ • Bayesian Opt  │
│ • Config class  │ │ • Data loading  │ │ • Random sample │
│ • Save/load     │ │ • Encoding      │ │ • Checkpointing │
└─────────────────┘ │ • Clustering    │ └────────┬────────┘
                    │ • Optimizer init│          │
                    └─────────────────┘          │
                                                 │ (Optional API call)
                                                 │
                                        ┌────────▼────────┐
                                        │   stage2.py     │
                                        │                 │
                                        │ • Bandit        │
                                        │ • Knapsack      │
                                        │ • Random        │
                                        │ • Greedy        │
                                        └─────────────────┘
```

## Files Description

### `config.py`
Configuration management using a dataclass. Handles:
- Command line argument parsing
- Configuration save/load to JSON
- Parameter validation
- External data loading

### `initialize_experiment.py`
First-time setup of the experiment:
- Loads and samples the main dataset
- Converts SMILES to fingerprints
- Prepares training/validation sets
- Initializes diversity set (in-house chemicals)
- Clusters the dataset
- Initializes Bayesian optimizer
- Saves all data to checkpoint directory

### `stage1.py`
Bayesian optimization iteration:
- Loads checkpoint state
- Runs BO to suggest candidate molecules
- Samples random baseline set
- Saves results for API querying / Stage 2

### `stage2.py`
Filtering and final selection:
- Loads priced data (from API or Stage 1)
- Applies filtering algorithm:
  - `bandit`: Multi-Armed Bandit selection
  - `knapsack`: 0/1 Knapsack optimization
  - `random`: Random baseline
  - `greedy_cost`: Select cheapest molecules
  - `greedy_activity`: Select highest activity molecules
- Updates optimizer and other models
- Increments iteration counter

### `run_pipeline.py`
Main orchestrator that ties everything together:
- Manages complete workflow
- Supports staged execution
- Handles checkpointing and resumption

## Usage

### Full Pipeline (single execution)

```bash
python run_pipeline.py --mode full \
    --filename ../data/price_merged.csv \
    --output_directory ../output \
    --checkpoint_dir ./checkpoints \
    --budget 10000 \
    --target_column Keck_Pria_AS_Retest \
    --stage2 bandit \
    --bo_points 100 \
    --plate_size 80
```

### Staged Execution (for API integration)

**Step 1: Initialize**
```bash
python run_pipeline.py --mode init \
    --filename ../data/price_merged.csv \
    --output_directory ../output \
    --checkpoint_dir ./checkpoints \
    --budget 10000 \
    --target_column Keck_Pria_AS_Retest \
    --stage2 bandit
```

**Step 2: Run Stage 1 (BO)**
```bash
python run_pipeline.py --mode stage1 \
    --checkpoint_dir ./checkpoints
```
This produces `stage1_bo_results.csv` and `stage1_random_results.csv`.

**Step 3: Query API for pricing**
(Your existing API code goes here)
Save results to `priced_bo_results.csv` and `priced_random_results.csv`.

**Step 4: Run Stage 2**
```bash
python run_pipeline.py --mode stage2 \
    --checkpoint_dir ./checkpoints \
    --priced_bo ./priced_bo_results.csv \
    --priced_random ./priced_random_results.csv
```

**Repeat Steps 2-4 until budget exhausted.**

### Single Iteration (Stage 1 + Stage 2)

```bash
python run_pipeline.py --mode iteration \
    --checkpoint_dir ./checkpoints
```

## Checkpoint Directory Structure

After initialization:
```
checkpoints/
├── config.json                    # Pipeline configuration
├── seed.csv                       # Random seed
├── new_fingerprints.csv           # Candidate molecules
├── all_random_selection.csv       # Pool for random baseline
├── training_data.csv              # Training set
├── optimizer_initialization_data.csv
├── train_x.csv                    # Features
├── train_y.csv                    # Labels
├── optimizer.joblib               # Saved optimizer
├── mab.joblib                     # Saved MAB (if bandit)
├── iteration_state.csv            # Current iteration
└── total_cost.csv                 # Running cost
```

After each iteration:
```
checkpoints/
├── ... (initialization files)
├── stage1_bo_results.csv          # BO candidates (for API)
├── stage1_random_results.csv      # Random candidates (for API)
├── water_mol.csv                  # Filler molecule
├── all_results.csv                # Accumulated BO results
├── all_sampled_random.csv         # Accumulated random results
├── total_uncertainties.csv        # Uncertainty tracking
├── all_bandit.csv                 # Stage 2 results (varies by method)
└── pos_retrieved.csv              # Positives found per iteration
```

## Programmatic Usage

```python
from config import PipelineConfig
from run_pipeline import PipelineRunner

# Create configuration
config = PipelineConfig(
    filename='data/molecules.csv',
    output_directory='output',
    checkpoint_dir='checkpoints',
    budget=10000,
    target_column='Activity',
    stage2='bandit',
    bo_points=100,
    plate_size=80
)

# Option 1: Full pipeline
runner = PipelineRunner(config)
results = runner.run_full_pipeline()

# Option 2: With API callback
def my_api_callback(bo_df, random_df):
    # Call your pricing API
    priced_bo = query_prices(bo_df)
    priced_random = query_prices(random_df)
    return priced_bo, priced_random

results = runner.run_full_pipeline(api_callback=my_api_callback)

# Option 3: Stage by stage
runner = PipelineRunner(config)
runner.initialize()

while runner.can_continue():
    stage1_result = runner.run_stage1()
    # ... call API ...
    stage2_result = runner.run_stage2(priced_bo, priced_random)
```

## Stage 2 Methods

| Method | Description | Budget Aware |
|--------|-------------|--------------|
| `bandit` | Multi-Armed Bandit with cluster exploration | Yes/No |
| `knapsack` | 0/1 Knapsack with optional diversity | Yes |
| `random` | Random selection baseline | Yes |
| `greedy_cost` | Select cheapest molecules | Yes |
| `greedy_activity` | Select highest predicted activity | Yes |

## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--budget` | Total budget for screening | Required |
| `--bo_points` | Candidates per iteration | 500 |
| `--plate_size` | Max molecules per plate | 80 |
| `--fixed_cost` | Fixed cost per iteration | 250 |
| `--num_clusters` | Number of clusters | 100 |
| `--budget_aware` | Enable budget constraints | True |

## Checkpointing

The pipeline automatically checkpoints after each stage. To resume from a checkpoint:

```bash
# Just run the same command - it will detect and resume
python run_pipeline.py --mode full --checkpoint_dir ./checkpoints ...

# Or resume with iteration mode
python run_pipeline.py --mode iteration --checkpoint_dir ./checkpoints
```

## HTCondor Integration

The pipeline supports HTCondor checkpointing:
- Exits with code 85 when runtime limit approaches
- Saves all state before exit
- Resumes automatically when resubmitted
