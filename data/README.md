# Dataset

## Data Source

The project uses a published synthetic pasteurization dataset:

https://doi.org/10.5281/zenodo.17412725

## Data Acquisition

Download the following files and place them in `data/raw/synthetic/`:

- synthetic_pasteurization_with_cip_signals1000_big_part1.csv
- synthetic_pasteurization_with_cip_signals1000_big_part2.csv

## Dataset Characteristics

- Total observations: 3,148,962
- Production batches: 1,000
- Original variables: 18
- Selected input features: 9
- Target classes: 6

## Data Partitioning

| Partition | Batch IDs | Observations |
|---|---|---:|
| Training | 1-349 | 1,099,113 |
| Validation | 350-424 | 236,378 |
| Testing | 425-499 | 236,077 |
| Excluded | 500 | - |
| Production simulation | 501-1000 | - |

Batch 500 is excluded because it spans both source files.

## Processed Data

The data preparation notebook generates:

- train.parquet
- validation.parquet
- test.parquet

These files are stored in `data/processed/`.

The temperature derivative is recomputed using a causal
backward finite difference within each production batch.

## Data Availability

Raw and processed datasets are excluded from Git version
control. Users must obtain the original dataset from its
published repository and comply with its licensing conditions.

The original raw files remain unchanged.
