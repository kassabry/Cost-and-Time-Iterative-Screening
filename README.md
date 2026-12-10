# Cost and Time Iterative Learning Chemical Screening

[Brief project description: what this project does, its purpose, and main goals]

## Table of Contents
- [Project Overview](#project-overview)
- [Installation](#installation)
- [Directory Structure](#directory-structure)
- [Usage](#usage)

---

## Project Overview

[Describe the overall purpose of this pipeline, the problem it solves, and any relevant background]

---

## Installation

### Requirements
- [List Python version and any system requirements]

### Setup
```bash
# Using conda
conda env create -f environment.yml

# Or using pip
pip install -r requirements.txt
```

### Docker
```bash
docker build -t discrete_bo .
```

---

## Usage

### Running the Pipeline

#### Getting Pricing Information Before Running Experiment

```bash
./api_wrapper.sh --ck {CHEMSPACE API KEY} --file {SMILES TXT FILE} \
--ch {CHUNK NUMBER -- IF CHUNKING}
```

Run the Jupyter notebook used to combine the results and parse the pricing information 
[FIGURE OUT WHAT THIS CODE IS AND ORGANIZE IT]

#### Running Main Experiment

#### Running Experiment using Real-Time Price Acquistion
```python
python run_pipeline.py --mode full --filename DATA.csv \
  --training_data FDA-DATA.csv \
  --output_directory output/ --checkpoint_dir checkpoints/ \
  --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME \
  --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --stage2 STAGE2-METHOD \
  --api_callback --api_key API-KEY
```

#### Running Experiment using Retrospective Pricing Data
```python
python run_pipeline.py --mode full --filename DATA.csv \
  --training_data FDA-DATA.csv \
  --output_directory output/ --checkpoint_dir checkpoints/ \
  --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME \
  --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --stage2 STAGE2-METHOD
```

There are a lot of additional arguments that can be used. These are the only required ones, but by release this should be config file with all the necessary arguments.

### Submitting HTCondor Jobs
Within the submission files, it is important to keep track of the output directories. There is a raw output directory and a general output directory. Due to the resource cost of the methods, all of the aggregation methods use the raw data, so make sure to specify that ouptut correctly. 
```bash
condor_submit_dag DAG_FILE.dag 
```
### Cleaning the Results
#### Unpacking the Results
I am on windows so all the commands used to unpack the resulting files are in powershell. However in general they all follow the same format:
```text
Raw Output: {AID}_{SEED}_{PROCESS ID}_{STAGE 2 METHOD}.tar.gz
Output Needed for Aggregation: {AID}/{AID}_{SEED}/{STAGE 2 METHOD}/
```
For the main experiments, that do not include the oversampling experiment:
```powershell
# Extract and reorganize tar.gz files
Get-ChildItem *.tar.gz | ForEach-Object {
    $tarFile = $_
    $baseName = $_.BaseName -replace '\.tar$',''
    
    Write-Host "`nProcessing: $($tarFile.Name)"
    
    # Split the filename by underscore
    $parts = $baseName -split '_'
    
    # Extract components (without the _0)
    $aidNumber = $parts[0] + '_' + $parts[1]  # AID_1454
    $seedDir = ($parts[0..2] -join '_')       # AID_1454_1864392
    
    Write-Host "  Target: $aidNumber/$seedDir/"
    
    # Extract the tar.gz
    Write-Host "  Extracting..."
    tar -xzf $tarFile.Name
    
    # The extraction creates: AID_1454_1864392_0_bandit/bandit/
    $extractedDir = $baseName
    
    # Get the content directories (bandit, random, etc.) directly from extracted dir
    if (Test-Path $extractedDir) {
        $contentDirs = Get-ChildItem -Path $extractedDir -Directory
        
        foreach ($content in $contentDirs) {
            # Create target structure: AID_1454/AID_1454_1864392/
            $targetParent = $aidNumber
            $targetMiddle = Join-Path $targetParent $seedDir
            
            if (-not (Test-Path $targetParent)) {
                New-Item -ItemType Directory -Path $targetParent | Out-Null
                Write-Host "  Created: $targetParent"
            }
            if (-not (Test-Path $targetMiddle)) {
                New-Item -ItemType Directory -Path $targetMiddle | Out-Null
                Write-Host "  Created: $targetMiddle"
            }
            
            # Move content to target location
            $targetPath = Join-Path $targetMiddle $content.Name
            Write-Host "  Moving: $($content.Name) -> $targetPath"
            Move-Item -Path $content.FullName -Destination $targetPath -Force
        }
        
        # Clean up the now-empty extracted directory
        Remove-Item $extractedDir -Recurse -Force
        Write-Host "  Cleaned up: $extractedDir"
    }
}

```

For the oversampling or pruning experiments:
```powershell
Get-ChildItem *.tar.gz | ForEach-Object {
    $tarFile = $_
    $baseName = $_.BaseName -replace '\.tar$',''
    
    Write-Host "`nProcessing: $($tarFile.Name)"
    
    # Split the filename by underscore
    $parts = $baseName -split '_'
    
    # Extract components from FILENAME (includes 10000)
    $aidNumber = $parts[0] + '_' + $parts[1]  # AID_1454
    $seedDir = ($parts[0..2] -join '_')       # AID_1454_2556362
    
    Write-Host "  Target: $aidNumber/$seedDir/$baseName/"
    
    # Remember what directories exist before extraction
    $beforeDirs = Get-ChildItem -Directory | Select-Object -ExpandProperty Name
    
    # Extract the tar.gz
    Write-Host "  Extracting..."
    tar -xzf $tarFile.Name
    
    # Find NEW directories (what was actually extracted)
    $afterDirs = Get-ChildItem -Directory | Select-Object -ExpandProperty Name
    $newDirs = $afterDirs | Where-Object { $_ -notin $beforeDirs }
    
    foreach ($extractedDir in $newDirs) {
        Write-Host "  Found extracted: $extractedDir"
        
        # Create target structure based on FILENAME
        $targetParent = $aidNumber
        $targetMiddle = Join-Path $targetParent $seedDir
        $targetFinal = Join-Path $targetMiddle $baseName
        
        if (-not (Test-Path $targetParent)) {
            New-Item -ItemType Directory -Path $targetParent | Out-Null
            Write-Host "  Created: $targetParent"
        }
        if (-not (Test-Path $targetMiddle)) {
            New-Item -ItemType Directory -Path $targetMiddle | Out-Null
            Write-Host "  Created: $targetMiddle"
        }
        if (-not (Test-Path $targetFinal)) {
            New-Item -ItemType Directory -Path $targetFinal | Out-Null
            Write-Host "  Created: $targetFinal"
        }
        
        # Move files from extracted nested directory to target
        $contentDirs = Get-ChildItem -Path $extractedDir -Directory
        foreach ($content in $contentDirs) {
            Write-Host "  Moving files from: $extractedDir\$($content.Name)"
            Get-ChildItem -Path $content.FullName | Move-Item -Destination $targetFinal -Force
        }
        
        # Clean up extracted directory
        Remove-Item $extractedDir -Recurse -Force
        Write-Host "  Cleaned up: $extractedDir"
    }
}

```

#### Running Aggregation Code
The general aggregation code that will output the main summary and analysis files is:
```bash
python aggregate_results.py --directory {PATH TO DIRECTORY} --target {TARGET COLUMN} --cluster_column {CLUSTER ASSIGNMENT COLUMN}
```
The alternative that also includes similarity calculations is:
```bash
python aggregate_similarity_results.py --directory {PATH TO DIRECTORY} --target {TARGET COLUMN}
```

If running the oversampling experiment the aggregation code is:
```bash
python aggregate_oversample.py --directory {PATH TO DIRECTORY} --target {TARGET COLUMN} --cluster_column {CLUSTER ASSIGNMENT COLUMN}
```
---


---

## Directory Structure

### Root Directory

#### Configuration & Environment Files
| File | Description |
|------|-------------|
| `environment.yml` | [Conda environment specification] |
| `requirements.txt` | [Pip requirements file] |
| `Dockerfile` | [Docker container configuration] |

#### Jupyter Notebooks
| Notebook | Description |
|----------|-------------|
| `analyze_price_distributions.ipynb` | A jupyter notebook used to analze the distribution of prices of all the AIDs |
| `bioassays_parsing.ipynb` | A jupyter notebook used to clean the general FDA dataset and parse the AIDs used in the experiment |
| `generate_dag.ipynb` | Used to generate the DAG files for the HTCondor runs |
| `merge_FDA_AIDS.ipynb` | Combines the FDA dataset with the AIDs and gives updated dataset statistics |

#### Directories
| Directory | Description |
|-----------|-------------|
| `code/` | Main source code for the pipeline |
| `data/` | Molecular datasets and assay data |
| `DAG_files/` | Contains all the DAG files used for the different experiments |
| `oversample_results/` | The initial results from our oversampling experiment |
| `price_distributions/` | Contains the KDE plots of the price distributions for each AID |
| `random_seeds/` | All the text files that have the random seeds used for each experiment kept for reproducibility |
| `rf_chemprop_tests/` | All the initial results from the activity predictor tests |
| `old_jupyter_notebooks/` | Contains old jupyter notebooks that were used prior to making a general code function |
---

### `code/` Directory

#### Main Pipeline Scripts
| File | Description |
|------|-------------|
| `main.py` | The main code file that is used to run the experiment |
| `start_node.py` | A code file used to initialize a starter node in the DAG, not used for anything other than that |
| `config.json` | An example JSON config file that will be used to streamline the main.py features (not implemented yet) |

#### Bayesian Optimization Modules
| File | Description |
|------|-------------|
| `BayesianOptimizer.py` | The initial Bayesian Optimizer code file used for the experiment - Uses sklearn instead of torch |
| `BatchedBO.py` | The main Bayesian Optimizer module used in the experiment - Batches the selection and uses torch to speed up selection |

#### Multi-Armed Bandit & Selection
| File | Description |
|------|-------------|
| `MultiArmedBandit.py` | The multi-armed bandit implementation used in this experiment |
| `knapsack_utils.py` | Contains the different implementations of the knapsack algorithm - Generated by Claude code but fixed up to fit our needs |
| `knapsack_limit_testing.py` | Code file used for the knapsack limit testing sub-experiment to test if the input amount affects the output |

#### Model Wrappers & Utilities
| File | Description |
|------|-------------|
| `chemprop_wrapper.py` | The wrapper function used to run Chemprop for our experiment |
| `pipeline_utils.py` | Contains all of the helper functions for the main experiment - Needs to be organized into multiple util files |

#### Results Aggregation & Analysis
| File | Description |
|------|-------------|
| `aggregate_results.py` | Aggregates all the results from the raw files into summaries based on AIDs and overall |
| `aggregate_oversample.py` | Similar to the aggregate_results.py file, but specifically for the the oversampling experiments with a slighlty different output format |
| `aggregate_knapsack_oversample.py` | Unsure the difference from the oversample file |
| `aggregate_similarity_results.py` | Additionally calculates similarity metrics on top of aggregation into separate summary files |
| `analyze_distributions.py` | Code file used to analyze the distribution of values from the Bayesian Optimizer |
| `plot_main.py` | Main plotting file that combined all the raw methods into one plot - Semi redundant with the other aggregation files |

#### HTCondor Job Submission
| File | Description |
|------|-------------|
| `test_job.sh` | Placeholder file that contains different commands to easily test the experiment under different scenarios |

#### Testing Scripts
| File | Description |
|------|-------------|
| `test_chemprop.py` | The main code file used for testing the activity predictors against each other (Chemprop vs. Random Forest) |
| `testing_notebook.ipynb` | Conglomeration of testing various code snippets - Understand it later |

#### Subdirectories
| Directory | Description |
|-----------|-------------|
| `api_code/` | The necessary code files for running the APIs to get pricing information |
| `archived_code/` | Initial attempt to clean up the main.py code into separate functional code sections |
| `checkpoints/` | Chemprops checkpoint files used when running the activity predictor experiment |
| `claude_cleaned_code/` | Claude's attempt to clean up main.py into distinct runnable sections - Works I think, I just need to understand it|
| `chtc_files/` | Contains the HTCondor files that are necessary for each experiment, separated by experiment |
| `lightning_logs/` | Logging outputs from the activity predictor experiment |
| `old_code/` | All the code files that have become outdated or otherwise not needed |

---

### `data/` Directory

#### Drug Library Files
| File | Description |
|------|-------------|
| `20240325-L1300-FDA-approved-Drug-Library_rdkitcan.csv` | Old FDA screening library used by the Drug Discovery facility |
| `lifechem_1-4_diversity_set.csv` | The LifeChem diversity data set currently used by the Drug Discovery facility |
| `MedChemExpress_HY_L022_FDA_Approved_2024_01_27.csv` | The updated FDA screening library used after the original |
| `PARSED_MedChemExpress_HY_L022_FDA_Approved_2024_01_27.csv` | The cleaned version of the updated FDA library used for the experiments |
| `price_merged.csv` | Pria-SSB data that was used for testing of the experimental methods with pricing information  |

#### Subdirectories

##### `assays_wo_fda/`
Bioassay datasets without FDA-approved compounds.

<!-- | File | Description |
|------|-------------|
| `AID_1454.csv` | [Description] |
| `AID_1645851.csv` | [Description] |
| `AID_1671188.csv` | [Description] |
| `AID_1671194.csv` | [Description] |
| `AID_1745857.csv` | [Description] |
| `AID_2417.csv` | [Description] |
| `AID_881.csv` | [Description] |
| `AID_902.csv` | [Description] | -->

##### `fda/`
FDA-approved compound subsets for each bioassay.

<!-- | File | Description |
|------|-------------|
| `FDA_AID_1454.csv` | [Description] |
| `FDA_AID_1645851.csv` | [Description] |
| `FDA_AID_1671188.csv` | [Description] |
| `FDA_AID_1671194.csv` | [Description] |
| `FDA_AID_1745857.csv` | [Description] |
| `FDA_AID_2417.csv` | [Description] |
| `FDA_AID_881.csv` | [Description] |
| `FDA_AID_902.csv` | [Description] | -->

##### `priced_assays/`
Full bioassay datasets with pricing information included prior to splitting across FDA and non-FDA datasets.

<!-- | File | Description |
|------|-------------|
| `AID_1454.csv` | [Description] |
| `AID_1645851.csv` | [Description] |
| `AID_1671188.csv` | [Description] |
| `AID_1671194.csv` | [Description] |
| `AID_1745857.csv` | [Description] |
| `AID_2417.csv` | [Description] |
| `AID_881.csv` | [Description] |
| `AID_902.csv` | [Description] | -->


## Authors

- Ryan Kassab, Anthony Gitter, and Josiah Hanna

## License

[License information]
