# SE4ML-SIGMOD26

Artifacts of Paper: "Enriching Schema to Improve the Accuracy of ML Classifiers"


## 0. Artifacts Organizaton.

The source files and the full-version paper are organized as follows:

```bash
.
├── data
│   ├── autofeat
│   │   ├── bioresponse
│   │   │   ├── connections.csv
│   │   │   ├── table_0_0.csv
│   │   │   ├── ...
│   │   │   └── tables.json
│   │   ├── ...
│   ├── bioresponse
│   │   ├── connections.csv
│   │   ├── discretized.csv
│   │   ├── main.csv
│   │   ├── meta_attr.csv
│   │   ├── meta.json
│   │   ├── raw
│   │   │   ├── table_0_0.csv
│   │   │   └── ...
│   │   ├── rel.csv
│   │   ├── relevant.csv
│   │   ├── tables.json
│   ├── ...
├── Makefile
├── README.md
├── requirements.txt
├── SE4ML_full_version.pdf
├── src
│   ├── config.yaml
│   ├── enricher
│   │   ├── enricher_base.py
│   │   ├── enricher_caafe.py
│   │   ├── enricher_feataug.py
│   │   ├── enricher_ganblr.py
│   │   ├── enricher_mtr.py
│   │   ├── enricher_openfe.py
│   │   ├── enricher_raft.py
│   │   ├── enricher_se.py
│   │   ├── enricher_se_wo_aggregation.py
│   │   ├── enricher_se_wo_extraction.py
│   │   ├── enricher_se_wo_llm_suggestion.py
│   │   ├── enricher_se_wo_llm.py
│   │   ├── enricher_se_wo_rf_suggestion.py
│   │   ├── enricher_se_wo_sample_gen.py
│   │   ├── enricher_se_wo_sample_sel.py
│   │   ├── enricher_zero.py
│   │   ├── eval_autofeat.py
│   │   └── __init__.py
│   ├── exp_config.yaml
│   ├── main.py
│   └── utils
│       ├── common.py
│       ├── exp_utils.py
│       ├── __init__.py
│       ├── prompts.py
│       ├── se_generation.py
│       ├── se_params.py
│       ├── se_selection.py
│       └── se_utils.py
├── third_party
│   ├── CAAFE
│   │   └── ...
│   ├── MTR
│   ├── FeatAug
│   │   └── ...
│   ├── MTR
│   │   └── ...
│   └── RAFT
│   │   └── ...
```



## 1. Quick Start.


### 1.1 Download the dataset.

All datasets used in this work can be downloaded from [Google Drive](https://drive.google.com/file/d/11JLD4P2iuiRxtfLAPFW4Nt8WOSiQb_aI/view?usp=sharing).

After downloading, please extract the contents and place them according to the specified file structure.


### 1.2 Setup the environment.

We provide our conda environment for quick start:
```bash
conda env create -f se4ml.yml
```


### 1.3 Setup the baselines (Optional).

**Note**: Readers who only wish to launch SE4ML can skip this section.

To support baseline comparisons, several third-party components are included:

- `FeatAug`, `MTR`, and `RAFT` can be initialized with:
  ```bash
  git submodule init
  git submodule update
  ```
  These baselines should be configured following their own `README.md`s.
- `AutoFeat` and `OpenFE` can be installed after setting up the conda environment.
- `GANBLR` is implemented in src/enricher/enricher_ganblr.py.

**Remark**: Unlike other baselines that inherit from the shared base class enricher_base.py, AutoFeat is evaluated separately using `eval_autofeat.py`. This allows us to reuse its original evaluation method for more faithful reproduction of its results.


### 1.4 Configure the experiment.

The default configuration for `SE4ML` is located in `src/config.yaml`, and all experiment settings are defined in `exp_config.yaml`.

Experiments listed under the `EXP_QUEUE` field will be executed sequentially. Users can selectively include experiment entries of interest.

To run all experiments, execute the following command from the `$PROJECT_ROOT` directory:

```bash
make clean && python src/main.py
```

If baselines are not configured, ensure that only `se` is included in the `BASELINE` field of each experiment entry under `EXP_POOL` in `exp_config.yaml`. Then run:
```bash
make clean && python src/main.py
```

The experiment results will be saved in the `exp_report` directory.


**Remarks**: 
(a) Runtime exceptions are caught to ensure all experiment entries in `EXP_QUEUE` can be executed without interruption.
(b) If an exception occurs during an experiment, its corresponding result saved in `exp_report` will be recorded as 0. 
(c) For debugging purposes, users may re-raise the caught exceptions by adding the following line at line 132 of `src/utils/exp_utils.py`:
```
except Exception as e:
    exp_records["pre_score"].append("0.0")
    exp_records["post_score"].append("0.0")
    exp_records["improvement"].append("0.0")
    exp_records["time"].append("0.0")
    exp_records["spec"].append(exp_signature)
--> raise e
```


## 2. Prompts

Prompts discussed in this paper can be found at: `src/utils/prompts.py`
