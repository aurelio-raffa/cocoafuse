# CoCoAFusE: Beyond Mixtures of Experts via Model Fusion

This repository is the official implementation of _CoCoAFusE: Beyond Mixtures of Experts via Model Fusion_. 

## Requirements

To install requirements:
- Download and install [Python 3.8.15](https://www.python.org/downloads/release/python-3815/)
- Install the [Pipenv](https://pipenv.pypa.io/en/latest/) package manager
- Run the following command from the repository root:
    ```setup
    pipenv install --dev
    ```
  > If the previous command does not work, try to delete the `Pipfile.lock` file, which is platform-dependent. Notice that the code might perform slightly differently in view of different package versions.
- Run the `setup.py` script
  > Depending on your system, it might be necessary to invoke the previous from within a Pipenv Shell, which can be opened by running `pipenv shell`
  - If the previous command does not work, manually install [CmdStan](https://mc-stan.org/docs/cmdstan-guide/installation.html)

### Get the data

#### Motorcycle Crash data

- [Main dataset link](https://www.kaggle.com/datasets/nirmalsankalana/mcycle?resource=download) - download the `dataset-72001.csv` file and rename it to `data.csv` under a newly-created `data/motorcycle` directory
- [Annotations by Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/=data/motor.dat) - download the `motor.dat` file and rename it to `attributes.tsv` under the `data/motorcycle` directory

#### Wind Turbine data

Download the `T1.csv` file from the [Wind Turbine Scada Dataset on Kaggle](https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset?resource=download) and rename it to `data.csv` under a newly created `data/wind_turbine` directory.

## Training

All experiments are implemented as [MLflow](https://mlflow.org/) pipelines, which are declared as [YAML](https://yaml.org/) files contained in the `config` folder.
To run an experiment, simply run the entrypoint `run_project.py` file from the root of the repository with two arguments:
- The path to the configuration file for the experiment
- A name for the experiment

For example, to run the "Switch" example, run
```train
python run_project.py config/switch.yaml switch
```
> Depending on your system, it might be necessary to invoke the previous from within a Pipenv Shell, which can be opened by running `pipenv shell`

## Evaluation

If you want to run individual stages of the pipelines, e.g., evaluation routines for an experiment, you can either:
- Comment the other stages in the pipeline YAML file (pay attention not to comment the `project_uri`, `log_artifacts`, `log_models`, `stages`, and `tags` fields or the pipeline will not launch)
- Invoke directly the corresponding script (in the `scr/examples` directory) with identical command line arguments as specified in the YAML
  > - The working directory must be the root of the repository in both cases
  > - Do not confuse hyphens with underscores in named arguments when passing them to command line, as the [Fire](https://pypi.org/project/fire/) utility we use to automatically generating command line interfaces (CLIs) treats them differently 

As an example of this second option, if you wish to replicate only the evaluation stage for MoE on the transition example, invoke the following

```eval
python src/examples/evaluate.py --data-path outputs/transition/test_data.csv --model-type MoE --model-path outputs/transition/moe/inference/model --output-path outputs/transition/moe/inference
```

## Pre-trained Models

As part of the repository, we provide pretrained models (i.e., the outputs of the pipelines) for the experiments using open datasets.
To use each model, uncompress the relative `model.zip` file to a directory `outputs\<EXPERIMENT NAME>\<MODEL NAME>\inference`.
You should then see a `model` directory containing 
- A `model.pkl` file
- An `asset` directory (containing files used by Stan).

> **Hint:** instead of manually creating all necessary nested directories, you can run the first stage (`setup.py`) of the corresponding pipeline so that they will be created for you.

## Results

While we take proper measures for reproducibility of the code (i.e., seeding), strong sense reproducibility with probabilistic programming languages such as Stan boils down to byte-level, platform-specific factors[^1]

## Contributing

This code is released under a [GNU General Public License Version 3 (GPLv3)](https://www.gnu.org/licenses/gpl-3.0.html).

[^1]: [Documentation](https://mc-stan.org/docs/reference-manual/reproducibility.html)
