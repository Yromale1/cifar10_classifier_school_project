# CIFAR10-Classifier

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

This project is aimed at building a classifier for the CIFAR-10 dataset using Python. The project includes steps for setting up the environment, managing dependencies, processing the dataset, extracting features, training the model, making predictions, and plotting results.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for cifar10_classifier
│                         and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── cifar10_classifier                <- Source code for use in this project.
    │
    ├── __init__.py    <- Makes cifar10_classifier a Python module
    │
    ├── dataset.py     <- Creates the dataset
    │
    ├── features.py    <- Scripts to turn raw data into features for modeling
    │
    ├── modeling       <- Scripts to train models and then use trained models to make
    │   │                 predictions
    │   ├── predict.py
    │   └── train.py
    │
    └── plots.py       <- Script to create exploratory and results oriented visualizations

```



--------
