#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = cifar10-classifier
PYTHON_VERSION = 3.9
PYTHON_INTERPRETER = python3

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python Dependencies
.PHONY: requirements
requirements:
	pip install -U pip
	pip install -r requirements.txt
	pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete






## Set up python interpreter environment
.PHONY: create_environment
create_environment:
	@bash -c "if [ ! -z `which virtualenvwrapper.sh` ]; then source `which virtualenvwrapper.sh`; mkvirtualenv $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); else mkvirtualenv.bat $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); fi"
	@echo ">>> New virtualenv created. Activate with:\nworkon $(PROJECT_NAME)"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Make Dataset
.PHONY: make_dataset
make_dataset:
	$(PYTHON_INTERPRETER) cifar10_classifier/dataset.py

## Extract Features
.PHONY: extract_features
extract_features:
	$(PYTHON_INTERPRETER) cifar10_classifier/features.py

## Train Model
.PHONY: train_model
train_model:
	$(PYTHON_INTERPRETER) cifar10_classifier/modeling/train.py

## Make predictions
.PHONY: make_predictions
make_predictions:
	$(PYTHON_INTERPRETER) cifar10_classifier/modeling/predict.py

## Plot predictions
.PHONY: plot_predictions
plot_predictions:
	$(PYTHON_INTERPRETER) cifar10_classifier/plots.py

## Run all steps
.PHONY: run_all
run_all: make_dataset extract_features train_model make_predictions plot_predictions

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@python3 -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
