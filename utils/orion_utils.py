"""
This module provides utility functions for parsing command-line arguments
and extracting model initialization parameters based on a given hyperparameter config file.
"""
import argparse
import sys
import inspect

def parse_arguments(arg_list):
    if arg_list is None:
        arg_list = sys.argv[1:]
    parser = argparse.ArgumentParser(description="Run a SpeechBrain experiment")
    parser.add_argument(
        "param_file",
        type=str,
        help="A yaml-formatted file using the extended YAML syntax. "
        "defined by SpeechBrain.",
    )
    # Accept extra args to override yaml
    run_opts, overrides = parser.parse_known_args(arg_list)

    # Ignore items that are "None", they were not passed
    run_opts = {k: v for k, v in vars(run_opts).items() if v is not None}

    param_file = run_opts["param_file"]
    run_opts = convert_to_dict(overrides)
    overrides = _convert_to_yaml(overrides)
    return param_file, run_opts, overrides

def _convert_to_yaml(overrides):
    """Convert args to yaml for overrides"""
    yaml_string = ""

    # Handle '--arg=val' type args
    joined_args = "=".join(overrides)
    split_args = joined_args.split("=")

    for arg in split_args:
        if arg.startswith("--"):
            yaml_string += "\n" + arg[len("--") :] + ":"
        else:
            yaml_string += " " + arg

    return yaml_string.strip()

def convert_to_dict(overrides):
    """Convert args like ['--hidden', '128', '--n_epochs', '4'] to a dict"""
    result = {}
    i = 0
    while i < len(overrides):
        if overrides[i].startswith("--"):
            key = overrides[i][2:]
            if i + 1 < len(overrides) and not overrides[i + 1].startswith("--"):
                val = overrides[i + 1]
                # Try to convert val to float or int if possible
                try:
                    val = float(val)
                    if val.is_integer():
                        val = int(val)
                except ValueError:
                    pass
                result[key] = val
                i += 2
            else:
                result[key] = True  # Flag argument
                i += 1
        else:
            i += 1
    return result

def get_model_kwargs(model_class, hparams):
    """
    Extract only the parameters from hparams that are accepted by model_class's __init__.
    """
    sig = inspect.signature(model_class.__init__)
    accepted_args = set(sig.parameters.keys()) - {"self"}
    model_kwargs = {k: v for k, v in hparams.items() if k in accepted_args}
    return model_kwargs

import numpy as np
def get_best_trial(experiment):
    trials = experiment.fetch_trials()
    #for trial in trials:
        #print(f"Trial {trial.id} - Objective: {trial.objective} - std_dev: {trial.std_dev}")
    valid_trials = [t for t in trials if t.objective is not None]
    mean_objective = np.mean([float(t.objective.value) for t in valid_trials])
    std_objective = np.std([float(t.objective.value) for t in valid_trials])
    print(f"Mean objective value across valid trials: {mean_objective:.4f}")
    print(f"Std dev objective value across valid trials: {std_objective:.4f}")
    best_trial = min(valid_trials, key=lambda t: float(t.objective.value))
    worst_trial = max(valid_trials, key=lambda t: float(t.objective.value))
    print(f"Worst trial {worst_trial.objective.value:.4f} and params {worst_trial.params}")
    print(f"Best trial {best_trial.objective.value:.4f} ± {best_trial.statistics[0].value:.4f} and params {best_trial.params}")
    return best_trial