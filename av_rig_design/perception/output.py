"""Reserve one native training run before Hydra writes logs or configuration."""

from pathlib import Path

from hydra.experimental.callback import Callback
from omegaconf import read_write


def _absolute(path, original_cwd):
    if not isinstance(path, str) or not path.strip():
        raise ValueError('Native output paths must be nonempty strings')
    path = Path(path).expanduser()
    return (path if path.is_absolute() else original_cwd / path).resolve()


class NativeTrainingOutput(Callback):
    """Keep native outputs together and refuse collisions before Hydra's writers."""

    def __init__(self, validate_checkpoints=True):
        if type(validate_checkpoints) is not bool:
            raise ValueError('validate_checkpoints must be Boolean')
        self.validate_checkpoints = validate_checkpoints

    def on_run_start(self, config, **kwargs):
        try:
            original_cwd = Path(config.hydra.runtime.cwd)
            experiment = config.experiment
            name = experiment.uuid
            if (not isinstance(name, str) or not name.strip() or name in ('.', '..')
                    or Path(name).name != name or '\\' in name):
                raise ValueError('experiment.uuid must be one run-directory name')
            base = _absolute(experiment.save_dir, original_cwd)
            run = base / name
            hydra_run = _absolute(config.hydra.run.dir, original_cwd)
            if hydra_run != run:
                raise ValueError('hydra.run.dir must equal experiment.save_dir/experiment.uuid')
            if self.validate_checkpoints:
                checkpoints = _absolute(experiment.checkpoint_path, original_cwd)
                if checkpoints == run or not checkpoints.is_relative_to(run):
                    raise ValueError('experiment.checkpoint_path must stay beneath the run directory')

            metadata = config.hydra.get('output_subdir', '.hydra')
            if metadata is not None:
                if (not isinstance(metadata, str) or not Path(metadata).parts
                        or Path(metadata).is_absolute() or '..' in Path(metadata).parts):
                    raise ValueError('hydra.output_subdir must stay beneath the run directory')

            logging = config.hydra.get('job_logging')
            logfiles = []
            if logging is not None:
                for handler in (logging.get('handlers') or {}).values():
                    filename = handler.get('filename') if handler is not None else None
                    if filename is not None:
                        logfile = _absolute(filename, run)
                        if logfile == run or not logfile.is_relative_to(run):
                            raise ValueError('Hydra file logging must stay beneath the run directory')
                        with read_write(handler):
                            handler.filename = str(logfile)
                        logfiles.append(logfile)

            # Resolve explicit relative destinations before Hydra changes the CWD.
            with read_write(experiment), read_write(config.hydra.run):
                experiment.save_dir = str(base)
                if self.validate_checkpoints:
                    experiment.checkpoint_path = str(checkpoints)
                config.hydra.run.dir = str(run)
            run.mkdir(parents=True, exist_ok=False)
            for logfile in logfiles:
                logfile.parent.mkdir(parents=True, exist_ok=True)
        except Exception as error:
            # Hydra warns and continues on ordinary callback exceptions. SystemExit
            # must propagate so an occupied run never reaches logging/config writers.
            raise SystemExit('Native output refused: ' + str(error)) from error

    def on_multirun_start(self, config, **kwargs):
        raise SystemExit('Native training does not support --multirun; launch one fresh run at a time')
