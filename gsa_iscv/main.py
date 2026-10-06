import warnings

import hydra
import numpy as np
import openturns as ot
from omegaconf import DictConfig

from .utils_logger import get_pylogger, set_project_root

set_project_root()

log = get_pylogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


def get_method(cfg: DictConfig):
    method = None
    if cfg.get("setup"):
        log.info(f"Instantiating experiment <{cfg.setup._target_}>")
        method = hydra.utils.instantiate(cfg.setup)
    return method


def seed_everything(seed: int | None):
    if seed is None:
        return
    np.random.seed(seed)
    ot.RandomGenerator.SetSeed(seed)
    log.info(f"Seed set to {seed}")


@hydra.main(version_base=None, config_path="./conf", config_name="config")
def main(cfg: DictConfig):
    seed_everything(cfg.get("seed"))
    method = get_method(cfg)
    if method is None:
        raise ValueError("No experiment setup configured. Set the 'setup' config group.")
    method()


if __name__ == "__main__":
    main()
