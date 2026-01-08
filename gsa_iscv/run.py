import warnings

import hydra
from omegaconf import DictConfig

from .utils_logger import get_pylogger, set_project_root

set_project_root()

log = get_pylogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


def get_method(cfg: DictConfig):
    if cfg.get("experiment"):
        log.info(f"Instantiating experiment <{cfg.experiment._target_}>")
        method = hydra.utils.instantiate(cfg.experiment)
    return method


@hydra.main(version_base=None, config_path="./conf", config_name="config")
def main(cfg: DictConfig):
    method = get_method(cfg)
    method.run_experiment()
    method.save_fig()


if __name__ == "__main__":
    main()
