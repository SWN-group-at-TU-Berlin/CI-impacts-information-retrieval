"""
This file is part of CI-impacts-information-retrieval.

CI-impacts-information-retrieval: program to extract information about damage to critical
infrastructure and its cascading effects on other infrastructure, society, economy and environment.
Copyright (C) 2026  Digital Water Systems, TU Berlin, contact: Anna Buch <anna.buch@tu-berlin.de>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
License of this project: <https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/blob/main/LICENSE.md>

---

Settings of the project and logger function.

The settings are read (highest priority first) from
1. environment variables,
2. the .env file in the project root (secrets, e.g. VLLM_API_KEY),
3. the config file configs/config.yaml (paths, LLM servers), or the file given by the env variable CI_IMPACTS_CONFIG.
"""

import logging
import os
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, YamlConfigSettingsSource

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.getenv("CI_IMPACTS_CONFIG", PROJECT_ROOT / "configs" / "config.yaml"))

# settings for CUDA and PyTorch, can be overwritten by environment variables
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # improve memory allocation
# debugging of CUDA errors (pinpoint exact line of error)
os.environ.setdefault("TORCH_USE_CUDA_DSA", "1")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")


class Settings(BaseSettings):
    """Settings of the project, the values and their description are in configs/config.yaml (see module docstring)"""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", yaml_file=CONFIG_FILE, extra="ignore")

    # set in configs/config.yaml
    PATH_DATA: Path
    PATH_RESULTS: Path
    PATH_LOGS: Path
    DOCLING_ARTIFACTS: Path
    SPACY_MODEL_PIPELINE: Path  # TODO move outside project folder, see related git issue
    HF_CACHE_DIR: Path | None
    LLM_EXTRACTOR_BASE_URL: str
    JUDGE_BASE_URL: str
    LLM_EXTRACTOR_MODEL: str
    JUDGE_MODEL: str

    # secret, set in .env: same key as `vllm serve --api-key`
    VLLM_API_KEY: str | None = None

    @field_validator("PATH_DATA", "PATH_RESULTS", "PATH_LOGS", "DOCLING_ARTIFACTS", "SPACY_MODEL_PIPELINE", "HF_CACHE_DIR")
    @classmethod
    def resolve_path(cls, path: Path | None) -> Path | None:
        """Relative paths are resolved from the project root, so that the settings do not depend on the working directory"""
        if path is None:
            return None
        path = Path(path).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # priority: arguments > environment variables > .env > config.yaml
        return init_settings, env_settings, dotenv_settings, YamlConfigSettingsSource(settings_cls), file_secret_settings


settings = Settings()


def init_logger(name):
    """
    Set up a logger instance
    Modified version based on code from <christina.ludwig@uni-heidelberg.de> for SM2T project
    name (str): Name of logger
    log_file (str): path to log file
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%m-%d-%Y %I:%M:%S",
    )
    # avoid duplicated handlers (and log lines) when the logger is initialized multiple times, e.g. module reloads
    if logger.handlers:
        return logger

    # Add stream handler
    streamhandler = logging.StreamHandler()
    streamhandler.setLevel(logging.INFO)
    streamhandler.setFormatter(formatter)
    logger.addHandler(streamhandler)

    # Add file handler
    os.makedirs(settings.PATH_LOGS, exist_ok=True)
    log_file = f"{settings.PATH_LOGS}/logs_{name}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
