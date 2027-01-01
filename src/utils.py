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
"""

import gc
import importlib.util
from collections.abc import Iterator

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

from src.settings import init_logger

logger = init_logger(__name__)


def gen_dict_extract(var: object, key: object) -> Iterator[object]:
    """Yield all values of key in nested dicts and lists, e.g. country names from geonamescache (Ci-GEO pairs)"""
    # See, https://stackoverflow.com/questions/59444065/differentiate-between-countries-and-cities-in-spacy-ner
    if isinstance(var, dict):
        for k, v in var.items():
            if k == key:
                yield v
            if isinstance(v, dict | list):
                yield from gen_dict_extract(v, key)
    elif isinstance(var, list):
        for d in var:
            yield from gen_dict_extract(d, key)


class EmbeddingModel:
    """Sentence embeddings (all-MiniLM-L6-v2) and their cosine similarity"""

    def __init__(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    def vector_calculation(self, token_pred: str, token_valid: str) -> np.ndarray:
        """Contextual vectors of the predicted and the validated text, one row each"""
        ## Comparison different methods to calc cosine similarity
        # NOTE when using en_core_web_trf --> better use sentence_transformer which also accounts for context within multi-word LLM responses
        # as proposed by spaCy developers: https://github.com/explosion/spaCy/discussions/10361
        # while en_core_web_lg can only be used for word-level similarity,

        ## Example
        ## see the differences in the cos. similarity scores depending on how the vectors were calculated:
        # cos. similarity:  ["aviation","air traffic"] # _trf: tensor([[0.6789]])  (<-> compared to 0.4534 with spacy en_core_web_lg)
        # cos. similarity: ["transportation","transport infrastructure"]  # _trf: tensor([[0.7618]]) (<-> compared to 0.7564 with spacy en_core_web_lg)

        # clean up GPU memory
        gc.collect()
        torch.cuda.empty_cache()
        torch.no_grad()

        # get contextual vectors
        sentences = [token_pred, token_valid]
        embedded_list = self.model.encode(sentences, device=self.model.device, batch_size=5)

        return embedded_list

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Calculate cosine similarity for contextual vectors"""
        similarity = cos_sim(vec_a, vec_b)
        return similarity.item()


def supports_flash_attention(device_id: int) -> bool:
    """
    Check if FlashAttention can be used, only supported for machines with Linux x86_64 + CUDA.
    See, GPU checks for flash.attn, https://github.com/Dao-AILab/flash-attention/blob/197f2083a2f0953af9319cf4ce32d0bf2aae4bd8/csrc/flash_attn/flash_api.cpp#L303:
    """
    if importlib.util.find_spec("flash_attn") is None or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device_id)

    # Check if the GPU architecture is Ampere (SM 8.x) or newer (SM 9.0)
    is_sm8x = major == 8 and minor >= 0
    is_sm90 = major == 9 and minor == 0

    return is_sm8x or is_sm90


def calc_recall(tps_no: int, fns_no: int) -> float:
    """Recall from the numbers of TPs and FNs, raises ZeroDivisionError if both are 0"""
    return tps_no / (tps_no + fns_no)


def calc_precision(tps_no: int, fps_no: int) -> float:
    """Precision from the numbers of TPs and FPs, raises ZeroDivisionError if both are 0"""
    return tps_no / (tps_no + fps_no)


def calc_f1(recall: float, precision: float) -> float:
    """Harmonic mean of precision and recall, raises ZeroDivisionError if both are 0"""
    return 2 * (precision * recall) / (precision + recall)
