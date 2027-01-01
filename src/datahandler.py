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

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.settings import init_logger

logger = init_logger(__name__)


class DataHandler:
    """Saves the results of the evaluation"""

    def __init__(self, eval_result_dir: str | Path, similarity_filename: str) -> None:
        """eval_result_dir: folder of the evaluation results, similarity_filename: e.g. smlrty_<llm output file>.parquet"""
        self.PATH_EVAL_RESULT = Path(eval_result_dir)
        self.SIMILARITY_LLM_FILENAME = similarity_filename

    def save_evaluation_results(self, entity_pred: str, df_smltry_selmax: pd.DataFrame, recall_score: float, precision_score: float, f1_score: float) -> None:
        """Save the similarities (csv, parquet), their scores (_stats.json) and distribution plot (_hist.png) of one entity"""
        similarity_filename = f"{entity_pred.replace('_pred', '')}_{self.SIMILARITY_LLM_FILENAME}"
        similarity_filepath = Path(self.PATH_EVAL_RESULT / similarity_filename)

        logger.info(f"Saving evaluation statistics, distribution plots, and scores to {similarity_filepath.stem} [.parquet, _stats.json]")

        with open(similarity_filepath, "w") as f:
            # results similarity df (with highest similarity per each valid_identifier) [csv, parquet]
            df_smltry_selmax.to_csv(similarity_filepath.with_suffix(".csv"), index=False)
            df_smltry_selmax_pyarrow = pa.Table.from_pandas(df_smltry_selmax.astype(dtype="string[pyarrow]"))
            pq.write_table(df_smltry_selmax_pyarrow, similarity_filepath.with_suffix(".parquet"))

            # summary statistics
            df_smltry_selmax_stats = pd.DataFrame(
                [
                    {
                        "recall": np.round(recall_score, 2),
                        "precision": np.round(precision_score, 2),
                        "f1_score": np.round(f1_score, 2),
                    }
                ]
            )
            f = similarity_filepath.parent / f"{similarity_filepath.stem}_stats.json"
            df_smltry_selmax_stats.to_json(f, indent=4)

            # distribution plots
            df_smltry_selmax["impact_sim_identical"].hist(bins=100)
            plt.savefig(similarity_filepath.parent / f"{similarity_filepath.stem}_hist.png")
            plt.close()
