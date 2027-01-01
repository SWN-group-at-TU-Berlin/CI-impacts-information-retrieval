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

Connect and inset to vector DB
"""

import json
from typing import Any
from uuid import UUID, uuid4

import psycopg2 as pg
from pydantic import BaseModel, ConfigDict, Field

from src.settings import init_logger

logger = init_logger(__name__)


class TextSource(BaseModel):
    """
    Data model to ensure a fixed structure for the text source entries in the database
    """

    id: UUID = Field(default_factory=uuid4)  #  unique entry id to prevent overwriting
    title: str
    source: str
    content: str
    authors: str | None = None
    metadata: dict[str, Any] | None = None

    # make model immutable
    model_config = ConfigDict(frozen=True)


def connect_db() -> pg.extensions.connection:
    """Open a connection to the local postgres database"""
    conn = pg.connect(
        host="localhost",  # TODO configure as env variables e.g os.environ.get('PG_HOST')
        user="postgres",
        dbname="postgres",
        port="5432",
        password="postgres",
    )
    logger.info(conn)
    return conn


def fill_db(entry: TextSource, schema_name: str = "public", table_name: str = "text_sources") -> None:
    """Insert the text source entry into the table, which is created if missing"""
    conn = connect_db()
    curs = conn.cursor()

    curs.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{table_name}(
            id SERIAL PRIMARY KEY,
            title TEXT,
            authors TEXT,
            source TEXT,
            content TEXT,
            metadata JSONB
        );
        """
    )

    curs.execute(
        f"""
        INSERT INTO {schema_name}.{table_name}(title, authors, source, content, metadata)
        VALUES
            ('{entry.authors}',
            '{entry.title}',
            '{entry.source}',
            '{entry.content}',
            '{json.dumps(entry.metadata)}'
        );
        """
    )
    conn.commit()

    curs.close()
    conn.close()
