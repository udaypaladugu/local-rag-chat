"""Where the index is kept: a JSON file (default) or PostgreSQL with pgvector.

Both stores offer exists(), rebuild(), count() and search(), so callers do not
need to know which one is in use. pgvector is used when a database URL is given.
"""
import json
import os

import rag_core

TABLE = "rag_chunks"


class StoreError(Exception):
    """The index could not be read or written."""


class IndexMissingError(StoreError):
    """Nothing has been indexed yet."""


class IndexDamagedError(StoreError):
    """The index exists but cannot be used. Rebuilding it should fix that."""


class StoreUnavailableError(StoreError):
    """The database cannot be reached."""


def open_store(docs_dir=None, index_file=None, database_url=None):
    """Return a PgStore if database_url is given, otherwise a JsonStore."""
    docs_dir = docs_dir or rag_core.DOCS_DIR
    if database_url:
        return PgStore(database_url, docs_dir)
    return JsonStore(docs_dir, index_file or rag_core.INDEX_FILE)


class JsonStore:
    """Index in a JSON file, held in memory and searched with numpy."""

    def __init__(self, docs_dir, index_file):
        self.docs_dir = docs_dir
        self.index_file = index_file
        self._index = None  # (items, vectors), loaded on first use

    def exists(self):
        return self._index is not None or os.path.exists(self.index_file)

    def _load(self):
        if self._index is None:
            if not os.path.exists(self.index_file):
                raise IndexMissingError("No index yet.")
            try:
                self._index = rag_core.load_index(self.docs_dir, self.index_file)
            except (ValueError, KeyError) as e:
                raise IndexDamagedError(f"Could not read {self.index_file}: {e}") from e
        return self._index

    def rebuild(self):
        """Index the documents again and return the list of chunks."""
        self._index = rag_core.build_index(self.docs_dir, self.index_file)
        return self._index[0]

    def count(self):
        return len(self._load()[0])

    def search(self, question, top_k=rag_core.TOP_K):
        items, vectors = self._load()
        return rag_core.retrieve(question, items, vectors, top_k=top_k)


class PgStore:
    """Index in a PostgreSQL table, searched by the database with pgvector.

    The search is exact (no approximate index), so it ranks chunks the same way
    JsonStore does.
    """

    def __init__(self, url, docs_dir, table=TABLE):
        try:
            import psycopg
            from psycopg import sql
        except ImportError as e:
            raise StoreError(
                "PostgreSQL support is not installed. Run: pip install -r requirements-postgres.txt"
            ) from e
        self._psycopg = psycopg
        self._sql = sql
        self.url = url
        self.docs_dir = docs_dir
        self.table = table

    def _run(self, work):
        """Run work(cursor) in one transaction, translating database errors."""
        psycopg = self._psycopg
        try:
            with psycopg.connect(self.url, connect_timeout=5) as connection:
                with connection.cursor() as cursor:
                    return work(cursor)
        except psycopg.errors.UndefinedTable as e:
            raise IndexMissingError("No index yet.") from e
        except psycopg.errors.DataException as e:
            raise IndexDamagedError(f"The index does not match the embedding model: {e}") from e
        except psycopg.OperationalError as e:
            raise StoreUnavailableError(f"Cannot reach the database: {e}") from e
        except psycopg.Error as e:
            raise StoreError(f"The database request failed: {e}") from e

    def _query(self, template):
        return self._sql.SQL(template).format(table=self._sql.Identifier(self.table))

    def exists(self):
        def work(cursor):
            cursor.execute("SELECT to_regclass(%s) IS NOT NULL", (f'"{self.table}"',))
            return cursor.fetchone()[0]

        return self._run(work)

    def rebuild(self):
        """Index the documents again and return the list of chunks."""
        items = rag_core.load_chunks(self.docs_dir)
        if not items:
            raise rag_core.NoContentError(
                f'No readable .txt, .md or .pdf content found in "{self.docs_dir}". '
                "Add some and run again."
            )
        for item in items:
            item["text"] = item["text"].replace("\x00", "")  # PostgreSQL text cannot hold NUL
        vectors = rag_core.embed_items(items)
        rows = [
            (i["source"], i["page"], i["chunk"], i["text"], json.dumps(vector))
            for i, vector in zip(items, vectors)
        ]

        def work(cursor):
            # One transaction: if anything fails, the previous index stays in place.
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(self._query("DROP TABLE IF EXISTS {table}"))
            create = self._query(
                "CREATE TABLE {table} (id serial PRIMARY KEY, source text NOT NULL, page int, "
                "chunk int NOT NULL, text text NOT NULL, embedding vector(%s) NOT NULL)"
                % len(vectors[0])
            )
            cursor.execute(create)
            cursor.executemany(
                self._query(
                    "INSERT INTO {table} (source, page, chunk, text, embedding) "
                    "VALUES (%s, %s, %s, %s, %s::vector)"
                ),
                rows,
            )

        self._run(work)
        return items

    def count(self):
        def work(cursor):
            cursor.execute(self._query("SELECT count(*) FROM {table}"))
            return cursor.fetchone()[0]

        return self._run(work)

    def search(self, question, top_k=rag_core.TOP_K):
        vector = json.dumps(rag_core.embed([question])[0].tolist())

        def work(cursor):
            # <=> is cosine distance, so similarity is 1 minus it.
            cursor.execute(
                self._query(
                    "SELECT source, page, chunk, text, 1 - (embedding <=> %s::vector) "
                    "FROM {table} ORDER BY embedding <=> %s::vector, id LIMIT %s"
                ),
                (vector, vector, top_k),
            )
            return [
                ({"source": source, "page": page, "chunk": chunk, "text": text}, float(score))
                for source, page, chunk, text, score in cursor.fetchall()
            ]

        return self._run(work)
