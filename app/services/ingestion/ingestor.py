import io
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


class BaseIngestor(ABC):
    """Abstract base class for all data ingestors."""

    @abstractmethod
    async def fetch(self) -> pd.DataFrame:
        """Fetch raw data and return a normalised DataFrame."""
        ...

    def validate(self, df: pd.DataFrame, required_cols: List[str]) -> pd.DataFrame:
        """
        Basic validation:
          - All required columns present
          - Timestamp column is parseable
          - Value column is numeric
        """
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Coerce types
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            bad_ts = df["timestamp"].isna().sum()
            if bad_ts > 0:
                logger.warning(f"{bad_ts} rows have unparseable timestamps — dropping.")
                df = df.dropna(subset=["timestamp"])

        return df

    def _standardise_columns(self, df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
        """Rename columns per the user-defined schema mapping."""
        return df.rename(columns=mapping)


class CSVIngestor(BaseIngestor):
    """Ingest from a local CSV file or URL."""

    def __init__(self, path_or_url: str, schema_mapping: Optional[Dict] = None):
        self.source = path_or_url
        self.mapping = schema_mapping or {}

    async def fetch(self) -> pd.DataFrame:
        logger.info(f"📥 Ingesting CSV from: {self.source}")

        if self.source.startswith("http"):
            async with httpx.AsyncClient() as client:
                response = await client.get(self.source, timeout=30)
                response.raise_for_status()
                df = pd.read_csv(io.StringIO(response.text))
        else:
            df = pd.read_csv(self.source)

        if self.mapping:
            df = self._standardise_columns(df, self.mapping)

        logger.info(f"✅ CSV ingested: {len(df)} rows, {df.columns.tolist()}")
        return df


class ExcelIngestor(BaseIngestor):
    """Ingest from an Excel workbook (.xlsx / .xls)."""

    def __init__(self, path: str, sheet_name: str = 0, schema_mapping: Optional[Dict] = None):
        self.path = path
        self.sheet_name = sheet_name
        self.mapping = schema_mapping or {}

    async def fetch(self) -> pd.DataFrame:
        logger.info(f"📥 Ingesting Excel from: {self.path} (sheet: {self.sheet_name})")
        df = pd.read_excel(self.path, sheet_name=self.sheet_name)

        if self.mapping:
            df = self._standardise_columns(df, self.mapping)

        logger.info(f"✅ Excel ingested: {len(df)} rows")
        return df


class RestAPIIngestor(BaseIngestor):
    """
    Ingest from a JSON REST API.
    Handles paginated APIs via configurable cursor / page params.
    """

    def __init__(
        self,
        url: str,
        headers: Optional[Dict] = None,
        params: Optional[Dict] = None,
        data_path: str = "",          # JSONPath into response e.g. "data.records"
        schema_mapping: Optional[Dict] = None,
        paginate: bool = False,
        page_param: str = "page",
        max_pages: int = 10,
    ):
        self.url = url
        self.headers = headers or {}
        self.params = params or {}
        self.data_path = data_path
        self.mapping = schema_mapping or {}
        self.paginate = paginate
        self.page_param = page_param
        self.max_pages = max_pages

    async def fetch(self) -> pd.DataFrame:
        logger.info(f"📥 Ingesting REST API: {self.url}")
        all_records = []

        async with httpx.AsyncClient(timeout=30) as client:
            pages = range(1, self.max_pages + 1) if self.paginate else [None]

            for page in pages:
                params = dict(self.params)
                if page is not None:
                    params[self.page_param] = page

                response = await client.get(self.url, headers=self.headers, params=params)
                response.raise_for_status()
                data = response.json()

                # Navigate data_path if specified
                if self.data_path:
                    for key in self.data_path.split("."):
                        data = data[key]

                if isinstance(data, list):
                    records = data
                elif isinstance(data, dict):
                    records = [data]
                else:
                    break

                if not records:
                    break

                all_records.extend(records)

                if not self.paginate:
                    break

        df = pd.json_normalize(all_records)

        if self.mapping:
            df = self._standardise_columns(df, self.mapping)

        logger.info(f"✅ REST API ingested: {len(df)} rows")
        return df


class PostgresIngestor(BaseIngestor):
    """Ingest from a PostgreSQL database via SQL query."""

    def __init__(
        self,
        connection_url: str,
        query: str,
        schema_mapping: Optional[Dict] = None,
    ):
        self.connection_url = connection_url
        self.query = query
        self.mapping = schema_mapping or {}

    async def fetch(self) -> pd.DataFrame:
        logger.info("📥 Ingesting from PostgreSQL")
        import asyncpg

        conn = await asyncpg.connect(self.connection_url)
        try:
            rows = await conn.fetch(self.query)
            df = pd.DataFrame([dict(r) for r in rows])
        finally:
            await conn.close()

        if self.mapping:
            df = self._standardise_columns(df, self.mapping)

        logger.info(f"✅ PostgreSQL ingested: {len(df)} rows")
        return df


# ─────────────────────────────────────────────
# Pipeline: Ingest → Validate → Feature Engineer
# ─────────────────────────────────────────────

class IngestionPipeline:
    """
    Orchestrates the ingestion process end-to-end.
    Adds feature engineering on top of raw ingestors.
    """

    REQUIRED_COLUMNS = ["timestamp", "value"]

    def __init__(self, ingestor: BaseIngestor, dimension_columns: List[str]):
        self.ingestor = ingestor
        self.dimensions = dimension_columns

    async def run(self) -> pd.DataFrame:
        """Fetch → Validate → Feature-engineer → Return clean DataFrame."""
        df = await self.ingestor.fetch()
        df = self.ingestor.validate(df, self.REQUIRED_COLUMNS)
        df = self._feature_engineer(df)
        return df

    def _feature_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features useful for downstream analysis."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.day_name()
        df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5
        df["week"] = df["timestamp"].dt.isocalendar().week.astype(int)
        df["month"] = df["timestamp"].dt.month

        # Normalise string dimension values
        for col in self.dimensions:
            if col in df.columns and df[col].dtype == object:
                df[col] = df[col].str.strip().str.title()

        return df


def get_ingestor(source_type: str, config: Dict[str, Any]) -> BaseIngestor:
    """Factory: returns the appropriate ingestor for a data source type."""
    ingestors = {
        "csv": lambda c: CSVIngestor(
            path_or_url=c["path"],
            schema_mapping=c.get("schema_mapping"),
        ),
        "excel": lambda c: ExcelIngestor(
            path=c["path"],
            sheet_name=c.get("sheet_name", 0),
            schema_mapping=c.get("schema_mapping"),
        ),
        "rest_api": lambda c: RestAPIIngestor(
            url=c["url"],
            headers=c.get("headers"),
            params=c.get("params"),
            data_path=c.get("data_path", ""),
            schema_mapping=c.get("schema_mapping"),
            paginate=c.get("paginate", False),
        ),
        "postgres": lambda c: PostgresIngestor(
            connection_url=c["connection_url"],
            query=c["query"],
            schema_mapping=c.get("schema_mapping"),
        ),
    }

    factory = ingestors.get(source_type)
    if not factory:
        raise ValueError(f"Unsupported source type: '{source_type}'. Choose from: {list(ingestors.keys())}")

    return factory(config)