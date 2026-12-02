"""
SAS7BDAT to Parquet converter using chunked pyreadstat streaming and atomic writes.
"""

import logging
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat

logger = logging.getLogger(__name__)


def _build_arrow_schema(meta: object) -> pa.Schema:
    """Build an upfront PyArrow schema from pyreadstat SAS7BDAT metadata."""
    var_types = getattr(meta, "readstat_variable_types", {}) or {}
    fields = []
    for col in meta.column_names:
        raw_type = str(var_types.get(col, "double")).lower()
        arrow_type = pa.string() if raw_type == "string" else pa.float64()
        fields.append(pa.field(col, arrow_type))
    return pa.schema(fields)


def convert_sas_to_parquet(
    sas_path: str = "data/raw/CY08MSP_STU_QQQ.SAS7BDAT",
    parquet_path: str = "data/interim/pisa2022.parquet",
    force: bool = False,
    chunksize: int = 50_000,
) -> Path:
    """
    Stream a SAS7BDAT file into compressed Parquet in fixed-size chunks with atomic rename.
    Idempotent: if parquet already exists and force is False, returns existing path.
    """
    out_file = Path(parquet_path)
    in_file = Path(sas_path)

    if out_file.exists() and out_file.stat().st_size > 10 * 1024 * 1024 and not force:
        logger.info(f"Parquet file already exists: {out_file} ({out_file.stat().st_size / (1024*1024):.1f} MB). Skipping conversion.")
        return out_file

    if not in_file.exists():
        raise FileNotFoundError(f"SAS file not found at: {in_file}")

    logger.info(f"Inspecting SAS metadata for streaming conversion: {in_file}...")
    _, meta = pyreadstat.read_sas7bdat(str(in_file), metadataonly=True)
    pa_schema = _build_arrow_schema(meta)
    string_cols = {field.name for field in pa_schema if pa.types.is_string(field.type)}
    numeric_cols = [field.name for field in pa_schema if not pa.types.is_string(field.type)]

    out_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = out_file.with_suffix(out_file.suffix + ".tmp")

    total_rows = 0
    writer = None
    try:
        writer = pq.ParquetWriter(str(temp_file), schema=pa_schema, compression="snappy")
        reader = pyreadstat.read_file_in_chunks(
            pyreadstat.read_sas7bdat,
            str(in_file),
            chunksize=chunksize,
        )
        for chunk_idx, (df_chunk, _) in enumerate(reader, start=1):
            for col in string_cols:
                if col in df_chunk.columns:
                    df_chunk[col] = df_chunk[col].map(
                        lambda x: None
                        if pd.isna(x)
                        else (x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x))
                    )
            for col in numeric_cols:
                if col in df_chunk.columns:
                    df_chunk[col] = pd.to_numeric(df_chunk[col], errors="coerce").astype("float64")

            table = pa.Table.from_pandas(df_chunk, schema=pa_schema, preserve_index=False)
            writer.write_table(table)
            total_rows += len(df_chunk)
            logger.info(f"Streamed chunk {chunk_idx}: {total_rows:,} cumulative rows written...")

        writer.close()
        writer = None
        temp_file.replace(out_file)
    except BaseException:
        if writer is not None:
            writer.close()
        if temp_file.exists():
            temp_file.unlink(missing_ok=True)
        raise

    logger.info(
        f"Conversion complete: {out_file} ({total_rows:,} rows, {len(pa_schema)} cols, "
        f"{out_file.stat().st_size / (1024*1024):.1f} MB)"
    )
    return out_file


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    convert_sas_to_parquet()
