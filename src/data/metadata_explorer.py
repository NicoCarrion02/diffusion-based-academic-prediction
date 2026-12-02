"""
PISA 2022 Metadata Explorer & Dictionary Parser.
Integrates CY08MSP_STU_QQQ.SAS7BDAT column descriptors with CY08MSP_STU_QQQ.FORMAT.SAS
value labels and formatting rules to extract formal variable types and codebooks.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Any
import pandas as pd
import pyreadstat

logger = logging.getLogger(__name__)

ORDINAL_KEYWORDS = [
    'agree', 'disagree', 'never', 'sometimes', 'often', 'always',
    'rarely', 'almost', 'less than', 'more than', 'at least',
    'none', 'low', 'medium', 'high', 'poor', 'fair', 'good', 'excellent',
    'level', 'stage', 'frequency', 'times a week', 'times a month',
    'strongly', 'not at all', 'to some extent', 'to a great extent',
    'completely', 'very', 'extremely', 'satisfied', 'dissatisfied',
    'day', 'days', 'year', 'years', 'grade', 'age', 'month', 'months',
    'hour', 'hours', 'week', 'weeks', 'time', 'times', 'lesson', 'lessons',
    'isced', 'younger', 'older', 'ladder', 'struggle', 'effort', 'easily',
    'once', 'twice'
]

ORDINAL_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in ORDINAL_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

ADMIN_VARS = {
    'CNTSCHID', 'CNTSTUID', 'CYC', 'STRATUM', 'SUBNATIO', 'NATCEN', 'VER_DAT',
    'CNT', 'CNTRYID', 'BOOKID', 'REGION', 'LANGTEST_QQQ', 'LANGTEST_COG', 'LANGTEST_PAQ',
    'WVARSTRR', 'UNIT', 'ADMINMODE'
}
_ADMIN_VARS_UPPER = {v.upper() for v in ADMIN_VARS}

KNOWN_NOMINALS = {
    'LANGN', 'PROGN', 'OCOD1', 'OCOD2', 'OCOD3', 'COBN_S', 'COBN_M', 'COBN_F',
    'ST250D06JA', 'ST250D07JA', 'ST251D08JA', 'ST251D09JA', 'ST330D10WA'
}

MISSING_TERMS = ['missing', 'valid skip', 'not applicable', 'invalid', 'no response', 'not reached']


def _strip_sas_comments(text: str) -> str:
    """Remove SAS /* ... */ block comments while preserving quoted strings."""
    out: List[str] = []
    i, n = 0, len(text)
    quote: Optional[str] = None
    while i < n:
        ch = text[i]
        if quote is not None:
            out.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    out.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                break
            out.append(" ")
            i = end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_sas_statements(text: str) -> List[str]:
    """Split SAS code into semicolon-terminated statements without splitting inside quotes."""
    statements: List[str] = []
    buf: List[str] = []
    i, n = 0, len(text)
    quote: Optional[str] = None
    while i < n:
        ch = text[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    buf.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
        elif ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def _parse_value_pairs(body: str) -> List[Tuple[str, str]]:
    """Parse quote-aware `key = "label"` pairs inside a SAS `value` block."""
    pairs: List[Tuple[str, str]] = []
    i, n = 0, len(body)
    while i < n:
        while i < n and body[i].isspace():
            i += 1
        if i >= n:
            break

        # Scan key up to unquoted '='
        key_buf: List[str] = []
        quote: Optional[str] = None
        found_eq = False
        while i < n:
            ch = body[i]
            if quote is not None:
                key_buf.append(ch)
                if ch == quote:
                    if i + 1 < n and body[i + 1] == quote:
                        key_buf.append(body[i + 1])
                        i += 2
                        continue
                    quote = None
                i += 1
            elif ch in ("'", '"'):
                quote = ch
                key_buf.append(ch)
                i += 1
            elif ch == "=":
                found_eq = True
                i += 1
                break
            else:
                key_buf.append(ch)
                i += 1

        if not found_eq:
            break

        while i < n and body[i].isspace():
            i += 1
        if i >= n:
            break

        # Scan label (quoted string with SAS doubled-quote unescaping, or unquoted token)
        if body[i] in ("'", '"'):
            q = body[i]
            i += 1
            val_buf: List[str] = []
            while i < n:
                ch = body[i]
                if ch == q:
                    if i + 1 < n and body[i + 1] == q:
                        val_buf.append(q)
                        i += 2
                        continue
                    i += 1
                    break
                val_buf.append(ch)
                i += 1
            raw_v = "".join(val_buf).strip()
        else:
            val_buf = []
            while i < n and not body[i].isspace():
                val_buf.append(body[i])
                i += 1
            raw_v = "".join(val_buf).strip()

        raw_k = "".join(key_buf).strip().strip("'").strip('"')
        if raw_k:
            pairs.append((raw_k, raw_v))
    return pairs


def _try_float(val: str) -> Optional[float]:
    try:
        parsed = float(val)
        return parsed if parsed == parsed and abs(parsed) != float("inf") else None
    except ValueError:
        return None


class PISAMetadataExplorer:
    """
    Parses and explores official OECD PISA metadata directly from SAS files.
    """

    def __init__(
        self,
        sas_data_path: str = "data/raw/CY08MSP_STU_QQQ.SAS7BDAT",
        sas_format_path: str = "data/raw/CY08MSP_STU_QQQ.FORMAT.SAS",
        cache_path: str = "data/interim/pisa_metadata_dictionary.json"
    ):
        self.sas_data_path = sas_data_path
        self.sas_format_path = sas_format_path
        self.cache_path = cache_path
        self.dictionary: Dict[str, Dict[str, Any]] = {}

    def parse_formats(self) -> tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
        """Parses PROC FORMAT value definitions and all FORMAT variable mappings."""
        if not os.path.exists(self.sas_format_path):
            raise FileNotFoundError(f"Format file not found at: {self.sas_format_path}")

        logger.info(f"Parsing SAS format definitions from {self.sas_format_path}...")
        with open(self.sas_format_path, "r", encoding="latin1") as f:
            text = _strip_sas_comments(f.read())

        format_defs: Dict[str, Dict[str, Any]] = {}
        var_to_format: Dict[str, str] = {}

        value_header = re.compile(r"^value\s+(\$?\s*\w+)\b(.*)$", re.DOTALL | re.IGNORECASE)
        format_header = re.compile(r"^format\b(.*)$", re.DOTALL | re.IGNORECASE)

        for stmt in _split_sas_statements(text):
            m_val = value_header.match(stmt)
            if m_val:
                fmt_name = m_val.group(1).upper().replace(" ", "")
                body = m_val.group(2).strip()

                categories: Dict[str, str] = {}
                missing_codes: Dict[str, str] = {}
                for raw_k, raw_v in _parse_value_pairs(body):
                    if any(term in raw_v.lower() for term in MISSING_TERMS):
                        missing_codes[raw_k] = raw_v
                    else:
                        categories[raw_k] = raw_v

                format_defs[fmt_name] = {
                    "categories": categories,
                    "missing_codes": missing_codes,
                    "is_missing_only": len(categories) == 0,
                }
                continue

            m_fmt = format_header.match(stmt)
            if m_fmt:
                tokens = m_fmt.group(1).split()
                pending_vars: List[str] = []
                for tok in tokens:
                    if "." in tok:
                        fmt_ref = tok.rstrip(".").upper().replace(" ", "")
                        for var_name in pending_vars:
                            var_to_format[var_name] = fmt_ref
                        pending_vars = []
                    else:
                        pending_vars.append(tok.upper())

        logger.info(f"Parsed {len(format_defs)} format definitions and {len(var_to_format)} variable mappings.")
        return format_defs, var_to_format

    def build_dictionary(self, force_reload: bool = False) -> Dict[str, Dict[str, Any]]:
        """
        Builds the unified dictionary combining SAS7BDAT metadata and SAS format definitions.
        Uses cached JSON if available to avoid re-reading 4GB SAS header.
        """
        if not force_reload and os.path.exists(self.cache_path):
            logger.info(f"Loading metadata dictionary from cache: {self.cache_path}")
            with open(self.cache_path, "r", encoding="utf-8") as f:
                self.dictionary = json.load(f)
            return self.dictionary

        format_defs, var_to_format = self.parse_formats()

        logger.info(f"Reading SAS7BDAT column metadata from {self.sas_data_path}...")
        _, meta = pyreadstat.read_sas7bdat(self.sas_data_path, metadataonly=True)

        dictionary = {}

        for col in meta.column_names:
            col_upper = col.upper()
            label = meta.column_names_to_labels.get(col, "")
            raw_type = meta.readstat_variable_types.get(col, "unknown")
            storage_width = meta.variable_storage_width.get(col, 0)

            fmt_name = var_to_format.get(col_upper)
            clean_fmt = fmt_name.lstrip("$") if fmt_name else None

            fdef = None
            if fmt_name:
                fdef = format_defs.get(fmt_name) or format_defs.get(clean_fmt) or format_defs.get("$" + clean_fmt)

            # Determine official variable type
            if col_upper.startswith("PV"):
                var_type = "plausible_value"
            elif col_upper.startswith("W_") or "SENWT" in col_upper:
                var_type = "survey_weight"
            elif col_upper in _ADMIN_VARS_UPPER:
                var_type = "identifier_admin"
            elif col_upper in KNOWN_NOMINALS:
                var_type = "nominal"
            elif col_upper == "GRADE":
                var_type = "ordinal"
            elif fdef is not None and fdef["is_missing_only"]:
                # Formats like TEACHSUPF, STUBMIF, WB156Q01HAF that only mark missing codes for continuous scales
                var_type = "continuous_scale"
            elif fdef is not None and len(fdef["categories"]) > 0:
                # Categorical with defined substantive categories
                cats = fdef["categories"]
                n_cats = len(cats)
                if n_cats == 2:
                    num_keys = [_try_float(k) for k in cats.keys()]
                    if all(v is not None for v in num_keys) and abs(num_keys[1] - num_keys[0]) > 1.0:
                        var_type = "ordinal"
                    else:
                        var_type = "binary"
                else:
                    cats_text = " ".join(cats.values())
                    if ORDINAL_PATTERN.search(cats_text):
                        var_type = "ordinal"
                    elif all(c.strip().isdigit() for c in cats.values()):
                        var_type = "ordinal"
                    else:
                        var_type = "nominal"
            elif str(raw_type).lower() == "double":
                var_type = "continuous_scale"
            else:
                logger.warning(
                    f"Variable '{col}' (format={fmt_name}, storage={raw_type}) cannot be deterministically mapped. "
                    f"Classifying as 'unknown'."
                )
                var_type = "unknown"

            dictionary[col] = {
                "name": col,
                "label": label,
                "variable_type": var_type,
                "storage_type": raw_type,
                "storage_width": storage_width,
                "format_name": fmt_name,
                "categories": fdef["categories"] if fdef else {},
                "missing_codes": fdef["missing_codes"] if fdef else {},
            }

        self.dictionary = dictionary

        # Save to cache atomically
        cache_file = Path(self.cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temp_cache = cache_file.with_suffix(cache_file.suffix + ".tmp")
        with open(temp_cache, "w", encoding="utf-8") as f:
            json.dump(dictionary, f, indent=2, ensure_ascii=False)
        temp_cache.replace(cache_file)
        logger.info(f"Cached metadata dictionary to {self.cache_path} ({len(dictionary)} variables).")

        return self.dictionary

    def get_variable(self, var_name: str) -> Optional[Dict[str, Any]]:
        """Returns metadata info for a specific variable."""
        if not self.dictionary:
            self.build_dictionary()
        return self.dictionary.get(var_name) or self.dictionary.get(var_name.upper())

    def search(self, query: str) -> pd.DataFrame:
        """Search variables by keyword across variable name and question label."""
        if not self.dictionary:
            self.build_dictionary()

        q = query.lower()
        matches = []
        for v in self.dictionary.values():
            if q in v["name"].lower() or q in v["label"].lower():
                matches.append({
                    "name": v["name"],
                    "variable_type": v["variable_type"],
                    "label": v["label"],
                    "format": v["format_name"],
                    "num_categories": len(v["categories"]),
                })
        return pd.DataFrame(matches)

    def get_columns_by_type(self, var_type: str) -> List[str]:
        """Returns all column names of a specific type (e.g. 'ordinal', 'continuous_scale', etc.)."""
        if not self.dictionary:
            self.build_dictionary()
        return [name for name, v in self.dictionary.items() if v["variable_type"] == var_type]

    def to_dataframe(self) -> pd.DataFrame:
        """Exports the entire metadata dictionary as a Pandas DataFrame."""
        if not self.dictionary:
            self.build_dictionary()
        rows = []
        for v in self.dictionary.values():
            rows.append({
                "name": v["name"],
                "variable_type": v["variable_type"],
                "label": v["label"],
                "storage_type": v["storage_type"],
                "format_name": v["format_name"],
                "num_categories": len(v["categories"]),
                "categories_preview": str(list(v["categories"].items())[:3]) if v["categories"] else "",
                "missing_codes": str(list(v["missing_codes"].items())) if v["missing_codes"] else "",
            })
        return pd.DataFrame(rows)

    def get_missing_codes(self, var_name: str) -> set:
        """Returns set of numeric missing codes declared in the SAS format for this variable."""
        var_info = self.get_variable(var_name)
        if not var_info or not var_info.get("missing_codes"):
            return set()
        codes = set()
        for k in var_info["missing_codes"].keys():
            clean_k = str(k).strip("'\"")
            codes.add(clean_k)
            try:
                f_val = float(clean_k)
                codes.add(f_val)
                if f_val.is_integer():
                    codes.add(int(f_val))
            except ValueError:
                pass
        return codes

    def get_schema_categorization(
        self,
        columns: List[str],
        ignore_cols: Optional[Iterable[str]] = None,
    ) -> Dict[str, List[str]]:
        """
        Categorizes a list of feature column names into:
        - nominal_cols
        - ordinal_discrete_cols
        - binary_cols
        - continuous_cols
        - other_cols
        """
        if not self.dictionary:
            self.build_dictionary()

        ignored = set(ignore_cols) if ignore_cols is not None else set()
        nominal_cols = []
        ordinal_discrete_cols = []
        binary_cols = []
        continuous_cols = []
        other_cols = []

        for col in columns:
            if col in ignored:
                continue
            v = self.dictionary.get(col) or self.dictionary.get(col.upper())
            if v is None:
                other_cols.append(col)
                continue
            v_type = v.get("variable_type")
            if v_type == "nominal":
                nominal_cols.append(col)
            elif v_type == "ordinal":
                ordinal_discrete_cols.append(col)
            elif v_type == "binary":
                binary_cols.append(col)
            elif v_type == "continuous_scale":
                continuous_cols.append(col)
            else:
                other_cols.append(col)

        return {
            "nominal_cols": nominal_cols,
            "ordinal_discrete_cols": ordinal_discrete_cols,
            "binary_cols": binary_cols,
            "continuous_cols": continuous_cols,
            "other_cols": other_cols,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    explorer = PISAMetadataExplorer()
    df_meta = explorer.build_dictionary()
    print("\nSummary of Variable Types:")
    df_table = explorer.to_dataframe()
    print(df_table["variable_type"].value_counts())
