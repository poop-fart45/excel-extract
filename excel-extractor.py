from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

import io
import json

import pandas as pd
from pydantic import BaseModel


class ExcelQuoteExtractor:
    """
    Load an arbitrary .xlsx quote and turn it into a
    layout-agnostic JSON payload for LLM use.

    Main responsibilities:
    - Read all sheets
    - Clean / normalize them
    - Heuristically detect table-like regions (for line items)
    - Build LLM prompts for summary + structured extraction
    """

    def __init__(
        self,
        max_rows_per_sheet: int = 500,
        max_cells_for_llm: int = 5_000,
        min_table_rows: int = 3,
        min_table_cols: int = 3,
    ) -> None:
        self.max_rows_per_sheet = max_rows_per_sheet
        self.max_cells_for_llm = max_cells_for_llm
        self.min_table_rows = min_table_rows
        self.min_table_cols = min_table_cols

    # ---------- PUBLIC API ----------

    def load_workbook(
        self,
        file_obj: io.BytesIO | io.BufferedReader | Any,
    ) -> Dict[str, pd.DataFrame]:
        """
        Given a file-like object for a .xlsx file, return
        {sheet_name: cleaned_dataframe}.
        """
        # Read all sheets at once
        sheets: Dict[str, pd.DataFrame] = pd.read_excel(
            file_obj,
            sheet_name=None,          # dict of DataFrames
            engine="openpyxl",
        )

        cleaned: Dict[str, pd.DataFrame] = {}
        for name, df in sheets.items():
            df = self._clean_sheet(df)
            if df.shape[0] == 0 or df.shape[1] == 0:
                continue
            cleaned[name] = df

        return cleaned

    def to_llm_payload(
        self,
        sheets: Dict[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """
        Convert workbook into a JSON-serializable payload:
        - full (truncated) rows per sheet
        - heuristic candidate tables that probably contain line items
        - "notes" cells likely holding metadata (top/bottom areas)
        """
        sheet_payloads: List[Dict[str, Any]] = []
        candidate_tables: List[Dict[str, Any]] = []
        notes: List[Dict[str, Any]] = []

        total_cells = 0

        for sheet_name, df in sheets.items():
            df_trunc = df.head(self.max_rows_per_sheet)
            nrows, ncols = df_trunc.shape

            # Estimate cells and enforce max_cells_for_llm
            cells_here = nrows * ncols
            if total_cells + cells_here > self.max_cells_for_llm:
                # reduce rows to stay under limit
                allowed_cells = max(self.max_cells_for_llm - total_cells, 0)
                if allowed_cells <= 0:
                    # no more budget; skip this sheet
                    break
                max_rows_for_sheet = max(allowed_cells // max(ncols, 1), 0)
                df_trunc = df_trunc.head(max_rows_for_sheet)
                nrows, ncols = df_trunc.shape
                cells_here = nrows * ncols

            total_cells += cells_here

            # Convert rows to JSON-friendly format
            rows_as_lists = df_trunc.astype(object).where(
                pd.notna(df_trunc), None
            ).values.tolist()

            sheet_payloads.append(
                {
                    "name": sheet_name,
                    "nrows": int(nrows),
                    "ncols": int(ncols),
                    "rows": rows_as_lists,
                }
            )

            # Heuristic: detect candidate tables
            tables_for_sheet = self._find_candidate_tables(df_trunc)
            for t in tables_for_sheet:
                t["sheet"] = sheet_name
                candidate_tables.append(t)

            # Heuristic: notes from top 5 rows and bottom 5 rows
            notes.extend(self._extract_notes_from_sheet(sheet_name, df_trunc))

        return {
            "sheets": sheet_payloads,
            "candidate_tables": candidate_tables,
            "notes": notes,
        }

    def build_summary_prompt(
        self,
        payload: Dict[str, Any],
    ) -> str:
        """
        Construct a prompt asking the LLM to summarize the quote.
        """
        payload_json = json.dumps(payload, ensure_ascii=False)

        return (
            "You are an expert purchasing and procurement assistant.\n\n"
            "You are given the contents of one or more Excel sheets that together "
            "represent a supplier quote. Suppliers may use arbitrary layouts, "
            "merged cells, missing headers, and multiple sheets.\n\n"
            "Your task:\n"
            "- Summarize what is being quoted.\n"
            "- List the main products or services, including approximate quantities and prices.\n"
            "- Call out currency, total price(s), taxes, discounts, and validity dates if present.\n"
            "- Mention any important terms or notes.\n\n"
            "Be concise but complete. Use bullet points where helpful.\n\n"
            "Here is the structured representation of the Excel workbook as JSON:\n\n"
            f"{payload_json}\n\n"
            "Now provide the summary."
        )

    def build_extraction_prompt(
        self,
        payload: Dict[str, Any],
        model_schema: Type[BaseModel],
    ) -> str:
        """
        Construct a prompt asking the LLM to output ONLY JSON that conforms
        to the given Pydantic model.
        """
        payload_json = json.dumps(payload, ensure_ascii=False)

        # You can switch to model_json_schema() depending on Pydantic version
        schema = model_schema.model_json_schema()
        schema_json = json.dumps(schema, ensure_ascii=False)

        return (
            "You are an expert data extraction system for supplier quotes.\n\n"
            "You are given the contents of one or more Excel sheets that together "
            "represent a supplier quote. Layout, headers, and formatting are "
            "unpredictable; you must infer the meaning from context.\n\n"
            "Your job is to extract structured data matching the following JSON schema.\n"
            "The schema corresponds exactly to the object you must output.\n\n"
            "JSON SCHEMA (for the object to output):\n"
            f"{schema_json}\n\n"
            "IMPORTANT RULES:\n"
            "- Output MUST be valid JSON that can be parsed without errors.\n"
            "- Do NOT include comments or explanations, only the JSON object.\n"
            "- If a field is missing in the quote, set it to null or an empty list, "
            "according to the schema.\n"
            "- For line items, try your best to infer part numbers, descriptions, "
            "quantities, unit prices, extended prices, and currency.\n\n"
            "Here is the structured representation of the Excel workbook as JSON:\n"
            f"{payload_json}\n\n"
            "Now output ONLY the JSON object that conforms to the schema."
        )

    # ---------- INTERNAL HELPERS ----------

    def _clean_sheet(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Basic cleaning to make downstream heuristics behave:
        - Drop fully empty rows/cols
        - Strip whitespace from string values
        """
        # Drop completely empty rows/columns
        df = df.dropna(how="all").dropna(axis=1, how="all")

        if df.empty:
            return df

        # Reset index so row numbers are compact
        df = df.reset_index(drop=True)

        # Strip whitespace from strings
        def _strip(val: Any) -> Any:
            if isinstance(val, str):
                s = val.strip()
                return s if s != "" else None
            return val

        df = df.applymap(_strip)
        return df

    def _find_candidate_tables(
        self,
        df: pd.DataFrame,
    ) -> List[Dict[str, Any]]:
        """
        Very simple heuristic: treat the whole cleaned sheet as one candidate table
        if it looks roughly tabular (enough rows & columns, some numeric content).
        You can refine this later if needed.
        """
        nrows, ncols = df.shape
        if nrows < self.min_table_rows or ncols < self.min_table_cols:
            return []

        # Check if at least one column is mostly numeric, and one mostly text-ish
        numeric_like_cols = 0
        text_like_cols = 0

        for col in df.columns:
            series = df[col].dropna()
            if series.empty:
                continue
            numeric_fraction = pd.to_numeric(
                series, errors="coerce"
            ).notna().mean()
            # Heuristic thresholds; can be tuned
            if numeric_fraction >= 0.6:
                numeric_like_cols += 1
            elif numeric_fraction <= 0.2:
                text_like_cols += 1

        looks_tabular = numeric_like_cols >= 1 and text_like_cols >= 1
        if not looks_tabular:
            return []

        # Treat the entire (truncated) sheet as a single candidate table
        rows_as_lists = df.astype(object).where(
            pd.notna(df), None
        ).values.tolist()

        return [
            {
                "start_row": 0,
                "end_row": int(nrows) - 1,
                "start_col": 0,
                "end_col": int(ncols) - 1,
                "nrows": int(nrows),
                "ncols": int(ncols),
                "rows": rows_as_lists,
                "reason": (
                    "Sheet appears to contain a table with both numeric and "
                    "text-like columns; likely line items."
                ),
            }
        ]

    def _extract_notes_from_sheet(
        self,
        sheet_name: str,
        df: pd.DataFrame,
        head_rows: int = 5,
        tail_rows: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Grab cells from the top and bottom of the sheet as 'notes'
        (often where quote numbers, supplier info, and totals live).
        """
        notes: List[Dict[str, Any]] = []

        def _collect_block(start: int, end: int) -> None:
            block = df.iloc[start:end]
            for r_idx, row in block.iterrows():
                for c_idx, val in enumerate(row):
                    if pd.isna(val):
                        continue
                    notes.append(
                        {
                            "sheet": sheet_name,
                            "row_index": int(r_idx),
                            "col_index": int(c_idx),
                            "value": val,
                        }
                    )

        nrows = df.shape[0]
        if nrows == 0:
            return notes

        # Top block
        top_end = min(head_rows, nrows)
        _collect_block(0, top_end)

        # Bottom block (avoid double-counting if overlap)
        if nrows > head_rows:
            bottom_start = max(nrows - tail_rows, top_end)
            _collect_block(bottom_start, nrows)

        return notes
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

import io
import json

import pandas as pd
from pydantic import BaseModel


class ExcelQuoteExtractor:
    """
    Load an arbitrary .xlsx quote and turn it into a
    layout-agnostic JSON payload for LLM use.

    Main responsibilities:
    - Read all sheets
    - Clean / normalize them
    - Heuristically detect table-like regions (for line items)
    - Build LLM prompts for summary + structured extraction
    """

    def __init__(
        self,
        max_rows_per_sheet: int = 500,
        max_cells_for_llm: int = 5_000,
        min_table_rows: int = 3,
        min_table_cols: int = 3,
    ) -> None:
        self.max_rows_per_sheet = max_rows_per_sheet
        self.max_cells_for_llm = max_cells_for_llm
        self.min_table_rows = min_table_rows
        self.min_table_cols = min_table_cols

    # ---------- PUBLIC API ----------

    def load_workbook(
        self,
        file_obj: io.BytesIO | io.BufferedReader | Any,
    ) -> Dict[str, pd.DataFrame]:
        """
        Given a file-like object for a .xlsx file, return
        {sheet_name: cleaned_dataframe}.
        """
        # Read all sheets at once
        sheets: Dict[str, pd.DataFrame] = pd.read_excel(
            file_obj,
            sheet_name=None,          # dict of DataFrames
            engine="openpyxl",
        )

        cleaned: Dict[str, pd.DataFrame] = {}
        for name, df in sheets.items():
            df = self._clean_sheet(df)
            if df.shape[0] == 0 or df.shape[1] == 0:
                continue
            cleaned[name] = df

        return cleaned

    def to_llm_payload(
        self,
        sheets: Dict[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """
        Convert workbook into a JSON-serializable payload:
        - full (truncated) rows per sheet
        - heuristic candidate tables that probably contain line items
        - "notes" cells likely holding metadata (top/bottom areas)
        """
        sheet_payloads: List[Dict[str, Any]] = []
        candidate_tables: List[Dict[str, Any]] = []
        notes: List[Dict[str, Any]] = []

        total_cells = 0

        for sheet_name, df in sheets.items():
            df_trunc = df.head(self.max_rows_per_sheet)
            nrows, ncols = df_trunc.shape

            # Estimate cells and enforce max_cells_for_llm
            cells_here = nrows * ncols
            if total_cells + cells_here > self.max_cells_for_llm:
                # reduce rows to stay under limit
                allowed_cells = max(self.max_cells_for_llm - total_cells, 0)
                if allowed_cells <= 0:
                    # no more budget; skip this sheet
                    break
                max_rows_for_sheet = max(allowed_cells // max(ncols, 1), 0)
                df_trunc = df_trunc.head(max_rows_for_sheet)
                nrows, ncols = df_trunc.shape
                cells_here = nrows * ncols

            total_cells += cells_here

            # Convert rows to JSON-friendly format
            rows_as_lists = df_trunc.astype(object).where(
                pd.notna(df_trunc), None
            ).values.tolist()

            sheet_payloads.append(
                {
                    "name": sheet_name,
                    "nrows": int(nrows),
                    "ncols": int(ncols),
                    "rows": rows_as_lists,
                }
            )

            # Heuristic: detect candidate tables
            tables_for_sheet = self._find_candidate_tables(df_trunc)
            for t in tables_for_sheet:
                t["sheet"] = sheet_name
                candidate_tables.append(t)

            # Heuristic: notes from top 5 rows and bottom 5 rows
            notes.extend(self._extract_notes_from_sheet(sheet_name, df_trunc))

        return {
            "sheets": sheet_payloads,
            "candidate_tables": candidate_tables,
            "notes": notes,
        }

    def build_summary_prompt(
        self,
        payload: Dict[str, Any],
    ) -> str:
        """
        Construct a prompt asking the LLM to summarize the quote.
        """
        payload_json = json.dumps(payload, ensure_ascii=False)

        return (
            "You are an expert purchasing and procurement assistant.\n\n"
            "You are given the contents of one or more Excel sheets that together "
            "represent a supplier quote. Suppliers may use arbitrary layouts, "
            "merged cells, missing headers, and multiple sheets.\n\n"
            "Your task:\n"
            "- Summarize what is being quoted.\n"
            "- List the main products or services, including approximate quantities and prices.\n"
            "- Call out currency, total price(s), taxes, discounts, and validity dates if present.\n"
            "- Mention any important terms or notes.\n\n"
            "Be concise but complete. Use bullet points where helpful.\n\n"
            "Here is the structured representation of the Excel workbook as JSON:\n\n"
            f"{payload_json}\n\n"
            "Now provide the summary."
        )

    def build_extraction_prompt(
        self,
        payload: Dict[str, Any],
        model_schema: Type[BaseModel],
    ) -> str:
        """
        Construct a prompt asking the LLM to output ONLY JSON that conforms
        to the given Pydantic model.
        """
        payload_json = json.dumps(payload, ensure_ascii=False)

        # You can switch to model_json_schema() depending on Pydantic version
        schema = model_schema.model_json_schema()
        schema_json = json.dumps(schema, ensure_ascii=False)

        return (
            "You are an expert data extraction system for supplier quotes.\n\n"
            "You are given the contents of one or more Excel sheets that together "
            "represent a supplier quote. Layout, headers, and formatting are "
            "unpredictable; you must infer the meaning from context.\n\n"
            "Your job is to extract structured data matching the following JSON schema.\n"
            "The schema corresponds exactly to the object you must output.\n\n"
            "JSON SCHEMA (for the object to output):\n"
            f"{schema_json}\n\n"
            "IMPORTANT RULES:\n"
            "- Output MUST be valid JSON that can be parsed without errors.\n"
            "- Do NOT include comments or explanations, only the JSON object.\n"
            "- If a field is missing in the quote, set it to null or an empty list, "
            "according to the schema.\n"
            "- For line items, try your best to infer part numbers, descriptions, "
            "quantities, unit prices, extended prices, and currency.\n\n"
            "Here is the structured representation of the Excel workbook as JSON:\n"
            f"{payload_json}\n\n"
            "Now output ONLY the JSON object that conforms to the schema."
        )

    # ---------- INTERNAL HELPERS ----------

    def _clean_sheet(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Basic cleaning to make downstream heuristics behave:
        - Drop fully empty rows/cols
        - Strip whitespace from string values
        """
        # Drop completely empty rows/columns
        df = df.dropna(how="all").dropna(axis=1, how="all")

        if df.empty:
            return df

        # Reset index so row numbers are compact
        df = df.reset_index(drop=True)

        # Strip whitespace from strings
        def _strip(val: Any) -> Any:
            if isinstance(val, str):
                s = val.strip()
                return s if s != "" else None
            return val

        df = df.applymap(_strip)
        return df

    def _find_candidate_tables(
        self,
        df: pd.DataFrame,
    ) -> List[Dict[str, Any]]:
        """
        Very simple heuristic: treat the whole cleaned sheet as one candidate table
        if it looks roughly tabular (enough rows & columns, some numeric content).
        You can refine this later if needed.
        """
        nrows, ncols = df.shape
        if nrows < self.min_table_rows or ncols < self.min_table_cols:
            return []

        # Check if at least one column is mostly numeric, and one mostly text-ish
        numeric_like_cols = 0
        text_like_cols = 0

        for col in df.columns:
            series = df[col].dropna()
            if series.empty:
                continue
            numeric_fraction = pd.to_numeric(
                series, errors="coerce"
            ).notna().mean()
            # Heuristic thresholds; can be tuned
            if numeric_fraction >= 0.6:
                numeric_like_cols += 1
            elif numeric_fraction <= 0.2:
                text_like_cols += 1

        looks_tabular = numeric_like_cols >= 1 and text_like_cols >= 1
        if not looks_tabular:
            return []

        # Treat the entire (truncated) sheet as a single candidate table
        rows_as_lists = df.astype(object).where(
            pd.notna(df), None
        ).values.tolist()

        return [
            {
                "start_row": 0,
                "end_row": int(nrows) - 1,
                "start_col": 0,
                "end_col": int(ncols) - 1,
                "nrows": int(nrows),
                "ncols": int(ncols),
                "rows": rows_as_lists,
                "reason": (
                    "Sheet appears to contain a table with both numeric and "
                    "text-like columns; likely line items."
                ),
            }
        ]

    def _extract_notes_from_sheet(
        self,
        sheet_name: str,
        df: pd.DataFrame,
        head_rows: int = 5,
        tail_rows: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Grab cells from the top and bottom of the sheet as 'notes'
        (often where quote numbers, supplier info, and totals live).
        """
        notes: List[Dict[str, Any]] = []

        def _collect_block(start: int, end: int) -> None:
            block = df.iloc[start:end]
            for r_idx, row in block.iterrows():
                for c_idx, val in enumerate(row):
                    if pd.isna(val):
                        continue
                    notes.append(
                        {
                            "sheet": sheet_name,
                            "row_index": int(r_idx),
                            "col_index": int(c_idx),
                            "value": val,
                        }
                    )

        nrows = df.shape[0]
        if nrows == 0:
            return notes

        # Top block
        top_end = min(head_rows, nrows)
        _collect_block(0, top_end)

        # Bottom block (avoid double-counting if overlap)
        if nrows > head_rows:
            bottom_start = max(nrows - tail_rows, top_end)
            _collect_block(bottom_start, nrows)

        return notes
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

import io
import json

import pandas as pd
from pydantic import BaseModel


class ExcelQuoteExtractor:
    """
    Load an arbitrary .xlsx quote and turn it into a
    layout-agnostic JSON payload for LLM use.

    Main responsibilities:
    - Read all sheets
    - Clean / normalize them
    - Heuristically detect table-like regions (for line items)
    - Build LLM prompts for summary + structured extraction
    """

    def __init__(
        self,
        max_rows_per_sheet: int = 500,
        max_cells_for_llm: int = 5_000,
        min_table_rows: int = 3,
        min_table_cols: int = 3,
    ) -> None:
        self.max_rows_per_sheet = max_rows_per_sheet
        self.max_cells_for_llm = max_cells_for_llm
        self.min_table_rows = min_table_rows
        self.min_table_cols = min_table_cols

    # ---------- PUBLIC API ----------

    def load_workbook(
        self,
        file_obj: io.BytesIO | io.BufferedReader | Any,
    ) -> Dict[str, pd.DataFrame]:
        """
        Given a file-like object for a .xlsx file, return
        {sheet_name: cleaned_dataframe}.
        """
        # Read all sheets at once
        sheets: Dict[str, pd.DataFrame] = pd.read_excel(
            file_obj,
            sheet_name=None,          # dict of DataFrames
            engine="openpyxl",
        )

        cleaned: Dict[str, pd.DataFrame] = {}
        for name, df in sheets.items():
            df = self._clean_sheet(df)
            if df.shape[0] == 0 or df.shape[1] == 0:
                continue
            cleaned[name] = df

        return cleaned

    def to_llm_payload(
        self,
        sheets: Dict[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """
        Convert workbook into a JSON-serializable payload:
        - full (truncated) rows per sheet
        - heuristic candidate tables that probably contain line items
        - "notes" cells likely holding metadata (top/bottom areas)
        """
        sheet_payloads: List[Dict[str, Any]] = []
        candidate_tables: List[Dict[str, Any]] = []
        notes: List[Dict[str, Any]] = []

        total_cells = 0

        for sheet_name, df in sheets.items():
            df_trunc = df.head(self.max_rows_per_sheet)
            nrows, ncols = df_trunc.shape

            # Estimate cells and enforce max_cells_for_llm
            cells_here = nrows * ncols
            if total_cells + cells_here > self.max_cells_for_llm:
                # reduce rows to stay under limit
                allowed_cells = max(self.max_cells_for_llm - total_cells, 0)
                if allowed_cells <= 0:
                    # no more budget; skip this sheet
                    break
                max_rows_for_sheet = max(allowed_cells // max(ncols, 1), 0)
                df_trunc = df_trunc.head(max_rows_for_sheet)
                nrows, ncols = df_trunc.shape
                cells_here = nrows * ncols

            total_cells += cells_here

            # Convert rows to JSON-friendly format
            rows_as_lists = df_trunc.astype(object).where(
                pd.notna(df_trunc), None
            ).values.tolist()

            sheet_payloads.append(
                {
                    "name": sheet_name,
                    "nrows": int(nrows),
                    "ncols": int(ncols),
                    "rows": rows_as_lists,
                }
            )

            # Heuristic: detect candidate tables
            tables_for_sheet = self._find_candidate_tables(df_trunc)
            for t in tables_for_sheet:
                t["sheet"] = sheet_name
                candidate_tables.append(t)

            # Heuristic: notes from top 5 rows and bottom 5 rows
            notes.extend(self._extract_notes_from_sheet(sheet_name, df_trunc))

        return {
            "sheets": sheet_payloads,
            "candidate_tables": candidate_tables,
            "notes": notes,
        }

    def build_summary_prompt(
        self,
        payload: Dict[str, Any],
    ) -> str:
        """
        Construct a prompt asking the LLM to summarize the quote.
        """
        payload_json = json.dumps(payload, ensure_ascii=False)

        return (
            "You are an expert purchasing and procurement assistant.\n\n"
            "You are given the contents of one or more Excel sheets that together "
            "represent a supplier quote. Suppliers may use arbitrary layouts, "
            "merged cells, missing headers, and multiple sheets.\n\n"
            "Your task:\n"
            "- Summarize what is being quoted.\n"
            "- List the main products or services, including approximate quantities and prices.\n"
            "- Call out currency, total price(s), taxes, discounts, and validity dates if present.\n"
            "- Mention any important terms or notes.\n\n"
            "Be concise but complete. Use bullet points where helpful.\n\n"
            "Here is the structured representation of the Excel workbook as JSON:\n\n"
            f"{payload_json}\n\n"
            "Now provide the summary."
        )

    def build_extraction_prompt(
        self,
        payload: Dict[str, Any],
        model_schema: Type[BaseModel],
    ) -> str:
        """
        Construct a prompt asking the LLM to output ONLY JSON that conforms
        to the given Pydantic model.
        """
        payload_json = json.dumps(payload, ensure_ascii=False)

        # You can switch to model_json_schema() depending on Pydantic version
        schema = model_schema.model_json_schema()
        schema_json = json.dumps(schema, ensure_ascii=False)

        return (
            "You are an expert data extraction system for supplier quotes.\n\n"
            "You are given the contents of one or more Excel sheets that together "
            "represent a supplier quote. Layout, headers, and formatting are "
            "unpredictable; you must infer the meaning from context.\n\n"
            "Your job is to extract structured data matching the following JSON schema.\n"
            "The schema corresponds exactly to the object you must output.\n\n"
            "JSON SCHEMA (for the object to output):\n"
            f"{schema_json}\n\n"
            "IMPORTANT RULES:\n"
            "- Output MUST be valid JSON that can be parsed without errors.\n"
            "- Do NOT include comments or explanations, only the JSON object.\n"
            "- If a field is missing in the quote, set it to null or an empty list, "
            "according to the schema.\n"
            "- For line items, try your best to infer part numbers, descriptions, "
            "quantities, unit prices, extended prices, and currency.\n\n"
            "Here is the structured representation of the Excel workbook as JSON:\n"
            f"{payload_json}\n\n"
            "Now output ONLY the JSON object that conforms to the schema."
        )

    # ---------- INTERNAL HELPERS ----------

    def _clean_sheet(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Basic cleaning to make downstream heuristics behave:
        - Drop fully empty rows/cols
        - Strip whitespace from string values
        """
        # Drop completely empty rows/columns
        df = df.dropna(how="all").dropna(axis=1, how="all")

        if df.empty:
            return df

        # Reset index so row numbers are compact
        df = df.reset_index(drop=True)

        # Strip whitespace from strings
        def _strip(val: Any) -> Any:
            if isinstance(val, str):
                s = val.strip()
                return s if s != "" else None
            return val

        df = df.applymap(_strip)
        return df

    def _find_candidate_tables(
        self,
        df: pd.DataFrame,
    ) -> List[Dict[str, Any]]:
        """
        Very simple heuristic: treat the whole cleaned sheet as one candidate table
        if it looks roughly tabular (enough rows & columns, some numeric content).
        You can refine this later if needed.
        """
        nrows, ncols = df.shape
        if nrows < self.min_table_rows or ncols < self.min_table_cols:
            return []

        # Check if at least one column is mostly numeric, and one mostly text-ish
        numeric_like_cols = 0
        text_like_cols = 0

        for col in df.columns:
            series = df[col].dropna()
            if series.empty:
                continue
            numeric_fraction = pd.to_numeric(
                series, errors="coerce"
            ).notna().mean()
            # Heuristic thresholds; can be tuned
            if numeric_fraction >= 0.6:
                numeric_like_cols += 1
            elif numeric_fraction <= 0.2:
                text_like_cols += 1

        looks_tabular = numeric_like_cols >= 1 and text_like_cols >= 1
        if not looks_tabular:
            return []

        # Treat the entire (truncated) sheet as a single candidate table
        rows_as_lists = df.astype(object).where(
            pd.notna(df), None
        ).values.tolist()

        return [
            {
                "start_row": 0,
                "end_row": int(nrows) - 1,
                "start_col": 0,
                "end_col": int(ncols) - 1,
                "nrows": int(nrows),
                "ncols": int(ncols),
                "rows": rows_as_lists,
                "reason": (
                    "Sheet appears to contain a table with both numeric and "
                    "text-like columns; likely line items."
                ),
            }
        ]

    def _extract_notes_from_sheet(
        self,
        sheet_name: str,
        df: pd.DataFrame,
        head_rows: int = 5,
        tail_rows: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Grab cells from the top and bottom of the sheet as 'notes'
        (often where quote numbers, supplier info, and totals live).
        """
        notes: List[Dict[str, Any]] = []

        def _collect_block(start: int, end: int) -> None:
            block = df.iloc[start:end]
            for r_idx, row in block.iterrows():
                for c_idx, val in enumerate(row):
                    if pd.isna(val):
                        continue
                    notes.append(
                        {
                            "sheet": sheet_name,
                            "row_index": int(r_idx),
                            "col_index": int(c_idx),
                            "value": val,
                        }
                    )

        nrows = df.shape[0]
        if nrows == 0:
            return notes

        # Top block
        top_end = min(head_rows, nrows)
        _collect_block(0, top_end)

        # Bottom block (avoid double-counting if overlap)
        if nrows > head_rows:
            bottom_start = max(nrows - tail_rows, top_end)
            _collect_block(bottom_start, nrows)

        return notes