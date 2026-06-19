"""
Document Processing Module
Handles PDF parsing, AI extraction, and data visualization
"""

import os
import re
import json
import hashlib
import tempfile
import pandas as pd
import plotly.graph_objects as go
from concurrent.futures import ThreadPoolExecutor
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from model_gateway import invoke_llm

# Module-level caches
_converter_cache = None
_file_cache = {}


def _get_converter():
    """Get or create the DocumentConverter instance (cached at module level)"""
    global _converter_cache
    if _converter_cache is None:
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True
        _converter_cache = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
    return _converter_cache


def clear_cache():
    """Clear the file processing cache"""
    global _file_cache
    _file_cache = {}


def _pdf_to_markdown(pdf_bytes: bytes) -> str:
    """
    Convert PDF bytes to markdown text using Docling.
    
    Args:
        pdf_bytes: Raw PDF file bytes
        
    Returns:
        Markdown text extracted from the PDF
    """
    converter = _get_converter()
    
    # Save to temp file (Docling requires file path)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    
    try:
        result = converter.convert(tmp_path)
        markdown_text = result.document.export_to_markdown()
        return markdown_text
    finally:
        os.unlink(tmp_path)


def _detect_doc_type(filename: str, text: str) -> str:
    """
    Detect document type using weighted keyword scoring.
    
    Args:
        filename: Name of the PDF file
        text: Extracted text content
        
    Returns:
        Document type: 'hotel', 'flight', 'meal', 'car', or 'generic'
    """
    keywords = {
        "hotel": ["hotel", "inn", "folio", "marriott", "hilton", "hyatt", "sheraton", 
                  "westin", "fairmont", "resort", "lodge", "accommodation", "room rate", 
                  "check-in", "check-out"],
        "flight": ["flight", "airline", "boarding", "airways", "airfare", "itinerary", 
                   "departure", "arrival", "seat", "gate"],
        "meal": ["meal", "restaurant", "food", "dining", "cafe", "bistro", "menu", 
                 "cuisine", "eatery", "tavern"],
        "car": ["car", "rental", "vehicle", "hertz", "avis", "enterprise", "budget rent", 
                "national car", "mileage", "odometer"]
    }
    
    filename_lower = filename.lower()
    text_lower = text.lower()
    
    scores = {}
    for doc_type, words in keywords.items():
        score = 0
        for word in words:
            # Filename matches weighted 3x
            if word in filename_lower:
                score += 3
            # Text matches weighted 1x
            if word in text_lower:
                score += 1
        scores[doc_type] = score
    
    # Return type with highest score, or 'generic' if all scores are 0
    max_score = max(scores.values())
    if max_score == 0:
        return "generic"
    
    return max(scores, key=scores.get)


def _extract_vendor_from_text(text: str) -> str:
    """
    Extract vendor name from document text.
    
    Args:
        text: Document text content
        
    Returns:
        Vendor name or "Unknown"
    """
    lines = text.split("\n")[:10]  # Check first 10 lines
    
    skip_keywords = ["invoice", "folio", "date", "page", "guest number", 
                     "charges", "credits", "description"]
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Skip lines with common header keywords
        if any(keyword in line.lower() for keyword in skip_keywords):
            continue
        
        # Return first line with letters and at least 3 characters
        if any(c.isalpha() for c in line) and len(line) >= 3:
            return line
    
    # Fallback: find first sequence of capitalized words
    for line in lines:
        words = line.split()
        capitalized = [w for w in words if w and w[0].isupper()]
        if len(capitalized) >= 2:
            return " ".join(capitalized)
    
    return "Unknown"


def _get_extraction_prompt(doc_type: str, text: str) -> str:
    """
    Generate the appropriate extraction prompt based on document type.
    
    Args:
        doc_type: Type of document (hotel, flight, meal, car, generic)
        text: Document text content
        
    Returns:
        Formatted prompt for the LLM
    """
    prompts = {
        "hotel": f"""Analyze this hotel invoice and extract all charges. Ignore any [image] tags.

STEP 1: Create a table with these columns separated by | (pipe):
Date | Vendor | Category | Description | Currency | Amount

Categories: Room, Food & Beverage, Parking, Spa & Wellness, Taxes & Fees, Telephone, Laundry, Minibar, Service Charge, Miscellaneous

Rules:
- One line per charge
- Date format: YYYY-MM-DD (or leave empty if not found)
- Amount: numeric only (no currency symbols)
- Include header row
- Use | to separate columns

Document:
{text}

Table:

STEP 2: Now convert the table above into a JSON array. Each row becomes a JSON object with these fields:
- date (from Date column)
- vendor (from Vendor column)
- doc_type (leave as empty string)
- category (from Category column)
- description (from Description column)
- currency (from Currency column)
- amount (from Amount column)
- confidence (set to 0.9)

Return ONLY the JSON array with no markdown, no code fences, no explanation:
[""",
        
        "flight": f"""Analyze this flight invoice and extract all charges. Ignore any [image] tags.

STEP 1: Create a table with these columns separated by | (pipe):
Date | Vendor | Category | Description | Currency | Amount

Categories: Airfare, Baggage Fee, Seat Upgrade, Travel Insurance, Change Fee, Taxes & Fees, Miscellaneous

Rules:
- One line per charge
- Date format: YYYY-MM-DD (or leave empty if not found)
- Amount: numeric only (no currency symbols)
- Include header row
- Use | to separate columns

Document:
{text}

Table:

STEP 2: Now convert the table above into a JSON array. Each row becomes a JSON object with these fields:
- date (from Date column)
- vendor (from Vendor column)
- doc_type (leave as empty string)
- category (from Category column)
- description (from Description column)
- currency (from Currency column)
- amount (from Amount column)
- confidence (set to 0.9)

Return ONLY the JSON array with no markdown, no code fences, no explanation:
[""",
        
        "meal": f"""Analyze this restaurant invoice and extract all charges. Ignore any [image] tags.

STEP 1: Create a table with these columns separated by | (pipe):
Date | Vendor | Category | Description | Currency | Amount

Categories: Breakfast, Lunch, Dinner, Coffee & Snacks, Alcohol, Taxes & Fees, Gratuity, Miscellaneous

Rules:
- One line per item/charge
- Date format: YYYY-MM-DD (or leave empty if not found)
- Amount: numeric only (no currency symbols)
- Include header row
- Use | to separate columns

Document:
{text}

Table:

STEP 2: Now convert the table above into a JSON array. Each row becomes a JSON object with these fields:
- date (from Date column)
- vendor (from Vendor column)
- doc_type (leave as empty string)
- category (from Category column)
- description (from Description column)
- currency (from Currency column)
- amount (from Amount column)
- confidence (set to 0.9)

Return ONLY the JSON array with no markdown, no code fences, no explanation:
[""",
        
        "car": f"""Analyze this car rental invoice and extract all charges. Ignore any [image] tags.

STEP 1: Create a table with these columns separated by | (pipe):
Date | Vendor | Category | Description | Currency | Amount

Categories: Base Rental, Fuel, Insurance, Toll Charges, GPS & Equipment, Taxes & Fees, Service Charge, Miscellaneous

Rules:
- One line per charge
- Date format: YYYY-MM-DD (or leave empty if not found)
- Amount: numeric only (no currency symbols)
- Include header row
- Use | to separate columns

Document:
{text}

Table:

STEP 2: Now convert the table above into a JSON array. Each row becomes a JSON object with these fields:
- date (from Date column)
- vendor (from Vendor column)
- doc_type (leave as empty string)
- category (from Category column)
- description (from Description column)
- currency (from Currency column)
- amount (from Amount column)
- confidence (set to 0.9)

Return ONLY the JSON array with no markdown, no code fences, no explanation:
["""
    }
    
    # Generic prompt for unknown types
    generic_prompt = f"""Analyze this invoice and extract all charges. Ignore any [image] tags.

STEP 1: Create a table with these columns separated by | (pipe):
Date | Vendor | Category | Description | Currency | Amount

Categories: Room, Food & Beverage, Parking, Airfare, Baggage Fee, Breakfast, Lunch, Dinner, Base Rental, Fuel, Insurance, Taxes & Fees, Miscellaneous

Rules:
- One line per charge
- Date format: YYYY-MM-DD (or leave empty if not found)
- Amount: numeric only (no currency symbols)
- Include header row
- Use | to separate columns

Document:
{text}

Table:

STEP 2: Now convert the table above into a JSON array. Each row becomes a JSON object with these fields:
- date (from Date column)
- vendor (from Vendor column)
- doc_type (leave as empty string)
- category (from Category column)
- description (from Description column)
- currency (from Currency column)
- amount (from Amount column)
- confidence (set to 0.9)

Return ONLY the JSON array with no markdown, no code fences, no explanation:
["""
    
    return prompts.get(doc_type, generic_prompt)


def _parse_amount(amount_str) -> float:
    """
    Parse amount string to float, handling various formats.
    
    Args:
        amount_str: Amount as string (may include currency symbols, separators)
        
    Returns:
        Parsed amount as positive float
    """
    if not amount_str or not isinstance(amount_str, str):
        return 0.0
    
    # Remove currency symbols
    amount_str = re.sub(r'[$€£¥₹]', '', amount_str)
    
    # Handle European format (comma as decimal separator)
    # e.g., "1.234,56" or "1,5"
    if ',' in amount_str and '.' in amount_str:
        # Both present: assume European (1.234,56)
        amount_str = amount_str.replace('.', '').replace(',', '.')
    elif ',' in amount_str:
        # Only comma: could be thousands or decimal
        # If there are digits after comma, treat as decimal
        if re.search(r',\d+$', amount_str):
            amount_str = amount_str.replace(',', '.')
        else:
            amount_str = amount_str.replace(',', '')
    else:
        # Only dots or neither: standard format
        amount_str = amount_str.replace(',', '')
    
    try:
        return abs(float(amount_str))
    except (ValueError, TypeError):
        return 0.0


def _parse_json_from_llm(llm_output: str) -> list:
    """
    Parse JSON array from LLM output using multiple strategies.
    
    Args:
        llm_output: Raw output from the LLM
        
    Returns:
        List of dictionaries (expense records)
    """
    # Prepend "[" since prompt ends with "["
    llm_output = "[" + llm_output
    
    # Remove markdown code fences
    llm_output = re.sub(r'```json\s*', '', llm_output)
    llm_output = re.sub(r'```\s*', '', llm_output)
    llm_output = llm_output.strip()
    
    # Strategy 1: Find array boundary using brace depth
    try:
        depth = 0
        start = llm_output.find('[')
        if start != -1:
            for i in range(start, len(llm_output)):
                if llm_output[i] == '[':
                    depth += 1
                elif llm_output[i] == ']':
                    depth -= 1
                    if depth == 0:
                        json_str = llm_output[start:i+1]
                        return json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        pass
    
    # Strategy 2: Extract individual objects
    try:
        objects = []
        depth = 0
        start = -1
        for i, char in enumerate(llm_output):
            if char == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0 and start != -1:
                    obj_str = llm_output[start:i+1]
                    try:
                        objects.append(json.loads(obj_str))
                    except json.JSONDecodeError:
                        pass
                    start = -1
        if objects:
            return objects
    except Exception:
        pass
    
    # Strategy 3: Direct parse
    try:
        return json.loads(llm_output)
    except json.JSONDecodeError:
        pass
    
    return []


def _normalize_expenses(rows: list, filename: str, text: str) -> list:
    """
    Normalize and validate expense records.
    
    Args:
        rows: Raw expense records from LLM
        filename: Original PDF filename
        text: Document text content
        
    Returns:
        Normalized list of expense dictionaries
    """
    doc_type = _detect_doc_type(filename, text)
    doc_type_map = {
        "hotel": "Hotel",
        "flight": "Flight",
        "meal": "Meal",
        "car": "Car Rental",
        "generic": ""
    }
    
    normalized = []
    for row in rows:
        # Extract vendor if missing
        vendor = row.get("vendor", "").strip()
        if not vendor or vendor == "Unknown":
            vendor = _extract_vendor_from_text(text)
        
        # Parse amount
        amount_str = str(row.get("amount", "0"))
        amount = _parse_amount(amount_str)
        
        # Build normalized record
        normalized_row = {
            "date": str(row.get("date", "")).strip(),
            "vendor": vendor,
            "doc_type": doc_type_map.get(doc_type, ""),
            "category": str(row.get("category", "")).strip(),
            "description": str(row.get("description", "")).strip(),
            "currency": str(row.get("currency", "USD")).strip(),
            "amount": amount,
            "confidence": float(row.get("confidence", 0.9))
        }
        
        normalized.append(normalized_row)
    
    return normalized


def _process_single_file(file_data: tuple) -> tuple:
    """
    Process a single PDF file.
    
    Args:
        file_data: Tuple of (filename, file_bytes)
        
    Returns:
        Tuple of (filename, normalized_rows, debug_info)
    """
    filename, file_bytes = file_data
    
    try:
        # Check cache
        file_hash = hashlib.md5(file_bytes).hexdigest()
        if file_hash in _file_cache:
            return (filename, _file_cache[file_hash], f"Cached: {len(_file_cache[file_hash])} rows")
        
        # Convert PDF to markdown
        text = _pdf_to_markdown(file_bytes)
        
        # Detect document type
        doc_type = _detect_doc_type(filename, text)
        
        # Get extraction prompt
        prompt = _get_extraction_prompt(doc_type, text)
        
        # Call LLM
        llm_output = invoke_llm(prompt)
        
        # Parse JSON
        rows = _parse_json_from_llm(llm_output)
        
        # Normalize
        normalized_rows = _normalize_expenses(rows, filename, text)
        
        # Cache result
        _file_cache[file_hash] = normalized_rows
        
        debug_info = f"Extracted {len(normalized_rows)} rows (type: {doc_type})"
        
        if len(normalized_rows) == 0:
            debug_info = f"ERROR: 0 rows extracted - doc_type={doc_type}, llm_output_len={len(llm_output)}"
        
        return (filename, normalized_rows, debug_info)
        
    except Exception as e:
        return (filename, [], f"ERROR: {str(e)}")


def process_invoices(uploaded_files, max_workers: int = 2, progress_callback=None):
    """
    Process multiple PDF invoices in parallel.
    
    Args:
        uploaded_files: List of uploaded file objects
        max_workers: Number of parallel workers
        progress_callback: Optional callback function(completed, total, filename)
        
    Returns:
        Tuple of (DataFrame, debug_info_dict)
    """
    # Prepare file data
    file_data_list = [(f.name, f.getvalue()) for f in uploaded_files]
    total = len(file_data_list)
    
    all_rows = []
    debug_info = {}
    completed = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process_single_file, fd) for fd in file_data_list]
        
        for future in futures:
            filename, rows, debug = future.result()
            
            all_rows.extend(rows)
            debug_info[filename] = debug
            
            completed += 1
            if progress_callback:
                progress_callback(completed, total, filename)
    
    # Create DataFrame
    if all_rows:
        df = pd.DataFrame(all_rows)
        df.columns = ["Date", "Vendor", "Doc Type", "Category", "Description", "Currency", "Amount", "Confidence"]
    else:
        # Empty DataFrame with correct columns
        df = pd.DataFrame(columns=["Date", "Vendor", "Doc Type", "Category", "Description", "Currency", "Amount", "Confidence"])
    
    return df, debug_info


def analyze_invoices(df: pd.DataFrame, budgets: dict = None):
    """
    Generate interactive Plotly charts from expense data.
    
    Args:
        df: DataFrame with expense data
        budgets: Optional dict with category budgets
        
    Returns:
        Tuple of 4 Plotly figures (vendor, category, doc_type, budget_vs_actual)
    """
    # Chart 1: Expenses by Vendor (horizontal bar)
    vendor_totals = df.groupby("Vendor")["Amount"].sum().sort_values()
    fig_vendor = go.Figure(data=[
        go.Bar(
            y=vendor_totals.index,
            x=vendor_totals.values,
            orientation='h',
            marker_color='#3B82F6'
        )
    ])
    fig_vendor.update_layout(
        title="Total Expenses by Vendor",
        xaxis_title="Amount ($)",
        yaxis_title="Vendor",
        font=dict(family="Inter"),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    # Chart 2: Expenses by Category (donut)
    category_totals = df.groupby("Category")["Amount"].sum()
    fig_category = go.Figure(data=[
        go.Pie(
            labels=category_totals.index,
            values=category_totals.values,
            hole=0.4
        )
    ])
    fig_category.update_layout(
        title="Expenses by Category",
        font=dict(family="Inter"),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    # Chart 3: Expenses by Document Type (bar)
    doc_type_totals = df.groupby("Doc Type")["Amount"].sum()
    colors = {
        "Hotel": "#3B82F6",
        "Flight": "#A855F7",
        "Meal": "#10B981",
        "Car Rental": "#F59E0B"
    }
    bar_colors = [colors.get(dt, "#6B7280") for dt in doc_type_totals.index]
    
    fig_doc_type = go.Figure(data=[
        go.Bar(
            x=doc_type_totals.index,
            y=doc_type_totals.values,
            marker_color=bar_colors
        )
    ])
    fig_doc_type.update_layout(
        title="Expenses by Document Type",
        xaxis_title="Document Type",
        yaxis_title="Amount ($)",
        font=dict(family="Inter"),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    # Chart 4: Budget vs Actual (grouped bar)
    if budgets is None:
        budgets = {"Hotel": 0, "Flight": 0, "Meal": 0, "Car Rental": 0}
    
    categories = ["Hotel", "Flight", "Meal", "Car Rental"]
    actual_values = []
    budget_values = []
    
    for cat in categories:
        actual = df[df["Doc Type"] == cat]["Amount"].sum()
        actual_values.append(actual)
        budget_values.append(budgets.get(cat, 0))
    
    fig_budget = go.Figure()
    
    # Actual bars (colored per category)
    for i, cat in enumerate(categories):
        fig_budget.add_trace(go.Bar(
            name=f"{cat} Actual",
            x=[cat],
            y=[actual_values[i]],
            marker_color=colors.get(cat, "#6B7280"),
            showlegend=False
        ))
    
    # Budget bars (semi-transparent with colored border)
    fig_budget.add_trace(go.Bar(
        name="Budget",
        x=categories,
        y=budget_values,
        marker=dict(
            color='rgba(0,0,0,0.15)',
            line=dict(color='#94A3B8', width=2)
        )
    ))
    
    fig_budget.update_layout(
        title="Budget vs. Actual by Category",
        xaxis_title="Category",
        yaxis_title="Amount ($)",
        barmode="overlay",
        font=dict(family="Inter"),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.1,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig_vendor, fig_category, fig_doc_type, fig_budget

# Made with Bob
