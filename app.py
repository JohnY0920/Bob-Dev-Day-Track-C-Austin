"""
AI Travel Expense Tracker
Streamlit web application for processing travel receipts with AI
"""

import streamlit as st
import pandas as pd
import hashlib
from doc_processing import process_invoices, analyze_invoices, clear_cache
from model_gateway import invoke_llm

# Page configuration
st.set_page_config(
    page_title="AI Travel Expense Tracker",
    page_icon="✈️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #F1F5F9;
    }
    
    .stApp {
        background-color: #F1F5F9;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1D4ED8 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .hero-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-bottom: 1rem;
    }
    
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    /* Cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 6px;
        font-weight: 500;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "df" not in st.session_state:
    st.session_state.df = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "processed_hashes" not in st.session_state:
    st.session_state.processed_hashes = set()

# Hero banner
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">✈️ AI Travel Expense Tracker</div>
    <div class="hero-subtitle">Upload receipts, extract data with AI, visualize spending</div>
    <div class="hero-badge">Powered by IBM watsonx.ai Granite 3</div>
</div>
""", unsafe_allow_html=True)

# File uploader
uploaded_files = st.file_uploader(
    "📄 Upload PDF Receipts (Hotels, Flights, Meals, Car Rentals)",
    type=["pdf"],
    accept_multiple_files=True,
    help="Maximum 10 files"
)

# Limit to 10 files
if uploaded_files and len(uploaded_files) > 10:
    st.error("⚠️ Maximum 10 files allowed. Only the first 10 will be processed.")
    uploaded_files = uploaded_files[:10]

# Control buttons
col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 1])

with col1:
    submit_clicked = st.button("⚡ Submit", type="primary", use_container_width=True)

with col2:
    analyze_clicked = st.button("📊 Analyze", use_container_width=True)

with col3:
    summary_clicked = st.button("📝 Generate Summary", use_container_width=True)

with col4:
    if st.session_state.df is not None and not st.session_state.df.empty:
        csv_data = st.session_state.df.to_csv(index=False)
        st.download_button(
            label="⬇️ Export CSV",
            data=csv_data,
            file_name="expenses.csv",
            mime="text/csv",
            use_container_width=True
        )

with col5:
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state.df = None
        st.session_state.summary = None
        st.session_state.processed_hashes = set()
        clear_cache()
        st.rerun()


def generate_summary(df: pd.DataFrame) -> str:
    """
    Generate AI-written plain-English expense summary.
    
    Args:
        df: DataFrame with expense data
        
    Returns:
        Plain text summary
    """
    # Compute statistics
    total_amount = df["Amount"].sum()
    num_items = len(df)
    
    # Category breakdown
    category_breakdown = df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    top_category = category_breakdown.index[0] if len(category_breakdown) > 0 else "Unknown"
    top_category_amount = category_breakdown.iloc[0] if len(category_breakdown) > 0 else 0
    
    # Top vendor
    vendor_breakdown = df.groupby("Vendor")["Amount"].sum().sort_values(ascending=False)
    top_vendor = vendor_breakdown.index[0] if len(vendor_breakdown) > 0 else "Unknown"
    top_vendor_amount = vendor_breakdown.iloc[0] if len(vendor_breakdown) > 0 else 0
    
    # Document type breakdown
    doc_type_breakdown = df.groupby("Doc Type")["Amount"].sum().to_dict()
    
    # Date range and daily spend
    try:
        df_with_dates = df[df["Date"] != ""].copy()
        if len(df_with_dates) > 0:
            df_with_dates["Date"] = pd.to_datetime(df_with_dates["Date"], errors="coerce")
            df_with_dates = df_with_dates.dropna(subset=["Date"])
            if len(df_with_dates) > 0:
                min_date = df_with_dates["Date"].min().strftime("%Y-%m-%d")
                max_date = df_with_dates["Date"].max().strftime("%Y-%m-%d")
                num_days = (df_with_dates["Date"].max() - df_with_dates["Date"].min()).days + 1
                avg_daily = total_amount / num_days if num_days > 0 else 0
                date_info = f"from {min_date} to {max_date}, averaging ${avg_daily:.2f} per day"
            else:
                date_info = "across multiple dates"
        else:
            date_info = "across multiple dates"
    except Exception:
        date_info = "across multiple dates"
    
    # Build prompt
    prompt = f"""You are a corporate travel expense analyst. Write exactly 3 short sentences summarizing this trip's expenses.

Data:
- Total spend: ${total_amount:.2f} {date_info}
- Line items: {num_items}
- Top category: {top_category} (${top_category_amount:.2f})
- Top vendor: {top_vendor} (${top_vendor_amount:.2f})
- By type: {doc_type_breakdown}

Requirements:
1. First sentence: total spend and date range
2. Second sentence: largest spending category and top vendor
3. Third sentence: one specific actionable recommendation to reduce costs

Do not restate every number. Do not use markdown. Do not use bullet points. Do not use headers. Do not use bold text. Do not add preamble, commentary, self-evaluation, or revision notes. Return plain text only."""
    
    # Call LLM
    summary = invoke_llm(prompt)
    
    # Clean up markdown remnants
    summary = summary.replace("**", "").replace("##", "").replace("*", "")
    summary = "\n".join([line.lstrip("- ") for line in summary.split("\n")])
    summary = summary.strip()
    
    return summary


# Submit button logic
if submit_clicked:
    if not uploaded_files:
        st.warning("⚠️ Please upload at least one PDF file.")
    else:
        # Filter out already processed files
        new_files = []
        for f in uploaded_files:
            file_hash = hashlib.md5(f.getvalue()).hexdigest()
            if file_hash not in st.session_state.processed_hashes:
                new_files.append(f)
        
        if not new_files:
            st.warning("⚠️ All uploaded files have already been processed.")
        else:
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def progress_callback(completed, total, filename):
                progress = completed / total
                progress_bar.progress(progress)
                status_text.text(f"Processing file {completed} of {total}: {filename}...")
            
            # Process files
            df, debug_info = process_invoices(new_files, max_workers=2, progress_callback=progress_callback)
            
            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()
            
            # Update session state
            if st.session_state.df is None:
                st.session_state.df = df
            else:
                st.session_state.df = pd.concat([st.session_state.df, df], ignore_index=True)
            
            # Mark files as processed (only successful ones)
            for f in new_files:
                file_hash = hashlib.md5(f.getvalue()).hexdigest()
                if f.name not in debug_info or not debug_info[f.name].startswith("ERROR"):
                    st.session_state.processed_hashes.add(file_hash)
            
            # Reset summary
            st.session_state.summary = None
            
            # Show results
            st.success(f"✅ Successfully processed {len(new_files)} file(s)")
            
            # Show errors if any
            errors = [fname for fname, info in debug_info.items() if info.startswith("ERROR")]
            if errors:
                st.warning(f"⚠️ Failed to process: {', '.join(errors)}")

# Results section
if st.session_state.df is not None and not st.session_state.df.empty:
    st.markdown("---")
    st.subheader("📊 Results")
    
    # Metric cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="📁 Files Processed",
            value=len(st.session_state.processed_hashes)
        )
    
    with col2:
        st.metric(
            label="📝 Line Items",
            value=len(st.session_state.df)
        )
    
    with col3:
        total_amount = st.session_state.df["Amount"].sum()
        st.metric(
            label="💰 Total Amount",
            value=f"${total_amount:,.2f}"
        )
    
    # Data table
    st.markdown("### 📋 Expense Details")
    
    # Prepare display dataframe
    display_df = st.session_state.df.copy()
    
    # Ensure all required columns exist
    required_cols = ["Date", "Vendor", "Doc Type", "Category", "Description", "Currency", "Amount"]
    for col in required_cols:
        if col not in display_df.columns:
            display_df[col] = ""
    
    # Select and rename columns for display
    display_df = display_df[required_cols]
    display_df.columns = ["📅 Date", "🏢 Vendor", "📄 Doc Type", "🏷️ Category", "📝 Description", "💱 Currency", "💵 Amount"]
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# Analyze button logic
if analyze_clicked:
    if st.session_state.df is None or st.session_state.df.empty:
        st.warning("⚠️ Please upload and submit receipts first.")
    else:
        st.markdown("---")
        st.subheader("📈 Spending Analysis")
        
        # Generate charts
        vendor_chart, category_chart, doc_type_chart, _ = analyze_invoices(st.session_state.df)
        
        # Display charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(vendor_chart, use_container_width=True)
        
        with col2:
            st.plotly_chart(category_chart, use_container_width=True)
        
        st.plotly_chart(doc_type_chart, use_container_width=True)

# Generate Summary button logic
if summary_clicked:
    if st.session_state.df is None or st.session_state.df.empty:
        st.warning("⚠️ Please upload and submit receipts first.")
    else:
        with st.spinner("Generating AI summary..."):
            st.session_state.summary = generate_summary(st.session_state.df)

# Display summary if available
if st.session_state.summary:
    st.markdown("---")
    st.subheader("🤖 AI Expense Summary")
    st.info(st.session_state.summary)

# Made with Bob
