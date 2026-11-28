import os
import subprocess
import sys
import socket
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Auto-start Flask (Inventory Management) on port 5000 if not already running
# Only attempted in local dev (skip when INVENTORY_URL env var is set, meaning
# we're in a hosted environment where Flask is a separate service).
# ---------------------------------------------------------------------------
def _flask_running(port=5000):
    try:
        with socket.create_connection(("localhost", port), timeout=1):
            return True
    except OSError:
        return False

if not os.environ.get("INVENTORY_URL") and not _flask_running():
    _flask_dir = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..",
                     "Inventory_management-main",
                     "Inventory_management-main")
    )
    if os.path.isdir(_flask_dir):
        subprocess.Popen(
            [sys.executable, "run.py"],
            cwd=_flask_dir,
        )
# ---------------------------------------------------------------------------

st.set_page_config(page_title='VyapaarNXT', page_icon='📈', layout='wide', initial_sidebar_state='expanded')

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'demand_model_pipeline.pkl')
DATA_PATH = os.path.join(os.path.dirname(__file__), 'online_retail_II.xlsx')

@st.cache_resource
def load_model(path=MODEL_PATH):
    return joblib.load(path)

@st.cache_data
def load_dataset(path=DATA_PATH):
    cache_path = path.replace('.xlsx', '.pkl')
    if os.path.exists(cache_path):
        df = pd.read_pickle(cache_path)
    else:
        df = pd.read_excel(path)
        df.to_pickle(cache_path)

    df = df[(df['Quantity'] > 0) & (df['Price'] > 0) & (df['Customer ID'].notna())]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['day_of_week'] = df['InvoiceDate'].dt.dayofweek
    df['month'] = df['InvoiceDate'].dt.month
    df['quarter'] = df['InvoiceDate'].dt.quarter
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_holiday_season'] = df['month'].isin([11, 12]).astype(int)
    df['product_id'] = df['StockCode'].astype(str)
    df['description_length'] = df['Description'].fillna('').str.len()

    keywords = {
        'lights': 'lights', 'candle': 'lights', 'holder': 'decor', 'vase': 'decor', 'frame': 'decor',
        'picture': 'decor', 'jumbo': 'toys', 'toy': 'toys', 'doll': 'toys', 'game': 'toys',
        'bag': 'bags', 'backpack': 'bags', 'purse': 'bags', 'mug': 'kitchen', 'cup': 'kitchen',
        'bowl': 'kitchen', 'plate': 'kitchen', 'spoon': 'kitchen', 'fork': 'kitchen', 'knife': 'kitchen',
        'bottle': 'kitchen', 'tea': 'kitchen', 'coffee': 'kitchen', 'wall': 'art', 'poster': 'art',
        'print': 'art', 'sticker': 'art', 'stocking': 'seasonal', 'christmas': 'seasonal', 'halloween': 'seasonal'
    }

    def extract_category(desc):
        if pd.isna(desc):
            return 'other'
        desc_lower = str(desc).lower()
        for keyword, category in keywords.items():
            if keyword in desc_lower:
                return category
        return 'other'

    df['product_category'] = df['Description'].apply(extract_category)
    product_category_stats = df.groupby('product_category').agg({
        'Price': 'mean',
        'Quantity': 'mean',
        'Invoice': 'count',
        'description_length': 'median',
        'InvoiceDate': 'min'
    }).reset_index()
    product_category_stats = product_category_stats.rename(columns={
        'Price': 'avg_price',
        'Quantity': 'avg_quantity',
        'Invoice': 'num_transactions',
        'description_length': 'median_description_length',
        'InvoiceDate': 'first_sale_date'
    })
    product_category_stats['days_since_product_launch'] = (
        pd.Timestamp.now() - product_category_stats['first_sale_date']).dt.days.clip(lower=0)
    product_category_stats = product_category_stats.drop(columns=['first_sale_date'])

    customer_stats = df.groupby('Customer ID').agg({
        'Invoice': 'count',
        'Quantity': 'sum',
        'Price': 'mean'
    }).reset_index()
    default_customer_transactions = int(customer_stats['Invoice'].median())
    default_customer_total_qty = float(customer_stats['Quantity'].median())
    default_customer_avg_price = float(customer_stats['Price'].median())

    country_stats = df.groupby('Country').agg({'Quantity': 'mean'}).reset_index()
    country_stats = country_stats.rename(columns={'Quantity': 'country_avg_qty'})

    categories = sorted(product_category_stats['product_category'].unique())
    countries = sorted(country_stats['Country'].unique())

    return (
        df,
        product_category_stats,
        customer_stats,
        country_stats,
        categories,
        countries,
        default_customer_transactions,
        default_customer_total_qty,
        default_customer_avg_price
    )


def init_page_state():
    if 'page' not in st.session_state:
        st.session_state.page = 'home'


def set_page(page: str):
    st.session_state.page = page


def render_navbar(selected_page: str):
    init_page_state()
    st.markdown('''
    <style>
    .navbar-wrapper { display:flex; align-items:center; justify-content:space-between; gap:2rem; padding:1rem 0; width:100%; flex-wrap:wrap; }
    .brand { font-size:1.5rem; font-weight:700; color:#252f40; white-space:nowrap; }
    .brand span { color:#ff5a5f; }
    .nav-links { display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap; }
    .nav-button { all:unset; cursor:pointer; color:#4b5563; font-weight:600; font-size:0.95rem; opacity:0.88; padding:0.65rem 1.2rem; border-radius:8px; transition:0.15s ease; border:1px solid #e5e7eb; white-space:nowrap; }
    .nav-button:hover { background:rgba(255,90,95,0.08); opacity:1; border-color:#ff5a5f; }
    .nav-button.active { color:#111827; opacity:1; background:rgba(255,90,95,0.12); border-color:#ff5a5f; }
    /* Force all nav buttons to stay on one line */
    [data-testid="stHorizontalBlock"] [data-testid="stButton"] button {
        white-space: nowrap !important;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    </style>
    ''', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5], gap='medium')
    
    with col1:
        st.markdown('<div class="brand">Vyapaar<span>NXT</span></div>', unsafe_allow_html=True)
    
    with col2:
        nav_cols = st.columns([1, 1.2, 1, 1.1, 1.8], gap='small')
        with nav_cols[0]:
            if st.button('Home', key='nav_home', use_container_width=True):
                set_page('home')
        with nav_cols[1]:
            if st.button('Solutions', key='nav_solutions', use_container_width=True):
                set_page('solutions')
        with nav_cols[2]:
            if st.button('About', key='nav_about', use_container_width=True):
                set_page('about')
        with nav_cols[3]:
            if st.button('Contact', key='nav_contact', use_container_width=True):
                set_page('contact')
        with nav_cols[4]:
            _ims_url = os.environ.get("INVENTORY_URL", "http://localhost:5000")
            st.markdown(
                f'<a href="{_ims_url}" target="_blank" style="'
                'display:block; text-align:center; color:#4b5563; font-weight:600; '
                'font-size:0.95rem; padding:0.65rem 0.8rem; border-radius:8px; '
                'border:1px solid #e5e7eb; text-decoration:none; white-space:nowrap; '
                'background:rgba(255,90,95,0.06); border-color:#ff5a5f; color:#ff5a5f;'
                '">📦 Inventory Management</a>',
                unsafe_allow_html=True
            )


def render_home_page():
    st.markdown('''
    <style>
    .hero-section { display:grid; grid-template-columns:1.1fr 0.9fr; gap:2rem; margin-top:1rem; margin-bottom:3rem; }
    .hero-copy { padding:2rem 0; }
    .hero-title { font-size:4.8rem; line-height:1.0; font-weight:800; color:#111827; margin:0; }
    .hero-title .accent { color:#ff5a5f; }
    .hero-text { font-size:1.15rem; color:#4b5563; margin-top:1.5rem; max-width:600px; }
    .hero-button { display:inline-block; margin-top:2rem; background:linear-gradient(135deg,#ff5a5f,#ff7b7b); color:white; padding:0.95rem 2rem; border-radius:999px; text-decoration:none; font-weight:700; box-shadow:0 20px 40px rgba(255,90,95,0.18); }
    .hero-panel { background:#ffffff; border-radius:28px; padding:1.75rem; box-shadow:0 25px 45px rgba(15,23,42,0.08); }
    .metric-card { background:linear-gradient(135deg,#fff5f5,#fff0f0); border-radius:22px; padding:1.3rem 1.4rem; margin-bottom:1rem; }
    .metric-label { color:#6b7280; font-size:1rem; margin-top:0.35rem; }
    .metric-value { font-size:2.4rem; font-weight:800; color:#111827; margin:0; }
    .solution-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:1.5rem; margin-top:2.5rem; margin-bottom:3rem; }
    .feature-card { background:#ffffff; border-radius:26px; padding:1.8rem; box-shadow:0 25px 45px rgba(15,23,42,0.06); min-height:240px; }
    .feature-icon { width:52px; height:52px; background:#ffefef; border-radius:16px; display:flex; align-items:center; justify-content:center; margin-bottom:1.2rem; }
    .feature-title { font-size:1.3rem; font-weight:700; margin-bottom:0.75rem; }
    .feature-text { color:#4b5563; line-height:1.75; font-size:1rem; }
    .stats-hero { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:2rem; }
    .stats-tile { background:#fff7f7; border-radius:22px; padding:1.4rem; text-align:center; min-height:120px; }
    .stats-value { font-size:1.7rem; font-weight:800; margin:0; color:#111827; }
    .stats-label { color:#6b7280; margin-top:0.3rem; }
    </style>
    <div class="hero-section">
      <div class="hero-copy">
        <h1 class="hero-title">Intelligent <span class="accent">Pricing</span> Solutions</h1>
        <p class="hero-text">Advanced analytics modules designed for next-generation e-commerce optimization. Predict demand, optimize price, and maximize revenue with a modern pricing intelligence experience.</p>
        <div style="display:flex; flex-wrap:nowrap; gap:0.6rem; margin-top:1.6rem;">
          <span style="background:#fff0f0; color:#ff5a5f; font-weight:600; font-size:0.88rem; padding:0.4rem 1rem; border-radius:999px; border:1px solid #ffd5d5; white-space:nowrap;">&#127919; Price Optimization</span>
          <span style="background:#fff0f0; color:#ff5a5f; font-weight:600; font-size:0.88rem; padding:0.4rem 1rem; border-radius:999px; border:1px solid #ffd5d5; white-space:nowrap;">&#128230; Inventory Management</span>
        </div>
        <div style="display:flex; gap:1.5rem; margin-top:2rem; flex-wrap:wrap; align-items:center;">
          <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#111827;">10K+</div>
            <div style="font-size:0.82rem; color:#6b7280; margin-top:0.15rem;">Products Optimized</div>
          </div>
          <div style="width:1px; height:40px; background:#e5e7eb;"></div>
          <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#111827;">98%</div>
            <div style="font-size:0.82rem; color:#6b7280; margin-top:0.15rem;">Forecast Accuracy</div>
          </div>
          <div style="width:1px; height:40px; background:#e5e7eb;"></div>
          <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#111827;">3x</div>
            <div style="font-size:0.82rem; color:#6b7280; margin-top:0.15rem;">Faster Decisions</div>
          </div>
        </div>
        <div style="display:inline-flex; align-items:center; gap:0.6rem; margin-top:1.8rem; background:#f9fafb; border:1px solid #e5e7eb; border-radius:12px; padding:0.6rem 1rem;">
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M10 2L12.4 7.2L18 8.1L14 12L15.1 17.6L10 14.9L4.9 17.6L6 12L2 8.1L7.6 7.2L10 2Z" fill="#ff5a5f" stroke="#ff5a5f" stroke-width="1" stroke-linejoin="round"/></svg>
          <span style="font-size:0.88rem; color:#374151; font-weight:600;">Trusted by 500+ e-commerce businesses worldwide</span>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-top:1.5rem;">
          <div style="background:linear-gradient(135deg,#fff5f5,#fff0f0); border-radius:18px; padding:1.2rem 1.4rem; border:1px solid #ffd5d5;">
            <div style="font-size:1.6rem; margin-bottom:0.5rem;">&#129504;</div>
            <div style="font-size:1rem; font-weight:700; color:#111827; margin-bottom:0.3rem;">AI-Powered</div>
            <div style="font-size:0.85rem; color:#6b7280; line-height:1.5;">Smart algorithms that learn from market patterns to deliver sharper pricing decisions.</div>
          </div>
          <div style="background:linear-gradient(135deg,#fff5f5,#fff0f0); border-radius:18px; padding:1.2rem 1.4rem; border:1px solid #ffd5d5;">
            <div style="font-size:1.6rem; margin-bottom:0.5rem;">&#9889;</div>
            <div style="font-size:1rem; font-weight:700; color:#111827; margin-bottom:0.3rem;">Real-Time Optimization</div>
            <div style="font-size:0.85rem; color:#6b7280; line-height:1.5;">Prices updated instantly based on live demand signals and competitor movements.</div>
          </div>
        </div>
      </div>
      <div class="hero-panel">
        <div class="metric-card">
          <p style="font-size:2.8rem; font-weight:800; color:#111827; margin:0;">$2.4M</p>
          <p style="font-size:1.1rem; color:#6b7280; margin-top:0.35rem;">Revenue</p>
        </div>
        <div class="metric-card">
          <p style="font-size:2.8rem; font-weight:800; color:#111827; margin:0;">+32%</p>
          <p style="font-size:1.1rem; color:#6b7280; margin-top:0.35rem;">Growth</p>
        </div>
        <div class="metric-card">
          <p style="font-size:2.8rem; font-weight:800; color:#111827; margin:0;">Active</p>
          <p style="font-size:1.1rem; color:#6b7280; margin-top:0.35rem;">Real-Time Insights</p>
        </div>
      </div>
    </div>
    ''', unsafe_allow_html=True)

    if st.button('Start Optimizing', key='home_start'):
        set_page('solutions')
        st.rerun()

    st.markdown('''
    <h2 style="font-size:2rem; color:#111827; margin-bottom:1rem; margin-top:2rem;">Solutions</h2>
    <div class="solution-grid" style="grid-template-columns:repeat(2,1fr);">
      <div class="feature-card">
        <div class="feature-icon">💡</div>
        <div class="feature-title">Dynamic Price Optimization</div>
        <div class="feature-text">Automatically identify optimal product prices using predictive analytics and demand signals.</div>
      </div>
      <div class="feature-card">
        <div class="feature-icon" style="background:linear-gradient(135deg,#43c6ac,#3b82f6);">📦</div>
        <div class="feature-title">Inventory Management</div>
        <div class="feature-text">Keep the right stock, at the right time, with maximum efficiency.</div>
      </div>
    </div>
    ''', unsafe_allow_html=True)

    st.markdown('''
    <style>
    .home-highlight { display:grid; grid-template-columns:3fr 1fr; gap:1.5rem; margin-bottom:3rem; }
    .home-card { background:#ffffff; border-radius:28px; padding:1.8rem; box-shadow:0 25px 45px rgba(15,23,42,0.06); }
    .home-card h3 { margin:0 0 1rem 0; font-size:1.3rem; }
    .home-card p { color:#4b5563; line-height:1.75; }
    .feature-list { display:grid; gap:1rem; margin-top:1.5rem; }
    .feature-row { display:flex; align-items:center; gap:0.8rem; }
    .badge { width:42px; height:42px; border-radius:14px; background:#ffefef; display:flex; align-items:center; justify-content:center; color:#ff5a5f; font-size:1rem; }
    </style>
    <div class="home-highlight">
      <div class="home-card">
        <h3>Brand new insight layer</h3>
        <p>Power pricing decisions with elastic demand analysis, forecasted revenue, and AI-driven recommendations—all from one intelligent hub.</p>
        <div style="margin-top:1.2rem; display:flex; gap:1.2rem; flex-wrap:wrap;">
          <div style="display:flex; align-items:center; gap:0.5rem;">
            <span style="font-size:1.4rem;">📊</span>
            <div><strong style="font-size:0.95rem; color:#111827;">Real-Time Analytics</strong><br><span style="font-size:0.85rem; color:#6b7280;">Live demand signals updated instantly</span></div>
          </div>
          <div style="display:flex; align-items:center; gap:0.5rem;">
            <span style="font-size:1.4rem;">🎯</span>
            <div><strong style="font-size:0.95rem; color:#111827;">Precision Pricing</strong><br><span style="font-size:0.85rem; color:#6b7280;">Optimal price at every market condition</span></div>
          </div>
          <div style="display:flex; align-items:center; gap:0.5rem;">
            <span style="font-size:1.4rem;">🔮</span>
            <div><strong style="font-size:0.95rem; color:#111827;">AI Forecasting</strong><br><span style="font-size:0.85rem; color:#6b7280;">Predict demand weeks ahead with confidence</span></div>
          </div>
        </div>
        <div style="margin-top:1.5rem; background:linear-gradient(135deg,#fff5f5,#fff0f0); border-radius:16px; padding:1rem 1.2rem; display:flex; align-items:center; gap:1rem;">
          <svg width="48" height="48" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="48" height="48" rx="14" fill="#ffefef"/>
            <polyline points="8,36 18,22 26,28 36,14" stroke="#ff5a5f" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
            <circle cx="36" cy="14" r="3" fill="#ff5a5f"/>
            <circle cx="26" cy="28" r="2.5" fill="#ff9a9a"/>
            <circle cx="18" cy="22" r="2.5" fill="#ff9a9a"/>
          </svg>
          <div>
            <div style="font-size:1.5rem; font-weight:800; color:#111827; line-height:1;">+18.4%</div>
            <div style="font-size:0.85rem; color:#6b7280; margin-top:0.2rem;">Average revenue lift reported by users</div>
          </div>
        </div>
      </div>
      <div class="home-card">
        <div class="feature-list">
          <div class="feature-row"><div class="badge">🧠</div><div><strong>Predictive Analytics</strong><br><span>Advanced algorithms trained on millions of transactions.</span></div></div>
          <div class="feature-row"><div class="badge">📊</div><div><strong>Elasticity Analysis</strong><br><span>Understand price sensitivity and demand curves in real-time.</span></div></div>
          <div class="feature-row"><div class="badge">⚡</div><div><strong>Simulation Engine</strong><br><span>Test thousands of pricing scenarios in seconds.</span></div></div>
        </div>
      </div>
    </div>
    ''', unsafe_allow_html=True)




def render_solutions_page():
    st.markdown('''
    <style>
    .solutions-hero { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; margin-bottom:2rem; }
    .solutions-title { font-size:2.6rem; margin:0; color:#111827; }
    .solutions-subtitle { color:#6b7280; margin:0.5rem 0 0; }
    .solution-card { background:#ffffff; border-radius:26px; padding:2rem; box-shadow:0 25px 45px rgba(15,23,42,0.06); min-height:280px; display:flex; flex-direction:column; justify-content:space-between; }
    .solution-icon { width:56px; height:56px; border-radius:18px; display:flex; align-items:center; justify-content:center; font-size:1.3rem; margin-bottom:1.3rem; }
    .solution-heading { font-size:1.3rem; font-weight:700; margin-bottom:0.85rem; }
    .solution-text { color:#4b5563; line-height:1.8; flex:1; }
    .solution-link-btn .stButton>button {
      background: transparent;
      color: #ff5a5f;
      padding: 0;
      min-width: auto;
      box-shadow: none;
      font-weight: 700;
      text-align: left;
    }
    .solution-link-btn .stButton>button:hover {
      text-decoration: underline;
      background: rgba(255,90,95,0.08);
    }
    </style>
    <div class="solutions-hero">
      <div>
        <h1 class="solutions-title">Solutions</h1>
        <p class="solutions-subtitle">Select the solution that fits your business and get started with intelligent pricing.</p>
      </div>
    </div>
    ''', unsafe_allow_html=True)

    cols = st.columns(2)
    with cols[0]:
        st.markdown('''
        <div class="solution-card">
          <div class="solution-icon" style="background:linear-gradient(135deg,#ffedea,#ffb3b3);">📈</div>
          <div class="solution-heading">Dynamic Price Optimization</div>
          <div class="solution-text">Find the best price point using predictive demand forecasting, competitor pricing, and inventory signals.</div>
        </div>
        ''', unsafe_allow_html=True)
        st.markdown('<div class="solution-link-btn">', unsafe_allow_html=True)
        if st.button('Open this solution', key='solution_direct_open'):
            set_page('dynamic_price')
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown('''
        <div class="solution-card">
          <div class="solution-icon" style="background:linear-gradient(135deg,#d3f9ff,#7dd3fc);">📦</div>
          <div class="solution-heading">Inventory Management</div>
          <div class="solution-text">Keep the right stock, at the right time, with maximum efficiency. Powered by the Inventory Management System.</div>
        </div>
        ''', unsafe_allow_html=True)
        st.markdown('<div class="solution-link-btn">', unsafe_allow_html=True)
        if st.button('Open this solution', key='solution_inventory_open'):
            import webbrowser
            webbrowser.open(os.environ.get("INVENTORY_URL", "http://localhost:5000"))
        st.markdown('</div>', unsafe_allow_html=True)



def render_about_page():
    st.markdown('''
    <style>
    .page-section { background:#ffffff; border-radius:28px; padding:2.2rem; box-shadow:0 25px 45px rgba(15,23,42,0.06); }
    .page-title { font-size:2.6rem; margin-bottom:1rem; color:#111827; }
    .page-text { color:#4b5563; line-height:1.8; font-size:1.05rem; }
    </style>
    <div class="page-section">
      <h1 class="page-title">About VyapaarNXT</h1>
      <p class="page-text">VyapaarNXT is a sleek pricing and revenue intelligence experience built to unlock smarter e-commerce decisions. The home page showcases high-quality product, demand, and pricing modules, while the Dynamic Price Optimization dashboard delivers the actual simulation engine you already own.</p>

      <p class="page-text" style="margin-top:1.2rem;">We believe that intelligent pricing is the single most impactful lever any e-commerce business can pull. Too often, pricing decisions are made on intuition or outdated spreadsheets — VyapaarNXT changes that. By combining machine learning with real retail transaction data, our platform surfaces the optimal price for any product, at any moment, under any market condition.</p>

      <h2 style="font-size:1.5rem; font-weight:700; color:#111827; margin-top:2rem; margin-bottom:0.8rem;">What We Do</h2>
      <p class="page-text">Our core engine is trained on millions of real e-commerce transactions. It models price elasticity, customer behavior, competitor positioning, and seasonal demand shifts to give you a precise, data-backed pricing recommendation — not a guess.</p>

      <div style="display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-top:1.5rem;">
        <div style="background:linear-gradient(135deg,#fff5f5,#fff0f0); border-radius:16px; padding:1.2rem;">
          <div style="font-size:1.5rem; margin-bottom:0.5rem;">&#127919;</div>
          <div style="font-weight:700; color:#111827; margin-bottom:0.3rem;">Price Optimization</div>
          <div style="font-size:0.9rem; color:#6b7280; line-height:1.6;">Simulate thousands of price points and identify the one that maximizes your revenue.</div>
        </div>
        <div style="background:linear-gradient(135deg,#fff5f5,#fff0f0); border-radius:16px; padding:1.2rem;">
          <div style="font-size:1.5rem; margin-bottom:0.5rem;">&#128230;</div>
          <div style="font-weight:700; color:#111827; margin-bottom:0.3rem;">Inventory Management</div>
          <div style="font-size:0.9rem; color:#6b7280; line-height:1.6;">Align stock levels with demand forecasts to reduce waste and prevent stockouts.</div>
        </div>
      </div>

      <h2 style="font-size:1.5rem; font-weight:700; color:#111827; margin-top:2rem; margin-bottom:0.8rem;">Our Mission</h2>
      <p class="page-text">To democratize advanced pricing intelligence — making tools that were once available only to large enterprises accessible to every e-commerce business, regardless of size. We're building the pricing co-pilot for the next generation of online retail.</p>

      <h2 style="font-size:1.5rem; font-weight:700; color:#111827; margin-top:2rem; margin-bottom:0.8rem;">Built on Real Data</h2>
      <p class="page-text">VyapaarNXT is powered by the Online Retail II dataset — a rich, real-world collection of over 1 million transactions from a UK-based online retailer. This ensures our models reflect actual buying patterns, price sensitivities, and seasonal trends rather than synthetic or simulated data.</p>
    </div>
    ''', unsafe_allow_html=True)


def render_contact_page():
    st.markdown('''
    <style>
    .page-section { background:#ffffff; border-radius:28px; padding:2.2rem; box-shadow:0 25px 45px rgba(15,23,42,0.06); }
    .page-title { font-size:2.6rem; margin-bottom:1rem; color:#111827; }
    .contact-item { margin-bottom:1.3rem; }
    .contact-label { font-weight:700; color:#111827; }
    .contact-text { color:#4b5563; line-height:1.75; }
    </style>
    <div class="page-section">
      <h1 class="page-title">Contact</h1>
      <div class="contact-item"><div class="contact-label">Email</div><div class="contact-text">support@vyapaarnxt.com</div></div>
      <div class="contact-item"><div class="contact-label">Phone</div><div class="contact-text">+XX-XXX-XXX-XXXX</div></div>
      <div class="contact-item"><div class="contact-label">Address</div><div class="contact-text">Nitte Meenakshi Institute of Technology, Yelahanka, Bangalore, Karnataka</div></div>
    </div>
    ''', unsafe_allow_html=True)


def render_dynamic_price_page():
    with st.spinner('Loading model and dataset...'):
        try:
            model_pipeline = load_model()
        except FileNotFoundError:
            st.error("Model file ('demand_model_pipeline.pkl') not found.")
            st.error("Please run 'python 2_train_model.py' to train and save the model first.")
            st.stop()
        except Exception as e:
            st.error(f"An error occurred while loading the model: {e}")
            st.stop()

        try:
            (
                df_dataset,
                product_category_stats,
                customer_stats,
                country_stats,
                categories,
                countries,
                default_customer_transactions,
                default_customer_total_qty,
                default_customer_avg_price
            ) = load_dataset()
        except Exception as e:
            st.error(f"Error loading Online Retail II dataset: {e}")
            st.stop()

    st.markdown('''
    <style>
    .breadcrumb { color:#6b7280; margin-bottom:1rem; font-size:0.95rem; }
    .page-title { font-size:3rem; font-weight:800; margin-bottom:0.2rem; color:#111827; }
    .page-subtitle { color:#4b5563; margin-bottom:1.7rem; font-size:1.1rem; }
    </style>
    ''', unsafe_allow_html=True)

    st.markdown('<div class="page-title">Dynamic Price Optimization</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Use the existing simulation engine to identify the most profitable price for a product.</div>', unsafe_allow_html=True)

    st.sidebar.header('Market & Product Settings')

    product_category = st.sidebar.selectbox('Product Category:', categories)
    Country = st.sidebar.selectbox('Country:', countries)

    min_price_raw = float(df_dataset['Price'].min())
    max_price_raw = float(df_dataset['Price'].quantile(0.99))
    slider_step = 0.5
    min_price = np.floor(min_price_raw / slider_step) * slider_step
    max_price = np.ceil(max_price_raw / slider_step) * slider_step

    default_our_price = np.clip(
        np.round((min_price + max_price) / 4 / slider_step) * slider_step,
        min_price,
        max_price
    )
    our_price = st.sidebar.slider(
        'Our Price ($):',
        min_value=round(min_price, 2),
        max_value=round(max_price, 2),
        value=round(default_our_price, 2),
        step=slider_step
    )
    default_competitor_price = np.clip(
        np.round(our_price * 1.05 / slider_step) * slider_step,
        min_price,
        max_price
    )
    competitor_price = st.sidebar.slider(
        'Competitor Price ($):',
        min_value=round(min_price, 2),
        max_value=round(max_price, 2),
        value=round(default_competitor_price, 2),
        step=slider_step
    )

    day_of_week = st.sidebar.selectbox('Day of the Week (0=Mon, 6=Sun):', (0, 1, 2, 3, 4, 5, 6))
    month = st.sidebar.selectbox('Month (1-12):', list(range(1, 13)), index=5)

    season_map = {
        12: 'winter', 1: 'winter', 2: 'winter',
        3: 'spring', 4: 'spring', 5: 'spring',
        6: 'summer', 7: 'summer', 8: 'summer',
        9: 'fall', 10: 'fall', 11: 'fall'
    }
    season = season_map[month]

    st.sidebar.markdown('---')
    st.sidebar.header('Customer & Product Profile')
    product_row = product_category_stats[product_category_stats['product_category'] == product_category].iloc[0]
    avg_price = product_row['avg_price']
    avg_quantity = product_row['avg_quantity']
    num_transactions = int(product_row['num_transactions'])
    description_length = int(product_row['median_description_length'])
    days_since_launch = int(product_row['days_since_product_launch'])

    customer_transactions_max = max(100, int(default_customer_transactions))
    customer_transactions_default = min(default_customer_transactions, customer_transactions_max)
    customer_transactions = st.sidebar.number_input(
        'Estimated Customer Transactions:',
        min_value=1,
        max_value=customer_transactions_max,
        value=customer_transactions_default
    )

    customer_total_qty_max = max(200.0, float(default_customer_total_qty))
    customer_total_qty_default = min(default_customer_total_qty, customer_total_qty_max)
    customer_total_qty = st.sidebar.number_input(
        'Customer Total Quantity:',
        min_value=1.0,
        max_value=customer_total_qty_max,
        value=customer_total_qty_default,
        step=1.0
    )

    customer_avg_price_max = max(round(max_price, 2), round(default_customer_avg_price, 2))
    customer_avg_price_default = min(round(default_customer_avg_price, 2), customer_avg_price_max)
    customer_avg_price = st.sidebar.number_input(
        'Customer Avg Price ($):',
        min_value=0.1,
        max_value=customer_avg_price_max,
        value=customer_avg_price_default,
        step=0.5
    )

    country_avg_qty = float(country_stats[country_stats['Country'] == Country]['country_avg_qty'].iloc[0])

    st.sidebar.header('Price Optimization')
    price_share = st.sidebar.slider('Price range width (% of price):', min_value=10, max_value=100, value=40)
    price_steps = st.sidebar.slider('Number of Prices to Test:', min_value=10, max_value=100, value=40)

    price_delta = our_price * price_share / 100.0
    price_range = np.linspace(max(0.5, our_price - price_delta), our_price + price_delta, price_steps)

    if st.sidebar.button('Run Price Optimization', type='primary'):
        inventory_ratio = customer_total_qty / (customer_total_qty + avg_quantity + 1)
        rolling_avg_demand = avg_quantity
        sim_df = pd.DataFrame({
            'day_of_week': [day_of_week] * len(price_range),
            'month': [month] * len(price_range),
            'quarter': [((month - 1) // 3) + 1] * len(price_range),
            'is_weekend': [1 if day_of_week >= 5 else 0] * len(price_range),
            'is_holiday_season': [1 if month in [11, 12] else 0] * len(price_range),
            'description_length': [description_length] * len(price_range),
            'Price': price_range,
            'competitor_price': [competitor_price] * len(price_range),
            'price_difference': price_range - competitor_price,
            'price_ratio': price_range / (competitor_price + 1e-8),
            'avg_quantity': [avg_quantity] * len(price_range),
            'num_transactions': [num_transactions] * len(price_range),
            'customer_transactions': [customer_transactions] * len(price_range),
            'customer_total_qty': [customer_total_qty] * len(price_range),
            'customer_avg_price': [customer_avg_price] * len(price_range),
            'country_avg_qty': [country_avg_qty] * len(price_range),
            'days_since_product_launch': [days_since_launch] * len(price_range),
            'inventory_ratio': [inventory_ratio] * len(price_range),
            'rolling_avg_demand': [rolling_avg_demand] * len(price_range),
            'product_category': [product_category] * len(price_range),
            'Country': [Country] * len(price_range),
            'season': [season] * len(price_range)
        })

        predicted_log = model_pipeline.predict(sim_df)
        predicted_demand = np.expm1(predicted_log)
        predicted_demand = np.maximum(0, predicted_demand)
        sim_df['predicted_demand'] = predicted_demand
        sim_df['revenue'] = sim_df['Price'] * sim_df['predicted_demand']

        best_row = sim_df.loc[sim_df['revenue'].idxmax()]

        st.markdown('''
        <style>
        .results-container { margin-top:1.5rem; }
        .results-row { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-bottom:1.5rem; }
        .results-card { background:#ffffff; border-radius:22px; padding:1.5rem; box-shadow:0 15px 35px rgba(15,23,42,0.08); }
        .results-value { font-size:2.2rem; font-weight:800; margin:0; color:#111827; }
        .results-label { color:#6b7280; font-size:1rem; margin-top:0.45rem; }
        </style>
        ''', unsafe_allow_html=True)

        st.markdown('<div class="results-container">', unsafe_allow_html=True)
        st.markdown('<div class="results-row">', unsafe_allow_html=True)
        st.markdown(f'<div class="results-card"><p class="results-label">Optimal Price</p><p class="results-value">${best_row["Price"]:.2f}</p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="results-card"><p class="results-label">Estimated Revenue</p><p class="results-value">${best_row["revenue"]:.2f}</p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="results-card"><p class="results-label">Predicted Units Sold</p><p class="results-value">{best_row["predicted_demand"]:.1f}</p></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('### 📈 Price vs Predicted Revenue')
        st.line_chart(sim_df.set_index('Price')['revenue'])

        st.markdown('### 📉 Price vs Predicted Demand (Price Elasticity)')
        st.line_chart(sim_df.set_index('Price')['predicted_demand'])

        st.markdown('### 📋 Simulation Data Table')
        table_df = sim_df[['Price', 'predicted_demand', 'revenue']].rename(columns={
            'Price': 'Our Price ($)',
            'predicted_demand': 'Predicted Demand (units)',
            'revenue': 'Predicted Revenue ($)'
        })
        st.dataframe(table_df)


def get_query_params():
    """Return query params as a plain dict, compatible with all Streamlit versions."""
    try:
        # Streamlit >= 1.30 uses st.query_params (a mapping-like object)
        qp = st.query_params
        return dict(qp)
    except Exception:
        pass
    try:
        return st.experimental_get_query_params()
    except Exception:
        pass
    return {}


def main():
    init_page_state()

    # Global style overrides — injected first so they apply across all pages
    st.markdown('''
    <style>
    /* Remove Streamlit default top padding and header space */
    #root > div:first-child { padding-top: 0 !important; }
    .stApp > header { display: none !important; }
    .stApp { margin-top: 0 !important; }
    [data-testid="stAppViewContainer"] { padding-top: 0 !important; }
    [data-testid="stHeader"] { display: none !important; }
    [data-testid="stToolbar"] { display: none !important; }
    .block-container { padding-top: 0.5rem !important; }
    /* Hide sidebar collapse/expand button so it can never be collapsed */
    [data-testid="collapsedControl"] { display: none !important; }
    [data-testid="stSidebarCollapseButton"] { display: none !important; }
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] { display: none !important; }
    /* Target Streamlit's actual rendered button element */
    [data-testid="stButton"] > button {
        background: linear-gradient(135deg, #ff5a5f 0%, #ff9a5c 100%) !important;
        color: white !important;
        padding: 0.85rem 2.5rem !important;
        border-radius: 999px !important;
        border: none !important;
        box-shadow: 0 6px 24px rgba(255,90,95,0.45) !important;
        font-weight: 800 !important;
        font-size: 1.05rem !important;
    }
    [data-testid="stButton"] > button:hover {
        background: linear-gradient(135deg, #e84e53 0%, #e88040 100%) !important;
        color: white !important;
        box-shadow: 0 10px 32px rgba(255,90,95,0.6) !important;
    }
    </style>
    ''', unsafe_allow_html=True)

    params = get_query_params()
    if 'page' in params and params.get('page'):
        page_param = params.get('page')
        if isinstance(page_param, (list, tuple)):
            requested_page = page_param[0]
        else:
            requested_page = page_param

        if requested_page in ['home', 'solutions', 'dynamic_price', 'about', 'contact']:
            set_page(requested_page)
    elif 'open_dynamic_price' in params:
        set_page('dynamic_price')
    else:
        # No page query param — always start on home for a fresh load
        if 'page' not in st.session_state:
            set_page('home')

    page = st.session_state.get('page', 'home')
    if page not in ['home', 'solutions', 'dynamic_price', 'about', 'contact']:
        page = 'home'
        st.session_state.page = page

    render_navbar(page)

    if page == 'home':
        render_home_page()
    elif page == 'solutions':
        render_solutions_page()
    elif page == 'dynamic_price':
        render_dynamic_price_page()
    elif page == 'about':
        render_about_page()
    else:
        render_contact_page()


if __name__ == '__main__':
    main()
