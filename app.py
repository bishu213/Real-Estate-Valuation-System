import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
import time
import os
from typing import Dict, List, Optional

# Page config
st.set_page_config(
    page_title="RealEstate AI - Smart Property Valuation", 
    page_icon="🏠", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------- Data Management -------------------------
class DataManager:
    """Manages data persistence for users, favorites, and chat history"""
    
    @staticmethod
    def save_data(filename: str, data):
        """Save data to JSON file"""
        try:
            with open(f"{filename}.json", 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving data: {e}")
    
    @staticmethod
    def load_data(filename: str, default=None):
        """Load data from JSON file"""
        try:
            with open(f"{filename}.json", 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return default if default is not None else {}
        except Exception as e:
            print(f"Error loading data: {e}")
            return default if default is not None else {}

# ------------------------- Sample Data with Images -------------------------
sample_properties = [
    {
        'id': 1, 
        'title': 'Luxury Villa in Downtown', 
        'location': 'Downtown', 
        'price': 750000, 
        'bedrooms': 4, 
        'bathrooms': 3, 
        'sqft': 2500, 
        'type': 'Villa', 
        'image_url': 'https://images.unsplash.com/photo-1613490493576-7fde63acd811?w=400',
        'year_built': 2018,
        'rating': 4.8,
        'description': 'Stunning modern villa with premium finishes and panoramic city views. Features smart home technology and private garden.',
        'features': ['Smart Home', 'Garden', 'Parking', 'Pool', 'City View'],
        'agent': 'Sarah Johnson',
        'agent_photo': 'https://images.unsplash.com/photo-1494790108755-2616b612b786?w=100'
    },
    {
        'id': 2, 
        'title': 'Modern Apartment with Sea View', 
        'location': 'Beachfront', 
        'price': 450000, 
        'bedrooms': 3, 
        'bathrooms': 2, 
        'sqft': 1800, 
        'type': 'Apartment', 
        'image_url': 'https://images.unsplash.com/photo-1545324418-cc1a3fa10c00?w=400',
        'year_built': 2020,
        'rating': 4.6,
        'description': 'Luxurious beachfront apartment with breathtaking ocean views. Includes concierge service and fitness center.',
        'features': ['Ocean View', 'Concierge', 'Gym', 'Balcony', 'Pool'],
        'agent': 'Mike Chen',
        'agent_photo': 'https://images.unsplash.com/photo-1472099645785-5658abf4ff4e?w=100'
    },
    {
        'id': 3, 
        'title': 'Cozy Family Home', 
        'location': 'Suburbs', 
        'price': 320000, 
        'bedrooms': 3, 
        'bathrooms': 2, 
        'sqft': 1600, 
        'type': 'House', 
        'image_url': 'https://images.unsplash.com/photo-1518780664697-55e3ad937233?w=400',
        'year_built': 2015,
        'rating': 4.4,
        'description': 'Perfect family home in quiet neighborhood with excellent schools. Recently renovated with energy-efficient features.',
        'features': ['Renovated', 'Energy Efficient', 'Garden', 'Garage', 'Playground'],
        'agent': 'Emily Davis',
        'agent_photo': 'https://images.unsplash.com/photo-1438761681033-6461ffad8d80?w=100'
    },
    {
        'id': 4, 
        'title': 'Urban Penthouse', 
        'location': 'City Center', 
        'price': 890000, 
        'bedrooms': 3, 
        'bathrooms': 3, 
        'sqft': 2200, 
        'type': 'Penthouse', 
        'image_url': 'https://images.unsplash.com/photo-1540518614846-7eded1027f2b?w=400',
        'year_built': 2022,
        'rating': 4.9,
        'description': 'Luxurious penthouse with panoramic city views, private terrace, and premium amenities.',
        'features': ['Terrace', 'City View', 'Luxury Finishes', 'Smart Home', 'Concierge'],
        'agent': 'David Wilson',
        'agent_photo': 'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=100'
    }
]

# Market trends data
market_data = pd.DataFrame({
    'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug'],
    'Average_Price': [450000, 465000, 480000, 490000, 505000, 520000, 535000, 545000],
    'Transactions': [120, 135, 142, 158, 165, 180, 175, 190],
    'Price_Per_Sqft': [280, 285, 295, 300, 310, 320, 325, 330]
})

# ------------------------- Session State Initialization -------------------------
def initialize_session_state():
    """Initialize all session state variables"""
    if 'users' not in st.session_state:
        st.session_state.users = DataManager.load_data('users', {})
    
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None
    
    if 'favorites' not in st.session_state:
        st.session_state.favorites = DataManager.load_data('favorites', {})
    
    if 'selected_menu' not in st.session_state:
        st.session_state.selected_menu = "Home"
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = DataManager.load_data('chat_history', {})
    
    if 'valuation_history' not in st.session_state:
        st.session_state.valuation_history = DataManager.load_data('valuation_history', {})
    
    if 'show_valuation' not in st.session_state:
        st.session_state.show_valuation = False
    
    if 'emi_result' not in st.session_state:
        st.session_state.emi_result = None
    
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    
    if 'auth_tab' not in st.session_state:
        st.session_state.auth_tab = 'login'
    
    if 'valuation_result' not in st.session_state:
        st.session_state.valuation_result = None
    
    if 'valuation_property' not in st.session_state:
        st.session_state.valuation_property = None

# ------------------------- Model Loader -------------------------
@st.cache_resource
def load_model():
    """Load the ML model with fallback to demo mode"""
    try:
        with open('real_estate_model.pkl', 'rb') as f:
            model = pickle.load(f)
            st.session_state.model_loaded = True
            return model
    except:
        return None

# ------------------------- Currency Conversion Functions -------------------------
def usd_to_inr(usd_amount):
    """Convert USD to Indian Rupees (approximate conversion rate)"""
    conversion_rate = 83.0  # Current approximate USD to INR rate
    return usd_amount * conversion_rate

def format_indian_currency(amount):
    """Format currency in Indian numbering system"""
    amount = float(amount)
    if amount >= 10000000:  # Crores
        return f"₹{amount/10000000:.2f} Crore"
    elif amount >= 100000:  # Lakhs
        return f"₹{amount/100000:.2f} Lakh"
    else:
        return f"₹{amount:,.0f}"

def format_currency_display(usd_amount, show_usd=True):
    """Format currency display with both USD and INR"""
    inr_amount = usd_to_inr(usd_amount)
    if show_usd:
        return f"${usd_amount:,.0f} ({format_indian_currency(inr_amount)})"
    else:
        return format_indian_currency(inr_amount)

# ------------------------- Enhanced CSS Styling -------------------------
st.markdown("""
<style>
    /* Main styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    /* Professional Navbar */
    .navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: white;
        padding: 1rem 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #f0f0f0;
    }
    
    .nav-brand {
        font-size: 1.5rem;
        font-weight: 700;
        color: #2c3e50;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .nav-items {
        display: flex;
        gap: 0.5rem;
    }
    
    /* Modern Card styling */
    .property-card {
        border-radius: 20px;
        overflow: hidden;
        background: white;
        box-shadow: 0 8px 30px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        margin-bottom: 2rem;
        border: 1px solid #f8f9fa;
        height: 100%;
        display: flex;
        flex-direction: column;
    }
    
    .property-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 20px 40px rgba(0,0,0,0.15);
    }
    
    .property-image-container {
        width: 100%;
        height: 250px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #f8f9fa;
    }
    
    .property-image {
        width: 100%;
        height: 100%;
        object-fit: cover;
    }
    
    .property-content {
        padding: 1.5rem;
        flex-grow: 1;
        display: flex;
        flex-direction: column;
    }
    
    /* Modern Auth Design */
    .auth-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 2rem;
    }
    
    .auth-card {
        background: white;
        border-radius: 24px;
        box-shadow: 0 25px 50px rgba(0,0,0,0.15);
        overflow: hidden;
        width: 100%;
        max-width: 420px;
        margin: 2rem;
    }
    
    .auth-header {
        background: white;
        padding: 2.5rem 2rem 1rem 2rem;
        text-align: center;
        border-bottom: 1px solid #f0f0f0;
    }
    
    .auth-body {
        padding: 2rem;
    }
    
    /* Form styling */
    .form-group {
        margin-bottom: 1.5rem;
    }
    
    .form-label {
        display: block;
        margin-bottom: 0.5rem;
        font-weight: 600;
        color: #2c3e50;
    }
    
    .form-input {
        width: 100%;
        padding: 0.8rem 1rem;
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        font-size: 1rem;
        transition: all 0.3s ease;
        background: white;
    }
    
    .form-input:focus {
        outline: none;
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.06);
        text-align: center;
        border-left: 4px solid #667eea;
        height: 100%;
        transition: transform 0.2s ease;
        margin-bottom: 1rem;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
    }
    
    /* Feature tags */
    .feature-tag {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        margin: 0.2rem;
        display: inline-block;
        font-weight: 500;
    }
    
    /* Agent info */
    .agent-info {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin-top: auto;
        padding-top: 1rem;
        border-top: 1px solid #f0f0f0;
    }
    
    .agent-avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        object-fit: cover;
    }
    
    /* Custom buttons */
    .auth-button {
        width: 100%;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-size: 1rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        margin-top: 1rem;
    }
    
    .auth-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom streamlit overrides */
    .stButton > button {
        border-radius: 12px;
        padding: 0.8rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        border: none;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
    }
    
    /* Property info styling */
    .property-title {
        color: #2c3e50;
        margin-bottom: 0.5rem;
        font-size: 1.2rem;
        font-weight: 600;
    }
    
    .property-description {
        color: #7f8c8d;
        margin-bottom: 1rem;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    
    .property-details {
        display: flex;
        justify-content: space-between;
        margin-bottom: 1rem;
        color: #666;
        font-size: 0.9rem;
    }
    
    .property-price {
        color: #667eea;
        font-size: 1.4rem;
        font-weight: bold;
        margin: 0;
    }
    
    /* Currency display */
    .currency-conversion {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1rem;
        border-left: 4px solid #27ae60;
    }
    
    /* Indian currency highlight */
    .inr-price {
        color: #27ae60;
        font-weight: 600;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------- Utility Functions -------------------------
def save_all_data():
    """Save all session state data to files"""
    DataManager.save_data('users', st.session_state.users)
    DataManager.save_data('favorites', st.session_state.favorites)
    DataManager.save_data('chat_history', st.session_state.chat_history)
    DataManager.save_data('valuation_history', st.session_state.valuation_history)

def safe_rerun():
    """Safely rerun the app"""
    st.rerun()

def validate_email(email: str) -> bool:
    """Basic email validation"""
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_phone(phone: str) -> bool:
    """Basic phone validation"""
    import re
    pattern = r'^[\+]?[1-9][\d]{0,15}$'
    return re.match(pattern, phone.replace(" ", "").replace("-", "")) is not None

def require_login():
    """Check if user is logged in, redirect to login if not"""
    if not st.session_state.current_user:
        st.warning("🔐 Please login to access this feature")
        if st.button("Go to Login"):
            st.session_state.selected_menu = "Login/Register"
            safe_rerun()
        return False
    return True

# ------------------------- Sidebar -------------------------
def render_sidebar():
    """Render the sidebar with user info and quick actions"""
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <h2 style="color: #2c3e50; margin-bottom: 0.5rem;">🏠 RealEstate AI</h2>
            <p style="color: #7f8c8d; font-size: 0.9rem;">Smart Property Valuation</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        if st.session_state.current_user:
            user_info = st.session_state.users[st.session_state.current_user]
            st.markdown(f"### 👋 Welcome, {user_info['name'].split()[0]}!")
            st.markdown(f"**Email:** {st.session_state.current_user}")
            st.markdown(f"**Member since:** {user_info['joined_date']}")
            
            # Logout button in sidebar
            if st.button("🚪 Logout", use_container_width=True, key="sidebar_logout"):
                st.session_state.current_user = None
                st.session_state.selected_menu = "Home"
                save_all_data()
                safe_rerun()
        else:
            st.markdown("### Welcome Guest!")
            st.info("🔐 Login to access all features and save your favorites.")
        
        st.markdown("---")
        st.markdown("### 📊 Market Snapshot")
        
        # Convert all metrics to INR
        avg_price_inr = usd_to_inr(545000)
        price_sqft_inr = usd_to_inr(330)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Avg Price", format_indian_currency(avg_price_inr), "+2.1%")
        with col2:
            st.metric("Trend", "📈 +5.2%")
        
        st.metric("Properties", "1,892", "+3.4%")
        st.metric("Days on Market", "26", "-8%")
        st.metric("Price/Sq Ft", format_indian_currency(price_sqft_inr), "+3.1%")
        
        st.markdown("---")
        st.markdown("### 🚀 Quick Actions")
        
        if st.button("🏠 Browse Properties", use_container_width=True):
            st.session_state.selected_menu = "Home"
            safe_rerun()
            
        if st.button("💰 Get Valuation", use_container_width=True):
            if require_login():
                st.session_state.selected_menu = "Property Valuation"
                safe_rerun()
            
        if st.button("📈 Market Analysis", use_container_width=True):
            if require_login():
                st.session_state.selected_menu = "Market Analysis"
                safe_rerun()

# ------------------------- Professional Navigation -------------------------
def create_navbar():
    """Create professional navigation bar"""
    st.markdown("""
    <div class="navbar">
        <div class="nav-brand">
            <span>🏠 RealEstate AI</span>
        </div>
        <div class="nav-items">
    """, unsafe_allow_html=True)
    
    # Define menu items based on login status
    if st.session_state.current_user:
        menu_items = ["Home", "Property Valuation", "Market Analysis", "EMI Calculator", "AI Assistant", "Favorites"]
    else:
        menu_items = ["Home", "Login/Register"]
    
    # Create navigation items
    cols = st.columns(len(menu_items))
    for i, item in enumerate(menu_items):
        with cols[i]:
            is_active = st.session_state.selected_menu == item
            display_name = item
            
            # Shorten display names for better fit
            if item == "Property Valuation":
                display_name = "Valuation"
            elif item == "Market Analysis":
                display_name = "Market"
            elif item == "EMI Calculator":
                display_name = "EMI"
            elif item == "AI Assistant":
                display_name = "Assistant"
            elif item == "Login/Register":
                display_name = "Login"
            
            if st.button(display_name, key=f"nav_{item}", use_container_width=True):
                st.session_state.selected_menu = item
                safe_rerun()
    
    # Add logout button to navbar if user is logged in
    if st.session_state.current_user:
        st.markdown("""
        <div style="margin-left: auto;">
        """, unsafe_allow_html=True)
        
        if st.button("🚪 Logout", key="navbar_logout", use_container_width=True):
            st.session_state.current_user = None
            st.session_state.selected_menu = "Home"
            save_all_data()
            safe_rerun()
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("""
        </div>
    </div>
    """, unsafe_allow_html=True)

# ------------------------- Enhanced Pages -------------------------

def login_register_page():
    """Modern login and registration page"""
    st.markdown("""
    <div class="auth-container">
        <div class="auth-card">
            <div class="auth-header">
                <h2 style="margin: 0; font-size: 1.8rem; color: #2c3e50;">Welcome to RealEstate AI</h2>
                <p style="margin: 0.5rem 0 0 0; color: #7f8c8d;">Smart property valuation platform</p>
            </div>
            <div class="auth-body">
    """, unsafe_allow_html=True)
    
    # Custom tabs implementation
    col1, col2 = st.columns(2)
    with col1:
        login_active = st.session_state.get('auth_tab', 'login') == 'login'
        if st.button("🔐 Sign In", use_container_width=True, type="primary" if login_active else "secondary"):
            st.session_state.auth_tab = 'login'
            safe_rerun()
    with col2:
        register_active = st.session_state.get('auth_tab', 'login') == 'register'
        if st.button("📝 Create Account", use_container_width=True, type="primary" if register_active else "secondary"):
            st.session_state.auth_tab = 'register'
            safe_rerun()
    
    st.markdown("---")
    
    if st.session_state.get('auth_tab', 'login') == 'login':
        # Login Form
        with st.form("login_form"):
            st.subheader("Sign In to Your Account")
            
            email = st.text_input("📧 Email Address", placeholder="your.email@example.com")
            password = st.text_input("🔑 Password", type="password", placeholder="Enter your password")
            
            if st.form_submit_button("🚀 Sign In", use_container_width=True):
                if not email or not password:
                    st.error("❌ Please fill in all fields")
                elif email in st.session_state.users:
                    if st.session_state.users[email]['password'] == password:
                        st.session_state.current_user = email
                        st.session_state.selected_menu = "Home"
                        st.success("🎉 Login successful!")
                        save_all_data()
                        time.sleep(1)
                        safe_rerun()
                    else:
                        st.error("❌ Invalid password")
                else:
                    st.error("❌ Email not registered")
    
    else:
        # Registration Form
        with st.form("register_form"):
            st.subheader("Create New Account")
            
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("👤 Full Name", placeholder="John Doe")
            with col2:
                phone = st.text_input("📞 Phone", placeholder="+1 234 567 8900")
            
            email = st.text_input("📧 Email Address", placeholder="your.email@example.com")
            
            col3, col4 = st.columns(2)
            with col3:
                password = st.text_input("🔑 Password", type="password", placeholder="Create password")
            with col4:
                confirm_password = st.text_input("✅ Confirm Password", type="password", placeholder="Confirm password")
            
            if st.form_submit_button("🌟 Create Account", use_container_width=True):
                if not all([email, password, confirm_password, name, phone]):
                    st.error("❌ Please fill in all fields")
                elif not validate_email(email):
                    st.error("❌ Please enter a valid email address")
                elif not validate_phone(phone):
                    st.error("❌ Please enter a valid phone number")
                elif password != confirm_password:
                    st.error("❌ Passwords do not match")
                elif len(password) < 6:
                    st.error("❌ Password must be at least 6 characters long")
                elif email in st.session_state.users:
                    st.error("❌ Email already registered")
                else:
                    st.session_state.users[email] = {
                        'password': password,
                        'name': name,
                        'phone': phone,
                        'joined_date': datetime.now().strftime("%Y-%m-%d")
                    }
                    st.session_state.favorites[email] = []
                    st.success("🎉 Account created successfully! Please sign in.")
                    save_all_data()
                    time.sleep(1)
                    st.session_state.auth_tab = 'login'
                    safe_rerun()
    
    st.markdown("""
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def home_page():
    """Modern home page with featured properties"""
    # Hero Section
    st.markdown("""
    <div class="main-header">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div style="flex: 2;">
                <h1 style="font-size: 3rem; margin-bottom: 1rem; font-weight: 700;">Find Your Dream Home</h1>
                <p style="font-size: 1.2rem; margin-bottom: 2rem; opacity: 0.9;">
                    AI-powered property valuation and market insights to help you make smart real estate decisions
                </p>
                <div style="display: flex; gap: 1rem;">
                    <div style="background: white; color: #667eea; padding: 1rem 2rem; border-radius: 12px; font-weight: 600;">
                        🏠 Browse Properties
                    </div>
                    <div style="background: transparent; color: white; border: 2px solid white; padding: 1rem 2rem; border-radius: 12px; font-weight: 600;">
                        💰 Get Valuation
                    </div>
                </div>
            </div>
            <div style="flex: 1; text-align: center;">
                <div style="font-size: 8rem;">🏠</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Fixed Market Overview - All in INR
    st.subheader("📈 Market Overview")
    
    # Create columns for the metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_price_inr = usd_to_inr(545000)
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;">Average Price</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #2c3e50;">{format_indian_currency(avg_price_inr)}</div>
            <div style="font-size: 0.8rem; color: #27ae60;">+2.1% ↗</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;">Properties Listed</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #2c3e50;">1,892</div>
            <div style="font-size: 0.8rem; color: #27ae60;">+5.7% ↗</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;">Days on Market</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #2c3e50;">26</div>
            <div style="font-size: 0.8rem; color: #e74c3c;">-8% ↘</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        price_sqft_inr = usd_to_inr(330)
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;">Price/Sq Ft</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #2c3e50;">{format_indian_currency(price_sqft_inr)}</div>
            <div style="font-size: 0.8rem; color: #27ae60;">+3.1% ↗</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Featured Properties - All prices in INR
    st.subheader("🌟 Featured Properties")
    st.markdown("<p style='color: #666; margin-bottom: 2rem;'>Discover handpicked properties with great value and potential</p>", unsafe_allow_html=True)
    
    # Display properties in a consistent grid
    cols = st.columns(2)
    for i, prop in enumerate(sample_properties):
        with cols[i % 2]:
            # Create a container for each property card with consistent sizing
            st.markdown('<div class="property-card">', unsafe_allow_html=True)
            
            # Property Image - FIXED: Consistent size for all images
            st.markdown(f'''
            <div class="property-image-container">
                <img src="{prop['image_url']}" class="property-image" alt="{prop['title']}">
            </div>
            ''', unsafe_allow_html=True)
            
            # Property Content
            st.markdown('<div class="property-content">', unsafe_allow_html=True)
            
            # Property Title and Rating
            col_title, col_rating = st.columns([3, 1])
            with col_title:
                st.markdown(f"<h3 class='property-title'>{prop['title']}</h3>", unsafe_allow_html=True)
            with col_rating:
                st.markdown(f"<div style='background: #27ae60; color: white; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 600; text-align: center;'>⭐ {prop['rating']}</div>", unsafe_allow_html=True)
            
            # Property Description
            st.markdown(f"<p class='property-description'>{prop['description']}</p>", unsafe_allow_html=True)
            
            # Location and Room Details
            col_loc, col_rooms = st.columns(2)
            with col_loc:
                st.markdown(f"📍 **{prop['location']}**")
            with col_rooms:
                st.markdown(f"🛏️ **{prop['bedrooms']} BR** | 🚿 **{prop['bathrooms']} BA**")
            
            # Features
            st.markdown("**Features:**")
            features_cols = st.columns(3)
            feature_tags_html = "".join([f'<span class="feature-tag">{feature}</span>' for feature in prop['features'][:3]])
            st.markdown(f'<div style="margin-bottom: 1rem;">{feature_tags_html}</div>', unsafe_allow_html=True)
            
            # Price and Square Footage - PRIMARY DISPLAY IN INR
            col_price, col_sqft = st.columns(2)
            with col_price:
                inr_price = usd_to_inr(prop['price'])
                st.markdown(f"<h4 class='property-price'>{format_indian_currency(inr_price)}</h4>", unsafe_allow_html=True)
                # Show USD as secondary
                st.markdown(f"<div style='font-size: 0.9rem; color: #7f8c8d;'>${prop['price']:,}</div>", unsafe_allow_html=True)
            with col_sqft:
                st.markdown(f"<div style='font-size: 0.8rem; color: #7f8c8d; text-align: right;'>{prop['sqft']} sqft</div>", unsafe_allow_html=True)
            
            # Agent Info
            col_agent_img, col_agent_info = st.columns([1, 4])
            with col_agent_img:
                st.markdown(f'<img src="{prop["agent_photo"]}" class="agent-avatar" alt="Agent">', unsafe_allow_html=True)
            with col_agent_info:
                st.markdown(f"**{prop['agent']}**")
                st.markdown("<div style='font-size: 0.8rem; color: #7f8c8d;'>Real Estate Agent</div>", unsafe_allow_html=True)
            
            # Action Buttons
            col_save, col_value = st.columns(2)
            with col_save:
                if st.button(f"❤️ Save", key=f"fav_{prop['id']}", use_container_width=True):
                    if st.session_state.current_user:
                        if prop['id'] not in st.session_state.favorites[st.session_state.current_user]:
                            st.session_state.favorites[st.session_state.current_user].append(prop['id'])
                            st.success("✅ Added to favorites!")
                            save_all_data()
                        else:
                            st.info("ℹ️ Already in favorites")
                    else:
                        st.warning("🔐 Please login to save properties")
            with col_value:
                if st.button(f"💰 Value", key=f"value_{prop['id']}", use_container_width=True):
                    if require_login():
                        st.session_state.selected_menu = "Property Valuation"
                        st.session_state.valuation_property = prop
                        safe_rerun()
            
            st.markdown('</div>', unsafe_allow_html=True)  # Close property-content
            st.markdown('</div>', unsafe_allow_html=True)  # Close property-card
            
            st.markdown("<br>", unsafe_allow_html=True)  # Add spacing between cards

def valuation_page():
    """Modern property valuation page - REQUIRES LOGIN"""
    if not require_login():
        return
        
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.markdown("# 💰 AI Property Valuation")
    st.markdown("Get accurate market value estimates using our advanced machine learning model")
    st.markdown('</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.form("val_form"):
            st.subheader("🏡 Property Details")
            
            col1a, col1b = st.columns(2)
            with col1a:
                property_type = st.selectbox("Property Type", ["Apartment", "House", "Villa", "Commercial", "Townhouse"])
                location = st.selectbox("Location", ["Downtown", "Suburbs", "Beachfront", "Rural", "Urban Core"])
                bedrooms = st.slider("Bedrooms", 1, 10, 3)
                bathrooms = st.slider("Bathrooms", 1, 8, 2)
            
            with col1b:
                sqft = st.number_input("Square Footage", 500, 10000, 1500, 100)
                year_built = st.slider("Year Built", 1900, 2024, 2010)
                lot_size = st.number_input("Lot Size (sqft)", 1000, 50000, 5000, 500)
                property_age = 2024 - year_built
                st.info(f"Property Age: {property_age} years")
            
            st.subheader("🛠️ Features & Amenities")
            col2a, col2b, col2c = st.columns(3)
            with col2a:
                parking = st.checkbox("Parking/Garage")
                garden = st.checkbox("Garden/Yard")
                pool = st.checkbox("Swimming Pool")
            with col2b:
                fireplace = st.checkbox("Fireplace")
                basement = st.checkbox("Basement")
                smart_home = st.checkbox("Smart Home")
            with col2c:
                renovated = st.checkbox("Recently Renovated")
                energy_efficient = st.checkbox("Energy Efficient")
                security_system = st.checkbox("Security System")
            
            st.subheader("📍 Location Factors")
            col3a, col3b, col3c = st.columns(3)
            with col3a:
                distance = st.slider("Distance from City Center (miles)", 0, 50, 5)
            with col3b:
                transport = st.selectbox("Public Transport", ["Excellent", "Good", "Average", "Poor"])
            with col3c:
                schools = st.selectbox("School Quality", ["Excellent", "Good", "Average", "Poor"])
            
            # Add to Favorites button in valuation form
            st.subheader("💾 Save Valuation")
            valuation_name = st.text_input("Valuation Name", placeholder="My Home Valuation")
            
            col_save, col_calc = st.columns(2)
            with col_save:
                save_valuation = st.form_submit_button("❤️ Save to Favorites", use_container_width=True)
            with col_calc:
                calculate_valuation = st.form_submit_button("🎯 Get AI Valuation", use_container_width=True)
            
            if calculate_valuation or save_valuation:
                with st.spinner("🤖 Analyzing property details..."):
                    time.sleep(2)
                    
                    # Demo valuation calculation
                    base_price_per_sqft = 250
                    
                    location_multipliers = {
                        "Downtown": 1.4, "Urban Core": 1.3, 
                        "Beachfront": 1.5, "Suburbs": 1.0, "Rural": 0.8
                    }
                    
                    type_multipliers = {
                        "Apartment": 1.0, "House": 1.2, "Villa": 1.5, 
                        "Commercial": 1.3, "Townhouse": 1.1
                    }
                    
                    feature_bonus = 0
                    if parking: feature_bonus += 5000
                    if garden: feature_bonus += 8000
                    if pool: feature_bonus += 15000
                    if fireplace: feature_bonus += 3000
                    if basement: feature_bonus += 10000
                    if smart_home: feature_bonus += 7000
                    if renovated: feature_bonus += 20000
                    if energy_efficient: feature_bonus += 5000
                    if security_system: feature_bonus += 2000
                    
                    base_value = sqft * base_price_per_sqft
                    location_adjustment = location_multipliers.get(location, 1.0)
                    type_adjustment = type_multipliers.get(property_type, 1.0)
                    
                    age_depreciation = max(0, (property_age - 10) * 0.005) if property_age > 10 else 0
                    room_adjustment = 1 + (bedrooms - 2) * 0.08 + (bathrooms - 1) * 0.05
                    
                    demo_val = (base_value * location_adjustment * type_adjustment * 
                               (1 - age_depreciation) * room_adjustment + feature_bonus)
                    
                    demo_val *= np.random.uniform(0.95, 1.05)
                    
                    st.session_state.valuation_result = demo_val
                    st.session_state.show_valuation = True
                    
                    # Save to favorites if requested
                    if save_valuation and valuation_name:
                        if st.session_state.current_user:
                            valuation_id = f"val_{int(time.time())}"
                            if st.session_state.current_user not in st.session_state.valuation_history:
                                st.session_state.valuation_history[st.session_state.current_user] = []
                            
                            st.session_state.valuation_history[st.session_state.current_user].append({
                                'id': valuation_id,
                                'name': valuation_name,
                                'timestamp': datetime.now().isoformat(),
                                'property_type': property_type,
                                'location': location,
                                'bedrooms': bedrooms,
                                'bathrooms': bathrooms,
                                'sqft': sqft,
                                'valuation': demo_val
                            })
                            save_all_data()
                            st.success(f"✅ Valuation '{valuation_name}' saved to favorites!")
    
    with col2:
        st.subheader("💡 Valuation Tips")
        st.info("""
        **For accurate valuation:**
        - Provide exact square footage
        - Include all recent renovations
        - Consider neighborhood comparables
        - Account for unique features
        """)
        
        if st.session_state.get('show_valuation', False):
            st.markdown("---")
            st.subheader("🎯 Valuation Result")
            
            valuation = st.session_state.valuation_result
            inr_valuation = usd_to_inr(valuation)
            
            # Create valuation display with PRIMARY IN INR
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 2rem; border-radius: 15px; color: white; text-align: center;">
                <h3>Estimated Value</h3>
                <div style="font-size: 2.5rem; font-weight: bold; margin: 1rem 0;">
                    {format_indian_currency(inr_valuation)}
                </div>
                <div style="font-size: 1.2rem; margin-bottom: 1rem;">
                    ${valuation:,.0f}
                </div>
                <div style="background: rgba(255,255,255,0.2); padding: 0.5rem; border-radius: 10px;">
                    Confidence: 92%
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Price breakdown in INR
            st.subheader("📊 Price Breakdown")
            col_break1, col_break2, col_break3 = st.columns(3)
            with col_break1:
                st.metric("Base Value", format_indian_currency(usd_to_inr(valuation * 0.6)))
            with col_break2:
                st.metric("Location Premium", format_indian_currency(usd_to_inr(valuation * 0.25)))
            with col_break3:
                st.metric("Feature Value", format_indian_currency(usd_to_inr(valuation * 0.15)))
            
            # Price Prediction for next years in INR
            st.subheader("📈 Price Prediction")
            prediction_1yr = valuation * 1.05  # 5% increase
            prediction_3yr = valuation * 1.16  # 16% increase over 3 years
            prediction_5yr = valuation * 1.28  # 28% increase over 5 years
            
            col_pred1, col_pred2, col_pred3 = st.columns(3)
            with col_pred1:
                st.metric("1 Year", format_indian_currency(usd_to_inr(prediction_1yr)), "+5%")
            with col_pred2:
                st.metric("3 Years", format_indian_currency(usd_to_inr(prediction_3yr)), "+16%")
            with col_pred3:
                st.metric("5 Years", format_indian_currency(usd_to_inr(prediction_5yr)), "+28%")

def market_analysis_page():
    """Market analysis page with trends and insights - REQUIRES LOGIN"""
    if not require_login():
        return
        
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.markdown("# 📊 Market Analysis")
    st.markdown("Comprehensive real estate market trends and insights")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Convert market data to INR
    market_data_inr = market_data.copy()
    market_data_inr['Average_Price_INR'] = market_data_inr['Average_Price'].apply(usd_to_inr)
    market_data_inr['Price_Per_Sqft_INR'] = market_data_inr['Price_Per_Sqft'].apply(usd_to_inr)
    
    # Market trends
    st.subheader("📈 Market Trends - Price vs Transactions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.line_chart(market_data_inr.set_index('Month')['Average_Price_INR'])
        st.caption("Average Property Prices Over Time (INR)")
    
    with col2:
        st.bar_chart(market_data_inr.set_index('Month')['Transactions'])
        st.caption("Number of Transactions")
    
    # Location analysis in INR
    st.subheader("🏙️ Price by Location")
    location_data = pd.DataFrame({
        'Location': ['Downtown', 'Beachfront', 'Urban Core', 'Suburbs', 'Rural'],
        'Avg_Price_INR': [usd_to_inr(750000), usd_to_inr(680000), usd_to_inr(550000), usd_to_inr(420000), usd_to_inr(320000)],
        'Price_per_SqFt_INR': [usd_to_inr(450), usd_to_inr(420), usd_to_inr(380), usd_to_inr(320), usd_to_inr(280)]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Format the INR values for display
        display_data = location_data.copy()
        display_data['Avg_Price'] = display_data['Avg_Price_INR'].apply(format_indian_currency)
        display_data['Price_per_SqFt'] = display_data['Price_per_SqFt_INR'].apply(format_indian_currency)
        
        st.dataframe(display_data[['Location', 'Avg_Price', 'Price_per_SqFt']], use_container_width=True)
    
    with col2:
        chart_data = location_data.set_index('Location')['Avg_Price_INR']
        st.bar_chart(chart_data)
    
    # Investment insights
    st.subheader("💡 Investment Insights")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("ROI Potential", "12.5%", "+2.3%")
    with col2:
        st.metric("Rental Yield", "4.8%", "+0.5%")
    with col3:
        st.metric("Price to Rent", "21x", "-1.2x")
    
    # Market predictions
    st.subheader("🔮 Market Predictions")
    st.info("""
    **Next 6 Months Forecast:**
    - Expected price growth: 3-5%
    - Inventory levels: Increasing
    - Buyer demand: Strong in suburban areas
    - Interest rates: Stable with potential slight increase
    """)

def emi_page():
    """EMI calculator page - REQUIRES LOGIN"""
    if not require_login():
        return
        
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.markdown("# 🧮 EMI Calculator")
    st.markdown("Calculate your monthly mortgage payments and plan your budget")
    st.markdown('</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.form("emi_form"):
            st.subheader("💰 Loan Details")
            
            property_price = st.number_input("Property Price ($)", 50000, 5000000, 300000, 10000)
            down_payment = st.number_input("Down Payment ($)", 0, property_price, 60000, 5000)
            loan_amount = property_price - down_payment
            
            # Show loan amount in both USD and INR
            st.metric("Loan Amount", f"${loan_amount:,}", f"{format_indian_currency(usd_to_inr(loan_amount))}")
            
            col_rate, col_tenure = st.columns(2)
            with col_rate:
                rate = st.slider("Interest Rate (%)", 1.0, 20.0, 6.5, 0.1)
            with col_tenure:
                tenure = st.slider("Loan Tenure (Years)", 1, 30, 20)
            
            if st.form_submit_button("📝 Calculate EMI", use_container_width=True):
                r = rate / 12 / 100
                n = tenure * 12
                if r > 0:
                    emi = loan_amount * r * (1 + r) ** n / ((1 + r) ** n - 1)
                else:
                    emi = loan_amount / n
                
                st.session_state.emi_result = {
                    'emi': emi,
                    'total_payment': emi * n,
                    'total_interest': emi * n - loan_amount,
                    'loan_amount': loan_amount,
                    'tenure': tenure
                }
    
    with col2:
        st.subheader("💡 Quick Tips")
        st.info("""
        **Recommended:**
        - 20% down payment
        - EMI < 40% of monthly income
        - Compare multiple lenders
        - Consider fixed vs variable rates
        """)
        
        if st.session_state.get('emi_result'):
            result = st.session_state.emi_result
            
            st.markdown("---")
            st.subheader("📋 EMI Breakdown")
            
            col_emi1, col_emi2 = st.columns(2)
            with col_emi1:
                st.metric("Monthly EMI", f"${result['emi']:,.2f}", f"₹{usd_to_inr(result['emi']):,.0f}")
                st.metric("Total Interest", f"${result['total_interest']:,.2f}", f"₹{usd_to_inr(result['total_interest']):,.0f}")
            with col_emi2:
                st.metric("Total Payment", f"${result['total_payment']:,.2f}", f"₹{usd_to_inr(result['total_payment']):,.0f}")
                st.metric("Principal", f"${result['loan_amount']:,.2f}", f"₹{usd_to_inr(result['loan_amount']):,.0f}")

def chatbot_page():
    """AI assistant chat page - REQUIRES LOGIN"""
    if not require_login():
        return
        
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.markdown("# 💬 AI Real Estate Assistant")
    st.markdown("Get instant answers to your real estate questions")
    st.markdown('</div>', unsafe_allow_html=True)
    
    uid = st.session_state.current_user
    if uid not in st.session_state.chat_history:
        st.session_state.chat_history[uid] = [
            {"role": "assistant", "content": "Hello! I'm your AI real estate assistant. I can help with property valuations, market trends, investment advice, and more. How can I assist you today?"}
        ]
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history[uid]:
            if msg["role"] == "user":
                st.markdown(f"""
                <div style="display: flex; justify-content: flex-end; margin-bottom: 1rem;">
                    <div style="background: #667eea; color: white; padding: 1rem; border-radius: 18px 18px 4px 18px; max-width: 70%;">
                        {msg["content"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="display: flex; justify-content: flex-start; margin-bottom: 1rem;">
                    <div style="background: #f8f9fa; color: #333; padding: 1rem; border-radius: 18px 18px 18px 4px; max-width: 70%; border: 1px solid #e0e0e0;">
                        {msg["content"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    # Quick questions
    st.subheader("💡 Quick Questions")
    col1, col2, col3 = st.columns(3)
    
    quick_questions = {
        "Current market trends?": "The current market shows a 5.2% price increase over the last quarter with high demand in suburban areas. Inventory is growing but still below pre-pandemic levels.",
        "Best investment areas?": "Based on recent data, Downtown and emerging suburban neighborhoods show the highest ROI potential. Areas with new infrastructure projects are particularly promising.",
        "Mortgage rate forecast?": "Rates are expected to remain stable around 6.5-7% for the next quarter. The Fed's monetary policy suggests potential slight increases later this year."
    }
    
    for i, (question, answer) in enumerate(quick_questions.items()):
        with [col1, col2, col3][i]:
            if st.button(question, use_container_width=True):
                st.session_state.chat_history[uid].append({"role": "user", "content": question})
                st.session_state.chat_history[uid].append({"role": "assistant", "content": answer})
                save_all_data()
                safe_rerun()
    
    # Chat input
    st.markdown("---")
    if prompt := st.chat_input("Ask me about real estate..."):
        st.session_state.chat_history[uid].append({"role": "user", "content": prompt})
        
        # AI responses based on keywords
        prompt_lower = prompt.lower()
        
        if any(word in prompt_lower for word in ['price', 'value', 'worth']):
            response = "Based on current market data, properties in that area are appreciating at about 4-6% annually. For a precise valuation, use our AI valuation tool with specific property details."
        elif any(word in prompt_lower for word in ['market', 'trend']):
            response = "The market is currently experiencing steady growth with a 5.2% year-over-year price increase. Demand remains strong, particularly for single-family homes in suburban areas."
        elif any(word in prompt_lower for word in ['investment', 'roi']):
            response = "Areas with new infrastructure development and good school districts typically offer the best ROI. Consider properties that need cosmetic updates for maximum value add."
        elif any(word in prompt_lower for word in ['mortgage', 'loan']):
            response = "Current mortgage rates are around 6.5-7% for 30-year fixed loans. I recommend comparing offers from multiple lenders and considering both fixed and adjustable rates."
        else:
            response = "That's a great question about real estate! For specific neighborhood insights or detailed property analysis, I recommend consulting with one of our local real estate experts who can provide personalized guidance based on current market conditions."
        
        st.session_state.chat_history[uid].append({"role": "assistant", "content": response})
        save_all_data()
        safe_rerun()

def favorites_page():
    """User favorites page - REQUIRES LOGIN"""
    if not require_login():
        return
    
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.markdown("# ❤️ Your Favorite Properties")
    st.markdown("Properties and valuations you've saved for future reference")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Tabs for Properties and Valuations
    tab1, tab2 = st.tabs(["🏠 Saved Properties", "💰 Saved Valuations"])
    
    with tab1:
        favs = st.session_state.favorites.get(st.session_state.current_user, [])
        
        if not favs:
            st.info("🌟 You haven't added any properties to favorites yet. Browse properties on the home page and click the heart icon to save them!")
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #666;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">❤️</div>
                <h3>No favorite properties yet</h3>
                <p>Start exploring properties and save your favorites to compare later!</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            for pid in favs:
                prop = next((p for p in sample_properties if p['id'] == pid), None)
                if prop:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.image(prop['image_url'], use_container_width=True)
                        st.markdown(f"### {prop['title']}")
                        st.markdown(f"**Location:** {prop['location']}")
                        st.markdown(f"**Price:** {format_currency_display(prop['price'])}")
                        st.markdown(f"**Size:** {prop['sqft']} sqft")
                        st.markdown(f"**Bedrooms:** {prop['bedrooms']} | **Bathrooms:** {prop['bathrooms']}")
                    
                    with col2:
                        if st.button("🗑️ Remove", key=f"remove_{prop['id']}", use_container_width=True):
                            st.session_state.favorites[st.session_state.current_user].remove(prop['id'])
                            save_all_data()
                            st.success("✅ Removed from favorites")
                            time.sleep(1)
                            safe_rerun()
                        if st.button("📊 Get Valuation", key=f"val_{prop['id']}", use_container_width=True):
                            st.session_state.selected_menu = "Property Valuation"
                            st.session_state.valuation_property = prop
                            safe_rerun()
                        if st.button("💬 Contact Agent", key=f"contact_{prop['id']}", use_container_width=True):
                            st.info(f"📞 Contact {prop['agent']} at +1 (555) 123-4567")
                    
                    st.markdown("---")
    
    with tab2:
        valuations = st.session_state.valuation_history.get(st.session_state.current_user, [])
        
        if not valuations:
            st.info("💡 You haven't saved any valuations yet. Use the Property Valuation page to create and save property valuations!")
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #666;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">💰</div>
                <h3>No saved valuations yet</h3>
                <p>Create property valuations and save them for future reference!</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            for i, val in enumerate(reversed(valuations[-5:])):  # Show last 5 valuations
                # Use get() method with default values to handle missing keys - FIXED ERROR
                val_name = val.get('name', 'Unnamed Valuation')
                property_type = val.get('property_type', 'Unknown')
                location = val.get('location', 'Unknown')
                valuation_amount = val.get('valuation', 0)
                bedrooms = val.get('bedrooms', 'N/A')  # FIXED: Using get() with default
                bathrooms = val.get('bathrooms', 'N/A')  # FIXED: Using get() with default
                sqft = val.get('sqft', 'N/A')  # FIXED: Using get() with default
                timestamp = val.get('timestamp', '')
                
                with st.expander(f"💰 {val_name} - {property_type} in {location}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**Valuation:** {format_currency_display(valuation_amount)}")
                        st.markdown(f"**Property Type:** {property_type}")
                        st.markdown(f"**Location:** {location}")
                    with col2:
                        st.markdown(f"**Bedrooms:** {bedrooms}")
                        st.markdown(f"**Bathrooms:** {bathrooms}")
                        st.markdown(f"**Square Footage:** {sqft}")
                        if timestamp:
                            try:
                                date_str = datetime.fromisoformat(timestamp).strftime('%Y-%m-%d %H:%M')
                                st.markdown(f"**Date:** {date_str}")
                            except:
                                st.markdown(f"**Date:** {timestamp}")
                        else:
                            st.markdown("**Date:** Unknown")
                    
                    if st.button("🗑️ Delete", key=f"del_val_{i}"):
                        # Find the exact valuation to remove
                        for saved_val in st.session_state.valuation_history[st.session_state.current_user]:
                            if (saved_val.get('name') == val_name and 
                                saved_val.get('property_type') == property_type and 
                                saved_val.get('location') == location and 
                                saved_val.get('valuation') == valuation_amount):
                                st.session_state.valuation_history[st.session_state.current_user].remove(saved_val)
                                save_all_data()
                                st.success("✅ Valuation deleted")
                                time.sleep(1)
                                safe_rerun()
                                break

# ------------------------- Main App -------------------------
def main():
    """Main application function"""
    # Initialize session state
    initialize_session_state()
    
    # Load model silently
    if not st.session_state.model_loaded:
        model = load_model()
    
    # Render sidebar
    render_sidebar()
    
    # Create professional navbar
    create_navbar()
    
    # Route to the selected page
    page = st.session_state.selected_menu
    
    if page == "Login/Register" or page == "Login":
        login_register_page()
    elif page == "Home":
        home_page()
    elif page == "Property Valuation" or page == "Valuation":
        valuation_page()
    elif page == "Market Analysis" or page == "Market":
        market_analysis_page()
    elif page == "EMI Calculator" or page == "EMI":
        emi_page()
    elif page == "AI Assistant":
        chatbot_page()
    elif page == "Favorites":
        favorites_page()

if __name__ == "__main__":
    main()