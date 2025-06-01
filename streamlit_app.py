"""
Main Application for Advanced Vehicle Chatbot
Web interface using Streamlit for the AI-powered vehicle assistant.
"""

import streamlit as st
import json
import pandas as pd
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from vector_database import VectorDatabase
from vehicle_data_collector import VehicleDataCollector, VEHICLE_FAQ_DATA
from advanced_vehicle_chatbot import AdvancedVehicleChatbot
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title="Advanced Vehicle Chatbot",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: #f1f8e9;
        border-left: 4px solid #4caf50;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """Initialize the chatbot system with caching for performance"""
    try:
        with st.spinner("🔧 Initializing AI-powered vehicle system..."):
            # Initialize components
            vector_db = VectorDatabase()
            collector = VehicleDataCollector()
            
            # Load or create dataset
            df = collector.load_dataset()
            
            # Check if database needs initialization
            stats = vector_db.get_collection_stats()
            if stats['total_documents'] == 0:
                st.info("🔄 Setting up vector database with vehicle data...")
                vector_db.add_vehicle_data(df)
                vector_db.add_faq_data(VEHICLE_FAQ_DATA)
            
            # Initialize chatbot
            chatbot = AdvancedVehicleChatbot(vector_db)
            
            return chatbot, vector_db, df
            
    except Exception as e:
        st.error(f"❌ Error initializing system: {e}")
        logger.error(f"Initialization error: {e}")
        return None, None, None

def display_vehicle_analytics(df):
    """Display vehicle analytics dashboard"""
    st.header("📊 Vehicle Dataset Analytics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Vehicles", len(df))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        avg_price = df['price'].mean()
        st.metric("Average Price", f"${avg_price:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        avg_mpg = df['fuel_efficiency'].mean()
        st.metric("Average MPG", f"{avg_mpg:.1f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        unique_makes = df['make'].nunique()
        st.metric("Vehicle Makes", unique_makes)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Price Distribution by Type")
        fig1 = px.box(df, x='type', y='price', color='type',
                     title="Vehicle Prices by Type")
        fig1.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.subheader("Fuel Efficiency by Type")
        fig2 = px.scatter(df, x='mpg_city', y='mpg_highway', 
                         color='type', size='price',
                         hover_data=['make', 'model'],
                         title="City vs Highway MPG")
        st.plotly_chart(fig2, use_container_width=True)

def display_chat_interface(chatbot):
    """Display the chat interface"""
    st.header("💬 AI Vehicle Assistant")
    
    # Initialize session state for chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat input
    user_input = st.chat_input("Ask me about vehicles...")
    
    if user_input:
        # Add user message to history
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_input,
            'timestamp': datetime.now()
        })
        
        # Generate bot response
        with st.spinner("🤖 Analyzing your request..."):
            bot_response = chatbot.generate_response(user_input)
        
        # Add bot response to history
        st.session_state.chat_history.append({
            'role': 'assistant',
            'content': bot_response,
            'timestamp': datetime.now()
        })
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            if message['role'] == 'user':
                with st.chat_message("user"):
                    st.write(message['content'])
            else:
                with st.chat_message("assistant"):
                    st.write(message['content'])
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        chatbot.clear_conversation()
        st.rerun()

def display_search_interface(vector_db):
    """Display the vector search interface"""
    st.header("🔍 Advanced Vehicle Search")
    
    search_query = st.text_input("Search vehicles using natural language:",
                                placeholder="e.g., 'fuel efficient SUV under $35000'")
    
    col1, col2 = st.columns(2)
    
    with col1:
        search_type = st.selectbox("Search Type:", 
                                  ["All", "Vehicles Only", "FAQ Only"])
    
    with col2:
        num_results = st.slider("Number of Results:", 1, 10, 5)
    
    if search_query:
        with st.spinner("🔍 Searching vector database..."):
            if search_type == "Vehicles Only":
                results = vector_db.search_vehicles(search_query, num_results)
                results_data = {"results": results}
            elif search_type == "FAQ Only":
                results = vector_db.search_faq(search_query, num_results)
                results_data = {"results": results}
            else:
                results_data = vector_db.search_similar(search_query, num_results)
        
        if results_data['results']:
            st.subheader(f"📋 Search Results for: '{search_query}'")
            
            for i, result in enumerate(results_data['results'], 1):
                with st.expander(f"Result {i} - {result['metadata'].get('type', 'Unknown')}"):
                    metadata = result['metadata']
                    
                    if metadata.get('type') == 'vehicle':
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Make:** {metadata.get('make', 'N/A')}")
                            st.write(f"**Model:** {metadata.get('model', 'N/A')}")
                            st.write(f"**Year:** {metadata.get('year', 'N/A')}")
                            st.write(f"**Type:** {metadata.get('vehicle_type', 'N/A')}")
                        with col2:
                            st.write(f"**Price:** ${int(metadata.get('price', 0)):,}")
                            st.write(f"**MPG:** {metadata.get('mpg_city', 'N/A')}/{metadata.get('mpg_highway', 'N/A')}")
                            st.write(f"**Category:** {metadata.get('price_category', 'N/A')}")
                            if result.get('distance'):
                                st.write(f"**Similarity:** {1-result['distance']:.2%}")
                    
                    elif metadata.get('type') == 'faq':
                        st.write(f"**Question:** {metadata.get('question', 'N/A')}")
                        st.write(f"**Answer:** {metadata.get('answer', 'N/A')}")
                        st.write(f"**Category:** {metadata.get('category', 'N/A')}")
                        if result.get('distance'):
                            st.write(f"**Similarity:** {1-result['distance']:.2%}")
        else:
            st.warning("No results found. Try a different search query.")

def display_system_info(chatbot, vector_db):
    """Display system information and statistics"""
    st.header("⚙️ System Information")
    
    # Database stats
    stats = vector_db.get_collection_stats()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Vector Database Stats")
        st.json(stats)
    
    with col2:
        st.subheader("🤖 Chatbot Status")
        conversation_summary = chatbot.get_conversation_summary()
        st.json(conversation_summary)
    
    # Performance metrics
    st.subheader("🚀 Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Documents in DB", stats.get('total_documents', 0))
    
    with col2:
        st.metric("Embedding Model", stats.get('embedding_model', 'N/A'))
    
    with col3:
        st.metric("Conversations", conversation_summary.get('total_interactions', 0))

def main():
    """Main application function"""
    # Header
    st.markdown('<h1 class="main-header">🚗 Advanced Vehicle Chatbot</h1>', 
                unsafe_allow_html=True)
    st.markdown("### Powered by AI, Vector Embeddings & Similarity Search")
    
    # Initialize system
    chatbot, vector_db, df = initialize_system()
    
    if not chatbot:
        st.error("❌ Failed to initialize the system. Please check the logs.")
        return
    
    st.success("✅ System initialized successfully!")
    
    # Sidebar navigation
    st.sidebar.title("🔧 Navigation")
    page = st.sidebar.selectbox("Choose a page:", [
        "💬 Chat Assistant",
        "🔍 Vector Search",
        "📊 Analytics",
        "⚙️ System Info"
    ])
    
    # Sidebar quick examples
    st.sidebar.markdown("### 💡 Example Queries")
    example_queries = [
        "Recommend a fuel-efficient sedan",
        "What's the best family SUV?",
        "Compare Tesla Model 3 vs Toyota Camry",
        "Show me electric vehicles",
        "Best truck for towing",
        "Luxury cars under $100,000"
    ]
    
    for query in example_queries:
        if st.sidebar.button(f"💬 {query}", key=f"example_{query}"):
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            
            # Add to chat history
            st.session_state.chat_history.append({
                'role': 'user',
                'content': query,
                'timestamp': datetime.now()
            })
            
            # Generate response
            response = chatbot.generate_response(query)
            st.session_state.chat_history.append({
                'role': 'assistant',
                'content': response,
                'timestamp': datetime.now()
            })
            
            st.rerun()
    
    # Display selected page
    if page == "💬 Chat Assistant":
        display_chat_interface(chatbot)
    elif page == "🔍 Vector Search":
        display_search_interface(vector_db)
    elif page == "📊 Analytics":
        display_vehicle_analytics(df)
    elif page == "⚙️ System Info":
        display_system_info(chatbot, vector_db)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "🔬 **Technology Stack:** Python, Streamlit, ChromaDB, Sentence Transformers, "
        "Pandas, Plotly | 🤖 **AI-Powered:** Vector embeddings for intelligent search"
    )

if __name__ == "__main__":
    main()
