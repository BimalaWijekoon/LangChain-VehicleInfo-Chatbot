# 🚗 Advanced Vehicle Chatbot

An AI-powered vehicle assistant that learns from datasets using vector embeddings and similarity search, replacing traditional rule-based systems with modern machine learning approaches.

## 🌟 Features

### 🤖 **AI-Powered Intelligence**
- **Vector Embeddings**: Uses sentence transformers to create semantic embeddings of vehicle data
- **Similarity Search**: ChromaDB vector database for intelligent content retrieval
- **Learning System**: Learns from vehicle datasets instead of pre-defined rules
- **Context Awareness**: Remembers conversation history and user preferences

### 🚙 **Vehicle Intelligence**
- **Smart Recommendations**: Personalized vehicle suggestions based on user preferences
- **Comparison Analysis**: Compare multiple vehicles across various dimensions
- **Specification Lookup**: Detailed vehicle specifications and features
- **Budget Analysis**: Price-aware recommendations with budget considerations

### 💻 **Multiple Interfaces**
- **Web Interface**: Modern Streamlit dashboard with analytics
- **CLI Interface**: Command-line chat for developers
- **Python API**: Direct integration into other applications

### 📊 **Analytics Dashboard**
- Vehicle dataset analytics and visualizations
- Real-time search performance metrics
- Conversation analytics and user preferences tracking

## 🏗️ Technology Stack

- **AI/ML**: Sentence Transformers, ChromaDB, Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Web Interface**: Streamlit, Plotly
- **Vector Database**: ChromaDB with persistent storage
- **Embeddings**: all-MiniLM-L6-v2 model for efficient semantic search

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)

### Installation

1. **Clone or navigate to the project directory:**
```bash
cd "g:\Langchain chatbot"
```

2. **Activate your virtual environment:**
```bash
# Windows
langchain_env\Scripts\activate

# Linux/Mac
source langchain_env/bin/activate
```

3. **Install additional dependencies:**
```bash
pip install streamlit plotly python-dotenv tqdm
```

4. **Run the setup script:**
```bash
python setup.py
```

### Usage

#### 🌐 Web Interface (Recommended)
```bash
streamlit run streamlit_app.py
```
Then open your browser to `http://localhost:8501`

#### 💻 Command Line Interface
```bash
python cli_interface.py
```

#### 🐍 Python API
```python
from advanced_vehicle_chatbot import AdvancedVehicleChatbot
from vector_database import VectorDatabase

# Initialize
vector_db = VectorDatabase()
chatbot = AdvancedVehicleChatbot(vector_db)

# Chat
response = chatbot.generate_response("Recommend a fuel efficient sedan")
print(response)
```

## 💬 Example Queries

Try these queries to see the AI in action:

```
🚗 Vehicle Recommendations:
• "Recommend a fuel efficient sedan under $30,000"
• "What's the best family SUV?"
• "Show me electric vehicles"
• "I need a luxury car with good performance"

🔍 Comparisons:
• "Compare Tesla Model 3 vs Honda Accord"
• "What's the difference between Toyota RAV4 and Ford Explorer?"

🎯 Specific Needs:
• "Best truck for towing"
• "Most reliable hybrid cars"
• "Cheapest cars with good safety features"
```

## 📁 Project Structure

```
g:\Langchain chatbot/
├── 📄 advanced_vehicle_chatbot.py    # Main AI chatbot logic
├── 📄 vector_database.py             # ChromaDB vector database manager
├── 📄 vehicle_data_collector.py      # Dataset creation and management
├── 📄 streamlit_app.py               # Web interface application
├── 📄 cli_interface.py               # Command line interface
├── 📄 setup.py                       # Setup and installation script
├── 📄 requirements.txt               # Python dependencies
├── 📄 README.md                      # This file
├── 📊 vehicle_dataset.csv            # Vehicle data (created by setup)
├── 🗂️ chroma_db/                     # Vector database storage
└── 🗂️ langchain_env/                 # Virtual environment
```

## 🧠 How It Works

### 1. **Data Collection**
- Vehicle specifications, features, and descriptions
- FAQ data for common questions
- Comprehensive dataset with 15+ vehicles across categories

### 2. **Vector Embeddings**
- Convert text descriptions to high-dimensional vectors
- Use sentence-transformers for semantic understanding
- Store embeddings in ChromaDB for fast similarity search

### 3. **Smart Retrieval**
- User queries converted to vectors
- Similarity search finds most relevant vehicles/information
- Context-aware responses based on retrieved data

### 4. **Intelligent Response**
- Combines retrieved information with conversation context
- Learns user preferences over time
- Provides personalized recommendations

## 🔧 Advanced Configuration

### Custom Dataset
Replace the sample dataset in `vehicle_data_collector.py`:

```python
# Add your own vehicle data
vehicles_data = [
    {
        "make": "YourMake", 
        "model": "YourModel",
        "year": 2024,
        # ... more fields
    }
]
```

### Vector Database Settings
Modify `vector_database.py` for different embedding models:

```python
# Change embedding model
self.embedding_model_name = "all-mpnet-base-v2"  # More accurate but slower
# or
self.embedding_model_name = "all-MiniLM-L6-v2"  # Faster but less accurate
```

### Web Interface Customization
Customize the Streamlit interface in `streamlit_app.py`:
- Add new pages
- Modify styling
- Add custom analytics

## 📊 Analytics Features

The web interface provides:
- **Vehicle Statistics**: Price distributions, fuel efficiency metrics
- **Search Analytics**: Vector similarity scores, query performance
- **Conversation Insights**: User preferences, interaction patterns
- **Database Metrics**: Document counts, embedding model info

## 🔍 Vector Search Capabilities

### Search Types
- **Semantic Search**: Understanding meaning, not just keywords
- **Filtered Search**: Search within specific categories (vehicles vs FAQs)
- **Similarity Scoring**: Confidence levels for search results
- **Multi-modal**: Search across different data types

### Search Examples
```python
# Search for vehicles
results = vector_db.search_vehicles("economical family car")

# Search FAQs
results = vector_db.search_faq("fuel efficiency tips")

# General search
results = vector_db.search_similar("luxury performance")
```

## 🚦 Performance

- **Fast Initialization**: < 30 seconds on modern hardware
- **Quick Responses**: < 2 seconds for most queries
- **Scalable**: Handles thousands of vehicles efficiently
- **Memory Efficient**: Optimized for local deployment

## 🔄 Future Enhancements

- [ ] Real-time vehicle data integration (APIs)
- [ ] Multi-language support
- [ ] Voice interface integration
- [ ] Advanced filtering and sorting
- [ ] User account management
- [ ] Integration with vehicle dealership APIs
- [ ] Mobile application
- [ ] Advanced analytics and reporting

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add your improvements
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is for educational and demonstration purposes. Vehicle data is simulated for training the AI system.

## 🛠️ Troubleshooting

### Common Issues

**Installation Problems:**
```bash
# If packages fail to install
pip install --upgrade pip
pip install -r requirements.txt
```

**ChromaDB Issues:**
```bash
# Clear database if corrupted
python -c "from vector_database import VectorDatabase; VectorDatabase().clear_collection()"
```

**Memory Issues:**
- Use smaller embedding model: `all-MiniLM-L6-v2`
- Reduce dataset size in `vehicle_data_collector.py`

### Performance Tips
- Use SSD storage for vector database
- Increase RAM for better performance
- Use GPU if available (PyTorch will auto-detect)

## 📞 Support

For issues, questions, or suggestions:
1. Check the troubleshooting section
2. Review the example code
3. Test with smaller datasets first
4. Check system requirements

---

**🎯 Built with Modern AI**: This chatbot demonstrates how vector embeddings and similarity search can replace traditional rule-based systems, creating more intelligent and flexible conversational AI.
#   L a n g C h a i n - V e h i c l e I n f o - C h a t b o t  
 