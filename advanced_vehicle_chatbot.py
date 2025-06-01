"""
Advanced Vehicle Chatbot
Uses vector embeddings and similarity search to provide intelligent responses about vehicles.
"""

import json
import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedVehicleChatbot:
    """
    Advanced chatbot that learns from vehicle dataset using vector embeddings
    and similarity search instead of pre-defined rules.
    """
    
    def __init__(self, vector_db):
        """Initialize the advanced chatbot with vector database"""
        self.vector_db = vector_db
        self.conversation_history = []
        self.user_preferences = {}
        
        # Intent patterns for better conversation flow
        self.intent_patterns = {
            'greeting': [
                r'\b(hello|hi|hey|good morning|good afternoon|good evening)\b',
                r'\b(start|begin|help)\b'
            ],
            'recommendation': [
                r'\b(recommend|suggest|best|good|looking for)\b',
                r'\b(need|want|searching for|find)\b'
            ],
            'comparison': [
                r'\b(compare|vs|versus|difference|better)\b',
                r'\b(which is|what\'s the difference)\b'
            ],
            'specification': [
                r'\b(mpg|fuel|efficiency|price|cost|features)\b',
                r'\b(engine|horsepower|specs|specifications)\b'
            ],
            'budget': [
                r'\$[\d,]+',
                r'\b(budget|afford|cheap|expensive|price range)\b'
            ]
        }
        
        logger.info("Advanced Vehicle Chatbot initialized with vector database")
    
    def detect_intent(self, user_input: str) -> List[str]:
        """Detect user intent from input text"""
        detected_intents = []
        user_input_lower = user_input.lower()
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, user_input_lower):
                    detected_intents.append(intent)
                    break
        
        return detected_intents if detected_intents else ['general']
    
    def extract_preferences(self, user_input: str) -> Dict:
        """Extract user preferences from input"""
        preferences = {}
        user_input_lower = user_input.lower()
        
        # Vehicle types
        vehicle_types = ['sedan', 'suv', 'truck', 'sports car', 'electric', 'hybrid', 'luxury', 'compact']
        for v_type in vehicle_types:
            if v_type in user_input_lower:
                preferences['type'] = v_type
                break
        
        # Budget extraction
        budget_match = re.search(r'\$?([\d,]+)', user_input)
        if budget_match:
            try:
                budget = int(budget_match.group(1).replace(',', ''))
                preferences['budget'] = budget
            except ValueError:
                pass
        
        # Fuel efficiency preferences
        if any(word in user_input_lower for word in ['fuel efficient', 'mpg', 'gas mileage', 'economical']):
            preferences['fuel_priority'] = True
        
        # Family preferences
        if any(word in user_input_lower for word in ['family', 'kids', 'children', 'seating', 'space']):
            preferences['family_oriented'] = True
        
        # Performance preferences
        if any(word in user_input_lower for word in ['fast', 'performance', 'sport', 'acceleration']):
            preferences['performance_oriented'] = True
        
        return preferences
    
    def update_user_preferences(self, new_preferences: Dict):
        """Update stored user preferences"""
        self.user_preferences.update(new_preferences)
        logger.info(f"Updated user preferences: {self.user_preferences}")
    
    def generate_response(self, user_input: str) -> str:
        """Generate intelligent response using vector similarity search"""
        # Store conversation
        self.conversation_history.append({
            'timestamp': datetime.now().isoformat(),
            'user_input': user_input,
            'user_preferences': self.user_preferences.copy()
        })
        
        # Detect intent and extract preferences
        intents = self.detect_intent(user_input)
        preferences = self.extract_preferences(user_input)
        self.update_user_preferences(preferences)
        
        logger.info(f"Detected intents: {intents}")
        logger.info(f"Extracted preferences: {preferences}")
        
        # Handle different intent types
        if 'greeting' in intents:
            return self._handle_greeting()
        elif 'recommendation' in intents:
            return self._handle_recommendation(user_input)
        elif 'comparison' in intents:
            return self._handle_comparison(user_input)
        elif 'specification' in intents:
            return self._handle_specification(user_input)
        else:
            return self._handle_general_query(user_input)
    
    def _handle_greeting(self) -> str:
        """Handle greeting interactions"""
        return (
            "Hello! 👋 I'm your advanced vehicle assistant powered by AI and machine learning. "
            "I can help you find the perfect vehicle based on your needs, compare different models, "
            "answer questions about specifications, and provide personalized recommendations.\n\n"
            "What kind of vehicle are you looking for today? You can ask me things like:\n"
            "• 'Recommend a fuel-efficient sedan under $30,000'\n"
            "• 'Compare Tesla Model 3 vs Honda Accord'\n"
            "• 'What's the best family SUV?'\n"
            "• 'Show me electric vehicles'"
        )
    
    def _handle_recommendation(self, user_input: str) -> str:
        """Handle vehicle recommendation requests"""
        # Get relevant context from vector database
        context = self.vector_db.get_relevant_context(user_input, max_results=5)
        
        # Get specific vehicle matches
        vehicle_results = self.vector_db.search_vehicles(user_input, n_results=3)
        
        if not vehicle_results:
            return "I couldn't find specific vehicles matching your criteria. Could you be more specific about what you're looking for?"
        
        response_parts = []
        response_parts.append("🚗 Based on your request, here are my top recommendations:\n")
        
        for i, result in enumerate(vehicle_results, 1):
            metadata = result['metadata']
            response_parts.append(
                f"{i}. **{metadata['year']} {metadata['make']} {metadata['model']}**\n"
                f"   • Type: {metadata['vehicle_type']}\n"
                f"   • Price: ${int(metadata['price']):,}\n"
                f"   • Fuel Economy: {metadata['mpg_city']}/{metadata['mpg_highway']} MPG\n"
                f"   • Category: {metadata['price_category']}\n"
            )
        
        # Add personalized insights based on preferences
        if self.user_preferences:
            response_parts.append("\n💡 **Personalized Insights:**")
            
            if self.user_preferences.get('fuel_priority'):
                best_mpg = max(vehicle_results, key=lambda x: int(x['metadata']['mpg_city']))
                response_parts.append(
                    f"For fuel efficiency, the {best_mpg['metadata']['make']} {best_mpg['metadata']['model']} "
                    f"offers the best economy at {best_mpg['metadata']['mpg_city']} city MPG."
                )
            
            if self.user_preferences.get('budget'):
                budget = self.user_preferences['budget']
                in_budget = [r for r in vehicle_results if int(r['metadata']['price']) <= budget]
                if in_budget:
                    response_parts.append(f"Within your ${budget:,} budget: {len(in_budget)} option(s) available.")
                else:
                    response_parts.append(f"Note: These recommendations are above your ${budget:,} budget.")
        
        response_parts.append("\nWould you like more details about any of these vehicles or need help with something else?")
        
        return "\n".join(response_parts)
    
    def _handle_comparison(self, user_input: str) -> str:
        """Handle vehicle comparison requests"""
        # Extract vehicle names from input
        vehicle_results = self.vector_db.search_vehicles(user_input, n_results=4)
        
        if len(vehicle_results) < 2:
            return "I need at least two vehicles to compare. Could you specify the vehicles you'd like me to compare?"
        
        response_parts = []
        response_parts.append("📊 **Vehicle Comparison:**\n")
        
        # Create comparison table
        vehicles = vehicle_results[:3]  # Compare top 3 matches
        
        for vehicle in vehicles:
            metadata = vehicle['metadata']
            response_parts.append(
                f"**{metadata['make']} {metadata['model']} ({metadata['year']})**\n"
                f"• Price: ${int(metadata['price']):,}\n"
                f"• Type: {metadata['vehicle_type']}\n"
                f"• Fuel Economy: {metadata['mpg_city']}/{metadata['mpg_highway']} MPG\n"
                f"• Price Category: {metadata['price_category']}\n"
            )
        
        # Add comparison insights
        response_parts.append("🔍 **Key Differences:**")
        
        # Price comparison
        prices = [int(v['metadata']['price']) for v in vehicles]
        cheapest_idx = prices.index(min(prices))
        most_expensive_idx = prices.index(max(prices))
        
        response_parts.append(
            f"• Most affordable: {vehicles[cheapest_idx]['metadata']['make']} {vehicles[cheapest_idx]['metadata']['model']} "
            f"(${min(prices):,})"
        )
        
        # Fuel efficiency comparison
        mpg_city = [int(v['metadata']['mpg_city']) for v in vehicles]
        most_efficient_idx = mpg_city.index(max(mpg_city))
        
        response_parts.append(
            f"• Best fuel economy: {vehicles[most_efficient_idx]['metadata']['make']} {vehicles[most_efficient_idx]['metadata']['model']} "
            f"({max(mpg_city)} city MPG)"
        )
        
        response_parts.append("\nWould you like more detailed specifications or help choosing between these options?")
        
        return "\n".join(response_parts)
    
    def _handle_specification(self, user_input: str) -> str:
        """Handle specification queries"""
        # Search for relevant vehicles and FAQs
        vehicle_results = self.vector_db.search_vehicles(user_input, n_results=2)
        faq_results = self.vector_db.search_faq(user_input, n_results=2)
        
        response_parts = []
        
        # Include FAQ information if relevant
        if faq_results:
            response_parts.append("📋 **Related Information:**\n")
            for result in faq_results:
                metadata = result['metadata']
                response_parts.append(f"**Q:** {metadata['question']}")
                response_parts.append(f"**A:** {metadata['answer']}\n")
        
        # Include specific vehicle specs if found
        if vehicle_results:
            response_parts.append("🔧 **Vehicle Specifications:**\n")
            for result in vehicle_results:
                metadata = result['metadata']
                response_parts.append(
                    f"**{metadata['year']} {metadata['make']} {metadata['model']}**\n"
                    f"• Price: ${int(metadata['price']):,}\n"
                    f"• Fuel Economy: {metadata['mpg_city']} city / {metadata['mpg_highway']} highway MPG\n"
                    f"• Efficiency Rating: {metadata['efficiency_category']}\n"
                )
        
        if not response_parts:
            return "I couldn't find specific information about that. Could you ask about a particular vehicle or specification?"
        
        response_parts.append("Need more detailed information about any specific vehicle?")
        return "\n".join(response_parts)
    
    def _handle_general_query(self, user_input: str) -> str:
        """Handle general queries using vector search"""
        # Search both vehicles and FAQs
        vehicle_results = self.vector_db.search_vehicles(user_input, n_results=2)
        faq_results = self.vector_db.search_faq(user_input, n_results=3)
        
        response_parts = []
        
        if faq_results:
            # Use the most relevant FAQ
            best_faq = faq_results[0]
            metadata = best_faq['metadata']
            
            response_parts.append(f"💬 {metadata['answer']}")
            
            if vehicle_results:
                response_parts.append(f"\n🚗 **Related Vehicles:**")
                for result in vehicle_results:
                    vm = result['metadata']
                    response_parts.append(
                        f"• {vm['year']} {vm['make']} {vm['model']} - ${int(vm['price']):,}"
                    )
        
        elif vehicle_results:
            response_parts.append("🚗 Here's what I found related to your question:\n")
            for result in vehicle_results:
                metadata = result['metadata']
                response_parts.append(
                    f"• **{metadata['year']} {metadata['make']} {metadata['model']}** "
                    f"({metadata['vehicle_type']}) - ${int(metadata['price']):,}\n"
                    f"  Fuel Economy: {metadata['mpg_city']}/{metadata['mpg_highway']} MPG"
                )
        
        else:
            response_parts.append(
                "I'm not sure about that specific question. I can help you with:\n"
                "• Vehicle recommendations\n"
                "• Comparing different cars\n"
                "• Fuel efficiency information\n"
                "• Pricing and features\n\n"
                "Try asking something like 'What's the best SUV for families?' or 'Compare electric cars'."
            )
        
        return "\n".join(response_parts)
    
    def get_conversation_summary(self) -> Dict:
        """Get summary of conversation and learned preferences"""
        return {
            "total_interactions": len(self.conversation_history),
            "user_preferences": self.user_preferences,
            "recent_queries": [entry['user_input'] for entry in self.conversation_history[-5:]],
            "database_stats": self.vector_db.get_collection_stats()
        }
    
    def clear_conversation(self):
        """Clear conversation history and preferences"""
        self.conversation_history = []
        self.user_preferences = {}
        logger.info("Conversation history and preferences cleared")

if __name__ == "__main__":
    # Test the advanced chatbot
    from vector_database import VectorDatabase
    from vehicle_data_collector import VehicleDataCollector, VEHICLE_FAQ_DATA
    
    # Initialize components
    print("Initializing Advanced Vehicle Chatbot...")
    
    # Set up vector database
    vector_db = VectorDatabase()
    collector = VehicleDataCollector()
    
    # Load data
    df = collector.load_dataset()
    
    # Check if database needs initialization
    stats = vector_db.get_collection_stats()
    if stats['total_documents'] == 0:
        print("Initializing vector database with vehicle data...")
        vector_db.add_vehicle_data(df)
        vector_db.add_faq_data(VEHICLE_FAQ_DATA)
    
    # Initialize chatbot
    chatbot = AdvancedVehicleChatbot(vector_db)
    
    print("\n" + "="*60)
    print("🚗 ADVANCED VEHICLE CHATBOT")
    print("Powered by Vector Embeddings & Similarity Search")
    print("="*60)
    
    # Interactive chat loop
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'bye']:
            print("\nChatbot: Thanks for using the Advanced Vehicle Chatbot! Goodbye! 👋")
            break
        
        if user_input.lower() == 'summary':
            summary = chatbot.get_conversation_summary()
            print(f"\nConversation Summary:")
            print(f"- Interactions: {summary['total_interactions']}")
            print(f"- Preferences: {summary['user_preferences']}")
            print(f"- Database: {summary['database_stats']['total_documents']} documents")
            continue
        
        if user_input:
            response = chatbot.generate_response(user_input)
            print(f"\nChatbot: {response}")
    
    # Show final summary
    print(f"\nFinal Summary:")
    summary = chatbot.get_conversation_summary()
    print(json.dumps(summary, indent=2))
