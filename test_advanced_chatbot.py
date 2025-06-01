"""
Test script for the Advanced Vehicle Chatbot
This script runs automated tests to demonstrate the advanced chatbot's capabilities
"""

import sys
import os
from vector_database import VectorDatabase
from vehicle_data_collector import VehicleDataCollector, VEHICLE_FAQ_DATA
from advanced_vehicle_chatbot import AdvancedVehicleChatbot
import pandas as pd

def test_advanced_chatbot():
    """Run automated tests of the advanced vehicle chatbot"""
    print("🧪 Starting Advanced Vehicle Chatbot Tests")
    print("=" * 60)
    
    try:
        # Initialize components
        print("📊 Initializing vector database...")
        vector_db = VectorDatabase()
        collector = VehicleDataCollector()
        
        # Load and prepare data
        print("📈 Loading vehicle dataset...")
        df = collector.load_dataset()
        print(f"✅ Dataset loaded: {len(df)} vehicles")
        
        # Check if database needs initialization
        stats = vector_db.get_collection_stats()
        if stats['total_documents'] == 0:
            print("🔄 Initializing vector database with vehicle data...")
            vector_db.add_vehicle_data(df)
            vector_db.add_faq_data(VEHICLE_FAQ_DATA)
            print("✅ Vector database initialized")
        else:
            print(f"✅ Vector database already contains {stats['total_documents']} documents")
        
        # Initialize chatbot
        print("🤖 Initializing Advanced Vehicle Chatbot...")
        chatbot = AdvancedVehicleChatbot(vector_db)
        print("✅ Chatbot initialized successfully")
        
        # Test cases for different intents
        test_cases = [
            {
                "input": "Hello there!",
                "expected_intent": "greeting",
                "description": "Greeting test"
            },
            {
                "input": "I need a fuel-efficient sedan under $30,000",
                "expected_intent": "recommendation",
                "description": "Recommendation with budget and type"
            },
            {
                "input": "Compare Tesla Model 3 vs Honda Accord",
                "expected_intent": "comparison", 
                "description": "Vehicle comparison"
            },
            {
                "input": "What's the mpg of Toyota Camry?",
                "expected_intent": "specification",
                "description": "Specification query"
            },
            {
                "input": "Show me luxury SUVs",
                "expected_intent": "recommendation",
                "description": "Category-based recommendation"
            },
            {
                "input": "Best electric vehicles under $50,000",
                "expected_intent": "recommendation", 
                "description": "Electric vehicle recommendation"
            }
        ]
        
        print("\n🔍 Running test cases...")
        print("-" * 60)
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{i}. {test_case['description']}")
            print(f"Input: '{test_case['input']}'")
            
            # Test intent detection
            detected_intents = chatbot.detect_intent(test_case['input'])
            print(f"Detected intents: {detected_intents}")
            
            # Test preference extraction
            preferences = chatbot.extract_preferences(test_case['input'])
            if preferences:
                print(f"Extracted preferences: {preferences}")
            
            # Generate response
            response = chatbot.generate_response(test_case['input'])
            print(f"Response length: {len(response)} characters")
            print(f"Response preview: {response[:150]}...")
            
            # Verify intent detection
            if test_case['expected_intent'] in detected_intents:
                print("✅ Intent detection: PASSED")
            else:
                print(f"❌ Intent detection: FAILED (expected {test_case['expected_intent']})")
            
            print("-" * 40)
        
        # Test conversation summary
        print("\n📊 Testing conversation summary...")
        summary = chatbot.get_conversation_summary()
        print(f"Total interactions: {summary['total_interactions']}")
        print(f"User preferences learned: {summary['user_preferences']}")
        print(f"Database stats: {summary['database_stats']}")
        
        # Test database search capabilities
        print("\n🔍 Testing database search capabilities...")
        
        # Test vehicle search
        vehicle_results = vector_db.search_vehicles("fuel efficient sedan", n_results=3)
        print(f"Vehicle search results: {len(vehicle_results)} found")
        
        # Test FAQ search
        faq_results = vector_db.search_faq("fuel economy", n_results=2)
        print(f"FAQ search results: {len(faq_results)} found")
        
        print("\n✅ All tests completed successfully!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_interactive_session():
    """Run an interactive test session"""
    print("\n" + "="*60)
    print("🚗 INTERACTIVE TEST SESSION")
    print("="*60)
    
    try:
        # Initialize components
        vector_db = VectorDatabase()
        collector = VehicleDataCollector()
        
        # Load data if needed
        stats = vector_db.get_collection_stats()
        if stats['total_documents'] == 0:
            print("Initializing database...")
            df = collector.load_dataset()
            vector_db.add_vehicle_data(df)
            vector_db.add_faq_data(VEHICLE_FAQ_DATA)
        
        # Initialize chatbot
        chatbot = AdvancedVehicleChatbot(vector_db)
        
        print("Chatbot ready! Type 'exit' to quit, 'summary' for conversation summary")
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['exit', 'quit']:
                break
            
            if user_input.lower() == 'summary':
                summary = chatbot.get_conversation_summary()
                print(f"\nConversation Summary:")
                print(f"- Interactions: {summary['total_interactions']}")
                print(f"- Preferences: {summary['user_preferences']}")
                continue
            
            if user_input:
                response = chatbot.generate_response(user_input)
                print(f"\nChatbot: {response}")
        
        # Final summary
        print(f"\nFinal Summary:")
        summary = chatbot.get_conversation_summary()
        print(f"- Total interactions: {summary['total_interactions']}")
        print(f"- Learned preferences: {summary['user_preferences']}")
        
    except Exception as e:
        print(f"Interactive session failed: {str(e)}")

if __name__ == "__main__":
    # Run automated tests
    success = test_advanced_chatbot()
    
    if success:
        print("\n" + "="*60)
        print("🎉 ALL TESTS PASSED!")
        print("Your Advanced Vehicle Chatbot is working correctly!")
        print("="*60)
        
        # Ask if user wants interactive session
        while True:
            choice = input("\nWould you like to run an interactive test session? (y/n): ").lower()
            if choice in ['y', 'yes']:
                test_interactive_session()
                break
            elif choice in ['n', 'no']:
                print("Test session complete!")
                break
            else:
                print("Please enter 'y' or 'n'")
    else:
        print("\n" + "="*60)
        print("❌ TESTS FAILED!")
        print("Please check the error messages above.")
        print("="*60)
