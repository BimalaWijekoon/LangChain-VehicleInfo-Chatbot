"""
Run Script for Advanced Vehicle Chatbot
This script provides easy commands to run, train, and test the chatbot
"""

import sys
import os
import subprocess

def run_streamlit_app():
    """Run the Streamlit web interface"""
    print("🚀 Starting Streamlit web interface...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])

def run_console_chatbot():
    """Run the chatbot in console mode"""
    print("🤖 Starting console chatbot...")
    subprocess.run([sys.executable, "advanced_vehicle_chatbot.py"])

def run_tests():
    """Run the test suite"""
    print("🧪 Running tests...")
    subprocess.run([sys.executable, "test_advanced_chatbot.py"])

def install_requirements():
    """Install required packages"""
    print("📦 Installing requirements...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def show_menu():
    """Show the main menu"""
    print("\n" + "="*60)
    print("🚗 ADVANCED VEHICLE CHATBOT - RUN SCRIPT")
    print("="*60)
    print("1. Install Requirements")
    print("2. Run Tests")
    print("3. Run Console Chatbot")
    print("4. Run Web Interface (Streamlit)")
    print("5. Exit")
    print("-"*60)

def main():
    """Main menu loop"""
    while True:
        show_menu()
        choice = input("Choose an option (1-5): ").strip()
        
        if choice == "1":
            install_requirements()
        elif choice == "2":
            run_tests()
        elif choice == "3":
            run_console_chatbot()
        elif choice == "4":
            run_streamlit_app()
        elif choice == "5":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-5.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
