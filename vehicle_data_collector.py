"""
Vehicle Data Collector
Collects and processes vehicle data for the advanced chatbot system.
"""

import pandas as pd
import requests
from bs4 import BeautifulSoup
import json
import time
import random
from typing import List, Dict, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VehicleDataCollector:
    """Collects vehicle data from various sources for training the chatbot"""
    
    def __init__(self):
        """Initialize the data collector"""
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
    def create_sample_vehicle_dataset(self) -> pd.DataFrame:
        """
        Create a comprehensive sample vehicle dataset for training
        In production, this would be replaced with real data sources
        """
        logger.info("Creating sample vehicle dataset...")
        
        # Comprehensive vehicle data
        vehicles_data = [
            # Sedans
            {
                "make": "Toyota", "model": "Camry", "year": 2023, "type": "Sedan",
                "engine": "2.5L 4-cylinder", "mpg_city": 28, "mpg_highway": 39,
                "price": 25000, "features": "Toyota Safety Sense 2.0, Apple CarPlay, Android Auto",
                "description": "The Toyota Camry is a reliable midsize sedan known for its fuel efficiency and spacious interior."
            },
            {
                "make": "Honda", "model": "Accord", "year": 2023, "type": "Sedan",
                "engine": "1.5L Turbo", "mpg_city": 32, "mpg_highway": 42,
                "price": 26000, "features": "Honda Sensing, Wireless phone charging, LED headlights",
                "description": "The Honda Accord offers excellent fuel economy and a refined driving experience."
            },
            {
                "make": "BMW", "model": "3 Series", "year": 2023, "type": "Sedan",
                "engine": "2.0L Twin-turbo", "mpg_city": 26, "mpg_highway": 36,
                "price": 42000, "features": "BMW iDrive, Premium sound system, Leather seats",
                "description": "The BMW 3 Series combines luxury, performance, and advanced technology."
            },
            
            # SUVs
            {
                "make": "Ford", "model": "Explorer", "year": 2023, "type": "SUV",
                "engine": "2.3L EcoBoost", "mpg_city": 21, "mpg_highway": 28,
                "price": 35000, "features": "Ford Co-Pilot360, SYNC 4, Third-row seating",
                "description": "The Ford Explorer is a versatile three-row SUV perfect for families."
            },
            {
                "make": "Toyota", "model": "RAV4", "year": 2023, "type": "SUV",
                "engine": "2.5L 4-cylinder", "mpg_city": 27, "mpg_highway": 35,
                "price": 30000, "features": "Toyota Safety Sense 2.0, All-wheel drive, Cargo space",
                "description": "The Toyota RAV4 is a compact SUV known for reliability and off-road capability."
            },
            {
                "make": "Tesla", "model": "Model Y", "year": 2023, "type": "Electric SUV",
                "engine": "Electric Motors", "mpg_city": 131, "mpg_highway": 117,
                "price": 55000, "features": "Autopilot, Over-the-air updates, Supercharger network",
                "description": "The Tesla Model Y is an all-electric SUV with cutting-edge technology and impressive range."
            },
            
            # Trucks
            {
                "make": "Ford", "model": "F-150", "year": 2023, "type": "Truck",
                "engine": "3.5L EcoBoost V6", "mpg_city": 20, "mpg_highway": 26,
                "price": 35000, "features": "Pro Trailer Backup Assist, SYNC 4, Mobile generator",
                "description": "The Ford F-150 is America's best-selling truck with impressive towing capacity."
            },
            {
                "make": "Chevrolet", "model": "Silverado 1500", "year": 2023, "type": "Truck",
                "engine": "5.3L V8", "mpg_city": 16, "mpg_highway": 22,
                "price": 34000, "features": "Chevy Safety Assist, Bed View Camera, Wireless charging",
                "description": "The Chevrolet Silverado 1500 offers strong performance and advanced safety features."
            },
            
            # Sports Cars
            {
                "make": "Porsche", "model": "911", "year": 2023, "type": "Sports Car",
                "engine": "3.0L Twin-turbo", "mpg_city": 20, "mpg_highway": 27,
                "price": 100000, "features": "Porsche Communication Management, Sport Chrono, PASM",
                "description": "The Porsche 911 is an iconic sports car with exceptional performance and handling."
            },
            {
                "make": "Chevrolet", "model": "Corvette", "year": 2023, "type": "Sports Car",
                "engine": "6.2L V8", "mpg_city": 15, "mpg_highway": 27,
                "price": 65000, "features": "Performance Data Recorder, Magnetic Ride Control, Carbon fiber",
                "description": "The Chevrolet Corvette is a mid-engine sports car with incredible performance value."
            },
            
            # Electric Vehicles
            {
                "make": "Tesla", "model": "Model 3", "year": 2023, "type": "Electric Sedan",
                "engine": "Electric Motors", "mpg_city": 142, "mpg_highway": 132,
                "price": 40000, "features": "Autopilot, Supercharger network, Mobile app control",
                "description": "The Tesla Model 3 is a popular electric sedan with impressive range and technology."
            },
            {
                "make": "Nissan", "model": "Leaf", "year": 2023, "type": "Electric Hatchback",
                "engine": "Electric Motor", "mpg_city": 123, "mpg_highway": 99,
                "price": 32000, "features": "ProPILOT Assist, e-Pedal, NissanConnect",
                "description": "The Nissan Leaf is an affordable electric vehicle with proven reliability."
            },
            
            # Luxury Vehicles
            {
                "make": "Mercedes-Benz", "model": "S-Class", "year": 2023, "type": "Luxury Sedan",
                "engine": "3.0L Twin-turbo", "mpg_city": 23, "mpg_highway": 32,
                "price": 110000, "features": "MBUX, Air suspension, Massaging seats, Burmester sound",
                "description": "The Mercedes-Benz S-Class represents the pinnacle of luxury and technology."
            },
            {
                "make": "Audi", "model": "A8", "year": 2023, "type": "Luxury Sedan",
                "engine": "3.0L Turbo V6", "mpg_city": 22, "mpg_highway": 31,
                "price": 85000, "features": "Virtual Cockpit, quattro AWD, Bang & Olufsen audio",
                "description": "The Audi A8 combines cutting-edge technology with luxurious comfort."
            },
            
            # Compact Cars
            {
                "make": "Honda", "model": "Civic", "year": 2023, "type": "Compact Car",
                "engine": "2.0L 4-cylinder", "mpg_city": 32, "mpg_highway": 42,
                "price": 24000, "features": "Honda Sensing, Apple CarPlay, LED lighting",
                "description": "The Honda Civic is a practical compact car with excellent fuel economy."
            },
            {
                "make": "Toyota", "model": "Corolla", "year": 2023, "type": "Compact Car",
                "engine": "2.0L 4-cylinder", "mpg_city": 31, "mpg_highway": 40,
                "price": 23000, "features": "Toyota Safety Sense 2.0, Wireless charging, Premium audio",
                "description": "The Toyota Corolla is a reliable and fuel-efficient compact sedan."
            },
            
            # Hybrids
            {
                "make": "Toyota", "model": "Prius", "year": 2023, "type": "Hybrid",
                "engine": "1.8L Hybrid", "mpg_city": 54, "mpg_highway": 50,
                "price": 28000, "features": "Toyota Safety Sense 2.0, Qi wireless charging, JBL audio",
                "description": "The Toyota Prius is the most fuel-efficient hybrid vehicle available."
            },
            {
                "make": "Honda", "model": "Insight", "year": 2023, "type": "Hybrid",
                "engine": "1.5L Hybrid", "mpg_city": 55, "mpg_highway": 49,
                "price": 26000, "features": "Honda Sensing, EV mode, Remote engine start",
                "description": "The Honda Insight offers excellent fuel economy in a stylish package."
            }
        ]
        
        df = pd.DataFrame(vehicles_data)
        
        # Add additional computed fields
        df['price_category'] = df['price'].apply(self._categorize_price)
        df['fuel_efficiency'] = (df['mpg_city'] + df['mpg_highway']) / 2
        df['efficiency_category'] = df['fuel_efficiency'].apply(self._categorize_efficiency)
        
        # Create comprehensive text for embeddings
        df['full_description'] = df.apply(self._create_full_description, axis=1)
        
        logger.info(f"Created dataset with {len(df)} vehicles")
        return df
    
    def _categorize_price(self, price: int) -> str:
        """Categorize vehicle price"""
        if price < 30000:
            return "Budget"
        elif price < 50000:
            return "Mid-range"
        elif price < 80000:
            return "Premium"
        else:
            return "Luxury"
    
    def _categorize_efficiency(self, mpg: float) -> str:
        """Categorize fuel efficiency"""
        if mpg < 20:
            return "Low efficiency"
        elif mpg < 30:
            return "Moderate efficiency"
        elif mpg < 50:
            return "High efficiency"
        else:
            return "Excellent efficiency"
    
    def _create_full_description(self, row: pd.Series) -> str:
        """Create comprehensive description for vector embeddings"""
        return f"""
        {row['year']} {row['make']} {row['model']} is a {row['type']} priced at ${row['price']:,}.
        Engine: {row['engine']}
        Fuel Economy: {row['mpg_city']} city / {row['mpg_highway']} highway MPG
        Price Category: {row['price_category']}
        Efficiency: {row['efficiency_category']}
        Key Features: {row['features']}
        Description: {row['description']}
        This vehicle offers {row['fuel_efficiency']:.1f} average MPG and falls in the {row['price_category'].lower()} price range.
        """
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "vehicle_dataset.csv"):
        """Save dataset to CSV file"""
        filepath = f"g:\\Langchain chatbot\\{filename}"
        df.to_csv(filepath, index=False)
        logger.info(f"Dataset saved to {filepath}")
        return filepath
    
    def load_dataset(self, filename: str = "vehicle_dataset.csv") -> pd.DataFrame:
        """Load dataset from CSV file"""
        filepath = f"g:\\Langchain chatbot\\{filename}"
        try:
            df = pd.read_csv(filepath)
            logger.info(f"Dataset loaded from {filepath}")
            return df
        except FileNotFoundError:
            logger.warning(f"Dataset file not found at {filepath}")
            return self.create_sample_vehicle_dataset()

# Additional FAQ data for training
VEHICLE_FAQ_DATA = [
    {
        "question": "What's the most fuel-efficient car?",
        "answer": "The Toyota Prius and Honda Insight are among the most fuel-efficient vehicles, achieving over 50 MPG in both city and highway driving.",
        "category": "fuel_efficiency"
    },
    {
        "question": "What's the best family SUV?",
        "answer": "The Ford Explorer and Toyota RAV4 are excellent family SUVs, offering three-row seating, safety features, and cargo space.",
        "category": "family_vehicles"
    },
    {
        "question": "What electric vehicles are available?",
        "answer": "Popular electric vehicles include the Tesla Model 3, Tesla Model Y, and Nissan Leaf, offering zero emissions and advanced technology.",
        "category": "electric_vehicles"
    },
    {
        "question": "What's the best truck for towing?",
        "answer": "The Ford F-150 with EcoBoost engine offers excellent towing capacity and advanced trailer assist features.",
        "category": "trucks"
    },
    {
        "question": "What luxury cars are available?",
        "answer": "Luxury options include the Mercedes-Benz S-Class, Audi A8, and BMW 3 Series, featuring premium materials and advanced technology.",
        "category": "luxury"
    },
    {
        "question": "What's the most affordable car?",
        "answer": "Budget-friendly options include the Toyota Corolla and Honda Civic, offering reliability and fuel efficiency at competitive prices.",
        "category": "budget"
    },
    {
        "question": "What sports cars are available?",
        "answer": "Performance vehicles include the Porsche 911 and Chevrolet Corvette, offering exceptional handling and acceleration.",
        "category": "sports_cars"
    },
    {
        "question": "What features should I look for in a car?",
        "answer": "Important features include safety systems (like Toyota Safety Sense or Honda Sensing), connectivity (Apple CarPlay/Android Auto), and fuel efficiency.",
        "category": "features"
    }
]

if __name__ == "__main__":
    collector = VehicleDataCollector()
    
    # Create and save dataset
    dataset = collector.create_sample_vehicle_dataset()
    collector.save_dataset(dataset)
    
    # Display sample data
    print("Sample Vehicle Dataset:")
    print(dataset.head())
    print(f"\nDataset shape: {dataset.shape}")
    print(f"\nColumn names: {list(dataset.columns)}")
