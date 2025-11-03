
"""
Project Setup Script
===================

Automated setup for the Synchrophasor Analytics POC
"""

import os
import subprocess
import sys

def setup_project():
    """
    Complete project setup with all dependencies and sample data
    """

    print("🚀 Setting up Synchrophasor Analytics POC...")
    print("=" * 60)

    # 1. Install requirements
    print("📦 Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

    # 2. Generate sample data if not exists
    if not os.path.exists("simplified_pmu_samples") and not os.path.exists("demo_pmu_samples"):
        print("\n📊 Generating sample PMU data...")
        try:
            # Try to use the full generator first
            try:
                from simplified_pmu_generator import SimplifiedPMUDataGenerator
                config = {
                    'num_samples': 30,
                    'sampling_rate': 60,
                    'event_duration': 3.0,
                    'base_voltage': 230.0,
                    'base_current': 1000.0
                }
                generator = SimplifiedPMUDataGenerator(config=config)
                generator.generate_event_samples(output_dir='simplified_pmu_samples')
                print("✅ Full PMU sample data generated!")
            except ImportError:
                # Fallback to demo generator
                from generate_demo_data import generate_demo_data
                generate_demo_data('demo_pmu_samples')
                print("✅ Demo PMU sample data generated!")
        except Exception as e:
            print(f"⚠️ Error generating sample data: {e}")
            print("You can generate data manually later.")
    else:
        print("✅ Sample data already exists!")

    # 3. Create necessary directories
    print("\n📁 Creating project directories...")
    directories = ['models', 'models/fault_models', 'models/tsa_models', 'models/vsa_models']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✅ Project directories created!")

    # 4. Test Streamlit installation
    print("\n🧪 Testing Streamlit installation...")
    try:
        import streamlit as st
        print("✅ Streamlit is ready!")
    except ImportError as e:
        print(f"❌ Streamlit import error: {e}")
        return False

    print("\n" + "=" * 60)
    print("🎉 PROJECT SETUP COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\n🚀 To start the POC:")
    print("   streamlit run synchrophasor_analytics_poc.py")
    print("\n🌐 Then open: http://localhost:8501")
    print("\n📋 Project ready for stakeholder demonstration!")

    return True

if __name__ == "__main__":
    success = setup_project()
    if not success:
        print("\n❌ Setup failed. Please check error messages above.")
        sys.exit(1)
