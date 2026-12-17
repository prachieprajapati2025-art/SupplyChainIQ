SupplyChainIQ 🚀

AI-Powered Supply Chain Intelligence Platform

SupplyChainIQ is an AI-powered supply chain intelligence platform designed to help businesses make smarter procurement and supplier management decisions using data analytics, machine learning, and optimization.

🎯 Project Overview

Supply chains face challenges such as supplier delays, unpredictable lead times, procurement costs, and inefficient resource allocation.

SupplyChainIQ aims to address these challenges through predictive analytics, supplier risk assessment, and intelligent allocation.

✨ Key Features

- Supplier Performance Analytics: Evaluate supplier performance using key performance indicators.
- Supplier Risk Scoring: Identify and assess potential supplier risks.
- Delay Prediction: Use machine learning models to estimate delivery delays.
- Demand Forecasting: Support data-driven planning through forecasting.
- Supplier Allocation: Optimize allocation across suppliers.
- Procurement Cost Analysis: Calculate and analyze procurement costs.
- Interactive Dashboard: Bring important supply chain insights together.

🧠 Machine Learning

The project includes trained machine learning models for delivery-delay prediction, including XGBoost and other forecasting models.

🛠️ Tech Stack

- Programming Language: Python
- Backend: FastAPI, Uvicorn
- Dashboard: Streamlit
- Data Processing: Pandas, NumPy
- Machine Learning: Scikit-learn, XGBoost, SciPy
- Optimization: Google OR-Tools
- Database & ORM: SQLAlchemy, Alembic
- Data Visualization: Plotly
- Data Validation: Pydantic
- Testing: Pytest

🧪 Testing

The project has passed 69 automated tests, with 3 warnings reported during the test run.

🎯 Project Goal

To make supply chain operations more intelligent, efficient, predictive, and data-driven.

👩‍💻 Developer

Developed as an AI/ML project to explore practical applications of machine learning, predictive analytics, and supply chain optimization.

🚀 Getting Started

1. Clone the repository

git clone https://github.com/prachieprajapati2025-art/SupplyChainIQ.git
cd SupplyChainIQ

2. Create a virtual environment

python -m venv .venv

3. Activate the environment

Windows:

.venv\Scripts\activate

4. Install dependencies

pip install -r requirements.txt

5. Initialize and seed the database

python -m src.data.seeder

This creates the database tables and populates them with synthetic demonstration data.

6. Launch the dashboard

streamlit run app/Home.py

Note: The application uses a configured SQLite database and compatible saved machine-learning model artifacts. The database is generated locally during initialization.