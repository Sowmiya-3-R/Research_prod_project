Fair and Transparent ride hailing platform using Market Calibration

An intelligent Reinforcement Learning (RL) and Machine Learning-based dynamic ride pricing system that calculates fair, transparent ride fares based on actual delivery cost factors—such as distance, route complexity, live traffic, and weather severity—rather than relying solely on opaque demand surges.

🎯 Project Overview

Traditional ride-hailing surge pricing relies heavily on raw supply-and-demand pressure, often leading to unpredictable price spikes for riders and inconsistent earnings for drivers. This project introduces a cost-aware pricing agent trained on real ride telemetry (real_ride_data.csv) to balance fair customer fares with sustainable driver compensation.

Key Features

Cost-Factor Driven Pricing: Evaluates trip distance, route conditions, live traffic congestion, and weather severity.

RL / ML Pricing Engine: Utilizes a trained pricing model (price_model.pkl) built via train_model.py and main.py.

Interactive Web Demo: Includes a frontend interface (ride_pricing_demo-3.html) connected to a Python backend (app.py) for real-time fare estimation.

📂 Repository Structure

Research_prod_project/
├── app.py                   # Backend web server / API endpoint for serving fare predictions
├── main.py                  # Core RL/ML pipeline orchestration and agent logic
├── train_model.py           # Model training script that generates price_model.pkl
├── price_model.pkl          # Serialized trained pricing model weights
├── real_ride_data.csv       # Dataset containing historical ride distance, traffic, and weather metrics
├── ride_pricing_demo-3.html # Interactive UI demo for testing ride fare predictions
└── requirements.txt         # Python dependencies required to run the project


🚀 Getting Started

1. Clone the Repository

git clone https://github.com/Sowmiya-3-R/Research_prod_project.git
cd Research_prod_project


2. Set Up a Virtual Environment & Install Dependencies

python3 -m venv venv
source venv/bin/activate      # On Windows use: venv\Scripts\activate
pip install -r requirements.txt


3. (Optional) Retrain the Pricing Model

If you modify real_ride_data.csv or update the training parameters, regenerate price_model.pkl:

python3 train_model.py


4. Run the Application

Start the backend server:

python3 app.py


Once the server is running, open ride_pricing_demo-3.html in your web browser (or navigate to the local server URL printed in your terminal) to test live ride fare predictions.

📊 Input Parameters Considered

Distance & Route: Base trip mileage and route structure.

Live Traffic: Real-time congestion multipliers affecting trip duration and fuel consumption.

Weather Severity: Adverse weather adjustments accounting for driver risk and travel delays.

🤝 Benefits

For Customers: Transparent, predictable pricing tied to tangible trip conditions rather than arbitrary demand spikes.

For Drivers: Fair compensation aligned with actual time, fuel, traffic, and weather effort.
