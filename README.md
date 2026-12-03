# Ride Sharing Platform & Dynamic Pricing

A machine learning-powered ride-sharing pricing platform that trains a predictive pricing model on ride data and serves predictions through a web interface.

## Project Structure
* `train_model.py` — Trains the machine learning pricing model using `real_ride_data.csv` and exports `price_model.pkl`.
* `app.py` — Backend web application that loads `price_model.pkl` to serve ride price predictions.
* `index.html` & `ride_pricing_demo.html` — Frontend interfaces for testing and demonstrating ride pricing.
* `real_ride_data.csv` — Dataset used for model training.

Getting Started

1. Clone the Repository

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

**📊 Input Parameters Considered**

Distance & Route: Base trip mileage and route structure.

Live Traffic: Real-time congestion multipliers affecting trip duration and fuel consumption.

Weather Severity: Adverse weather adjustments accounting for driver risk and travel delays.

**🤝 Benefits**

For Customers: Transparent, predictable pricing tied to tangible trip conditions rather than arbitrary demand spikes.

For Drivers: Fair compensation aligned with actual time, fuel, traffic, and weather effort.
