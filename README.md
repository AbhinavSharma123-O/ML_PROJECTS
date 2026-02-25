🏎️ Formula 1 Strategy Engine: Predictive Tire Degradation
📌 Project Overview
The Formula 1 Strategy Engine is a data-driven pit stop predictor built using raw F1 telemetry data.

In Formula 1, predicting tire wear is a complex physics problem. As a race progresses, tires degrade (slowing the car down), but fuel burns off (making the car lighter and faster). A naive regression model will fail to separate these variables and falsely conclude that old tires are faster than new ones.

This project uses an unsupervised anomaly detection algorithm alongside a fuel-corrected multiple linear regression model to isolate the true physical degradation of Pirelli rubber.

🧠 The Machine Learning Pipeline
This project relies on a two-tier data science architecture to ensure high-fidelity calculations:

Domain Knowledge Filtering: Raw telemetry is pulled via the FastF1 API. We use the boolean IsAccurate flag to proactively drop in-laps, out-laps, and laps completed under the Safety Car.

Phase 1: Unsupervised Learning (DBSCAN): Standard racing laps form a dense mathematical cluster. We apply StandardScaler and DBSCAN to detect and remove geometric outliers (e.g., a driver locking up a brake or hitting heavy traffic).

Phase 2: Supervised Learning (Multiple Linear Regression): We run regression on the cleaned dataset, using TyreLife and LapNumber as independent variables. This mathematically uncouples the tire degradation penalty from the fuel weight gain.

⚙️ Tech Stack
Data Acquisition: fastf1 (Direct API connection)

Data Manipulation: pandas, numpy

Machine Learning: scikit-learn (DBSCAN, LinearRegression, StandardScaler)

Visualization: matplotlib, seaborn

🚀 Quick Start (Local Execution)
Follow these steps to run the strategy engine on your local machine.

1. Clone the repository and navigate into it:

Bash
git clone https://github.com/yourusername/f1-strategy-engine.git
cd f1-strategy-engine
2. Create a virtual environment and install dependencies:

Bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
3. Run the application:

Bash
python strategy_engine.py
Note: The first execution will take a moment as it downloads the raw session data from the FastF1 API. Subsequent runs will be instant as the data is cached locally.

🐳 Docker Deployment (Recommended)
To avoid any dependency or operating system conflicts, you can run the pre-configured Docker container. This guarantees the code will execute flawlessly on any machine.

1. Build the Docker image:

Bash
docker build -t f1-strategy-engine .
2. Run the container:

Bash
docker run -it --rm f1-strategy-engine
📊 Example Output
When executed, the script outputs the exact pace deficit for specific drivers and plots a fuel-corrected degradation trendline.

Plaintext
Connecting to FastF1 API for 2024 Bahrain...

--- VER (SOFT TIRE) ---
Degradation Penalty: +0.065s per lap
Fuel Weight Gain: -0.054s per lap

--- HAM (SOFT TIRE) ---
Degradation Penalty: -0.004s per lap
Fuel Weight Gain: -0.004s per lap
(Note: As highlighted in the output above, models can fail when subjected to human strategy. Hamilton's data was heavily corrupted by traffic and "dirty air", proving that mathematical models require clean-air conditions to accurately calculate physical wear).

👨‍💻 Author
Abhinav Sharma
B.Tech CSE (Artificial Intelligence & Data Science) @ C.V. Raman Global University