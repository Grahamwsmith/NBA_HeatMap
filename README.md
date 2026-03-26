# NBA Shot Heatmap Generator

A robust Python data pipeline and interactive web application for generating high-quality NBA hex-bin shot charts. This tool visualizes a player's or team's shooting efficiency and volume across different court zones compared to the league average.

## 🏀 Features
* **Live Player Search**: Dynamically search through all historical and active NBA players using the official `nba_api`.
* **Dynamic Shot Charts**: Generates beautiful, team-color-coordinated hexbin heatmaps based on accurate shot locations.
* **League Average Context**: Visually measures True Shooting capability by plotting a player's Field Goal Percentage (FG%) against the league average for every zone on the court.
* **Interactive UI**: Includes a fully functional local Flask web server for seamless, browser-based generation.
* **CLI Pipeline**: Exposes a robust command-line interface `main.py` enabling automation, advanced filtering, or local CSV ingest (ideal for external CV integrations).

## 🛠️ Technology Stack
* **Backend**: Python, Flask, `nba_api` (official unauthenticated NBA API wrapper)
* **Data Processing**: Pandas, NumPy, SciPy
* **Visualization**: Matplotlib (for static premium images), Plotly (for interactive HTML visuals)
* **Frontend**: HTML5, Vanilla CSS, Vanilla JavaScript

## 📥 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Grahamwsmith/NBA_HeatMap.git
   cd NBA_HeatMap/NBA_Heat_Map
   ```

2. **Install Dependencies:**
   Make sure you have Python 3.8+ installed. Then install the necessary pip packages via the `Requirements` file:
   ```bash
   pip install -r Requirements
   ```

## 🚀 Usage

### 1. Web Application (Recommended)
You can launch an interactive UI on your local machine to search for players dynamically.
Navigate to the `Python_Pipeline` directory and run the server:
```bash
cd Python_Pipeline
python web_app.py
```
Then, open your browser and visit: **http://127.0.0.1:5000**


### 2. Command-Line Interface (CLI)
You can directly output static PNG arrays or interactive HTML graphics without starting the server by using the Python module system.

**Generate a Team's Shot Chart (All players combined):**
```bash
python -m Python_Pipeline.main --team-id 1610612762 --season 2022-23
```

**Generate a specific player map interactively:**
```bash
python -m Python_Pipeline.main --player-id 203507 --season 2022-23 --interactive
```

**Generate from your own custom CSV:**
```bash
python -m Python_Pipeline.main --csv custom_shot_data.csv
```

## 📝 License
This project is open-source. Please note that data is sourced from `stats.nba.com` and must be used in accordance with the NBA's terms of service regarding statistical usage rights.
