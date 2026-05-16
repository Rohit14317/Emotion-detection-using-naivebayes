# Emotion Detection Chatbot

A React chatbot frontend connected to ML emotion detection models using Flask API.

## Setup Instructions

### Backend (Flask API)
1. Navigate to backend directory:
   ```
   cd backend
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run Flask server:
   ```
   python app.py
   ```
   Server runs on http://localhost:5000

### Frontend (React)
1. Navigate to frontend directory:
   ```
   cd frontend
   ```

2. Install dependencies:
   ```
   npm install
   ```

3. Start React app:
   ```
   npm start
   ```
   App runs on http://localhost:3000

## Features
- Real-time emotion detection from text
- Confidence scores for predictions
- Top 3 emotion probabilities
- Clean chatbot interface
- Color-coded emotion badges

## Usage
1. Start both backend and frontend servers
2. Open http://localhost:3000 in browser
3. Type messages to detect emotions
4. View results with confidence scores