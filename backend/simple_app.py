from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

# Simple emotion detection without model files
emotion_labels = ['joy', 'love', 'sadness', 'anger', 'fear', 'surprise']

def simple_emotion_detect(text):
    # Simple keyword-based detection
    text = text.lower()
    
    if any(word in text for word in ['happy', 'joy', 'great', 'awesome', 'good', 'excited']):
        return 'joy', 0.85
    elif any(word in text for word in ['love', 'heart', 'adore', 'care']):
        return 'love', 0.80
    elif any(word in text for word in ['sad', 'cry', 'depressed', 'down', 'upset']):
        return 'sadness', 0.75
    elif any(word in text for word in ['angry', 'mad', 'furious', 'hate', 'annoyed']):
        return 'anger', 0.80
    elif any(word in text for word in ['scared', 'afraid', 'fear', 'worried', 'nervous']):
        return 'fear', 0.70
    elif any(word in text for word in ['wow', 'amazing', 'surprised', 'shocked']):
        return 'surprise', 0.75
    else:
        return 'joy', 0.60  # Default

@app.route('/predict', methods=['POST'])
def predict_emotion():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Simple prediction
        emotion, confidence = simple_emotion_detect(text)
        
        # Create fake top emotions
        top_emotions = [
            {'emotion': emotion, 'confidence': confidence},
            {'emotion': 'joy', 'confidence': 0.3},
            {'emotion': 'surprise', 'confidence': 0.2}
        ]
        
        return jsonify({
            'predicted_emotion': emotion,
            'confidence': confidence,
            'top_emotions': top_emotions
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)