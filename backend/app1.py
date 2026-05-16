from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB
from sklearn.feature_selection import SelectKBest, chi2

app = Flask(__name__)
CORS(app)

# Load GoEmotion 6-emotion model
try:
    goemotion_system = joblib.load('goemotion_6emotions_nb_ensemble.pkl')
    vectorizers = goemotion_system['vectorizers']
    selectors = goemotion_system['selectors']
    nb_models = goemotion_system['models']
    emotion_labels = goemotion_system['emotion_labels']
    weights = goemotion_system['weights']
    print("GoEmotion 6-emotion model loaded successfully!")
except:
    # Fallback initialization
    print("Model not found, using fallback...")
    emotion_labels = ['joy', 'love', 'sadness', 'anger', 'fear', 'surprise']
    vectorizers = None
    nb_models = None

def preprocess_text(text):
    """Advanced preprocessing for GoEmotion model"""
    text = text.lower()
    # Handle Reddit patterns
    text = re.sub(r'\[NAME\]', 'person', text)
    text = re.sub(r'\[.*?\]', '', text)
    # Expand contractions
    contractions = {
        "won't": "will not", "can't": "cannot", "n't": " not", 
        "'re": " are", "'ve": " have", "'ll": " will", 
        "'d": " would", "'m": " am"
    }
    for k, v in contractions.items():
        text = re.sub(k, v, text)
    text = re.sub(r'[^a-zA-Z\s!?.]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_emotion_6(text):
    """Predict emotion using GoEmotion 6-emotion ensemble"""
    if not vectorizers or not nb_models:
        return 'joy', 0.5, [('joy', 0.5), ('love', 0.3), ('surprise', 0.2)]
    
    processed = preprocess_text(text)
    
    # Transform with all vectorizers
    text_vecs = {}
    for name, vec in vectorizers.items():
        text_vecs[name] = vec.transform([processed])
    
    # Apply feature selection
    text_sel = {}
    for name in text_vecs.keys():
        text_sel[name] = selectors[name].transform(text_vecs[name])
    
    # Get predictions from all models
    test_data = [
        text_sel['tfidf_word'],
        text_sel['tfidf_char'],
        text_sel['count_word'],
        text_sel['tfidf_mixed'],
        (text_sel['count_word'] > 0).astype(int)
    ]
    
    ensemble_proba = np.zeros(6)
    for i, (name, model, _) in enumerate(nb_models):
        proba = model.predict_proba(test_data[i])[0]
        ensemble_proba += weights[i] * proba
    
    pred = np.argmax(ensemble_proba)
    confidence = ensemble_proba[pred]
    
    # Top 3 emotions
    top_3_idx = np.argsort(ensemble_proba)[-3:][::-1]
    top_3 = [(emotion_labels[idx], float(ensemble_proba[idx])) for idx in top_3_idx]
    
    return emotion_labels[pred], float(confidence), top_3

@app.route('/predict', methods=['POST'])
def predict_emotion():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Get prediction
        predicted_emotion, confidence, top_3 = predict_emotion_6(text)
        
        # Format response
        top_emotions = [
            {
                'emotion': emotion,
                'confidence': conf
            }
            for emotion, conf in top_3
        ]
        
        return jsonify({
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'top_emotions': top_emotions,
            'all_probabilities': {
                emotion: conf for emotion, conf in top_3
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model': 'GoEmotion 6-Emotion Naive Bayes Ensemble',
        'emotions': emotion_labels
    })

@app.route('/test', methods=['GET'])
def test_model():
    """Test endpoint with sample predictions"""
    test_texts = [
        "I'm so happy and excited about this!",
        "This makes me really angry and frustrated",
        "I love you so much, you mean everything to me",
        "I'm scared and worried about what might happen",
        "I feel so sad and disappointed",
        "Wow, that's really surprising!"
    ]
    
    results = []
    for text in test_texts:
        emotion, conf, top_3 = predict_emotion_6(text)
        results.append({
            'text': text,
            'predicted_emotion': emotion,
            'confidence': conf,
            'top_3': top_3
        })
    
    return jsonify({'test_results': results})

if __name__ == '__main__':
    app.run(debug=True, port=5000)