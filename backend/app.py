from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.feature_selection import SelectKBest, chi2

app = Flask(__name__)
CORS(app)

# Load high accuracy ensemble models
try:
    tfidf1 = joblib.load('tfidf1_enhanced.pkl')
    tfidf2 = joblib.load('tfidf2_enhanced.pkl')
    count_vec = joblib.load('count_vec_enhanced.pkl')
    selector1 = joblib.load('selector1_enhanced.pkl')
    selector2 = joblib.load('selector2_enhanced.pkl')
    selector3 = joblib.load('selector3_enhanced.pkl')
    nb1 = joblib.load('nb1_enhanced.pkl')
    nb2 = joblib.load('nb2_enhanced.pkl')
    nb3 = joblib.load('nb3_enhanced.pkl')
    emotion_labels = joblib.load('emotion_labels_enhanced.pkl')
    models = [('NB1', nb1), ('CNB', nb2), ('NB3', nb3)]
except:
    # Create enhanced model on startup
    from datasets import load_dataset
    print("Creating enhanced model...")
    
    dataset = load_dataset("emotion")
    emotion_labels = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
    
    texts = list(dataset['train']['text']) + list(dataset['validation']['text'])
    labels = list(dataset['train']['label']) + list(dataset['validation']['label'])
    
    # Enhanced vectorizers
    tfidf1 = TfidfVectorizer(max_features=30000, ngram_range=(1,3), min_df=2, max_df=0.95, sublinear_tf=True)
    tfidf2 = TfidfVectorizer(max_features=25000, ngram_range=(2,5), analyzer='char_wb', min_df=1, max_df=0.9)
    count_vec = CountVectorizer(max_features=20000, ngram_range=(1,2), min_df=2, max_df=0.95)
    
    # Fit vectorizers
    X1 = tfidf1.fit_transform(texts)
    X2 = tfidf2.fit_transform(texts)
    X3 = count_vec.fit_transform(texts)
    
    # Feature selection
    selector1 = SelectKBest(chi2, k=15000)
    selector2 = SelectKBest(chi2, k=12000)
    selector3 = SelectKBest(chi2, k=10000)
    
    X1_sel = selector1.fit_transform(X1, labels)
    X2_sel = selector2.fit_transform(X2, labels)
    X3_sel = selector3.fit_transform(X3, labels)
    
    # Train enhanced models
    nb1 = MultinomialNB(alpha=0.1, fit_prior=False)
    nb2 = ComplementNB(alpha=0.5, norm=True)
    nb3 = MultinomialNB(alpha=0.3, fit_prior=True)
    
    nb1.fit(X1_sel, labels)
    nb2.fit(X2_sel, labels)
    nb3.fit(X3_sel, labels)
    
    models = [('NB1', nb1), ('CNB', nb2), ('NB3', nb3)]
    print("Enhanced model created!")

def advanced_preprocess(text):
    text = text.lower()
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"can't", "cannot", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'d", " would", text)
    text = re.sub(r"'m", " am", text)
    text = re.sub(r'[^a-zA-Z\s!?.]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.route('/predict', methods=['POST'])
def predict_emotion():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Preprocess text
        processed_text = advanced_preprocess(text)
        
        # Enhanced ensemble prediction
        X1 = selector1.transform(tfidf1.transform([processed_text]))
        X2 = selector2.transform(tfidf2.transform([processed_text]))
        X3 = selector3.transform(count_vec.transform([processed_text]))
        
        prob1 = models[0][1].predict_proba(X1)[0]
        prob2 = models[1][1].predict_proba(X2)[0]
        prob3 = models[2][1].predict_proba(X3)[0]
        
        # Weighted ensemble
        ensemble_prob = 0.4 * prob1 + 0.35 * prob2 + 0.25 * prob3
        prediction = np.argmax(ensemble_prob)
        probabilities = ensemble_prob
        
        # Get top 3 emotions
        top_indices = np.argsort(probabilities)[-3:][::-1]
        top_emotions = [
            {
                'emotion': emotion_labels[i],
                'confidence': float(probabilities[i])
            }
            for i in top_indices
        ]
        
        return jsonify({
            'predicted_emotion': emotion_labels[prediction],
            'confidence': float(probabilities[prediction]),
            'top_emotions': top_emotions,
            'all_probabilities': {
                emotion_labels[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)