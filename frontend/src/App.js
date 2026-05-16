import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [messages, setMessages] = useState([
    {
      type: 'bot',
      text: 'Hello! I\'m your AI Emotion Detection Assistant. Share your thoughts and I\'ll analyze the emotions behind your words.',
      isWelcome: true,
      timestamp: new Date()
    }
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    const userMessage = { type: 'user', text: input, timestamp: new Date() };
    setMessages(prev => [...prev, userMessage]);
    setLoading(true);

    try {
      const response = await axios.post('http://localhost:5000/predict', {
        text: input
      });

      const botMessage = {
        type: 'bot',
        text: `I've analyzed your message and detected **${response.data.predicted_emotion}** as the primary emotion.`,
        emotion: response.data.predicted_emotion,
        confidence: response.data.confidence,
        topEmotions: response.data.top_emotions,
        timestamp: new Date()
      };

      setMessages(prev => [...prev, botMessage]);
    } catch (error) {
      const errorMessage = {
        type: 'bot',
        text: 'I apologize, but I\'m experiencing technical difficulties. Please try again in a moment.',
        error: true,
        timestamp: new Date()
      };
      setMessages(prev => [...prev, errorMessage]);
    }

    setInput('');
    setLoading(false);
  };

  const getEmotionColor = (emotion) => {
    const colors = {
      joy: 'linear-gradient(135deg, #FFD700 0%, #FFA500 100%)',
      sadness: 'linear-gradient(135deg, #4169E1 0%, #1E90FF 100%)',
      anger: 'linear-gradient(135deg, #FF4500 0%, #DC143C 100%)',
      fear: 'linear-gradient(135deg, #800080 0%, #9932CC 100%)',
      love: 'linear-gradient(135deg, #FF69B4 0%, #FF1493 100%)',
      surprise: 'linear-gradient(135deg, #32CD32 0%, #00FF00 100%)'
    };
    return colors[emotion] || 'linear-gradient(135deg, #666 0%, #888 100%)';
  };

  const getEmotionEmoji = (emotion) => {
    const emojis = {
      joy: '😊',
      sadness: '😢',
      anger: '😠',
      fear: '😨',
      love: '❤️',
      surprise: '😲'
    };
    return emojis[emotion] || '😐';
  };

  const formatTime = (timestamp) => {
    return timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  return (
    <div className="App">
      <div className="chat-container">
        <div className="chat-header">
          <div className="header-content">
            <div className="bot-avatar">
              <div className="avatar-circle">
                <span className="bot-icon">🧠</span>
              </div>
              <div className="status-indicator"></div>
            </div>
            <div className="header-text">
              <h1>EmotiSense AI</h1>
              <p>Advanced Emotion Detection Assistant</p>
            </div>
          </div>
        </div>
        
        <div className="chat-messages">
          {messages.map((message, index) => (
            <div key={index} className={`message ${message.type} ${message.isWelcome ? 'welcome' : ''}`}>
              {message.type === 'bot' && !message.isWelcome && (
                <div className="message-avatar">
                  <div className="avatar-small">
                    <span>🧠</span>
                  </div>
                </div>
              )}
              <div className="message-content">
                <div className="message-text">
                  {message.text}
                </div>
                {message.emotion && (
                  <div className="emotion-analysis">
                    <div className="primary-emotion">
                      <div 
                        className="emotion-badge"
                        style={{ background: getEmotionColor(message.emotion) }}
                      >
                        <span className="emotion-emoji">{getEmotionEmoji(message.emotion)}</span>
                        <span className="emotion-name">{message.emotion}</span>
                        <span className="confidence-score">{(message.confidence * 100).toFixed(1)}%</span>
                      </div>
                    </div>
                    <div className="emotion-breakdown">
                      <div className="breakdown-header">Emotion Analysis</div>
                      <div className="emotion-bars">
                        {message.topEmotions?.slice(0, 3).map((em, i) => (
                          <div key={i} className="emotion-bar">
                            <div className="bar-info">
                              <span className="bar-emoji">{getEmotionEmoji(em.emotion)}</span>
                              <span className="bar-name">{em.emotion}</span>
                              <span className="bar-percentage">{(em.confidence * 100).toFixed(1)}%</span>
                            </div>
                            <div className="progress-bar">
                              <div 
                                className="progress-fill"
                                style={{ 
                                  width: `${em.confidence * 100}%`,
                                  background: getEmotionColor(em.emotion)
                                }}
                              ></div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
                <div className="message-time">
                  {message.timestamp && formatTime(message.timestamp)}
                </div>
              </div>
              {message.type === 'user' && (
                <div className="message-avatar user-avatar">
                  <div className="avatar-small user">
                    <span>👤</span>
                  </div>
                </div>
              )}
            </div>
          ))}
          {loading && (
            <div className="message bot typing-message">
              <div className="message-avatar">
                <div className="avatar-small">
                  <span>🧠</span>
                </div>
              </div>
              <div className="message-content">
                <div className="typing-indicator">
                  <div className="typing-dots">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>
                  <span className="typing-text">Analyzing emotions...</span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-input">
          <div className="input-container">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={(e) => e.key === 'Enter' && sendMessage()}
              placeholder="Share your thoughts and feelings..."
              disabled={loading}
              className="message-input"
            />
            <button 
              onClick={sendMessage} 
              disabled={loading || !input.trim()}
              className="send-button"
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                <path d="M22 2L11 13" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                <path d="M22 2L15 22L11 13L2 9L22 2Z" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
              </svg>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;