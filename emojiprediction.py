# emojiprediction.py - FIXED MODEL ARCHITECTURE
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, Conv1D, GlobalMaxPooling1D, SpatialDropout1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os

print("🚀 Starting Emotion Prediction Training...")

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Cell 1: Data Loading
print("📂 Loading ISEAR dataset...")

try:
    # Load with pipe separator (correct for ISEAR)
    df = pd.read_csv('isear.csv', sep='|', encoding='utf-8', on_bad_lines='skip', engine='python')
    print("✅ Dataset loaded successfully!")
    print(f"📊 Original dataset size: {len(df)} rows")
    
    # ISEAR dataset specific columns
    text_col = 'SIT'  # Situation description
    emotion_col = 'EMOT'  # Emotion label
    
    print(f"🎯 Using '{text_col}' for text and '{emotion_col}' for emotions")
    
    # Keep only necessary columns
    df = df[[text_col, emotion_col]].copy()
    
    # Remove rows with missing values
    initial_count = len(df)
    df = df.dropna()
    print(f"📊 After removing NaN: {len(df)} samples")
    
    # Convert to string
    df[text_col] = df[text_col].astype(str)
    df[emotion_col] = df[emotion_col].astype(str)
    
    # Remove very short texts
    df = df[df[text_col].str.len() > 10]
    print(f"📊 After removing short texts: {len(df)} samples")
    
    print(f"🎭 Emotion distribution:\n{df[emotion_col].value_counts()}")

except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    print("💡 Creating sample data for testing...")
    
    # Create sample data
    sample_data = {
        'text': [
            "I feel incredibly happy and joyful about my success in the competition",
            "I am terrified and scared of the dark room and loud noises",
            "This situation makes me absolutely furious and angry with everyone",
            "I feel deeply sad and depressed about losing my favorite possession",
            "This disgusting smell makes me feel sick and nauseous",
            "I am embarrassed and ashamed of my behavior at the party",
            "I feel guilty and remorseful about hurting my friend's feelings",
            "I am overjoyed and excited about my vacation starting tomorrow",
            "The horror movie left me frightened and anxious all night",
            "The unfair treatment made me irritated and annoyed all day"
        ],
        'emotion': [
            'joy', 'fear', 'anger', 'sadness', 'disgust',
            'shame', 'guilt', 'joy', 'fear', 'anger'
        ]
    }
    df = pd.DataFrame(sample_data)
    text_col = 'text'
    emotion_col = 'emotion'
    print("✅ Created sample dataset for testing")

print(f"📊 Final dataset size: {len(df)} samples")

# Cell 2: Text Preprocessing
def enhanced_preprocess(text):
    """Enhanced text cleaning for better feature extraction"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    
    # Remove special characters but keep basic punctuation for context
    text = re.sub(r'[^a-zA-Z\s\.\!\?]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Basic spelling normalization
    replacements = {
        "don't": "do not", "can't": "cannot", "won't": "will not",
        "i'm": "i am", "you're": "you are", "it's": "it is",
        "that's": "that is", "what's": "what is", "i've": "i have",
        "i'll": "i will", "i'd": "i would"
    }
    
    for wrong, correct in replacements.items():
        text = text.replace(wrong, correct)
    
    return text.strip()

print("\n🧹 Enhanced text preprocessing...")
df['cleaned_text'] = df[text_col].apply(enhanced_preprocess)

# Remove very short texts and duplicates
initial_count = len(df)
df = df[df['cleaned_text'].str.len() > 10]
df = df.drop_duplicates(subset=['cleaned_text'])
print(f"📊 Removed {initial_count - len(df)} short/duplicate texts")
print(f"📊 Final dataset size: {len(df)} samples")

# Cell 3: Label Processing
print("\n🏷️ Enhanced label encoding...")

# Emotion label cleaning
def clean_emotion_label(emotion):
    emotion = str(emotion).lower().strip()
    
    # Normalize similar emotions
    emotion_mapping = {
        'joy': 'joy', 'happy': 'joy', 'happiness': 'joy', 'pleasure': 'joy',
        'fear': 'fear', 'scared': 'fear', 'afraid': 'fear', 'anxiety': 'fear',
        'anger': 'anger', 'angry': 'anger', 'mad': 'anger', 'furious': 'anger',
        'sadness': 'sadness', 'sad': 'sadness', 'unhappy': 'sadness', 'depressed': 'sadness',
        'disgust': 'disgust', 'disgusted': 'disgust', 'revulsion': 'disgust',
        'shame': 'shame', 'ashamed': 'shame', 'embarrassment': 'shame',
        'guilt': 'guilt', 'guilty': 'guilt', 'remorse': 'guilt'
    }
    
    return emotion_mapping.get(emotion, emotion)

df['cleaned_emotion'] = df[emotion_col].apply(clean_emotion_label)

# Remove emotions with too few samples
emotion_counts = df['cleaned_emotion'].value_counts()
print("📊 Emotion distribution after cleaning:")
for emotion, count in emotion_counts.items():
    print(f"  {emotion}: {count} samples")

# Keep only emotions with sufficient samples
min_samples = 10
valid_emotions = emotion_counts[emotion_counts >= min_samples].index
df = df[df['cleaned_emotion'].isin(valid_emotions)]

print(f"📊 Dataset after filtering rare emotions: {len(df)} samples")

label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['cleaned_emotion'])

# Emoji mapping
emoji_map = {
    'joy': '😊', 'fear': '😨', 'anger': '😠', 'sadness': '😢',
    'disgust': '🤢', 'shame': '😳', 'guilt': '😞'
}

print("📋 Final emotions and emojis:")
for emotion in label_encoder.classes_:
    emoji = emoji_map.get(emotion, '❓')
    count = (df['cleaned_emotion'] == emotion).sum()
    print(f"  {emoji} {emotion}: {count} samples")

# Cell 4: Data Preparation
print("\n📝 Advanced data preparation...")

# Enhanced tokenization
max_words = 8000
max_length = 100

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>", filters='')
tokenizer.fit_on_texts(df['cleaned_text'])

sequences = tokenizer.texts_to_sequences(df['cleaned_text'])
X = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')
y = df['label'].values

print(f"📊 Input shape: {X.shape}")
print(f"📊 Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create validation set
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Validation set: {X_val.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")
print(f"📝 Vocabulary size: {len(tokenizer.word_index)}")

# Cell 5: FIXED Model Architecture
def create_emotion_model(vocab_size, max_length, num_classes):
    """Create a working emotion classification model"""
    
    model = Sequential([
        # Embedding layer
        Embedding(vocab_size, 200, input_length=max_length, embeddings_regularizer=l2(0.0001)),
        SpatialDropout1D(0.3),
        
        # Option 1: CNN Branch (remove GlobalMaxPooling1D to keep 3D output)
        Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.0001)),
        # Remove GlobalMaxPooling1D to maintain 3D shape for LSTM
        
        # Bidirectional LSTM layers
        Bidirectional(LSTM(128, return_sequences=True, kernel_regularizer=l2(0.0001))),
        Dropout(0.4),
        
        Bidirectional(LSTM(64, kernel_regularizer=l2(0.0001))),
        Dropout(0.4),
        
        # Dense layers
        Dense(128, activation='relu', kernel_regularizer=l2(0.0001)),
        Dropout(0.5),
        
        Dense(64, activation='relu', kernel_regularizer=l2(0.0001)),
        Dropout(0.4),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    return model

def create_alternative_model(vocab_size, max_length, num_classes):
    """Alternative: CNN + LSTM with proper shape handling"""
    
    model = Sequential([
        # Embedding layer
        Embedding(vocab_size, 200, input_length=max_length, embeddings_regularizer=l2(0.0001)),
        SpatialDropout1D(0.3),
        
        # CNN for feature extraction
        Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.0001)),
        Dropout(0.3),
        
        # LSTM for sequence processing
        Bidirectional(LSTM(128, return_sequences=True, kernel_regularizer=l2(0.0001))),
        Dropout(0.4),
        
        # Global max pooling to reduce to 2D
        GlobalMaxPooling1D(),
        
        # Dense layers
        Dense(128, activation='relu', kernel_regularizer=l2(0.0001)),
        Dropout(0.5),
        
        Dense(64, activation='relu', kernel_regularizer=l2(0.0001)),
        Dropout(0.4),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    return model

def create_simple_lstm_model(vocab_size, max_length, num_classes):
    """Simple LSTM model that definitely works"""
    
    model = Sequential([
        # Embedding layer
        Embedding(vocab_size, 128, input_length=max_length),
        SpatialDropout1D(0.3),
        
        # First LSTM layer
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.4),
        
        # Second LSTM layer
        Bidirectional(LSTM(64)),
        Dropout(0.4),
        
        # Dense layers
        Dense(64, activation='relu'),
        Dropout(0.3),
        
        Dense(32, activation='relu'),
        Dropout(0.3),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    return model

print("🛠️ Building optimized model...")
vocab_size = min(max_words, len(tokenizer.word_index)) + 1
num_classes = len(label_encoder.classes_)

# Use the simple LSTM model to ensure it works
model = create_simple_lstm_model(vocab_size, max_length, num_classes)

# Enhanced optimizer
optimizer = Adam(learning_rate=0.001)

model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("📋 Model Summary:")
model.summary()

# Calculate class weights
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))

print("\n⚖️ Class weights:")
for i, weight in enumerate(class_weights):
    emotion = label_encoder.inverse_transform([i])[0]
    emoji = emoji_map.get(emotion, '❓')
    print(f"  {emoji} {emotion}: {weight:.2f}")

# Cell 6: Train the Model
print("\n🏋️‍♂️ Starting training...")

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        patience=5,
        factor=0.5,
        min_lr=0.00001,
        verbose=1
    ),
    ModelCheckpoint(
        'best_emotion_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

print("📊 Training Configuration:")
print(f"  Epochs: 50")
print(f"  Batch size: 32")
print(f"  Early stopping: patience=10")
print(f"  Learning rate reduction: patience=5")

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

# Cell 7: Evaluate the Model
print("\n📊 Evaluating model...")

# Load the best model
model.load_weights('best_emotion_model.h5')

# Final evaluation
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"🎯 Final Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"📉 Final Test Loss: {test_loss:.4f}")

# Make predictions
y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

# Calculate per-class accuracy
class_accuracies = []
for emotion_idx in range(num_classes):
    mask = y_test == emotion_idx
    if np.sum(mask) > 0:
        class_acc = accuracy_score(y_test[mask], y_pred_classes[mask])
        class_accuracies.append(class_acc)
        emotion_name = label_encoder.inverse_transform([emotion_idx])[0]
        print(f"  {emoji_map.get(emotion_name, '❓')} {emotion_name}: {class_acc:.1%}")

print(f"📊 Average class accuracy: {np.mean(class_accuracies):.1%}")

# Confusion Matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix - Emotion Prediction', fontsize=14)
plt.xlabel('Predicted Emotion', fontsize=12)
plt.ylabel('True Emotion', fontsize=12)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Classification Report
print("\n📊 Detailed Performance Report:")
print(classification_report(y_test, y_pred_classes,
                          target_names=label_encoder.classes_,
                          digits=4))

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Cell 8: Prediction Function
def predict_emotion(text, model, tokenizer, label_encoder, emoji_map, max_length=100):
    """Predict emotion from text"""
    # Preprocess
    cleaned_text = enhanced_preprocess(text)
    
    if len(cleaned_text) < 5:
        return "❓", "unknown", 0.0
    
    # Tokenize and pad
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(sequence, maxlen=max_length, padding='post')
    
    # Predict
    prediction = model.predict(padded_sequence, verbose=0)
    predicted_class = np.argmax(prediction[0])
    confidence = np.max(prediction[0])
    
    # Get results
    predicted_emotion = label_encoder.inverse_transform([predicted_class])[0]
    predicted_emoji = emoji_map.get(predicted_emotion, '❓')
    
    return predicted_emoji, predicted_emotion, confidence

# Test the model
print("\n🧪 Testing the model with sample texts...")
test_samples = [
    "I am so happy and excited about my success!",
    "I feel scared and anxious about the future",
    "This situation makes me very angry and frustrated",
    "I feel guilty about what I have done wrong",
    "This is disgusting and makes me feel sick",
    "I am so embarrassed about my mistake",
    "I feel very sad and depressed today"
]

print("📝 Prediction Results:")
print("=" * 60)
for i, text in enumerate(test_samples, 1):
    emoji, emotion, confidence = predict_emotion(text, model, tokenizer, label_encoder, emoji_map)
    print(f"{i}. '{text}'")
    print(f"   → {emoji} {emotion} (confidence: {confidence:.1%})")
    print("-" * 60)

# Cell 9: Save the Model
print("\n💾 Saving model and resources...")

# Save the model
model.save('emotion_predictor.h5')
print("✅ Model saved: emotion_predictor.h5")

# Save all resources
import pickle
with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
print("✅ Tokenizer saved: tokenizer.pkl")

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
print("✅ Label encoder saved: label_encoder.pkl")

print("\n" + "="*50)
print(f"🎉 TRAINING COMPLETED SUCCESSFULLY!")
print(f"🎯 Final Test Accuracy: {test_accuracy*100:.2f}%")
if test_accuracy >= 0.90:
    print("🏆 TARGET ACHIEVED: Accuracy above 90%! 🏆")
else:
    print("📈 Close to target! Consider training with more data or epochs.")
print("="*50)
