import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, GlobalMaxPooling1D, GlobalAveragePooling1D,
    Dense, Dropout, BatchNormalization, Flatten, Input, Concatenate,
    LSTM, Bidirectional
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

class CNN1DClassifier:
    """
    1D CNN model for stock price direction classification
    Predicts whether stock price will go up or down
    """
    
    def __init__(self, sequence_length, n_features):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = self.build_model()
        
    def build_model(self):
        """Build 1D CNN model for sequence classification"""
        model = Sequential([
            # First convolutional block
            Conv1D(filters=64, kernel_size=3, activation='relu', 
                   input_shape=(self.sequence_length, self.n_features)),
            BatchNormalization(),
            Dropout(0.3),
            MaxPooling1D(pool_size=2),
            
            # Second convolutional block
            Conv1D(filters=128, kernel_size=3, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            MaxPooling1D(pool_size=2),
            
            # Third convolutional block
            Conv1D(filters=256, kernel_size=3, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            MaxPooling1D(pool_size=2),
            
            # Fourth convolutional block
            Conv1D(filters=128, kernel_size=3, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            # Global pooling
            GlobalMaxPooling1D(),
            
            # Dense layers
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            # Output layer
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the CNN model"""
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy', patience=15, restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, X, threshold=0.5):
        """Make predictions"""
        probabilities = self.model.predict(X, verbose=0)
        predictions = (probabilities > threshold).astype(int)
        return predictions, probabilities
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions, probabilities = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'predictions': predictions.flatten(),
            'probabilities': probabilities.flatten(),
            'confusion_matrix': confusion_matrix(y_test, predictions)
        }
    
    def save_model(self, filepath):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"CNN Classifier saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load pre-trained model"""
        try:
            self.model = tf.keras.models.load_model(filepath)
            print(f"Hybrid CNN-LSTM loaded from: {filepath}")
        except Exception as e:
            print(f"Error loading model: {e}")

class ModelEvaluator:
    """
    Utility class for evaluating and comparing classification models
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def plot_confusion_matrix(cm, title="Confusion Matrix"):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
        plt.title(title)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    
    @staticmethod
    def plot_training_history(history, title="Training History"):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title)
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Train Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        
        # Precision
        axes[1, 0].plot(history.history['precision'], label='Train Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        
        # Recall
        axes[1, 1].plot(history.history['recall'], label='Train Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def compare_models(results_dict):
        """Compare multiple model results"""
        model_names = list(results_dict.keys())
        accuracies = [results_dict[name]['accuracy'] for name in model_names]
        precisions = [results_dict[name]['classification_report']['1']['precision'] 
                     for name in model_names]
        recalls = [results_dict[name]['classification_report']['1']['recall'] 
                  for name in model_names]
        f1_scores = [results_dict[name]['classification_report']['1']['f1-score'] 
                    for name in model_names]
        
        # Create comparison plot
        x = np.arange(len(model_names))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bars1 = ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
        bars2 = ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
        bars3 = ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
        bars4 = ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Scores')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45)
        ax.legend()
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        def add_value_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        add_value_labels(bars1)
        add_value_labels(bars2)
        add_value_labels(bars3)
        add_value_labels(bars4)
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed comparison
        print("\n" + "="*80)
        print("DETAILED MODEL COMPARISON")
        print("="*80)
        
        for name in model_names:
            result = results_dict[name]
            print(f"\n{name.upper()}:")
            print(f"  Accuracy: {result['accuracy']:.4f}")
            print(f"  Precision: {result['classification_report']['1']['precision']:.4f}")
            print(f"  Recall: {result['classification_report']['1']['recall']:.4f}")
            print(f"  F1-Score: {result['classification_report']['1']['f1-score']:.4f}")

if __name__ == "__main__":
    # Example usage
    sequence_length = 60
    n_features = 22
    
    # Initialize models
    cnn_classifier = CNN1DClassifier(sequence_length, n_features)
    hybrid_model = HybridCNNLSTM(sequence_length, n_features)
    
    print("CNN Classification Models initialized successfully!")
    print(f"CNN Classifier: {cnn_classifier.model.count_params()} parameters")
    print(f"Hybrid CNN-LSTM: {hybrid_model.model.count_params()} parameters")
    
    # Print model summaries
    print("\n" + "="*50)
    print("CNN CLASSIFIER ARCHITECTURE")
    print("="*50)
    cnn_classifier.model.summary()
    
    print("\n" + "="*50)
    print("HYBRID CNN-LSTM ARCHITECTURE") 
    print("="*50)
    hybrid_model.model.summary() tf.keras.models.load_model(filepath)
            print(f"CNN Classifier loaded from: {filepath}")
        except Exception as e:
            print(f"Error loading model: {e}")

class HybridCNNLSTM:
    """
    Hybrid CNN-LSTM model for enhanced sequence classification
    Combines CNN for feature extraction with LSTM for temporal modeling
    """
    
    def __init__(self, sequence_length, n_features):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = self.build_model()
    
    def build_model(self):
        """Build hybrid CNN-LSTM model"""
        # Input layer
        input_layer = Input(shape=(self.sequence_length, self.n_features))
        
        # CNN branch for feature extraction
        cnn_branch = Conv1D(filters=64, kernel_size=3, activation='relu')(input_layer)
        cnn_branch = BatchNormalization()(cnn_branch)
        cnn_branch = Dropout(0.3)(cnn_branch)
        cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch)
        
        cnn_branch = Conv1D(filters=128, kernel_size=3, activation='relu')(cnn_branch)
        cnn_branch = BatchNormalization()(cnn_branch)
        cnn_branch = Dropout(0.3)(cnn_branch)
        cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch)
        
        cnn_branch = Conv1D(filters=64, kernel_size=3, activation='relu')(cnn_branch)
        cnn_branch = BatchNormalization()(cnn_branch)
        cnn_branch = Dropout(0.3)(cnn_branch)
        
        # LSTM branch for temporal modeling
        lstm_branch = Bidirectional(
            LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)
        )(input_layer)
        lstm_branch = BatchNormalization()(lstm_branch)
        
        lstm_branch = Bidirectional(
            LSTM(32, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)
        )(lstm_branch)
        lstm_branch = BatchNormalization()(lstm_branch)
        
        # Global pooling for both branches
        cnn_features = GlobalMaxPooling1D()(cnn_branch)
        lstm_features = GlobalMaxPooling1D()(lstm_branch)
        
        # Concatenate features
        combined = Concatenate()([cnn_features, lstm_features])
        
        # Dense layers
        x = Dense(256, activation='relu')(combined)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        
        x = Dense(64, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        # Output layer
        output = Dense(1, activation='sigmoid')(x)
        
        # Create model
        model = Model(inputs=input_layer, outputs=output)
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the hybrid model"""
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy', patience=20, restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, X, threshold=0.5):
        """Make predictions"""
        probabilities = self.model.predict(X, verbose=0)
        predictions = (probabilities > threshold).astype(int)
        return predictions, probabilities
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions, probabilities = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'predictions': predictions.flatten(),
            'probabilities': probabilities.flatten(),
            'confusion_matrix': confusion_matrix(y_test, predictions)
        }
    
    def save_model(self, filepath):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Hybrid CNN-LSTM saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load pre-trained model"""
        try:
            self.model =