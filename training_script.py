import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import StockDataPreprocessor
from gan_lstm_model import StockGAN, LSTMPredictor
from cnn_classifier import CNN1DClassifier, HybridCNNLSTM, ModelEvaluator

class StockPredictorTrainer:
    """
    Main training class that orchestrates the entire training process
    """
    
    def __init__(self, symbol="AAPL", period="2y", sequence_length=60, test_size=0.2):
        self.symbol = symbol
        self.period = period
        self.sequence_length = sequence_length
        self.test_size = test_size
        
        # Initialize preprocessor
        self.preprocessor = StockDataPreprocessor(symbol, period)
        self.data_splits = None
        
        # Models
        self.gan = None
        self.lstm_predictor = None
        self.cnn_classifier = None
        self.hybrid_model = None
        
        # Results
        self.results = {}
        
    def prepare_data(self):
        """Fetch and preprocess data"""
        print(f"Fetching data for {self.symbol}...")
        
        if not self.preprocessor.fetch_stock_data():
            raise Exception("Failed to fetch stock data")
        
        print("Preparing data splits...")
        self.data_splits = self.preprocessor.prepare_train_test_split(
            test_size=self.test_size, 
            sequence_length=self.sequence_length
        )
        
        print(f"Data preparation complete!")
        print(f"Training sequences: {self.data_splits['X_train'].shape[0]}")
        print(f"Test sequences: {self.data_splits['X_test'].shape[0]}")
        print(f"Features: {len(self.data_splits['feature_columns'])}")
        
        return True
    
    def initialize_models(self):
        """Initialize all models"""
        n_features = len(self.data_splits['feature_columns'])
        
        # Initialize GAN
        self.gan = StockGAN(
            sequence_length=self.sequence_length,
            n_features=n_features,
            latent_dim=100
        )
        
        # Initialize LSTM Predictor
        self.lstm_predictor = LSTMPredictor(
            sequence_length=self.sequence_length,
            n_features=n_features
        )
        
        # Initialize CNN Classifier
        self.cnn_classifier = CNN1DClassifier(
            sequence_length=self.sequence_length,
            n_features=n_features
        )
        
        # Initialize Hybrid Model
        self.hybrid_model = HybridCNNLSTM(
            sequence_length=self.sequence_length,
            n_features=n_features
        )
        
        print("All models initialized successfully!")
    
    def train_gan(self, epochs=1000, batch_size=32):
        """Train the GAN model"""
        print("\n" + "="*60)
        print("TRAINING GAN MODEL")
        print("="*60)
        
        history = self.gan.train(
            X_train=self.data_splits['X_train'],
            epochs=epochs,
            batch_size=batch_size,
            save_interval=200
        )
        
        # Plot GAN training history
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(history['discriminator_loss'])
        plt.title('Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        
        plt.subplot(1, 3, 2)
        plt.plot(history['generator_loss'])
        plt.title('Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        
        plt.subplot(1, 3, 3)
        plt.plot(history['discriminator_accuracy'])
        plt.title('Discriminator Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        
        plt.tight_layout()
        plt.show()
        
        # Generate sample sequences
        generated_sequences = self.gan.generate_sequences(n_sequences=5)
        print(f"Generated {generated_sequences.shape[0]} sample sequences")
        
        return history
    
    def train_lstm_predictor(self, epochs=100, batch_size=32):
        """Train the LSTM predictor for price prediction"""
        print("\n" + "="*60)
        print("TRAINING LSTM PREDICTOR")
        print("="*60)
        
        # Split training data for validation
        val_split = 0.2
        val_idx = int(len(self.data_splits['X_train']) * (1 - val_split))
        
        X_train_split = self.data_splits['X_train'][:val_idx]
        y_train_split = self.data_splits['y_reg_train'][:val_idx]
        X_val_split = self.data_splits['X_train'][val_idx:]
        y_val_split = self.data_splits['y_reg_train'][val_idx:]
        
        history = self.lstm_predictor.train(
            X_train=X_train_split,
            y_train=y_train_split,
            X_val=X_val_split,
            y_val=y_val_split,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Evaluate on test set
        lstm_results = self.lstm_predictor.evaluate(
            X_test=self.data_splits['X_test'],
            y_test=self.data_splits['y_reg_test'],
            price_scaler=self.preprocessor.price_scaler
        )
        
        self.results['LSTM_Predictor'] = lstm_results
        
        print(f"\nLSTM Predictor Results:")
        print(f"RMSE: {lstm_results['RMSE']:.4f}")
        print(f"MAE: {lstm_results['MAE']:.4f}")
        print(f"MAPE: {lstm_results['MAPE']:.2f}%")
        
        # Plot predictions vs actual
        plt.figure(figsize=(12, 6))
        plt.plot(lstm_results['actual'][-100:], label='Actual', alpha=0.7)
        plt.plot(lstm_results['predictions'][-100:], label='Predicted', alpha=0.7)
        plt.title('LSTM Price Predictions vs Actual (Last 100 days)')
        plt.xlabel('Days')
        plt.ylabel('Price')
        plt.legend()
        plt.show()
        
        return history, lstm_results
    
    def train_cnn_classifier(self, epochs=100, batch_size=32):
        """Train the CNN classifier for price direction"""
        print("\n" + "="*60)
        print("TRAINING CNN CLASSIFIER")
        print("="*60)
        
        # Split training data for validation
        val_split = 0.2
        val_idx = int(len(self.data_splits['X_train']) * (1 - val_split))
        
        X_train_split = self.data_splits['X_train'][:val_idx]
        y_train_split = self.data_splits['y_clf_train'][:val_idx]
        X_val_split = self.data_splits['X_train'][val_idx:]
        y_val_split = self.data_splits['y_clf_train'][val_idx:]
        
        history = self.cnn_classifier.train(
            X_train=X_train_split,
            y_train=y_train_split,
            X_val=X_val_split,
            y_val=y_val_split,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Evaluate on test set
        cnn_results = self.cnn_classifier.evaluate(
            X_test=self.data_splits['X_test'],
            y_test=self.data_splits['y_clf_test']
        )
        
        self.results['CNN_Classifier'] = cnn_results
        
        print(f"\nCNN Classifier Results:")
        print(f"Accuracy: {cnn_results['accuracy']:.4f}")
        print(f"Precision: {cnn_results['classification_report']['1']['precision']:.4f}")
        print(f"Recall: {cnn_results['classification_report']['1']['recall']:.4f}")
        print(f"F1-Score: {cnn_results['classification_report']['1']['f1-score']:.4f}")
        
        # Plot training history
        ModelEvaluator.plot_training_history(history, "CNN Classifier Training")
        
        # Plot confusion matrix
        ModelEvaluator.plot_confusion_matrix(
            cnn_results['confusion_matrix'], 
            "CNN Classifier Confusion Matrix"
        )
        
        return history, cnn_results
    
    def train_hybrid_model(self, epochs=100, batch_size=32):
        """Train the hybrid CNN-LSTM model"""
        print("\n" + "="*60)
        print("TRAINING HYBRID CNN-LSTM MODEL")
        print("="*60)
        
        # Split training data for validation
        val_split = 0.2
        val_idx = int(len(self.data_splits['X_train']) * (1 - val_split))
        
        X_train_split = self.data_splits['X_train'][:val_idx]
        y_train_split = self.data_splits['y_clf_train'][:val_idx]
        X_val_split = self.data_splits['X_train'][val_idx:]
        y_val_split = self.data_splits['y_clf_train'][val_idx:]
        
        history = self.hybrid_model.train(
            X_train=X_train_split,
            y_train=y_train_split,
            X_val=X_val_split,
            y_val=y_val_split,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Evaluate on test set
        hybrid_results = self.hybrid_model.evaluate(
            X_test=self.data_splits['X_test'],
            y_test=self.data_splits['y_clf_test']
        )
        
        self.results['Hybrid_CNN_LSTM'] = hybrid_results
        
        print(f"\nHybrid CNN-LSTM Results:")
        print(f"Accuracy: {hybrid_results['accuracy']:.4f}")
        print(f"Precision: {hybrid_results['classification_report']['1']['precision']:.4f}")
        print(f"Recall: {hybrid_results['classification_report']['1']['recall']:.4f}")
        print(f"F1-Score: {hybrid_results['classification_report']['1']['f1-score']:.4f}")
        
        # Plot training history
        ModelEvaluator.plot_training_history(history, "Hybrid CNN-LSTM Training")
        
        # Plot confusion matrix
        ModelEvaluator.plot_confusion_matrix(
            hybrid_results['confusion_matrix'], 
            "Hybrid CNN-LSTM Confusion Matrix"
        )
        
        return history, hybrid_results
    
    def compare_classification_models(self):
        """Compare all classification models"""
        print("\n" + "="*60)
        print("COMPARING CLASSIFICATION MODELS")
        print("="*60)
        
        classification_results = {
            'CNN_Classifier': self.results['CNN_Classifier'],
            'Hybrid_CNN_LSTM': self.results['Hybrid_CNN_LSTM']
        }
        
        ModelEvaluator.compare_models(classification_results)
    
    def save_models(self, model_dir="models/"):
        """Save all trained models"""
        import os
        os.makedirs(model_dir, exist_ok=True)
        
        # Save GAN
        self.gan.save_models(f"{model_dir}{self.symbol}_gan")
        
        # Save LSTM Predictor
        self.lstm_predictor.save_model(f"{model_dir}{self.symbol}_lstm_predictor.h5")
        
        # Save CNN Classifier
        self.cnn_classifier.save_model(f"{model_dir}{self.symbol}_cnn_classifier.h5")
        
        # Save Hybrid Model
        self.hybrid_model.save_model(f"{model_dir}{self.symbol}_hybrid_model.h5")
        
        # Save preprocessor
        import pickle
        with open(f"{model_dir}{self.symbol}_preprocessor.pkl", 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        print(f"All models saved to {model_dir}")
    
    def generate_prediction_report(self):
        """Generate comprehensive prediction report"""
        print("\n" + "="*80)
        print("STOCK PREDICTOR COMPREHENSIVE REPORT")
        print("="*80)
        print(f"Symbol: {self.symbol}")
        print(f"Training Period: {self.period}")
        print(f"Sequence Length: {self.sequence_length}")
        print(f"Features: {len(self.data_splits['feature_columns'])}")
        
        # LSTM Results
        if 'LSTM_Predictor' in self.results:
            lstm_res = self.results['LSTM_Predictor']
            print(f"\nLSTM PRICE PREDICTION:")
            print(f"  RMSE: {lstm_res['RMSE']:.4f}")
            print(f"  MAE: {lstm_res['MAE']:.4f}")
            print(f"  MAPE: {lstm_res['MAPE']:.2f}%")
        
        # Classification Results
        for model_name in ['CNN_Classifier', 'Hybrid_CNN_LSTM']:
            if model_name in self.results:
                res = self.results[model_name]
                print(f"\n{model_name.upper().replace('_', ' ')}:")
                print(f"  Accuracy: {res['accuracy']:.4f}")
                print(f"  Precision: {res['classification_report']['1']['precision']:.4f}")
                print(f"  Recall: {res['classification_report']['1']['recall']:.4f}")
                print(f"  F1-Score: {res['classification_report']['1']['f1-score']:.4f}")

def main():
    """Main training function"""
    # Configuration
    SYMBOL = "AAPL"  # Change to desired stock symbol
    PERIOD = "2y"    # 2 years of data
    SEQUENCE_LENGTH = 60
    TEST_SIZE = 0.2
    
    # Training parameters
    GAN_EPOCHS = 500
    LSTM_EPOCHS = 50
    CNN_EPOCHS = 50
    BATCH_SIZE = 32
    
    # Initialize trainer
    trainer = StockPredictorTrainer(
        symbol=SYMBOL,
        period=PERIOD,
        sequence_length=SEQUENCE_LENGTH,
        test_size=TEST_SIZE
    )
    
    try:
        # Step 1: Prepare data
        trainer.prepare_data()
        
        # Step 2: Initialize models
        trainer.initialize_models()
        
        # Step 3: Train models
        print("Starting training process...")
        
        # Train GAN (for sequence generation)
        trainer.train_gan(epochs=GAN_EPOCHS, batch_size=BATCH_SIZE)
        
        # Train LSTM Predictor (for price prediction)
        trainer.train_lstm_predictor(epochs=LSTM_EPOCHS, batch_size=BATCH_SIZE)
        
        # Train CNN Classifier (for direction classification)
        trainer.train_cnn_classifier(epochs=CNN_EPOCHS, batch_size=BATCH_SIZE)
        
        # Train Hybrid Model (enhanced classification)
        trainer.train_hybrid_model(epochs=CNN_EPOCHS, batch_size=BATCH_SIZE)
        
        # Step 4: Compare models
        trainer.compare_classification_models()
        
        # Step 5: Generate report
        trainer.generate_prediction_report()
        
        # Step 6: Save models
        trainer.save_models()
        
        print("\n" + "="*80)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*80)
        
    except Exception as e:
        print(f"Error during training: {e}")
        raise

if __name__ == "__main__":
    main()