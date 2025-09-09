import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import tensorflow as tf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import StockDataPreprocessor
from gan_lstm_model import LSTMPredictor
from cnn_classifier import CNN1DClassifier, HybridCNNLSTM

class StockPredictor:
    """
    Main prediction class for making stock predictions using trained models
    """
    
    def __init__(self, symbol, model_dir="models/"):
        self.symbol = symbol
        self.model_dir = model_dir
        
        # Models
        self.lstm_predictor = None
        self.cnn_classifier = None
        self.hybrid_model = None
        self.preprocessor = None
        
        # Load models and preprocessor
        self.load_models()
    
    def load_models(self):
        """Load all trained models and preprocessor"""
        try:
            # Load preprocessor
            with open(f"{self.model_dir}{self.symbol}_preprocessor.pkl", 'rb') as f:
                self.preprocessor = pickle.load(f)
            
            # Load LSTM Predictor
            self.lstm_predictor = LSTMPredictor(60, 22)  # sequence_length=60, n_features=22
            self.lstm_predictor.load_model(f"{self.model_dir}{self.symbol}_lstm_predictor.h5")
            
            # Load CNN Classifier
            self.cnn_classifier = CNN1DClassifier(60, 22)
            self.cnn_classifier.load_model(f"{self.model_dir}{self.symbol}_cnn_classifier.h5")
            
            # Load Hybrid Model
            self.hybrid_model = HybridCNNLSTM(60, 22)
            self.hybrid_model.load_model(f"{self.model_dir}{self.symbol}_hybrid_model.h5")
            
            print(f"All models loaded successfully for {self.symbol}")
            
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Please ensure models are trained and saved first.")
    
    def update_data_and_predict(self):
        """Fetch latest data and make predictions"""
        # Fetch latest data
        if not self.preprocessor.fetch_stock_data():
            print("Failed to fetch latest data")
            return None
        
        # Add technical indicators
        self.preprocessor.add_technical_indicators()
        
        # Get latest sequence for prediction
        latest_sequence = self.preprocessor.get_latest_sequence()
        
        # Make predictions
        predictions = self.make_predictions(latest_sequence)
        
        return predictions
    
    def make_predictions(self, sequence):
        """Make predictions using all models"""
        predictions = {}
        
        # Price prediction using LSTM
        price_pred_scaled = self.lstm_predictor.predict(sequence)
        price_prediction = self.preprocessor.inverse_transform_price(price_pred_scaled)
        predictions['price_prediction'] = price_prediction[0][0]
        
        # Direction prediction using CNN
        cnn_pred, cnn_prob = self.cnn_classifier.predict(sequence)
        predictions['cnn_direction'] = int(cnn_pred[0][0])
        predictions['cnn_probability'] = float(cnn_prob[0][0])
        
        # Direction prediction using Hybrid model
        hybrid_pred, hybrid_prob = self.hybrid_model.predict(sequence)
        predictions['hybrid_direction'] = int(hybrid_pred[0][0])
        predictions['hybrid_probability'] = float(hybrid_prob[0][0])
        
        # Get current price for comparison
        current_price = self.preprocessor.processed_data['Close'].iloc[-1]
        predictions['current_price'] = current_price
        
        # Calculate predicted change
        predictions['predicted_change'] = predictions['price_prediction'] - current_price
        predictions['predicted_change_percent'] = (predictions['predicted_change'] / current_price) * 100
        
        return predictions
    
    def generate_trading_signal(self, predictions):
        """Generate trading signals based on predictions"""
        signals = {}
        
        # Price-based signal
        if predictions['predicted_change_percent'] > 1.0:  # More than 1% increase
            signals['price_signal'] = 'STRONG_BUY'
        elif predictions['predicted_change_percent'] > 0.5:  # 0.5% to 1% increase
            signals['price_signal'] = 'BUY'
        elif predictions['predicted_change_percent'] < -1.0:  # More than 1% decrease
            signals['price_signal'] = 'STRONG_SELL'
        elif predictions['predicted_change_percent'] < -0.5:  # 0.5% to 1% decrease
            signals['price_signal'] = 'SELL'
        else:
            signals['price_signal'] = 'HOLD'
        
        # Direction-based signals
        # CNN signal
        if predictions['cnn_direction'] == 1 and predictions['cnn_probability'] > 0.7:
            signals['cnn_signal'] = 'BUY'
        elif predictions['cnn_direction'] == 0 and predictions['cnn_probability'] < 0.3:
            signals['cnn_signal'] = 'SELL'
        else:
            signals['cnn_signal'] = 'HOLD'
        
        # Hybrid model signal
        if predictions['hybrid_direction'] == 1 and predictions['hybrid_probability'] > 0.7:
            signals['hybrid_signal'] = 'BUY'
        elif predictions['hybrid_direction'] == 0 and predictions['hybrid_probability'] < 0.3:
            signals['hybrid_signal'] = 'SELL'
        else:
            signals['hybrid_signal'] = 'HOLD'
        
        # Consensus signal
        buy_signals = sum([
            signals['price_signal'] in ['BUY', 'STRONG_BUY'],
            signals['cnn_signal'] == 'BUY',
            signals['hybrid_signal'] == 'BUY'
        ])
        
        sell_signals = sum([
            signals['price_signal'] in ['SELL', 'STRONG_SELL'],
            signals['cnn_signal'] == 'SELL',
            signals['hybrid_signal'] == 'SELL'
        ])
        
        if buy_signals >= 2:
            signals['consensus'] = 'BUY'
        elif sell_signals >= 2:
            signals['consensus'] = 'SELL'
        else:
            signals['consensus'] = 'HOLD'
        
        return signals
    
    def print_prediction_report(self, predictions, signals):
        """Print comprehensive prediction report"""
        print("\n" + "="*80)
        print(f"STOCK PREDICTION REPORT - {self.symbol}")
        print("="*80)
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Current Price: ${predictions['current_price']:.2f}")
        
        print(f"\nPRICE PREDICTIONS:")
        print(f"  Predicted Price: ${predictions['price_prediction']:.2f}")
        print(f"  Predicted Change: ${predictions['predicted_change']:.2f}")
        print(f"  Predicted Change %: {predictions['predicted_change_percent']:.2f}%")
        
        print(f"\nDIRECTION PREDICTIONS:")
        print(f"  CNN Classifier:")
        print(f"    Direction: {'UP' if predictions['cnn_direction'] == 1 else 'DOWN'}")
        print(f"    Confidence: {predictions['cnn_probability']:.2%}")
        
        print(f"  Hybrid CNN-LSTM:")
        print(f"    Direction: {'UP' if predictions['hybrid_direction'] == 1 else 'DOWN'}")
        print(f"    Confidence: {predictions['hybrid_probability']:.2%}")
        
        print(f"\nTRADING SIGNALS:")
        print(f"  Price-based Signal: {signals['price_signal']}")
        print(f"  CNN Signal: {signals['cnn_signal']}")
        print(f"  Hybrid Signal: {signals['hybrid_signal']}")
        print(f"  CONSENSUS SIGNAL: {signals['consensus']}")
        
        # Risk assessment
        print(f"\nRISK ASSESSMENT:")
        confidence_avg = (predictions['cnn_probability'] + predictions['hybrid_probability']) / 2
        if abs(predictions['predicted_change_percent']) > 2.0:
            risk_level = "HIGH"
        elif abs(predictions['predicted_change_percent']) > 1.0:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        print(f"  Volatility Risk: {risk_level}")
        print(f"  Model Confidence: {confidence_avg:.2%}")
        
        # Recommendation
        print(f"\nRECOMMENDation:")
        if signals['consensus'] == 'BUY' and confidence_avg > 0.6:
            recommendation = "Consider BUYING - Models agree on upward movement with good confidence"
        elif signals['consensus'] == 'SELL' and confidence_avg > 0.6:
            recommendation = "Consider SELLING - Models agree on downward movement with good confidence"
        else:
            recommendation = "HOLD or wait for clearer signals - Mixed predictions or low confidence"
        
        print(f"  {recommendation}")
    
    def plot_predictions_with_history(self, days_back=30):
        """Plot predictions along with recent price history"""
        # Get recent price data
        recent_data = self.preprocessor.processed_data.tail(days_back)
        
        # Make predictions
        predictions = self.update_data_and_predict()
        if predictions is None:
            return
        
        # Create plot
        plt.figure(figsize=(14, 10))
        
        # Plot 1: Price history and prediction
        plt.subplot(2, 2, 1)
        plt.plot(recent_data.index, recent_data['Close'], label='Historical Price', color='blue')
        plt.axhline(y=predictions['current_price'], color='green', linestyle='--', label='Current Price')
        plt.axhline(y=predictions['price_prediction'], color='red', linestyle='--', label='Predicted Price')
        plt.title(f'{self.symbol} - Price Prediction')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.xticks(rotation=45)
        
        # Plot 2: Technical indicators
        plt.subplot(2, 2, 2)
        plt.plot(recent_data.index, recent_data['RSI'], label='RSI', color='purple')
        plt.axhline(y=70, color='red', linestyle='--', alpha=0.5)
        plt.axhline(y=30, color='green', linestyle='--', alpha=0.5)
        plt.title('RSI Indicator')
        plt.ylabel('RSI')
        plt.legend()
        plt.xticks(rotation=45)
        
        # Plot 3: Volume
        plt.subplot(2, 2, 3)
        plt.bar(recent_data.index, recent_data['Volume'], alpha=0.7, color='orange')
        plt.title('Trading Volume')
        plt.ylabel('Volume')
        plt.xticks(rotation=45)
        
        # Plot 4: Prediction confidence
        plt.subplot(2, 2, 4)
        models = ['CNN', 'Hybrid']
        confidences = [predictions['cnn_probability'], predictions['hybrid_probability']]
        colors = ['blue', 'green']
        
        bars = plt.bar(models, confidences, color=colors, alpha=0.7)
        plt.title('Model Confidence Levels')
        plt.ylabel('Confidence')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, conf in zip(bars, confidences):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{conf:.2%}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        return predictions

class BatchPredictor:
    """
    Class for making predictions on multiple stocks
    """
    
    def __init__(self, symbols, model_dir="models/"):
        self.symbols = symbols
        self.model_dir = model_dir
        self.predictors = {}
        
        # Initialize predictors for each symbol
        for symbol in symbols:
            try:
                self.predictors[symbol] = StockPredictor(symbol, model_dir)
            except Exception as e:
                print(f"Failed to initialize predictor for {symbol}: {e}")
    
    def predict_all(self):
        """Make predictions for all symbols"""
        results = {}
        
        for symbol in self.predictors:
            try:
                print(f"\nMaking predictions for {symbol}...")
                predictor = self.predictors[symbol]
                predictions = predictor.update_data_and_predict()
                
                if predictions:
                    signals = predictor.generate_trading_signal(predictions)
                    results[symbol] = {
                        'predictions': predictions,
                        'signals': signals
                    }
                    print(f"✓ Predictions completed for {symbol}")
                else:
                    print(f"✗ Failed to make predictions for {symbol}")
                    
            except Exception as e:
                print(f"Error predicting {symbol}: {e}")
        
        return results
    
    def generate_portfolio_report(self, results):
        """Generate portfolio-level analysis"""
        print("\n" + "="*100)
        print("PORTFOLIO PREDICTION SUMMARY")
        print("="*100)
        
        buy_recommendations = []
        sell_recommendations = []
        hold_recommendations = []
        
        for symbol, data in results.items():
            consensus = data['signals']['consensus']
            if consensus == 'BUY':
                buy_recommendations.append(symbol)
            elif consensus == 'SELL':
                sell_recommendations.append(symbol)
            else:
                hold_recommendations.append(symbol)
        
        print(f"BUY Recommendations ({len(buy_recommendations)}): {', '.join(buy_recommendations)}")
        print(f"SELL Recommendations ({len(sell_recommendations)}): {', '.join(sell_recommendations)}")
        print(f"HOLD Recommendations ({len(hold_recommendations)}): {', '.join(hold_recommendations)}")
        
        # Detailed table
        print(f"\nDETAILED ANALYSIS:")
        print(f"{'Symbol':<8} {'Current':<8} {'Predicted':<10} {'Change%':<8} {'Consensus':<10} {'Confidence':<10}")
        print("-" * 70)
        
        for symbol, data in results.items():
            pred = data['predictions']
            signals = data['signals']
            avg_conf = (pred['cnn_probability'] + pred['hybrid_probability']) / 2
            
            print(f"{symbol:<8} ${pred['current_price']:<7.2f} ${pred['price_prediction']:<9.2f} "
                  f"{pred['predicted_change_percent']:<7.1f}% {signals['consensus']:<10} {avg_conf:<9.1%}")

def main():
    """Main prediction function"""
    # Single stock prediction
    SYMBOL = "AAPL"  # Change to desired stock symbol
    
    print("Stock Predictor - Making Live Predictions")
    print("="*50)
    
    try:
        # Initialize predictor
        predictor = StockPredictor(SYMBOL)
        
        # Make predictions
        predictions = predictor.update_data_and_predict()
        
        if predictions:
            # Generate trading signals
            signals = predictor.generate_trading_signal(predictions)
            
            # Print report
            predictor.print_prediction_report(predictions, signals)
            
            # Plot predictions
            predictor.plot_predictions_with_history(days_back=30)
        
        # Batch prediction example
        print("\n" + "="*80)
        print("BATCH PREDICTION EXAMPLE")
        print("="*80)
        
        # Portfolio of stocks to analyze
        portfolio = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
        
        # Note: This will only work if models are trained for these symbols
        print(f"Note: Batch prediction requires trained models for each symbol")
        print(f"Portfolio symbols: {', '.join(portfolio)}")
        
        # Uncomment the following lines if you have trained models for multiple stocks
        # batch_predictor = BatchPredictor(portfolio)
        # batch_results = batch_predictor.predict_all()
        # batch_predictor.generate_portfolio_report(batch_results)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        print("Please ensure models are trained and saved first by running train_model.py")

if __name__ == "__main__":
    main()