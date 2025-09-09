import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class RegressionEvaluator:
    """
    Comprehensive evaluation metrics for regression models (price prediction)
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        """Calculate all regression metrics"""
        # Flatten arrays if needed
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        metrics = {}
        
        # Basic metrics
        metrics['MSE'] = mean_squared_error(y_true, y_pred)
        metrics['RMSE'] = np.sqrt(metrics['MSE'])
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)
        metrics['R2'] = r2_score(y_true, y_pred)
        
        # Percentage metrics
        metrics['MAPE'] = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        metrics['SMAPE'] = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true))) * 100
        
        # Statistical metrics
        residuals = y_true - y_pred
        metrics['Mean_Residual'] = np.mean(residuals)
        metrics['Std_Residual'] = np.std(residuals)
        
        # Direction accuracy (for stock prices)
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            metrics['Direction_Accuracy'] = np.mean(true_direction == pred_direction) * 100
        
        return metrics
    
    @staticmethod
    def plot_predictions(y_true, y_pred, title="Predictions vs Actual", sample_size=100):
        """Plot predictions against actual values"""
        # Sample data if too large
        if len(y_true) > sample_size:
            indices = np.random.choice(len(y_true), sample_size, replace=False)
            y_true_sample = y_true[indices]
            y_pred_sample = y_pred[indices]
        else:
            y_true_sample = y_true
            y_pred_sample = y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16)
        
        # Scatter plot
        axes[0, 0].scatter(y_true_sample, y_pred_sample, alpha=0.6)
        axes[0, 0].plot([y_true_sample.min(), y_true_sample.max()], 
                       [y_true_sample.min(), y_true_sample.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Predicted vs Actual')
        
        # Time series plot
        axes[0, 1].plot(y_true_sample, label='Actual', alpha=0.7)
        axes[0, 1].plot(y_pred_sample, label='Predicted', alpha=0.7)
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Values')
        axes[0, 1].set_title('Time Series Comparison')
        axes[0, 1].legend()
        
        # Residuals plot
        residuals = y_true_sample - y_pred_sample
        axes[1, 0].scatter(y_pred_sample, residuals, alpha=0.6)
        axes[1, 0].axhline(y=0, color='r', linestyle='--')
        axes[1, 0].set_xlabel('Predicted Values')
        axes[1, 0].set_ylabel('Residuals')
        axes[1, 0].set_title('Residual Plot')
        
        # Histogram of residuals
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, density=True)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Residual Distribution')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def statistical_tests(y_true, y_pred):
        """Perform statistical tests on predictions"""
        residuals = y_true.flatten() - y_pred.flatten()
        
        tests = {}
        
        # Normality test (Shapiro-Wilk)
        if len(residuals) <= 5000:  # Shapiro-Wilk has sample size limit
            stat, p_value = stats.shapiro(residuals)
            tests['Normality_Test'] = {
                'statistic': stat,
                'p_value': p_value,
                'is_normal': p_value > 0.05
            }
        
        # Mean test (t-test against zero)
        stat, p_value = stats.ttest_1samp(residuals, 0)
        tests['Mean_Zero_Test'] = {
            'statistic': stat,
            'p_value': p_value,
            'mean_is_zero': p_value > 0.05
        }
        
        return tests

class ClassificationEvaluator:
    """
    Comprehensive evaluation metrics for classification models (direction prediction)
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def calculate_metrics(y_true, y_pred, y_prob=None):
        """Calculate all classification metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['Accuracy'] = accuracy_score(y_true, y_pred)
        metrics['Precision'] = precision_score(y_true, y_pred, average='weighted')
        metrics['Recall'] = recall_score(y_true, y_pred, average='weighted')
        metrics['F1_Score'] = f1_score(y_true, y_pred, average='weighted')
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None)
        recall_per_class = recall_score(y_true, y_pred, average=None)
        f1_per_class = f1_score(y_true, y_pred, average=None)
        
        metrics['Precision_Down'] = precision_per_class[0] if len(precision_per_class) > 0 else 0
        metrics['Precision_Up'] = precision_per_class[1] if len(precision_per_class) > 1 else 0
        metrics['Recall_Down'] = recall_per_class[0] if len(recall_per_class) > 0 else 0
        metrics['Recall_Up'] = recall_per_class[1] if len(recall_per_class) > 1 else 0
        metrics['F1_Down'] = f1_per_class[0] if len(f1_per_class) > 0 else 0
        metrics['F1_Up'] = f1_per_class[1] if len(f1_per_class) > 1 else 0
        
        # Confusion matrix
        metrics['Confusion_Matrix'] = confusion_matrix(y_true, y_pred)
        
        # ROC-AUC (if probabilities provided)
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            metrics['AUC'] = auc(fpr, tpr)
            metrics['FPR'] = fpr
            metrics['TPR'] = tpr
        
        return metrics
    
    @staticmethod
    def plot_classification_metrics(y_true, y_pred, y_prob=None, title="Classification Results"):
        """Plot classification evaluation metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16)
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'], ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_ylabel('Actual')
        axes[0, 0].set_xlabel('Predicted')
        
        # Classification Report Heatmap
        report = classification_report(y_true, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).iloc[:-1, :].T
        sns.heatmap(report_df, annot=True, cmap='RdYlBu', ax=axes[0, 1])
        axes[0, 1].set_title('Classification Report')
        
        # ROC Curve (if probabilities provided)
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            axes[1, 0].plot(fpr, tpr, color='darkorange', lw=2, 
                           label=f'ROC curve (AUC = {roc_auc:.2f})')
            axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            axes[1, 0].set_xlim([0.0, 1.0])
            axes[1, 0].set_ylim([0.0, 1.05])
            axes[1, 0].set_xlabel('False Positive Rate')
            axes[1, 0].set_ylabel('True Positive Rate')
            axes[1, 0].set_title('ROC Curve')
            axes[1, 0].legend(loc="lower right")
            
            # Probability distribution
            axes[1, 1].hist(y_prob[y_true == 0], bins=20, alpha=0.5, label='Down', density=True)
            axes[1, 1].hist(y_prob[y_true == 1], bins=20, alpha=0.5, label='Up', density=True)
            axes[1, 1].set_xlabel('Predicted Probability')
            axes[1, 1].set_ylabel('Density')
            axes[1, 1].set_title('Probability Distribution')
            axes[1, 1].legend()
        else:
            # Prediction distribution if no probabilities
            unique, counts = np.unique(y_pred, return_counts=True)
            axes[1, 0].bar(['Down', 'Up'], counts, alpha=0.7)
            axes[1, 0].set_title('Prediction Distribution')
            axes[1, 0].set_ylabel('Count')
            
            # Actual vs Predicted over time
            axes[1, 1].plot(y_true[:100], label='Actual', alpha=0.7, marker='o', markersize=3)
            axes[1, 1].plot(y_pred[:100], label='Predicted', alpha=0.7, marker='s', markersize=3)
            axes[1, 1].set_xlabel('Time')
            axes[1, 1].set_ylabel('Direction (0=Down, 1=Up)')
            axes[1, 1].set_title('Predictions Over Time (First 100 samples)')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()

class TradingPerformanceEvaluator:
    """
    Evaluate trading performance based on predictions
    """
    
    def __init__(self, initial_capital=10000):
        self.initial_capital = initial_capital
    
    def simulate_trading(self, prices, predictions, signals, transaction_cost=0.001):
        """Simulate trading based on predictions"""
        portfolio_value = [self.initial_capital]
        cash = self.initial_capital
        shares = 0
        trades = []
        
        for i in range(1, len(prices)):
            current_price = prices[i]
            signal = signals[i-1] if i-1 < len(signals) else 'HOLD'
            
            # Execute trades based on signals
            if signal == 'BUY' and cash > current_price * (1 + transaction_cost):
                # Buy shares
                shares_to_buy = int(cash / (current_price * (1 + transaction_cost)))
                if shares_to_buy > 0:
                    cost = shares_to_buy * current_price * (1 + transaction_cost)
                    cash -= cost
                    shares += shares_to_buy
                    trades.append({
                        'day': i,
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares_to_buy,
                        'cost': cost
                    })
            
            elif signal == 'SELL' and shares > 0:
                # Sell all shares
                revenue = shares * current_price * (1 - transaction_cost)
                cash += revenue
                trades.append({
                    'day': i,
                    'action': 'SELL',
                    'price': current_price,
                    'shares': shares,
                    'revenue': revenue
                })
                shares = 0
            
            # Calculate portfolio value
            portfolio_value.append(cash + shares * current_price)
        
        # Final portfolio value
        final_value = cash + shares * prices[-1]
        
        return {
            'portfolio_values': portfolio_value,
            'final_value': final_value,
            'total_return': (final_value - self.initial_capital) / self.initial_capital * 100,
            'trades': trades,
            'final_cash': cash,
            'final_shares': shares
        }
    
    def calculate_trading_metrics(self, portfolio_values, prices):
        """Calculate trading performance metrics"""
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        benchmark_returns = np.diff(prices) / prices[:-1]
        
        metrics = {}
        
        # Return metrics
        metrics['Total_Return'] = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] * 100
        metrics['Benchmark_Return'] = (prices[-1] - prices[0]) / prices[0] * 100
        metrics['Excess_Return'] = metrics['Total_Return'] - metrics['Benchmark_Return']
        
        # Risk metrics
        metrics['Volatility'] = np.std(returns) * np.sqrt(252) * 100  # Annualized
        metrics['Sharpe_Ratio'] = metrics['Total_Return'] / metrics['Volatility'] if metrics['Volatility'] > 0 else 0
        
        # Drawdown
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak * 100
        metrics['Max_Drawdown'] = np.min(drawdown)
        
        # Win rate
        positive_returns = returns > 0
        metrics['Win_Rate'] = np.mean(positive_returns) * 100
        
        return metrics
    
    def plot_trading_performance(self, portfolio_values, prices, trades=None):
        """Plot trading performance"""
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        
        # Portfolio value vs benchmark
        days = range(len(portfolio_values))
        normalized_portfolio = np.array(portfolio_values) / portfolio_values[0] * 100
        normalized_benchmark = np.array(prices[:len(portfolio_values)]) / prices[0] * 100
        
        axes[0].plot(days, normalized_portfolio, label='Portfolio', linewidth=2)
        axes[0].plot(days, normalized_benchmark, label='Buy & Hold', linewidth=2)
        axes[0].set_title('Portfolio Performance vs Buy & Hold')
        axes[0].set_ylabel('Value (Normalized to 100)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Mark trades on the chart
        if trades:
            buy_days = [trade['day'] for trade in trades if trade['action'] == 'BUY']
            sell_days = [trade['day'] for trade in trades if trade['action'] == 'SELL']
            
            for day in buy_days:
                if day < len(normalized_portfolio):
                    axes[0].scatter(day, normalized_portfolio[day], color='green', marker='^', s=100, zorder=5)
            
            for day in sell_days:
                if day < len(normalized_portfolio):
                    axes[0].scatter(day, normalized_portfolio[day], color='red', marker='v', s=100, zorder=5)
        
        # Returns distribution
        returns = np.diff(portfolio_values) / portfolio_values[:-1] * 100
        axes[1].hist(returns, bins=30, alpha=0.7, density=True)
        axes[1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        axes[1].set_title('Daily Returns Distribution')
        axes[1].set_xlabel('Daily Return (%)')
        axes[1].set_ylabel('Density')
        axes[1].grid(True, alpha=0.3)
        
        # Drawdown
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (np.array(portfolio_values) - peak) / peak * 100
        axes[2].fill_between(days, drawdown, 0, alpha=0.3, color='red')
        axes[2].plot(days, drawdown, color='red', linewidth=1)
        axes[2].set_title('Portfolio Drawdown')
        axes[2].set_xlabel('Days')
        axes[2].set_ylabel('Drawdown (%)')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    """Example usage of evaluation metrics"""
    # Generate sample data for demonstration
    np.random.seed(42)
    n_samples = 1000
    
    # Sample regression data
    y_true_reg = np.random.randn(n_samples).cumsum() + 100
    y_pred_reg = y_true_reg + np.random.randn(n_samples) * 2
    
    # Sample classification data
    y_true_clf = np.random.binomial(1, 0.6, n_samples)
    y_pred_clf = np.random.binomial(1, 0.55, n_samples)
    y_prob_clf = np.random.beta(2, 2, n_samples)
    
    print("Evaluation Metrics Demonstration")
    print("="*50)
    
    # Regression evaluation
    print("\nRegression Evaluation:")
    reg_evaluator = RegressionEvaluator()
    reg_metrics = reg_evaluator.calculate_metrics(y_true_reg, y_pred_reg)
    
    for metric, value in reg_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Classification evaluation
    print("\nClassification Evaluation:")
    clf_evaluator = ClassificationEvaluator()
    clf_metrics = clf_evaluator.calculate_metrics(y_true_clf, y_pred_clf, y_prob_clf)
    
    for metric, value in clf_metrics.items():
        if metric not in ['Confusion_Matrix', 'FPR', 'TPR']:
            print(f"{metric}: {value:.4f}")
    
    # Trading performance evaluation
    print("\nTrading Performance Evaluation:")
    prices = y_true_reg
    signals = ['BUY' if p == 1 else 'SELL' for p in y_pred_clf]
    
    trading_evaluator = TradingPerformanceEvaluator()
    trading_results = trading_evaluator.simulate_trading(prices, y_pred_reg, signals)
    trading_metrics = trading_evaluator.calculate_trading_metrics(
        trading_results['portfolio_values'], prices
    )
    
    for metric, value in trading_metrics.items():
        print(f"{metric}: {value