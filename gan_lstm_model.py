import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization, Input, 
    LeakyReLU, Reshape, TimeDistributed, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy, MeanSquaredError
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle

class StockGAN:
    """
    Generative Adversarial Network with LSTM for stock sequence generation
    """
    
    def __init__(self, sequence_length, n_features, latent_dim=100):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.latent_dim = latent_dim
        
        # Build models
        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()
        self.gan = self.build_gan()
        
    def build_generator(self):
        """Build LSTM-based generator for sequence generation"""
        model = Sequential([
            # Input layer
            Dense(256, input_shape=(self.latent_dim,)),
            LeakyReLU(alpha=0.2),
            BatchNormalization(),
            Dropout(0.3),
            
            # Reshape for LSTM
            Dense(self.sequence_length * 128),
            LeakyReLU(alpha=0.2),
            BatchNormalization(),
            Dropout(0.3),
            Reshape((self.sequence_length, 128)),
            
            # LSTM layers
            LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            # Output layer
            TimeDistributed(Dense(self.n_features, activation='tanh'))
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='mse'
        )
        
        return model
    
    def build_discriminator(self):
        """Build LSTM-based discriminator for sequence classification"""
        model = Sequential([
            # LSTM layers
            LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3,
                 input_shape=(self.sequence_length, self.n_features)),
            BatchNormalization(),
            
            LSTM(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            # Dense layers
            Dense(128),
            LeakyReLU(alpha=0.2),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64),
            LeakyReLU(alpha=0.2),
            BatchNormalization(),
            Dropout(0.3),
            
            # Output layer
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss=BinaryCrossentropy(),
            metrics=['accuracy']
        )
        
        return model
    
    def build_gan(self):
        """Build the combined GAN model"""
        # Make discriminator non-trainable when training generator
        self.discriminator.trainable = False
        
        # GAN input
        gan_input = Input(shape=(self.latent_dim,))
        
        # Generate sequence
        generated_sequence = self.generator(gan_input)
        
        # Discriminator output
        gan_output = self.discriminator(generated_sequence)
        
        # Combined model
        gan = Model(gan_input, gan_output)
        gan.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss=BinaryCrossentropy()
        )
        
        return gan
    
    def train(self, X_train, epochs=1000, batch_size=32, save_interval=100):
        """Train the GAN model"""
        # Normalize training data to [-1, 1] for tanh activation
        X_train = 2 * X_train - 1
        
        # Training history
        history = {
            'discriminator_loss': [],
            'generator_loss': [],
            'discriminator_accuracy': []
        }
        
        for epoch in range(epochs):
            # Train discriminator
            # Select random batch of real sequences
            idx = np.random.randint(0, X_train.shape[0], batch_size)
            real_sequences = X_train[idx]
            
            # Generate fake sequences
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            fake_sequences = self.generator.predict(noise, verbose=0)
            
            # Labels
            real_labels = np.ones((batch_size, 1))
            fake_labels = np.zeros((batch_size, 1))
            
            # Train discriminator
            self.discriminator.trainable = True
            d_loss_real = self.discriminator.train_on_batch(real_sequences, real_labels)
            d_loss_fake = self.discriminator.train_on_batch(fake_sequences, fake_labels)
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
            
            # Train generator
            self.discriminator.trainable = False
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            valid_labels = np.ones((batch_size, 1))
            g_loss = self.gan.train_on_batch(noise, valid_labels)
            
            # Store losses
            history['discriminator_loss'].append(d_loss[0])
            history['generator_loss'].append(g_loss)
            history['discriminator_accuracy'].append(d_loss[1])
            
            # Print progress
            if epoch % save_interval == 0:
                print(f"Epoch {epoch}: D_loss: {d_loss[0]:.4f}, "
                      f"D_acc: {d_loss[1]:.4f}, G_loss: {g_loss:.4f}")
        
        return history
    
    def generate_sequences(self, n_sequences=1):
        """Generate new stock sequences"""
        noise = np.random.normal(0, 1, (n_sequences, self.latent_dim))
        generated = self.generator.predict(noise, verbose=0)
        
        # Convert from [-1, 1] back to [0, 1]
        generated = (generated + 1) / 2
        
        return generated
    
    def save_models(self, filepath_prefix):
        """Save the trained models"""
        self.generator.save(f"{filepath_prefix}_generator.h5")
        self.discriminator.save(f"{filepath_prefix}_discriminator.h5")
        print(f"Models saved with prefix: {filepath_prefix}")
    
    def load_models(self, filepath_prefix):
        """Load pre-trained models"""
        try:
            self.generator = tf.keras.models.load_model(f"{filepath_prefix}_generator.h5")
            self.discriminator = tf.keras.models.load_model(f"{filepath_prefix}_discriminator.h5")
            self.gan = self.build_gan()
            print(f"Models loaded from prefix: {filepath_prefix}")
        except Exception as e:
            print(f"Error loading models: {e}")

class LSTMPredictor:
    """
    LSTM model for stock price prediction (regression task)
    """
    
    def __init__(self, sequence_length, n_features):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = self.build_model()
        
    def build_model(self):
        """Build LSTM model for price prediction"""
        model = Sequential([
            # First LSTM layer
            LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3,
                 input_shape=(self.sequence_length, self.n_features)),
            BatchNormalization(),
            
            # Second LSTM layer
            LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            # Third LSTM layer
            LSTM(32, return_sequences=False, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            # Dense layers
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            # Output layer
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss=MeanSquaredError(),
            metrics=['mae']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the LSTM model"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=15, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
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
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X_test, y_test, price_scaler):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        # Inverse transform to original scale
        y_test_orig = price_scaler.inverse_transform(y_test.reshape(-1, 1))
        predictions_orig = price_scaler.inverse_transform(predictions)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test_orig, predictions_orig))
        mae = mean_absolute_error(y_test_orig, predictions_orig)
        mape = np.mean(np.abs((y_test_orig - predictions_orig) / y_test_orig)) * 100
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'predictions': predictions_orig,
            'actual': y_test_orig
        }
    
    def save_model(self, filepath):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load pre-trained model"""
        try:
            self.model = tf.keras.models.load_model(filepath)
            print(f"Model loaded from: {filepath}")
        except Exception as e:
            print(f"Error loading model: {e}")

if __name__ == "__main__":
    # Example usage
    sequence_length = 60
    n_features = 22
    
    # Initialize models
    gan = StockGAN(sequence_length, n_features)
    lstm_predictor = LSTMPredictor(sequence_length, n_features)
    
    print("Models initialized successfully!")
    print(f"GAN Generator: {gan.generator.count_params()} parameters")
    print(f"GAN Discriminator: {gan.discriminator.count_params()} parameters")
    print(f"LSTM Predictor: {lstm_predictor.model.count_params()} parameters")
