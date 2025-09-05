import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import pickle
import joblib
import warnings
warnings.filterwarnings('ignore')

class GoldPriceXGBoostModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_trained = False
        self.model_metadata = {}
        
    def create_features(self, df):
        """
        Optimized feature engineering for gold price prediction
        """
        df = df.copy()
        
        # Basic technical indicators (shorter windows for limited data)
        df['SMA_5'] = df['Şimdi'].rolling(window=5, min_periods=1).mean()
        df['SMA_10'] = df['Şimdi'].rolling(window=10, min_periods=1).mean()
        df['SMA_20'] = df['Şimdi'].rolling(window=20, min_periods=1).mean()
        
        # Exponential moving averages
        df['EMA_5'] = df['Şimdi'].ewm(span=5).mean()
        df['EMA_10'] = df['Şimdi'].ewm(span=10).mean()
        
        # MACD (simplified)
        df['MACD'] = df['EMA_5'] - df['EMA_10']
        
        # RSI (shorter period)
        delta = df['Şimdi'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=7, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=7, min_periods=1).mean()
        rs = gain / (loss + 1e-10)  # Avoid division by zero
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands (shorter period)
        df['BB_middle'] = df['Şimdi'].rolling(window=10, min_periods=1).mean()
        bb_std = df['Şimdi'].rolling(window=10, min_periods=1).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
        df['BB_width'] = df['BB_upper'] - df['BB_lower']
        df['BB_position'] = (df['Şimdi'] - df['BB_lower']) / (df['BB_width'] + 1e-10)
        
        # Price momentum features
        df['momentum_1'] = df['Şimdi'].pct_change(1)
        df['momentum_3'] = df['Şimdi'].pct_change(3)
        df['momentum_5'] = df['Şimdi'].pct_change(5)
        
        # Volatility features
        df['volatility_5'] = df['Şimdi'].rolling(window=5, min_periods=1).std()
        df['volatility_10'] = df['Şimdi'].rolling(window=10, min_periods=1).std()
        
        # Price position features
        df['price_vs_sma5'] = df['Şimdi'] / (df['SMA_5'] + 1e-10) - 1
        df['price_vs_sma10'] = df['Şimdi'] / (df['SMA_10'] + 1e-10) - 1
        
        # High-Low spread if available
        if 'Yüksek' in df.columns and 'Düşük' in df.columns:
            df['hl_spread'] = (df['Yüksek'] - df['Düşük']) / (df['Şimdi'] + 1e-10)
            df['close_vs_high'] = df['Şimdi'] / (df['Yüksek'] + 1e-10)
            df['close_vs_low'] = df['Şimdi'] / (df['Düşük'] + 1e-10)
        
        # Time-based features
        df['day_of_week'] = df.index.dayofweek
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        
        # Limited lag features (to avoid too much data loss)
        for lag in [1, 2, 3, 5]:
            df[f'price_lag_{lag}'] = df['Şimdi'].shift(lag)
        
        # Fill any remaining NaN with forward fill
        df = df.ffill().bfill()
        
        print(f"📊 After filling NaN: {df.shape}")
        print("NaN counts by column:")
        nan_counts = df.isnull().sum()
        for col, count in nan_counts.items():
            if count > 0:
                print(f"   {col}: {count} NaN values")
            
        return df
    
    def prepare_data(self, df, target_col='Şimdi', forecast_days=1):
        """
        Prepare data for XGBoost training
        """
        print(f"📊 Initial data shape: {df.shape}")
        
        # Create features
        df_features = self.create_features(df)
        print(f"📊 After feature engineering: {df_features.shape}")
        
        # Create target (next day price change percentage)
        # This is more stable for ML models than absolute prices
        df_features['target'] = df_features[target_col].pct_change().shift(-forecast_days) * 100
        
        print(f"📊 Target created (price change %): {df_features['target'].notna().sum()} valid targets")
        print(f"📊 Target range: {df_features['target'].min():.2f}% to {df_features['target'].max():.2f}%")
        
        # Select feature columns (exclude target and original price columns)
        exclude_cols = ['target', 'Şimdi', 'Açılış', 'Yüksek', 'Düşük', 'Fark %', 'Hac.']
        feature_cols = [col for col in df_features.columns if col not in exclude_cols]
        
        # Check NaN in features before cleaning
        print("NaN counts in features:")
        feature_nan_counts = df_features[feature_cols + ['target']].isnull().sum()
        for col, count in feature_nan_counts.items():
            if count > 0:
                print(f"   {col}: {count} NaN values")
        
        # Remove rows with NaN values
        df_clean = df_features.dropna()
        print(f"📊 After cleaning NaN values: {df_clean.shape}")
        
        if len(df_clean) < 20:
            raise ValueError(f"Insufficient data for training. Need at least 20 samples, got {len(df_clean)}. "
                           f"Please provide more historical data.")
        
        X = df_clean[feature_cols]
        y = df_clean['target']
        
        self.feature_names = feature_cols
        print(f"✅ Final training data: {len(X)} samples, {len(feature_cols)} features")
        
        return X, y, df_clean
    
    def train_model(self, X, y, test_size=0.2):
        """
        Train XGBoost model with time series split
        """
        print("🚀 TRAINING XGBOOST MODEL")
        print("-" * 40)
        
        # Check minimum data requirements
        min_samples = 20
        if len(X) < min_samples:
            raise ValueError(f"Need at least {min_samples} samples for training, got {len(X)}")
        
        # Adjust test_size if data is limited
        if len(X) < 500:
            test_size = 0.1  # Use smaller test set for limited data
            print(f"⚠️  Limited data detected. Using test_size={test_size}")
        
        # Time series split for validation
        tscv = TimeSeriesSplit(n_splits=min(5, len(X)//50))  # Adjust splits based on data size
        
        # Split data (ensure we have enough for both train and test)
        test_samples = max(int(len(X) * test_size), 10)  # At least 10 test samples
        train_samples = len(X) - test_samples
        
        X_train = X.iloc[:train_samples]
        X_test = X.iloc[train_samples:]
        y_train = y.iloc[:train_samples]
        y_test = y.iloc[train_samples:]
        
        print(f"📊 Training samples: {len(X_train)}")
        print(f"📊 Testing samples: {len(X_test)}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # XGBoost parameters (more conservative to prevent overfitting)
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 4,  # Reduced depth
            'learning_rate': 0.05,  # Lower learning rate
            'n_estimators': 500,  # Fewer estimators
            'subsample': 0.7,  # More regularization
            'colsample_bytree': 0.7,
            'reg_alpha': 0.1,  # L1 regularization
            'reg_lambda': 0.1,  # L2 regularization
            'random_state': 42,
            'early_stopping_rounds': 30,
            'eval_metric': 'rmse'
        }
        
        # Train model
        self.model = xgb.XGBRegressor(**params)
        
        # Fit with early stopping
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=False
        )
        
        # Predictions
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Evaluation metrics
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        print(f"📊 TRAINING METRICS:")
        print(f"   MAE: {train_mae:.2f}")
        print(f"   RMSE: {train_rmse:.2f}")
        print(f"   R²: {train_r2:.4f}")
        print()
        print(f"📊 TESTING METRICS:")
        print(f"   MAE: {test_mae:.2f}")
        print(f"   RMSE: {test_rmse:.2f}")
        print(f"   R²: {test_r2:.4f}")
        
        # Mark as trained and save metadata
        self.is_trained = True
        self.model_metadata = {
            'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'features_count': len(self.feature_names),
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2
        }
        
        # Model eğitimi başarı durumu
        print(f"\n✅ MODEL EĞİTİMİ TAMAMLANDI!")
        print(f"📊 Toplam {len(X)} örnek ile eğitildi")
        print(f"🎯 Test doğruluğu: R² = {test_r2:.4f}")
        
        if test_r2 > 0.1:
            print("🟢 Model performansı: MÜKEMMEL")
        elif test_r2 > 0:
            print("🟡 Model performansı: İYİ") 
        else:
            print("🟠 Model performansı: İyileştirme gerekli")
        
        return {
            'train_metrics': {'mae': train_mae, 'rmse': train_rmse, 'r2': train_r2},
            'test_metrics': {'mae': test_mae, 'rmse': test_rmse, 'r2': test_r2},
            'predictions': {'train': y_pred_train, 'test': y_pred_test},
            'actual': {'train': y_train, 'test': y_test}
        }
    
    def get_feature_importance(self, top_n=15):
        """
        Get and visualize feature importance
        """
        if self.model is None:
            print("❌ Model not trained yet!")
            return None
            
        importance = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(top_n)
        
        sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance - XGBoost Model', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()  # Close instead of show for integration
        
        return feature_importance
    
    def predict_future(self, df, days=30):
        """
        Predict future price changes and convert to prices
        """
        if self.model is None:
            print("❌ Model not trained yet!")
            return None
            
        print(f"🔮 GENERATING {days}-DAY FORECAST")
        print("-" * 40)
        
        # Prepare the last available data
        df_features = self.create_features(df)
        feature_cols = self.feature_names
        
        predictions = []
        current_price = df['Şimdi'].iloc[-1]
        current_data = df_features.iloc[-1:][feature_cols].copy()
        
        for day in range(days):
            # Scale current data
            current_scaled = self.scaler.transform(current_data)
            
            # Predict next day's price change percentage
            price_change_pct = self.model.predict(current_scaled)[0]
            
            # Convert percentage change to actual price
            next_price = current_price * (1 + price_change_pct / 100)
            predictions.append(next_price)
            
            # Update current price for next iteration
            current_price = next_price
            
            # Update lag features (simplified)
            if 'price_lag_1' in current_data.columns:
                current_data.iloc[0, current_data.columns.get_loc('price_lag_1')] = next_price
            
        # Create forecast dates
        last_date = df.index[-1]
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                     periods=days, freq='D')
        
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'predicted_price': predictions
        })
        
        return forecast_df
    
    def save_model(self, filepath='gold_xgboost_model.pkl'):
        """
        Save the trained model and all necessary components
        """
        if not self.is_trained:
            print("❌ Model not trained yet! Cannot save.")
            return False
            
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'metadata': self.model_metadata,
            'is_trained': self.is_trained
        }
        
        try:
            joblib.dump(model_data, filepath)
            print(f"✅ Model saved successfully to '{filepath}'")
            return True
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return False
    
    def load_model(self, filepath='gold_xgboost_model.pkl'):
        """
        Load a pre-trained model
        """
        try:
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.model_metadata = model_data.get('metadata', {})
            self.is_trained = model_data.get('is_trained', True)
            
            print(f"✅ Model loaded successfully from '{filepath}'")
            print(f"📊 Features: {len(self.feature_names)}")
            if self.model_metadata:
                print(f"📊 Training date: {self.model_metadata.get('training_date', 'Unknown')}")
                print(f"📊 Data range: {self.model_metadata.get('data_range', 'Unknown')}")
            return True
            
        except FileNotFoundError:
            print(f"❌ Model file '{filepath}' not found!")
            return False
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def predict_with_saved_model(self, df, days=30):
        """
        Make predictions using a loaded model
        """
        if not self.is_trained:
            print("❌ No trained model available!")
            return None
            
        return self.predict_future(df, days)
    
    def plot_predictions(self, results, df):
        """
        Plot actual vs predicted prices
        """
        plt.figure(figsize=(15, 10))
        
        # Plot historical prices
        plt.subplot(2, 1, 1)
        plt.plot(df.index[-200:], df['Şimdi'].iloc[-200:], 
                label='Actual Prices', color='blue', alpha=0.7)
        plt.title('Gold Price - Actual vs Predicted (Last 200 Days)', fontweight='bold')
        plt.ylabel('Price (TRY)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot prediction accuracy
        plt.subplot(2, 1, 2)
        test_actual = results['actual']['test']
        test_pred = results['predictions']['test']
        
        plt.scatter(test_actual, test_pred, alpha=0.6, color='red')
        plt.plot([test_actual.min(), test_actual.max()], 
                [test_actual.min(), test_actual.max()], 'k--', lw=2)
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title('Prediction Accuracy - Actual vs Predicted')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('xgboost_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()  # Close instead of show for integration


def run_xgboost_analysis(csv_file):
    """
    Main function to run XGBoost analysis
    """
    try:
        # Load and prepare data
        df = pd.read_csv(csv_file, encoding='utf-8-sig')
        df.columns = [col.strip() for col in df.columns]
        
        # Parse dates and convert numbers
        df['Tarih'] = pd.to_datetime(df['Tarih'], format='%d.%m.%Y')
        
        numeric_columns = ['Şimdi', 'Açılış', 'Yüksek', 'Düşük']
        for col in numeric_columns:
            if col in df.columns:
                print(f"Converting {col}: {df[col].iloc[0]} -> ", end="")
                df[col] = (df[col].astype(str)
                          .str.replace('.', '', regex=False)
                          .str.replace(',', '.', regex=False)
                          .astype(float))
                print(f"{df[col].iloc[0]}")
        
        print(f"📊 After number conversion: NaN count = {df.isnull().sum().sum()}")
        
        # Remove empty volume column early
        if 'Hac.' in df.columns:
            df.drop(columns=['Hac.'], inplace=True)
            print("📊 Removed empty 'Hac.' column")
        
        df.set_index('Tarih', inplace=True)
        df.sort_index(inplace=True)  # This sorts chronologically (oldest first)
        
        print(f"📊 Data after sorting: {df.index[0].date()} to {df.index[-1].date()}")
        
        print("🏆 XGBOOST GOLD PRICE PREDICTION")
        print("=" * 50)
        print(f"📊 Data Range: {df.index[0].date()} to {df.index[-1].date()}")
        print(f"📈 Total Records: {len(df):,}")
        
        # Check if we have enough data
        if len(df) < 50:
            print("⚠️  WARNING: Very limited data available!")
            print(f"   Current: {len(df)} records")
            print(f"   Recommended: At least 200+ records for robust ML training")
            print("   Proceeding with simplified model...")
        
        print("=" * 50)
        
        # Initialize model
        model = GoldPriceXGBoostModel()
        
        # Prepare data
        try:
            X, y, df_clean = model.prepare_data(df)
            print(f"✅ Features created: {len(model.feature_names)}")
            print(f"✅ Training samples: {len(X)}")
        except ValueError as ve:
            print(f"❌ Data preparation failed: {ve}")
            print("💡 Suggestions:")
            print("   - Provide more historical data (at least 6 months)")
            print("   - Check data quality and completeness")
            print("   - Use SARIMA model instead for limited data")
            return None, None, None
        
        # Train model
        try:
            results = model.train_model(X, y)
        except ValueError as ve:
            print(f"❌ Model training failed: {ve}")
            return None, None, None
        
        # Feature importance
        print(f"\n📊 FEATURE IMPORTANCE ANALYSIS")
        print("-" * 40)
        try:
            importance_df = model.get_feature_importance()
            print("Top 10 Most Important Features:")
            for i, row in importance_df.head(10).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
        except Exception as e:
            print(f"⚠️  Feature importance analysis failed: {e}")
        
        # Future predictions
        try:
            forecast = model.predict_future(df, days=min(30, len(df)//3))  # Limit forecast based on data
            print(f"\n🔮 FORECAST:")
            print("-" * 40)
            for i in range(0, min(len(forecast), 21), 7):  # Show up to 3 weeks
                row = forecast.iloc[i]
                print(f"📅 {row['date'].date()}: {row['predicted_price']:,.2f} TRY")
        except Exception as e:
            print(f"⚠️  Forecasting failed: {e}")
            forecast = None
        
        # Plot results
        try:
            model.plot_predictions(results, df)
            print(f"\n✅ Analysis complete! Check generated charts:")
            print(f"   📊 feature_importance.png")
            print(f"   📈 xgboost_predictions.png")
        except Exception as e:
            print(f"⚠️  Plotting failed: {e}")
        
        # Save the trained model
        print(f"\n💾 SAVING TRAINED MODEL")
        print("-" * 40)
        model.model_metadata['data_range'] = f"{df.index[0].date()} to {df.index[-1].date()}"
        if model.save_model():
            print("🎯 Model ready for use in main analysis!")
        
        return model, results, forecast
        
    except FileNotFoundError:
        print(f"❌ ERROR: File '{csv_file}' not found.")
        return None, None, None
    except Exception as e:
        print(f"❌ UNEXPECTED ERROR: {e}")
        print("🔧 Try using SARIMA model instead for limited data")
        return None, None, None


if __name__ == "__main__":
    csv_file = 'GAU_TRY Geçmiş Verileri.csv'
    model, results, forecast = run_xgboost_analysis(csv_file)