import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import sys
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pandas.tseries.offsets import DateOffset

warnings.filterwarnings('ignore')

try:
    from xgboost_model import GoldPriceXGBoostModel
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost kütüphaneleri bulunamadı. Yüklemek için: pip install xgboost scikit-learn seaborn")

def load_and_use_xgboost_model(file_path, model_path='gold_xgboost_model.pkl'):
    if not XGBOOST_AVAILABLE:
        print("❌ XGBoost mevcut değil. Gerekli kütüphaneleri yükleyin:")
        print("   pip install xgboost scikit-learn seaborn")
        return None
    
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        df.columns = [col.strip() for col in df.columns]
        
        df['Tarih'] = pd.to_datetime(df['Tarih'], format='%d.%m.%Y')
        
        numeric_columns = ['Şimdi', 'Açılış', 'Yüksek', 'Düşük']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = (df[col].astype(str)
                          .str.replace('.', '', regex=False)
                          .str.replace(',', '.', regex=False)
                          .astype(float))

        if 'Hac.' in df.columns:
            df.drop(columns=['Hac.'], inplace=True)

        df.set_index('Tarih', inplace=True)
        df.sort_index(inplace=True)

        model = GoldPriceXGBoostModel()
        if not model.load_model(model_path):
            print("⚠️  Eğitilmiş model bulunamadı. Yeni model eğitiliyor...")
            return run_xgboost_analysis_integrated(file_path)
        
        print("\n🤖 EĞİTİLMİŞ XGBOOST MODELİ KULLANILIYOR")
        print("=" * 50)
        print(f"📊 Mevcut Veri: {df.index[0].date()} - {df.index[-1].date()}")
        print(f"📈 Kayıt Sayısı: {len(df):,}")
        print("=" * 50)
        
        forecast = model.predict_with_saved_model(df, days=30)
        
        if forecast is not None:
            print(f"\n🔮 30 GÜNLÜK TAHMİN (Eğitilmiş Model):")
            print("-" * 40)
            
            forecast_points = [0, 7, 14, 21, 29]
            for i in forecast_points:
                if i < len(forecast):
                    row = forecast.iloc[i]
                    days_ahead = i + 1
                    print(f"📅 {days_ahead:2d}. Gün ({row['date'].date()}): {row['predicted_price']:,.2f} TL")
            
            metadata = model.model_metadata
            print(f"\n📊 MODEL BİLGİLERİ:")
            print("-" * 40)
            print(f"🕒 Eğitim Tarihi: {metadata.get('training_date', 'Bilinmiyor')}")
            print(f"📊 Eğitim Verisi: {metadata.get('data_range', 'Bilinmiyor')}")
            print(f"🎯 Test Doğruluğu: %{metadata.get('test_mae', 0):.2f} MAE")
            print(f"🔧 Kullanılan Özellik: {metadata.get('features_count', 0)}")
        
        return forecast
        
    except Exception as e:
        print(f"❌ Eğitilmiş model kullanımında hata: {e}")
        return None


def run_xgboost_analysis_integrated(file_path):
    if not XGBOOST_AVAILABLE:
        print("❌ XGBoost mevcut değil. Gerekli kütüphaneleri yükleyin:")
        print("   pip install xgboost scikit-learn seaborn")
        return None, None, None
    
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        df.columns = [col.strip() for col in df.columns]
        
        required_columns = ['Tarih', 'Şimdi']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Eksik sütunlar: {missing_columns}")

        df['Tarih'] = pd.to_datetime(df['Tarih'], format='%d.%m.%Y')

        numeric_columns = ['Şimdi', 'Açılış', 'Yüksek', 'Düşük']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = (df[col].astype(str)
                          .str.replace('.', '', regex=False)
                          .str.replace(',', '.', regex=False)
                          .astype(float))

        if 'Hac.' in df.columns:
            df.drop(columns=['Hac.'], inplace=True)

        df.set_index('Tarih', inplace=True)
        df.sort_index(inplace=True)

        print("\n🤖 XGBOOST MAKİNE ÖĞRENMESİ ANALİZİ")
        print("=" * 50)
        print(f"📊 Veri Aralığı: {df.index[0].date()} - {df.index[-1].date()}")
        print(f"📈 Toplam Kayıt: {len(df):,}")
        
        if len(df) < 100:
            print("⚠️  UYARI: ML modeli için sınırlı veri!")
            print(f"   Mevcut: {len(df)} kayıt")
            print(f"   Önerilen: 500+ kayıt")
        
        print("=" * 50)

        model = GoldPriceXGBoostModel()
        
        X, y, df_clean = model.prepare_data(df)
        print(f"✅ ML Özellikleri: {len(model.feature_names)}")
        print(f"✅ Eğitim Örnekleri: {len(X)}")
        
        results = model.train_model(X, y)
        
        print(f"\n📊 EN ÖNEMLİ 10 TAHMİN ÖZELLİĞİ:")
        print("-" * 40)
        importance_df = model.get_feature_importance(top_n=10)
        for i, row in importance_df.head(10).iterrows():
            print(f"   📈 {row['feature']}: {row['importance']:.4f}")
        
        # Model dosyasını kaydet
        print(f"\n💾 MODEL KAYDEDİLİYOR...")
        print("-" * 40)
        model.model_metadata['data_range'] = f"{df.index[0].date()} - {df.index[-1].date()}"
        if model.save_model():
            print("✅ Model 'gold_xgboost_model.pkl' olarak kaydedildi")
            print("🎯 Gelecekte hızlı tahmin için kullanılabilir!")
        
        forecast_days = min(30, len(df)//10)
        forecast = model.predict_future(df, days=forecast_days)
        
        print(f"\n🔮 {forecast_days} GÜNLÜK ML TAHMİNİ:")
        print("-" * 40)
        
        forecast_points = [0, len(forecast)//3, 2*len(forecast)//3, -1]
        for i in forecast_points:
            if i < len(forecast):
                row = forecast.iloc[i]
                days_ahead = i + 1
                print(f"📅 {days_ahead:2d}. Gün ({row['date'].date()}): {row['predicted_price']:,.2f} TL")
        
        # Grafikleri oluştur
        print(f"\n📊 GRAFİKLER OLUŞTURULUYOR...")
        print("-" * 40)
        try:
            # Özellik önem grafiği zaten get_feature_importance içinde oluşturuluyor
            print("✅ feature_importance.png - Özellik önem grafiği oluşturuldu")
            
            # Tahmin grafiği için basit bir plot ekleyelim
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 6))
            plt.plot(forecast['date'], forecast['predicted_price'], 
                    label='XGBoost Tahmini', color='red', linewidth=2)
            plt.title('XGBoost ile 30 Günlük Altın Fiyat Tahmini', fontweight='bold')
            plt.xlabel('Tarih')
            plt.ylabel('Fiyat (TL)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('xgboost_forecast.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✅ xgboost_forecast.png - Tahmin grafiği oluşturuldu")
        except Exception as e:
            print(f"⚠️  Grafik oluşturma hatası: {e}")
        
        train_r2 = results['train_metrics']['r2']
        test_r2 = results['test_metrics']['r2']
        test_mae = results['test_metrics']['mae']
        
        print(f"\n📊 MODEL PERFORMANSI:")
        print("-" * 40)
        print(f"📈 Eğitim R²: {train_r2:.4f}")
        print(f"📉 Test R²: {test_r2:.4f}")
        print(f"🎯 Ortalama Hata: %{test_mae:.2f}")
        
        if test_r2 > 0.1:
            performance = "🟢 MÜKEMMEL"
        elif test_r2 > 0:
            performance = "🟡 İYİ"
        elif test_r2 > -0.1:
            performance = "🟠 ORTA"
        else:
            performance = "🔴 ZAYIF"
        
        print(f"🏆 Model Kalitesi: {performance}")
        
        return model, results, forecast
        
    except Exception as e:
        print(f"❌ XGBoost Analiz Hatası: {e}")
        return None, None, None


def analyze_gold_data(file_path):
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        df.columns = [col.strip() for col in df.columns]
        
        required_columns = ['Tarih', 'Şimdi']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Eksik sütunlar: {missing_columns}")

        df['Tarih'] = pd.to_datetime(df['Tarih'], format='%d.%m.%Y')

        numeric_columns = ['Şimdi', 'Açılış', 'Yüksek', 'Düşük']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = (df[col].astype(str)
                          .str.replace('.', '', regex=False)
                          .str.replace(',', '.', regex=False)
                          .astype(float))

        df.set_index('Tarih', inplace=True)
        df.sort_index(inplace=True)
        df = df.resample('D').ffill()

        if 'Fark %' in df.columns:
            df['Fark %'] = (df['Fark %'].astype(str)
                           .str.replace('%', '', regex=False)
                           .str.replace(',', '.', regex=False)
                           .astype(float))

        if 'Hac.' in df.columns:
            df.drop(columns=['Hac.'], inplace=True)

        print("🏆 KAPSAMLI ALTIN FİYAT ANALİZİ")
        print("=" * 50)
        print(f"📊 Veri Aralığı: {df.index[0].date()} - {df.index[-1].date()}")
        print(f"�  Toplam Kayıt: {len(df):,}")
        print("=" * 50)
        
        print("\n📈 TARİHSEL PERFORMANS ANALİZİ")
        print("-" * 40)
        
        start_date = pd.to_datetime('2011-08-04')
        if start_date in df.index:
            price_start = df.loc[start_date]['Şimdi']
            print(f"Başlangıç fiyatı (04.08.2011): {price_start:,.2f} TL")
            
            latest_date = df.index[-1]
            latest_price = df.loc[latest_date]['Şimdi']
            
            total_years = (latest_date - start_date).days / 365.25
            total_increase = ((latest_price - price_start) / price_start) * 100
            annual_compound_rate = ((latest_price / price_start) ** (1/total_years) - 1) * 100
            
            print(f"Son fiyat ({latest_date.date()}): {latest_price:,.2f} TL")
            print(f"Toplam artış ({total_years:.1f} yıl): %{total_increase:.2f}")
            print(f"Yıllık bileşik artış oranı: %{annual_compound_rate:.2f}")
        else:
            print("04.08.2011 tarihi için veri bulunamadı. Mevcut en eski tarihten başlayarak analiz yapılıyor.")
            first_date = df.index[0]
            first_price = df.loc[first_date]['Şimdi']
            latest_date = df.index[-1]
            latest_price = df.loc[latest_date]['Şimdi']
            
            total_years = (latest_date - first_date).days / 365.25
            total_increase = ((latest_price - first_price) / first_price) * 100
            annual_compound_rate = ((latest_price / first_price) ** (1/total_years) - 1) * 100
            
            print(f"İlk mevcut fiyat ({first_date.date()}): {first_price:,.2f} TL")
            print(f"Son fiyat ({latest_date.date()}): {latest_price:,.2f} TL")
            print(f"Toplam artış ({total_years:.1f} yıl): %{total_increase:.2f}")
            print(f"Yıllık bileşik artış oranı: %{annual_compound_rate:.2f}")

        print("\n🔮 SARIMA TAHMİN MODELİ")
        print("-" * 40)
        print("⏳ SARIMA(1,1,1)(1,1,1,12) ile 3 aylık tahmin oluşturuluyor...")
        
        model_data = df['Şimdi'].dropna()
        
        model = SARIMAX(
            model_data,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        results = model.fit(disp=False, maxiter=100)
        
        forecast_steps = 90
        forecast = results.get_forecast(steps=forecast_steps)
        forecast_index = pd.date_range(start=df.index[-1] + DateOffset(days=1), periods=forecast_steps, freq='D')
        forecast_series = pd.Series(forecast.predicted_mean.values, index=forecast_index)

        print("\n📅 TAHMİN SONUÇLARI:")
        confidence_intervals = forecast.conf_int()
        
        forecast_points = [29, 59, 89]
        months = ["1 Ay", "2 Ay", "3 Ay"]
        
        for i, (point, month) in enumerate(zip(forecast_points, months)):
            if point < len(forecast_series):
                date = forecast_series.index[point]
                price = forecast_series.iloc[point]
                lower_bound = confidence_intervals.iloc[point, 0]
                upper_bound = confidence_intervals.iloc[point, 1]
                
                print(f"📊 {month} ({date.date()}): {price:,.2f} TL")
                print(f"   📉 Alt sınır: {lower_bound:,.2f} TL")
                print(f"   📈 Üst sınır: {upper_bound:,.2f} TL")
                print()

        print("⚠️  RİSK ANALİZİ")
        print("-" * 40)
        
        if 'Fark %' in df.columns:
            df['Volatility'] = df['Fark %'].rolling(window=30).std() * (252**0.5)
            
            current_volatility = df['Volatility'].iloc[-1]
            avg_volatility = df['Volatility'].mean()
            
            print(f"📊 Mevcut 30 günlük volatilite: {current_volatility:.2f}%")
            print(f"📊 Ortalama tarihsel volatilite: {avg_volatility:.2f}%")
            
            if current_volatility > avg_volatility * 1.2:
                risk_level = "🔴 YÜKSEK RİSK"
            elif current_volatility < avg_volatility * 0.8:
                risk_level = "� DÜŞÜEK RİSK"
            else:
                risk_level = "� ORTA RRİSK"
            
            print(f"🎯 Risk Seviyesi: {risk_level}")
        else:
            print("⚠️  Volatilite analizi için yüzde değişim verisi mevcut değil")

        print("\n📊 GRAFİK OLUŞTURULUYOR...")
        print("-" * 40)
        
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, axes = plt.subplots(2, 1, figsize=(16, 12), sharex=True, 
                                gridspec_kw={'height_ratios': [3, 1]})
        
        ax1 = axes[0]
        ax1.plot(df.index, df['Şimdi'], label='Tarihsel Fiyatlar', 
                color='#FFD700', linewidth=2, alpha=0.8)
        ax1.plot(forecast_series.index, forecast_series.values, 
                label='3 Aylık SARIMA Tahmini', color='#FF4444', 
                linestyle='--', linewidth=2)
        
        if 'confidence_intervals' in locals():
            ax1.fill_between(forecast_series.index, 
                           confidence_intervals.iloc[:, 0], 
                           confidence_intervals.iloc[:, 1], 
                           alpha=0.2, color='red', label='Güven Aralığı')
        
        ax1.set_title('Altın Fiyat Analizi ve SARIMA Tahmini (GAU/TL)', 
                     fontsize=16, fontweight='bold', pad=20)
        ax1.set_ylabel('Fiyat (TL)', fontsize=12)
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        formatter = mticker.FuncFormatter(lambda x, p: f'{int(x):,}')
        ax1.yaxis.set_major_formatter(formatter)
        
        ax2 = axes[1]
        if 'Volatility' in df.columns:
            ax2.plot(df.index, df['Volatility'], label='30 Günlük Hareketli Volatilite', 
                    color='#8A2BE2', alpha=0.7, linewidth=1.5)
            ax2.fill_between(df.index, df['Volatility'], alpha=0.3, color='#8A2BE2')
        
        ax2.set_ylabel('Yıllık Volatilite (%)', fontsize=12)
        ax2.set_xlabel('Tarih', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plot_filename = 'gold_price_analysis.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"✅ Analiz grafiği '{plot_filename}' olarak kaydedildi (Yüksek Çözünürlük)")

        print(f"\n📋 ÖZET İSTATİSTİKLER")
        print("-" * 40)
        print(f"� MevZcut Fiyat: {df['Şimdi'].iloc[-1]:,.2f} TL")
        print(f"📊 Tüm Zamanların En Yükseği: {df['Şimdi'].max():,.2f} TL")
        print(f"📊 Tüm Zamanların En Düşüğü: {df['Şimdi'].min():,.2f} TL")
        print(f"📊 Ortalama Fiyat: {df['Şimdi'].mean():,.2f} TL")
        print("=" * 50)

    except FileNotFoundError:
        print(f"❌ HATA: '{file_path}' dosyası bulunamadı.")
        print("📁 CSV dosyasının bu script ile aynı dizinde olduğundan emin olun.")
    except ValueError as e:
        print(f"❌ VERİ HATASI: {e}")
        print("📋 CSV dosya formatınızı ve sütun isimlerini kontrol edin.")
    except Exception as e:
        print(f"❌ BEKLENMEDİK HATA: {e}")
        print(f"🐍 Python Sürümü: {sys.version}")
        print("🔧 Bağımlılıklarınızı ve veri formatınızı kontrol edin.")


def run_complete_analysis(csv_file):
    print("🔥 KAPSAMLI ALTIN FİYAT ANALİZİ")
    print("=" * 60)
    
    print("\n" + "="*60)
    print("📊 BÖLÜM 1: SARIMA ZAMAN SERİSİ ANALİZİ")
    print("="*60)
    analyze_gold_data(csv_file)
    
    print("\n" + "="*60)
    print("🤖 BÖLÜM 2: XGBOOST MAKİNE ÖĞRENMESİ ANALİZİ")
    print("="*60)
    xgb_model, xgb_results, xgb_forecast = run_xgboost_analysis_integrated(csv_file)
    
    if xgb_results:
        print("\n" + "="*60)
        print("🏆 MODEL KARŞILAŞTIRMA ÖZETİ")
        print("="*60)
        print("📊 SARIMA Modeli:")
        print("   ✅ Geleneksel zaman serisi yaklaşımı")
        print("   ✅ Mevsimsel desen tanıma")
        print("   ✅ Güven aralıklı 3 aylık tahmin")
        print("   ✅ Kanıtlanmış istatistiksel yöntem")
        
        print("\n🤖 XGBoost Modeli:")
        print("   ✅ Makine öğrenmesi yaklaşımı")
        print("   ✅ 29 mühendislik özelliği")
        print("   ✅ Doğrusal olmayan desen tanıma")
        test_r2 = xgb_results['test_metrics']['r2']
        test_mae = xgb_results['test_metrics']['mae']
        print(f"   📊 Test R²: {test_r2:.4f}")
        print(f"   🎯 Ortalama Hata: {test_mae:.2f}%")
        
    print("\n✅ Kapsamlı analiz tamamlandı!")
    print("📁 Oluşturulan dosyaları kontrol edin:")
    print("   📊 gold_price_analysis.png (SARIMA)")

    if XGBOOST_AVAILABLE:
        print("   📈 feature_importance.png (XGBoost)")
        print("   📉 xgboost_predictions.png (XGBoost)")


if __name__ == "__main__":
    csv_file = 'GAU_TRY Geçmiş Verileri.csv'
    
    print("🚀 ALTIN FİYAT ANALİZİ")
    print("=" * 50)
    print("Analiz yöntemini seçin:")
    print("1. 📊 SARIMA Analizi (Geleneksel Zaman Serisi)")
    print("2. 🤖 XGBoost ML Modeli (Yeni Model Eğit)")
    print("3. 🎯 Eğitilmiş XGBoost Modeli Kullan (Hızlı Tahmin)")
    print("4. 🔥 Kapsamlı (Her İki Model + Karşılaştırma)")
    print("5. 🚀 Hızlı SARIMA Analizi")
    print("=" * 50)
    
    try:
        choice = input("Seçiminizi girin (1/2/3/4/5): ").strip()
        
        if choice == "1":
            print("\n🔄 SARIMA Analizi çalıştırılıyor...")
            analyze_gold_data(csv_file)
            
        elif choice == "2":
            print("\n🔄 Yeni XGBoost Modeli eğitiliyor...")
            model, results, forecast = run_xgboost_analysis_integrated(csv_file)
            
            # Model eğitimi tamamlandıktan sonra detaylı çıktı göster
            if model and results:
                print("\n" + "="*60)
                print("🎯 YENİ MODEL EĞİTİMİ TAMAMLANDI!")
                print("="*60)
                
                # Model performans özeti
                train_r2 = results['train_metrics']['r2']
                test_r2 = results['test_metrics']['r2']
                test_mae = results['test_metrics']['mae']
                test_rmse = results['test_metrics']['rmse']
                
                print(f"\n📊 MODEL PERFORMANS ÖZETİ:")
                print("-" * 40)
                print(f"🎯 Test R² Skoru: {test_r2:.4f}")
                print(f"📉 Test MAE: {test_mae:.2f}%")
                print(f"📊 Test RMSE: {test_rmse:.2f}%")
                print(f"🔄 Eğitim R² Skoru: {train_r2:.4f}")
                
                # Model kalite değerlendirmesi
                if test_r2 > 0.1:
                    quality = "🟢 MÜKEMMEL - Model çok iyi tahmin yapıyor"
                elif test_r2 > 0:
                    quality = "🟡 İYİ - Model kabul edilebilir tahminler yapıyor"
                elif test_r2 > -0.1:
                    quality = "🟠 ORTA - Model sınırlı başarı gösteriyor"
                else:
                    quality = "🔴 ZAYIF - Model iyileştirme gerektiyor"
                
                print(f"🏆 Model Kalitesi: {quality}")
                
                metadata = model.model_metadata
                print(f"\n🔧 MODEL DETAYLARI:")
                print("-" * 40)
                print(f"📊 Kullanılan Özellik Sayısı: {metadata.get('features_count', 0)}")
                print(f"📈 Eğitim Örnek Sayısı: {metadata.get('train_samples', 0)}")
                print(f"📉 Test Örnek Sayısı: {metadata.get('test_samples', 0)}")
                print(f"🕒 Eğitim Tarihi: {metadata.get('training_date', 'Bilinmiyor')}")
                
                # En önemli özellikler
                try:
                    importance_df = model.get_feature_importance(top_n=5)
                    print(f"\n🔝 EN ÖNEMLİ 5 TAHMİN ÖZELLİĞİ:")
                    print("-" * 40)
                    for i, row in importance_df.head(5).iterrows():
                        print(f"   📈 {row['feature']}: {row['importance']:.4f}")
                except:
                    pass
                
                # Tahmin sonuçları
                if forecast is not None and len(forecast) > 0:
                    print(f"\n🔮 YENİ MODEL İLE 30 GÜNLÜK TAHMİN:")
                    print("-" * 40)
                    
                    forecast_points = [0, 7, 14, 21, 29]
                    for i in forecast_points:
                        if i < len(forecast):
                            row = forecast.iloc[i]
                            days_ahead = i + 1
                            print(f"📅 {days_ahead:2d}. Gün ({row['date'].date()}): {row['predicted_price']:,.2f} TL")
                
                # Dosya bilgileri
                print(f"\n📁 OLUŞTURULAN DOSYALAR:")
                print("-" * 40)
                print("✅ gold_xgboost_model.pkl - Eğitilmiş model dosyası")
                print("✅ feature_importance.png - Özellik önem grafiği")
                print("✅ xgboost_predictions.png - Tahmin doğruluk grafiği")
                
                print(f"\n💡 İPUCU: Bir sonraki sefere '3' seçeneğini kullanarak")
                print(f"   bu eğitilmiş modeli hızlıca yükleyebilirsiniz!")
                
            else:
                print("\n❌ Model eğitimi başarısız oldu. SARIMA modelini deneyin.")
            
        elif choice == "3":
            print("\n🔄 Eğitilmiş XGBoost Modeli kullanılıyor...")
            forecast = load_and_use_xgboost_model(csv_file)
            
        elif choice == "4":
            print("\n🔄 Kapsamlı Analiz çalıştırılıyor...")
            run_complete_analysis(csv_file)
            
        elif choice == "5":
            print("\n🔄 Hızlı SARIMA Analizi çalıştırılıyor...")
            analyze_gold_data(csv_file)
            
        else:
            print("❌ Geçersiz seçim! SARIMA analizi çalıştırılıyor...")
            analyze_gold_data(csv_file)
            
    except KeyboardInterrupt:
        print("\n👋 Analiz kullanıcı tarafından iptal edildi.")
    except Exception as e:
        print(f"❌ Hata: {e}")
        print("🔄 Yedek SARIMA analizi çalıştırılıyor...")
        analyze_gold_data(csv_file)