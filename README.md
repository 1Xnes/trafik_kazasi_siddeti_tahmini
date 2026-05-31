# Trafik Kazası Şiddeti Tahmini - Streamlit Demo

Bu repo, **Road Accidents Severity Dataset** ile eğitilen final modelin Streamlit web demosudur.
Uygulama, kaydedilmiş `best_model_pipeline.joblib` ve `label_encoder.joblib` dosyalarını kullanarak yeni kaza senaryoları için kaza şiddeti tahmini üretir.

## İçerik

```text
.
├── app.py
├── requirements.txt
├── runtime.txt
├── .streamlit/config.toml
└── models/
    ├── best_model_pipeline.joblib
    └── label_encoder.joblib
```

## Lokal çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud'a yükleme

1. Bu klasörü GitHub reposuna yükle.
2. Streamlit Cloud üzerinden **New app** seç.
3. Repo olarak bu projeyi seç.
4. Main file path alanına `app.py` yaz.
5. Deploy et.

## Model notu

Model dosyaları `joblib` formatındadır. `scikit-learn==1.6.1` ile eğitildiği için `requirements.txt` içinde aynı sürüm sabitlendi.

## Eğitim amaçlı uyarı

Bu demo, dönem sonu projesi için hazırlanmış bir makine öğrenmesi arayüzüdür. Gerçek trafik güvenliği kararlarında tek başına kullanılmamalıdır.
