"""
Trafik Kazası Şiddeti Tahmini - Streamlit Demo

Bu uygulama, proje kapsamında eğitilen en iyi modeli kullanarak yeni bir kaza
kaydı için kaza şiddeti tahmini yapar. GitHub/Streamlit Cloud için tek dosyalık
uygulama mantığıyla hazırlanmıştır; model dosyaları models/ klasöründe tutulur.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# Sayfa ayarları
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Trafik Kazası Şiddeti Tahmini",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "best_model_pipeline.joblib"
ENCODER_PATH = APP_DIR / "models" / "label_encoder.joblib"

CLASS_LABELS_TR = {
    "Fatal injury": "Ölümcül yaralanma",
    "Serious Injury": "Ciddi yaralanma",
    "Slight Injury": "Hafif yaralanma",
}

CLASS_EXPLANATIONS = {
    "Fatal injury": "Model, kaza sonucunun ölümcül yaralanma sınıfına yakın olduğunu düşünüyor. Veri setinde bu sınıf çok az olduğu için tahmin dikkatli yorumlanmalıdır.",
    "Serious Injury": "Model, kaza sonucunun ciddi yaralanma sınıfına yakın olduğunu düşünüyor. Bu sınıf, karar destek açısından kritik kabul edilir.",
    "Slight Injury": "Model, kaza sonucunun hafif yaralanma sınıfına yakın olduğunu düşünüyor. Veri setindeki çoğunluk sınıf budur.",
}

RISK_BADGES = {
    "Fatal injury": ("Yüksek risk", "danger"),
    "Serious Injury": ("Orta / kritik risk", "warning"),
    "Slight Injury": ("Düşük / hafif risk", "success"),
}

FEATURE_LABELS = {
    "Day_of_week": "Haftanın günü",
    "Age_band_of_driver": "Sürücü yaş aralığı",
    "Sex_of_driver": "Sürücü cinsiyeti",
    "Educational_level": "Sürücü eğitim seviyesi",
    "Vehicle_driver_relation": "Sürücü-araç ilişkisi",
    "Driving_experience": "Sürüş deneyimi",
    "Type_of_vehicle": "Araç türü",
    "Owner_of_vehicle": "Araç sahibi",
    "Service_year_of_vehicle": "Aracın hizmet yılı",
    "Defect_of_vehicle": "Araç arıza durumu",
    "Area_accident_occured": "Kaza alanı",
    "Lanes_or_Medians": "Şerit / refüj yapısı",
    "Road_allignment": "Yol hizalaması",
    "Types_of_Junction": "Kavşak türü",
    "Road_surface_type": "Yol yüzeyi türü",
    "Road_surface_conditions": "Yol yüzeyi koşulu",
    "Light_conditions": "Işık koşulları",
    "Weather_conditions": "Hava koşulları",
    "Type_of_collision": "Çarpışma türü",
    "Number_of_vehicles_involved": "Karışan araç sayısı",
    "Number_of_casualties": "Yaralı / etkilenen kişi sayısı",
    "Vehicle_movement": "Araç hareketi",
    "Casualty_class": "Kazazede sınıfı",
    "Sex_of_casualty": "Kazazede cinsiyeti",
    "Age_band_of_casualty": "Kazazede yaş aralığı",
    "Work_of_casuality": "Kazazede işi / durumu",
    "Fitness_of_casuality": "Kazazede fiziksel uygunluğu",
    "Pedestrian_movement": "Yaya hareketi",
    "Cause_of_accident": "Kaza nedeni",
    "Hour": "Kaza saati",
    "Time_period": "Günün dönemi",
}

GROUPS = {
    "Zaman": ["Day_of_week", "Hour", "Time_period"],
    "Sürücü ve araç": [
        "Age_band_of_driver",
        "Sex_of_driver",
        "Educational_level",
        "Vehicle_driver_relation",
        "Driving_experience",
        "Type_of_vehicle",
        "Owner_of_vehicle",
        "Service_year_of_vehicle",
        "Defect_of_vehicle",
    ],
    "Yol ve çevre": [
        "Area_accident_occured",
        "Lanes_or_Medians",
        "Road_allignment",
        "Types_of_Junction",
        "Road_surface_type",
        "Road_surface_conditions",
        "Light_conditions",
        "Weather_conditions",
    ],
    "Kaza koşulu ve kazazede": [
        "Type_of_collision",
        "Number_of_vehicles_involved",
        "Number_of_casualties",
        "Vehicle_movement",
        "Casualty_class",
        "Sex_of_casualty",
        "Age_band_of_casualty",
        "Work_of_casuality",
        "Fitness_of_casuality",
        "Pedestrian_movement",
        "Cause_of_accident",
    ],
}

NUMERIC_DEFAULTS = {
    "Number_of_vehicles_involved": 2,
    "Number_of_casualties": 1,
    "Hour": 14,
}

NUMERIC_RANGES = {
    "Number_of_vehicles_involved": (1, 8, 1),
    "Number_of_casualties": (1, 8, 1),
    "Hour": (0, 23, 1),
}


# -----------------------------------------------------------------------------
# CSS: tek dosyada modern arayüz
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    :root {
        --bg: #f8fafc;
        --card: rgba(255,255,255,0.92);
        --ink: #0f172a;
        --muted: #64748b;
        --line: #e2e8f0;
        --blue: #2563eb;
        --cyan: #0891b2;
        --green: #16a34a;
        --amber: #d97706;
        --red: #dc2626;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.10), transparent 28rem),
            radial-gradient(circle at bottom right, rgba(8, 145, 178, 0.10), transparent 26rem),
            var(--bg);
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: white;
    }
    div[data-testid="stSidebar"] * { color: white !important; }

    .hero {
        padding: 2.1rem 2.2rem;
        border-radius: 28px;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0891b2 100%);
        color: white;
        box-shadow: 0 24px 70px rgba(15, 23, 42, 0.22);
        margin-bottom: 1.2rem;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 340px;
        height: 340px;
        border-radius: 999px;
        right: -90px;
        top: -130px;
        background: rgba(255,255,255,0.12);
    }
    .hero h1 {
        font-size: 2.55rem;
        line-height: 1.05;
        margin: 0 0 .65rem 0;
        color: white;
        font-weight: 850;
        letter-spacing: -.03em;
    }
    .hero p {
        font-size: 1.03rem;
        color: rgba(255,255,255,0.85);
        max-width: 880px;
        margin: 0;
    }
    .hero .chips { margin-top: 1.2rem; display:flex; gap:.6rem; flex-wrap: wrap; }
    .chip {
        display: inline-flex;
        align-items: center;
        padding: .45rem .72rem;
        border-radius: 999px;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.18);
        color: white;
        font-size: .88rem;
        backdrop-filter: blur(8px);
    }

    .metric-card, .result-card, .info-card {
        background: var(--card);
        border: 1px solid rgba(226,232,240,0.9);
        border-radius: 22px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 12px 40px rgba(15,23,42,0.07);
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 820;
        color: var(--ink);
        margin: .1rem 0;
    }
    .metric-label { color: var(--muted); font-size: .86rem; }

    .result-card {
        padding: 1.45rem;
        border-radius: 26px;
        margin-top: .5rem;
    }
    .result-title {
        font-size: 1.95rem;
        font-weight: 850;
        color: var(--ink);
        margin-bottom: .2rem;
    }
    .result-subtitle { color: var(--muted); font-size: .98rem; }

    .badge {
        display: inline-flex;
        padding: .45rem .75rem;
        border-radius: 999px;
        font-weight: 750;
        font-size: .9rem;
        margin-bottom: .7rem;
    }
    .badge.success { color: #166534; background: #dcfce7; border: 1px solid #86efac; }
    .badge.warning { color: #92400e; background: #fef3c7; border: 1px solid #fbbf24; }
    .badge.danger { color: #991b1b; background: #fee2e2; border: 1px solid #fca5a5; }

    .prob-row { margin: .9rem 0; }
    .prob-head { display: flex; justify-content: space-between; margin-bottom: .28rem; color: #334155; font-weight: 720; }
    .prob-shell { height: 13px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
    .prob-fill { height: 13px; border-radius: 999px; background: linear-gradient(90deg, #2563eb, #06b6d4); }

    .section-title {
        font-size: 1.18rem;
        color: var(--ink);
        font-weight: 800;
        margin: 0.4rem 0 0.6rem;
    }

    .small-muted { color: var(--muted); font-size: .88rem; }
    .footer-note { color: #64748b; font-size: .82rem; padding-top: 1rem; }

    div.stButton > button, div.stDownloadButton > button {
        border-radius: 14px;
        border: 0;
        background: linear-gradient(135deg, #2563eb, #0891b2);
        color: white;
        font-weight: 750;
        box-shadow: 0 10px 25px rgba(37,99,235,0.25);
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border: 0;
        color: white;
        transform: translateY(-1px);
    }

    div[data-testid="stTabs"] button { font-weight: 750; }

    .stDataFrame { border-radius: 18px; overflow: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Model yardımcıları
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        missing = []
        if not MODEL_PATH.exists():
            missing.append(str(MODEL_PATH))
        if not ENCODER_PATH.exists():
            missing.append(str(ENCODER_PATH))
        raise FileNotFoundError("Eksik model dosyası: " + ", ".join(missing))
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    return model, label_encoder


def extract_model_schema(model) -> Tuple[List[str], List[str], List[str], Dict[str, List[str]]]:
    """Pipeline içinden beklenen kolonları ve kategorileri çıkarır."""
    feature_order = list(getattr(model, "feature_names_in_", []))
    preprocessor = model.named_steps["preprocess"]

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    category_options: Dict[str, List[str]] = {}

    for name, transformer, cols in preprocessor.transformers_:
        cols = list(cols)
        if name == "num":
            numeric_cols = cols
        elif name == "cat":
            categorical_cols = cols
            encoder = transformer.named_steps.get("ordinal")
            if encoder is not None and hasattr(encoder, "categories_"):
                for col, cats in zip(cols, encoder.categories_):
                    clean_cats = [str(c) for c in cats if str(c).lower() != "nan"]
                    category_options[col] = clean_cats

    return feature_order, numeric_cols, categorical_cols, category_options


def get_default_value(feature: str, category_options: Dict[str, List[str]]):
    if feature in NUMERIC_DEFAULTS:
        return NUMERIC_DEFAULTS[feature]
    options = category_options.get(feature, [])
    if not options:
        return ""
    preferred = {
        "Day_of_week": "Monday",
        "Age_band_of_driver": "31-50",
        "Sex_of_driver": "Male",
        "Educational_level": "Junior high school",
        "Vehicle_driver_relation": "Owner",
        "Driving_experience": "5-10yr",
        "Type_of_vehicle": "Automobile",
        "Owner_of_vehicle": "Owner",
        "Service_year_of_vehicle": "2-5yrs",
        "Defect_of_vehicle": "No defect",
        "Area_accident_occured": "Residential areas",
        "Lanes_or_Medians": "Undivided Two way",
        "Road_allignment": "Tangent road with flat terrain",
        "Types_of_Junction": "No junction",
        "Road_surface_type": "Asphalt roads",
        "Road_surface_conditions": "Dry",
        "Light_conditions": "Daylight",
        "Weather_conditions": "Normal",
        "Type_of_collision": "Vehicle with vehicle collision",
        "Vehicle_movement": "Going straight",
        "Casualty_class": "Driver or rider",
        "Sex_of_casualty": "Male",
        "Age_band_of_casualty": "31-50",
        "Work_of_casuality": "Driver",
        "Fitness_of_casuality": "Normal",
        "Pedestrian_movement": "Not a Pedestrian",
        "Cause_of_accident": "No distancing",
        "Time_period": "Öğleden sonra",
    }.get(feature)
    if preferred in options:
        return preferred
    return options[0]


def safe_option(value: str, options: List[str]) -> str:
    """Preset değerini modeldeki kategori listesinden güvenli biçimde seçer."""
    if value in options:
        return value
    return options[0] if options else value


def build_default_record(feature_order: List[str], category_options: Dict[str, List[str]]) -> Dict[str, object]:
    return {col: get_default_value(col, category_options) for col in feature_order}


def make_presets(feature_order: List[str], category_options: Dict[str, List[str]]) -> Dict[str, Dict[str, object]]:
    base = build_default_record(feature_order, category_options)

    def with_values(**kwargs):
        record = base.copy()
        for key, value in kwargs.items():
            if key in category_options:
                record[key] = safe_option(str(value), category_options[key])
            else:
                record[key] = value
        return record

    return {
        "Düşük risk örneği - gündüz, kuru yol": with_values(
            Day_of_week="Monday",
            Hour=14,
            Time_period="Öğleden sonra",
            Road_surface_conditions="Dry",
            Light_conditions="Daylight",
            Weather_conditions="Normal",
            Types_of_Junction="No junction",
            Type_of_collision="Vehicle with vehicle collision",
            Number_of_vehicles_involved=2,
            Number_of_casualties=1,
            Cause_of_accident="No distancing",
        ),
        "Yağmurlu kavşak senaryosu": with_values(
            Day_of_week="Friday",
            Hour=18,
            Time_period="Akşam",
            Road_surface_conditions="Wet or damp",
            Light_conditions="Darkness - lights lit",
            Weather_conditions="Raining",
            Types_of_Junction="Crossing",
            Type_of_collision="Vehicle with vehicle collision",
            Number_of_vehicles_involved=3,
            Number_of_casualties=2,
            Cause_of_accident="No priority to vehicle",
        ),
        "Gece / ışıksız yol senaryosu": with_values(
            Day_of_week="Saturday",
            Hour=23,
            Time_period="Gece",
            Road_surface_conditions="Dry",
            Light_conditions="Darkness - no lighting",
            Weather_conditions="Normal",
            Types_of_Junction="No junction",
            Type_of_collision="Rollover",
            Number_of_vehicles_involved=1,
            Number_of_casualties=2,
            Cause_of_accident="Driving at high speed",
        ),
        "Yaya çarpışması senaryosu": with_values(
            Day_of_week="Tuesday",
            Hour=8,
            Time_period="Sabah",
            Casualty_class="Pedestrian",
            Pedestrian_movement="Crossing from driver's nearside",
            Type_of_collision="Collision with pedestrians",
            Number_of_vehicles_involved=1,
            Number_of_casualties=1,
            Cause_of_accident="No priority to pedestrian",
        ),
        "Çok araçlı / çok yaralılı senaryo": with_values(
            Day_of_week="Sunday",
            Hour=20,
            Time_period="Akşam",
            Type_of_collision="Vehicle with vehicle collision",
            Number_of_vehicles_involved=5,
            Number_of_casualties=4,
            Cause_of_accident="Overspeed",
            Weather_conditions="Raining and Windy",
            Road_surface_conditions="Wet or damp",
        ),

        "Örnek Ölümcül Kaza #89": with_values(
            # Bu senaryo doğrudan RTA Dataset.csv içindeki 89 numaralı
            # gerçek Fatal injury kaydından alınmıştır.
            Day_of_week="Sunday",
            Hour=15,
            Time_period="Öğleden sonra",
            Age_band_of_driver="31-50",
            Sex_of_driver="Male",
            Educational_level="Junior high school",
            Vehicle_driver_relation="Employee",
            Driving_experience="5-10yr",
            Type_of_vehicle="Automobile",
            Owner_of_vehicle="Owner",
            Service_year_of_vehicle="2-5yrs",
            Defect_of_vehicle="No defect",
            Area_accident_occured="Office areas",
            Lanes_or_Medians="Double carriageway (median)",
            Road_allignment="Tangent road with flat terrain",
            Types_of_Junction="No junction",
            Road_surface_type="Asphalt roads",
            Road_surface_conditions="Dry",
            Light_conditions="Daylight",
            Weather_conditions="Normal",
            Type_of_collision="Vehicle with vehicle collision",
            Number_of_vehicles_involved=2,
            Number_of_casualties=1,
            Vehicle_movement="Reversing",
            Casualty_class="Driver or rider",
            Sex_of_casualty="Male",
            Age_band_of_casualty="18-30",
            Work_of_casuality="Self-employed",
            Fitness_of_casuality="Normal",
            Pedestrian_movement="Not a Pedestrian",
            Cause_of_accident="Moving Backward",
        ),
        "Örnek Ölümcül Kaza #90": with_values(
            # Bu senaryo da doğrudan eğitim veri setindeki gerçek
            # Fatal injury kayıtlarından biridir. Eksik ham değerlerin
            # yerine model pipeline'ındaki varsayılan/güvenli değerler kullanılır.
            Day_of_week="Sunday",
            Hour=15,
            Time_period="Öğleden sonra",
            Age_band_of_driver="31-50",
            Sex_of_driver="Male",
            Educational_level="Junior high school",
            Vehicle_driver_relation="Employee",
            Driving_experience="Above 10yr",
            Type_of_vehicle="Lorry (41?100Q)",
            Defect_of_vehicle="No defect",
            Area_accident_occured="Other",
            Lanes_or_Medians="Two-way (divided with broken lines road marking)",
            Road_allignment="Tangent road with flat terrain",
            Types_of_Junction="No junction",
            Road_surface_type="Earth roads",
            Road_surface_conditions="Dry",
            Light_conditions="Daylight",
            Weather_conditions="Normal",
            Type_of_collision="Vehicle with vehicle collision",
            Number_of_vehicles_involved=2,
            Number_of_casualties=1,
            Vehicle_movement="Going straight",
            Casualty_class="Driver or rider",
            Sex_of_casualty="Male",
            Age_band_of_casualty="31-50",
            Work_of_casuality="Self-employed",
            Fitness_of_casuality="Normal",
            Pedestrian_movement="Not a Pedestrian",
            Cause_of_accident="Moving Backward",
        ),
    }


def as_dataframe(record: Dict[str, object], feature_order: List[str]) -> pd.DataFrame:
    return pd.DataFrame([{col: record.get(col, np.nan) for col in feature_order}])


def predict_record(model, label_encoder, record: Dict[str, object], feature_order: List[str]):
    X = as_dataframe(record, feature_order)
    pred_encoded = model.predict(X)[0]
    pred_label = label_encoder.inverse_transform([int(pred_encoded)])[0]

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
    elif hasattr(model.named_steps.get("model"), "predict_proba"):
        proba = model.predict_proba(X)[0]

    classes = list(label_encoder.classes_)
    if proba is None:
        proba_map = {cls: np.nan for cls in classes}
    else:
        proba_map = {cls: float(p) for cls, p in zip(classes, proba)}
    return pred_label, proba_map, X


def probability_html(proba_map: Dict[str, float]) -> str:
    """Sınıf olasılık barlarını üretir.

    HTML'i tek satırlı parçalardan kuruyoruz; aksi halde Streamlit/Markdown
    bazı iç blokları kod bloğu gibi gösterebiliyor.
    """
    rows = []
    for cls, p in sorted(proba_map.items(), key=lambda x: x[1], reverse=True):
        percent = 0 if pd.isna(p) else round(p * 100, 1)
        tr = CLASS_LABELS_TR.get(cls, cls)
        rows.append(
            '<div class="prob-row">'
            f'<div class="prob-head"><span>{tr}</span><span>{percent}%</span></div>'
            f'<div class="prob-shell"><div class="prob-fill" style="width:{percent}%;"></div></div>'
            '</div>'
        )
    return "".join(rows)


def render_prediction_card(pred_label: str, proba_map: Dict[str, float]):
    badge_text, badge_style = RISK_BADGES.get(pred_label, ("Model sonucu", "success"))
    confidence = proba_map.get(pred_label, np.nan)
    confidence_text = "-" if pd.isna(confidence) else f"%{confidence * 100:.1f}"
    pred_tr = CLASS_LABELS_TR.get(pred_label, pred_label)
    explanation = CLASS_EXPLANATIONS.get(pred_label, "Model tahmini üretildi.")

    st.markdown(
        f"""
        <div class="result-card">
            <div class="badge {badge_style}">{badge_text}</div>
            <div class="result-title">{pred_tr}</div>
            <div class="result-subtitle">Model güveni: <b>{confidence_text}</b></div>
            <p class="small-muted" style="margin-top:.8rem;">{explanation}</p>
            <div style="margin-top:1rem;">{probability_html(proba_map)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clean_display_df(df: pd.DataFrame) -> pd.DataFrame:
    """Streamlit Cloud/Arrow uyumu için karışık tipli object kolonları metne çevirir."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].map(lambda x: "-" if pd.isna(x) else str(x))
    return out


def render_input_table(record: Dict[str, object], feature_order: List[str]):
    rows = []
    for col in feature_order:
        rows.append({"Değişken": FEATURE_LABELS.get(col, col), "Kolon": col, "Değer": record.get(col)})
    st.dataframe(clean_display_df(pd.DataFrame(rows)), use_container_width=True, hide_index=True)


def render_record_form(
    record: Dict[str, object],
    feature_order: List[str],
    numeric_cols: List[str],
    category_options: Dict[str, List[str]],
    key_prefix: str,
) -> Dict[str, object]:
    output = record.copy()
    for group_name, cols in GROUPS.items():
        with st.expander(group_name, expanded=(group_name in ["Zaman", "Yol ve çevre"])):
            grid = st.columns(3)
            for idx, col in enumerate(cols):
                if col not in feature_order:
                    continue
                label = FEATURE_LABELS.get(col, col)
                with grid[idx % 3]:
                    if col in numeric_cols:
                        min_v, max_v, step = NUMERIC_RANGES.get(col, (0, 10, 1))
                        value = int(record.get(col, NUMERIC_DEFAULTS.get(col, min_v)))
                        value = max(min_v, min(max_v, value))
                        output[col] = st.slider(label, min_value=min_v, max_value=max_v, value=value, step=step, key=f"{key_prefix}_{col}")
                    else:
                        options = category_options.get(col, [str(record.get(col, ""))])
                        current = str(record.get(col, options[0] if options else ""))
                        default_index = options.index(current) if current in options else 0
                        output[col] = st.selectbox(label, options=options, index=default_index, key=f"{key_prefix}_{col}")
    return output


# -----------------------------------------------------------------------------
# Uygulama başı
# -----------------------------------------------------------------------------
try:
    model, label_encoder = load_artifacts()
    feature_order, numeric_cols, categorical_cols, category_options = extract_model_schema(model)
except Exception as exc:
    st.error("Model dosyaları yüklenemedi.")
    st.exception(exc)
    st.stop()

presets = make_presets(feature_order, category_options)
default_record = build_default_record(feature_order, category_options)

with st.sidebar:
    st.markdown("### 🚦 Trafik Kazası Şiddeti")
    st.markdown("Bu demo, proje sonunda kaydedilen **HistGradientBoosting** modelini kullanır.")
    st.divider()
    st.markdown("#### Model özeti")
    st.markdown("- **Model:** HistGradientBoosting")
    st.markdown("- **Ana metrik:** Macro F1")
    st.markdown("- **Macro F1:** 0.468")
    st.markdown("- **Accuracy:** 0.793")
    st.markdown("- **Girdi sayısı:** 31 değişken")
    st.divider()
    st.caption("Not: Bu uygulama eğitim amaçlıdır. Gerçek trafik güvenliği kararlarında tek başına kullanılmamalıdır.")

st.markdown(
    """
<div class="hero">
    <h1>Trafik Kazası Şiddeti Tahmini</h1>
    <p>Road Accidents Severity Dataset üzerinde eğitilen final modelini kullanarak yeni kaza senaryoları için tahmin üretir. Hazır presetleri deneyebilir veya tüm değişkenleri manuel olarak değiştirebilirsin.</p>
    <div class="chips">
        <span class="chip">HistGradientBoosting</span>
        <span class="chip">31 giriş değişkeni</span>
        <span class="chip">3 sınıflı tahmin</span>
        <span class="chip">Preset + manuel test</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown('<div class="metric-card"><div class="metric-label">Final model</div><div class="metric-value">HGB</div><div class="small-muted">Boosting tabanlı model</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown('<div class="metric-card"><div class="metric-label">Macro F1</div><div class="metric-value">0.468</div><div class="small-muted">Ana seçim metriği</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown('<div class="metric-card"><div class="metric-label">Accuracy</div><div class="metric-value">0.793</div><div class="small-muted">Genel doğruluk</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown('<div class="metric-card"><div class="metric-label">Sınıflar</div><div class="metric-value">3</div><div class="small-muted">Hafif / ciddi / ölümcül</div></div>', unsafe_allow_html=True)

st.write("")

tab_preset, tab_manual, tab_info = st.tabs(["⚡ Hazır demolar", "🧪 Manuel test", "ℹ️ Model nasıl çalışıyor?"])

with tab_preset:
    left, right = st.columns([0.95, 1.05], gap="large")
    with left:
        st.markdown('<div class="section-title">Hazır senaryo seç</div>', unsafe_allow_html=True)
        selected_preset = st.selectbox("Preset", options=list(presets.keys()), label_visibility="collapsed")
        selected_record = presets[selected_preset]
        st.markdown("Seçilen senaryonun ana değişkenleri:")
        summary_cols = [
            "Day_of_week",
            "Hour",
            "Time_period",
            "Weather_conditions",
            "Road_surface_conditions",
            "Light_conditions",
            "Type_of_collision",
            "Number_of_vehicles_involved",
            "Number_of_casualties",
            "Cause_of_accident",
        ]
        summary = pd.DataFrame(
            [{"Değişken": FEATURE_LABELS.get(c, c), "Değer": selected_record.get(c)} for c in summary_cols]
        )
        st.dataframe(clean_display_df(summary), use_container_width=True, hide_index=True)
        run_preset = st.button("Bu senaryoyu tahmin et", type="primary", use_container_width=True)

    with right:
        if run_preset or True:
            pred_label, proba_map, _ = predict_record(model, label_encoder, selected_record, feature_order)
            render_prediction_card(pred_label, proba_map)

with tab_manual:
    st.markdown('<div class="section-title">Manuel test alanı</div>', unsafe_allow_html=True)
    st.markdown('<p class="small-muted">Aşağıdaki alanları değiştirip kendi kaza senaryonu test edebilirsin.</p>', unsafe_allow_html=True)

    with st.form("manual_prediction_form"):
        manual_record = render_record_form(default_record, feature_order, numeric_cols, category_options, key_prefix="manual")
        submitted = st.form_submit_button("Manuel senaryoyu tahmin et", use_container_width=True)

    if submitted:
        pred_label, proba_map, X = predict_record(model, label_encoder, manual_record, feature_order)
        c1, c2 = st.columns([0.9, 1.1], gap="large")
        with c1:
            render_prediction_card(pred_label, proba_map)
        with c2:
            st.markdown('<div class="section-title">Girilen kayıt</div>', unsafe_allow_html=True)
            render_input_table(manual_record, feature_order)

with tab_info:
    info1, info2 = st.columns([1, 1], gap="large")
    with info1:
        st.markdown(
            """
            <div class="info-card">
                <div class="section-title">Tahmin akışı</div>
                <p class="small-muted"><b>1.</b> Kullanıcı yeni kaza kaydını girer.</p>
                <p class="small-muted"><b>2.</b> Pipeline eksik değer doldurma ve encoding adımlarını uygular.</p>
                <p class="small-muted"><b>3.</b> HistGradientBoosting modeli sınıf tahmini üretir.</p>
                <p class="small-muted"><b>4.</b> Label encoder sayısal çıktıyı sınıf adına çevirir.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with info2:
        st.markdown(
            """
            <div class="info-card">
                <div class="section-title">Neden demo olarak kullanışlı?</div>
                <p class="small-muted">Bu arayüz, notebook çıktısını sadece tablo olarak bırakmak yerine son modeli etkileşimli biçimde göstermeyi sağlar.</p>
                <p class="small-muted">Presetler sunum sırasında hızlı örnek verir; manuel test alanı ise farklı koşulların model sonucuna etkisini denemeye yarar.</p>
                <p class="small-muted"><b>Uyarı:</b> Model eğitim projesi amaçlıdır; gerçek karar destek sistemi olarak kullanılmadan önce daha geniş veriyle doğrulanmalıdır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Beklenen kolonlar")
    schema_df = pd.DataFrame(
        [{"Kolon": col, "Açıklama": FEATURE_LABELS.get(col, col), "Tip": "Sayısal" if col in numeric_cols else "Kategorik"} for col in feature_order]
    )
    st.dataframe(clean_display_df(schema_df), use_container_width=True, hide_index=True)

st.markdown('<p class="footer-note">Hazırlayan: Enes Ayhan Benli · Veri Analizine Giriş Dersi Dönem Sonu Projesi</p>', unsafe_allow_html=True)
