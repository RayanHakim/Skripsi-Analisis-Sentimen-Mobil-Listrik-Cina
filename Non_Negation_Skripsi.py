import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import string
import warnings
import threading
import numpy as np
import emoji
import ast
from tqdm import tqdm
from collections import Counter
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Library untuk Machine Learning (Scikit-Learn)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Library Pengolahan Kata (NLTK & Gensim)
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from gensim.models import FastText, Word2Vec
from imblearn.over_sampling import SMOTE

# Mengabaikan pesan warning agar terminal bersih
warnings.filterwarnings('ignore')

# PENGATURAN AWAL & LOKASI FILE
BASE_PATH = r"C:\Users\LENOVO\OneDrive\Documents\Skripsi\Program Skripsi\Fix 2 Program Skripsi"

SLANG_FILE = "slangwords.txt"
STOPWORDS_FILE = "stopwords.txt"

# Daftar Pilihan Dataset yang akan muncul di menu Dropdown
DATASET_GROUPS = {
    "IndoNLU": [
        "indonlu_sentiment.xlsx"
    ],
    "AION HYPTEC HT": [
        "youtube_aion_hyptecht_fitra.xlsx",
        "youtube_aion_hyptecht_fitra_eri.xlsx"
    ],
    "BYD SEAL": [
        "youtube_byd_seal_otodriver.xlsx",
        "youtube_byd_seal_ridwan.xlsx"
    ],
    "DENZA D9": [
        "youtube_denza_d9_motomobi.xlsx",
        "youtube_denza_d9_ridwan.xlsx"
    ],
    "WULING AIR EV": [
        "youtube_wuling_airev_otodriver.xlsx"
    ],
    "GABUNGAN SEMUA MOBIL": [
        "youtube_aion_hyptecht_fitra.xlsx",
        "youtube_aion_hyptecht_fitra_eri.xlsx",
        "youtube_byd_seal_otodriver.xlsx",
        "youtube_byd_seal_ridwan.xlsx",
        "youtube_denza_d9_motomobi.xlsx",
        "youtube_denza_d9_ridwan.xlsx",
        "youtube_wuling_airev_otodriver.xlsx"
    ],
    "INSTAGRAM CYBERBULLYING": [
        "dataset_komentar_instagram_cyberbullying.csv"
    ],
    "TWITTER PROVIDER": [
        "dataset_tweet_sentiment_cellular_service_provider.csv"
    ]
}

# Variabel global untuk menyimpan state aplikasi
root = None 
canvas_cm = None
canvas_dist = None
canvas_pie = None
global_best_model = None
global_best_vectorizer = None
global_best_preprocessor_type = None 
global_all_results = None 
manual_test_window = None 
manual_entry_uji = None
manual_lbl_hasil_uji = None

# Set kata-kata yang akan dihapus (stopwords)
nltk_stopwords_indonesian = set()
nltk_stopwords_english = set()
FINAL_STOPWORDS = set()

# Daftar kata negasi 
NEGATION_WORDS = [
    "tidak", "bukan", "jangan", "kurang", "belum", 
    "tak", "tiada", "anti", "ga", "gak", "gk"
]

KAMUS_ALAY = {}
SLANG_PATTERN = None

# FUNGSI MEMUAT RESOURCE (Kamus & Stopwords)

def load_resources():
    # Fungsi ini bertugas menyiapkan alat-alat bahasa sebelum analisis dimulai
    global KAMUS_ALAY, SLANG_PATTERN, FINAL_STOPWORDS, nltk_stopwords_indonesian, nltk_stopwords_english
    
    # 1. Download data NLTK jika belum ada
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk_stopwords_indonesian = set(stopwords.words('indonesian'))
        nltk_stopwords_english = set(stopwords.words('english'))
    except:
        pass

    # 2. Membaca kamus kata gaul (slangwords.txt)
    try:
        slang_path = os.path.join(BASE_PATH, SLANG_FILE)
        if os.path.exists(slang_path):
            with open(slang_path, 'r', encoding='utf-8') as f:
                content = f.read()
                KAMUS_ALAY = ast.literal_eval(content)
            if KAMUS_ALAY:
                # Membuat pola pencarian cepat untuk mengganti kata alay
                sorted_keys = sorted(KAMUS_ALAY.keys(), key=len, reverse=True)
                pattern_str = r'\b(' + '|'.join(map(re.escape, sorted_keys)) + r')\b'
                SLANG_PATTERN = re.compile(pattern_str)
    except Exception as e:
        print(f"Gagal memuat kamus slang: {e}")

    # 3. Membaca stopwords tambahan (stopwords.txt)
    try:
        stopwords_path = os.path.join(BASE_PATH, STOPWORDS_FILE)
        custom_stopwords = set()
        if os.path.exists(stopwords_path):
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                custom_stopwords = set(line.strip() for line in f if line.strip())
        
        # Menggabungkan semua daftar stopwords
        FINAL_STOPWORDS = nltk_stopwords_indonesian.union(nltk_stopwords_english).union(custom_stopwords)
        
        # --- MODIFIKASI: MENONAKTIFKAN PERLINDUNGAN KATA NEGASI ---
        # Kode di bawah dikomentari agar kata negasi (tidak, jangan) 
        # dianggap sebagai stopword biasa dan dihapus.
        
        # for neg_word in NEGATION_WORDS:
        #     if neg_word in FINAL_STOPWORDS:
        #         FINAL_STOPWORDS.remove(neg_word)     
    except:
        FINAL_STOPWORDS = nltk_stopwords_indonesian.union(nltk_stopwords_english)

# Mengaktifkan progress bar untuk pandas
tqdm.pandas(desc="Memproses Data")

# Daftar Algoritma & Metode yang akan dibandingkan
MODEL_OPTIONS = [
    "LR + CountVec", "LR + FastText", "LR + TF-IDF", "LR + Word2Vec",
    "NB + CountVec", "NB + FastText", "NB + TF-IDF", "NB + Word2Vec",
    "SVM + CountVec", "SVM + FastText", "SVM + TF-IDF", "SVM + Word2Vec",
    "RF + CountVec", "RF + FastText", "RF + TF-IDF", "RF + Word2Vec",
    "Ensemble (LR, NB, SVM, RF)"
]

# FUNGSI PREPROCESSING (Pembersihan Data)-

def normalize_slang(text):
    # Mengubah kata tidak baku menjadi baku (cth: 'aq' -> 'aku')
    if SLANG_PATTERN:
        return SLANG_PATTERN.sub(lambda x: KAMUS_ALAY[x.group(0)], text)
    words = text.split()
    return ' '.join([KAMUS_ALAY.get(w, w) for w in words])

def handle_emoji(text):
    # Mengubah icon emoji menjadi teks (cth: 😊 -> emoji_senyum) agar bisa dianalisis
    text = emoji.demojize(text, language='id', delimiters=(" emoji ", " "))
    text = text.replace("_", " ")
    return text

def clean_base(text):
    # Menghapus link website, mention (@user), dan hashtag (#topik)
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#\w+', '', text) 
    return text

def handle_negation(text):
    # --- MODIFIKASI: MENONAKTIFKAN NEGATION HANDLING ---
    # Fungsi ini sekarang hanya mengembalikan teks asli (bypass).
    # Tidak ada penggabungan kata dengan underscore.
    return text

def preprocess_standard(text, stopword_set=FINAL_STOPWORDS):
    # Pembersihan standar: Lowercase, Hapus Angka, Hapus Tanda Baca
    text = str(text).lower()
    text = clean_base(text)
    text = handle_emoji(text)
    text = normalize_slang(text)
    text = re.sub(r'\d+', '', text) # Hapus angka
    text = text.translate(str.maketrans('', '', string.punctuation)) # Hapus tanda baca
    text = re.sub(r'\s+', ' ', text).strip() # Hapus spasi berlebih
    text = handle_negation(text) # Ini sekarang pass-through
    
    # Hapus kata-kata umum yang tidak penting (stopwords)
    words = [word for word in text.split() if word not in stopword_set]
    return ' '.join(words)

def preprocess_tokenize(text, stopword_set=FINAL_STOPWORDS):
    # Preprocessing khusus yang menggunakan tokenisasi NLTK (lebih pintar memisah kata)
    text = str(text).lower()
    text = clean_base(text)
    text = handle_emoji(text)
    text = normalize_slang(text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = handle_negation(text) # Ini sekarang pass-through
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stopword_set]
    return " ".join(tokens)

def preprocess_w2v_ft(text, stopword_set=FINAL_STOPWORDS):
    # Preprocessing khusus untuk model Word2Vec/FastText (membutuhkan struktur kalimat utuh)
    if not isinstance(text, str): return ""
    text = text.lower()
    text = clean_base(text)
    text = handle_emoji(text)
    text = normalize_slang(text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = handle_negation(text) # Ini sekarang pass-through
    tokens = word_tokenize(text)
    processed_tokens = [t for t in tokens if t not in stopword_set and (len(t) > 1 or '_' in t)]
    return " ".join(processed_tokens)

def preprocess_svm_tfidf_custom(text):
    return preprocess_standard(text, stopword_set=FINAL_STOPWORDS)

def preprocess_svm_w2v_extended(text):
    if not isinstance(text, str): return []
    text = str(text).lower()
    text = clean_base(text)
    text = handle_emoji(text)
    text = normalize_slang(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    text = handle_negation(text) # Ini sekarang pass-through
    tokens = word_tokenize(text)
    processed_tokens = [word for word in tokens if word not in FINAL_STOPWORDS]
    return processed_tokens

def vectorize_comments(comments, model, vector_size):
    # Fungsi ini mengubah kalimat menjadi angka-angka (vektor) menggunakan model Word2Vec/FastText
    vectors = []
    for comment in comments:
        words = comment.split() if isinstance(comment, str) else comment 
        valid_vectors = []
        for word in words:
            if word in model.wv:
                valid_vectors.append(model.wv[word])
            elif '_' in word: 
                parts = word.split('_')
                part_vecs = [model.wv[p] for p in parts if p in model.wv]
                if part_vecs:
                    valid_vectors.append(np.mean(part_vecs, axis=0))
        if len(valid_vectors) > 0:
            vectors.append(np.mean(valid_vectors, axis=0))
        else:
            vectors.append(np.zeros(vector_size))
    return np.array(vectors)

# MESIN UTAMA (Training & Evaluasi Model)

def run_single_model_analysis(df, model_name, dataset_name):
    # Fungsi ini menjalankan satu skenario pelatihan model dari awal sampai akhir
    
    y = df['Sentimen']
    y_data_for_plot = y
    
    # Cek apakah ini model Ensemble (gabungan) atau Single
    is_ensemble = (model_name == "Ensemble (LR, NB, SVM, RF)")
    default_labels = sorted(y.unique())
    acc = 0.0
    report = {'weighted avg': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0}}
    cm = np.zeros((len(default_labels), len(default_labels)), dtype=int)
    
    return_vectorizer = None; return_model = None; return_prepro_type = None

    root.after(0, lambda: update_status(f"Sedang memproses {model_name}..."))
    
    try: 
        if is_ensemble:
            #  LOGIKA ENSEMBLE 
            # Menyiapkan data berbeda untuk tiap model agar hasil voting lebih variatif
            X_lr = df['Komentar'].astype(str).progress_apply(preprocess_standard)
            X_nb = df['Komentar'].astype(str).progress_apply(preprocess_tokenize)
            X_svm = df['Komentar'].astype(str).progress_apply(preprocess_svm_tfidf_custom)
            X_rf = df['Komentar'].astype(str).progress_apply(preprocess_standard)

            # Bagi data latih (80%) dan uji (20%)
            idx_train, idx_test, y_train, y_test = train_test_split(df.index, y, test_size=0.2, random_state=42)
            
            X_train_lr = X_lr.loc[idx_train]; X_test_lr = X_lr.loc[idx_test]
            X_train_nb = X_nb.loc[idx_train]; X_test_nb = X_nb.loc[idx_test]
            X_train_svm = X_svm.loc[idx_train]; X_test_svm = X_svm.loc[idx_test]
            X_train_rf = X_rf.loc[idx_train]; X_test_rf = X_rf.loc[idx_test]

            # Inisialisasi Vectorizer
            cv_lr = CountVectorizer(); cv_nb = CountVectorizer()
            tf_svm = TfidfVectorizer(); tf_rf = TfidfVectorizer()
            
            # Mengubah teks ke angka
            X_train_lr_vec = cv_lr.fit_transform(X_train_lr); X_test_lr_vec = cv_lr.transform(X_test_lr)
            X_train_nb_vec = cv_nb.fit_transform(X_train_nb); X_test_nb_vec = cv_nb.transform(X_test_nb)
            X_train_svm_vec = tf_svm.fit_transform(X_train_svm); X_test_svm_vec = tf_svm.transform(X_test_svm)
            X_train_rf_vec = tf_rf.fit_transform(X_train_rf); X_test_rf_vec = tf_rf.transform(X_test_rf)
            
            # SMOTE: Menyeimbangkan data (jika positif/negatif tidak seimbang)
            smote = SMOTE(random_state=42)
            def apply_smote(X, y):
                try: return smote.fit_resample(X, y)
                except: return X, y

            X_train_lr_res, y_train_lr_res = apply_smote(X_train_lr_vec, y_train)
            X_train_nb_res, y_train_nb_res = apply_smote(X_train_nb_vec, y_train)
            X_train_svm_res, y_train_svm_res = apply_smote(X_train_svm_vec, y_train)
            X_train_rf_res, y_train_rf_res = apply_smote(X_train_rf_vec, y_train)

            # Melatih 4 Model Sekaligus
            clf1 = LogisticRegression(max_iter=2000, random_state=42).fit(X_train_lr_res, y_train_lr_res)
            clf2 = MultinomialNB().fit(X_train_nb_res, y_train_nb_res)
            clf3 = LinearSVC(max_iter=3000, random_state=42).fit(X_train_svm_res, y_train_svm_res)
            clf4 = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_rf_res, y_train_rf_res)
            
            # Prediksi masing-masing model
            pred1 = clf1.predict(X_test_lr_vec); pred2 = clf2.predict(X_test_nb_vec)
            pred3 = clf3.predict(X_test_svm_vec); pred4 = clf4.predict(X_test_rf_vec)
            
            # Voting: Mengambil keputusan berdasarkan suara terbanyak
            y_pred = []
            for p1, p2, p3, p4 in zip(pred1, pred2, pred3, pred4):
                votes = [p1, p2, p3, p4]
                most_common = Counter(votes).most_common(1)[0][0]
                y_pred.append(most_common)
            
            # Hitung Akurasi
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, y_pred, labels=default_labels)
            
            return_model = clf1; return_vectorizer = cv_lr; return_prepro_type = 'standard'

        else:
            # LOGIKA SINGLE MODEL 
            vectorizer = None; prepro_func_name = ''; model_instance = None 

            # Pemilihan Kombinasi Model & Vectorizer
            if model_name == "LR + CountVec": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; vectorizer = CountVectorizer(); model_instance = LogisticRegression(max_iter=2000)
            elif model_name == "LR + FastText": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_tokenize)
                prepro_func_name = 'tokenize'; model_instance = LogisticRegression(max_iter=2000)
            elif model_name == "LR + TF-IDF": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; vectorizer = TfidfVectorizer(max_features=5000); model_instance = LogisticRegression(max_iter=2000)
            elif model_name == "LR + Word2Vec": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_w2v_ft)
                prepro_func_name = 'w2v_ft'; model_instance = LogisticRegression(max_iter=3000)
            
            elif model_name == "NB + CountVec": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_tokenize)
                prepro_func_name = 'tokenize'; vectorizer = CountVectorizer(); model_instance = MultinomialNB()
            elif model_name == "NB + FastText": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; model_instance = GaussianNB()
            elif model_name == "NB + TF-IDF": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_tokenize)
                prepro_func_name = 'tokenize'; vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2)); model_instance = MultinomialNB()
            elif model_name == "NB + Word2Vec": 
                X_tokens = df['Komentar'].progress_apply(preprocess_svm_w2v_extended) 
                non_empty_indices = X_tokens.apply(len) > 0; X_tokens = X_tokens[non_empty_indices]; y = y[non_empty_indices]; X = X_tokens 
                prepro_func_name = 'w2v_svm'; model_instance = GaussianNB()
            
            elif model_name == "SVM + CountVec": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; vectorizer = CountVectorizer(); model_instance = LinearSVC(random_state=42, max_iter=3000)
            elif model_name == "SVM + FastText": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; model_instance = LinearSVC(random_state=42, max_iter=3000)
            elif model_name == "SVM + TF-IDF": 
                X = df['Komentar'].astype(str).progress_apply(preprocess_svm_tfidf_custom)
                prepro_func_name = 'svm_custom'; vectorizer = TfidfVectorizer(); model_instance = LinearSVC(random_state=42, max_iter=3000)
            elif model_name == "SVM + Word2Vec": 
                X_tokens = df['Komentar'].progress_apply(preprocess_svm_w2v_extended) 
                X = X_tokens; prepro_func_name = 'w2v_svm'; model_instance = LinearSVC(random_state=42, max_iter=3000)
            
            elif model_name == "RF + CountVec":
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; vectorizer = CountVectorizer(); model_instance = RandomForestClassifier(n_estimators=100, random_state=42)
            elif model_name == "RF + TF-IDF":
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; vectorizer = TfidfVectorizer(max_features=5000); model_instance = RandomForestClassifier(n_estimators=100, random_state=42)
            elif model_name == "RF + FastText":
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                prepro_func_name = 'standard'; model_instance = RandomForestClassifier(n_estimators=100, random_state=42)
            elif model_name == "RF + Word2Vec":
                X = df['Komentar'].astype(str).progress_apply(preprocess_w2v_ft)
                prepro_func_name = 'w2v_ft'; model_instance = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                raise ValueError(f"Model tidak dikenal: {model_name}")

            # Membagi dataset
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            X_train_ready = None; X_test_ready = None; embedding_model = None 

            # Proses Vektorisasi
            if vectorizer:
                X_train_ready = vectorizer.fit_transform(X_train)
                X_test_ready = vectorizer.transform(X_test)
            elif "FastText" in model_name or "Word2Vec" in model_name:
                X_train_tokens = [t.split() for t in X_train] if isinstance(X_train.iloc[0], str) else X_train
                X_test_tokens = [t.split() for t in X_test] if isinstance(X_test.iloc[0], str) else X_test
                model_type = FastText if "FastText" in model_name else Word2Vec
                embedding_model = model_type(sentences=X_train_tokens, vector_size=100, window=5, min_count=1, epochs=10)
                X_train_ready = vectorize_comments(X_train_tokens, embedding_model, 100)
                X_test_ready = vectorize_comments(X_test_tokens, embedding_model, 100)

            # Penerapan SMOTE untuk mengatasi Imbalanced Data
            min_samples = y_train.value_counts().min()
            k_neighbors = min(min_samples - 1, 5) 
            if k_neighbors > 0:
                smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                try: X_train_resampled, y_train_resampled = smote.fit_resample(X_train_ready, y_train)
                except: X_train_resampled, y_train_resampled = X_train_ready, y_train
            else:
                 X_train_resampled, y_train_resampled = X_train_ready, y_train

            # Training Model
            model_instance.fit(X_train_resampled, y_train_resampled)
            
            # Evaluasi Model
            y_pred = model_instance.predict(X_test_ready)
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, y_pred, labels=default_labels)
            
            return_model = model_instance
            return_prepro_type = prepro_func_name
            if vectorizer: return_vectorizer = vectorizer
            elif embedding_model: return_vectorizer = embedding_model

    except Exception as e:
        print(f"Error pada {model_name}: {e}")
        
    return {
        "dataset_name": dataset_name, "model_name": model_name, "is_ensemble": is_ensemble, 
        "accuracy": acc, "report": report, "cm": cm, "labels": default_labels,
        "y_data_for_plot": y_data_for_plot, "model_obj": return_model,
        "vectorizer_obj": return_vectorizer, "prepro_type": return_prepro_type
    }

# FUNGSI HANDLER FILE & GUI APLIKASI

def standardize_columns(df):
    # Memastikan kolom data selalu bernama 'Komentar' dan 'Sentimen'
    cols = df.columns.str.lower()
    mapping = {}
    for col in df.columns:
        low = col.lower()
        if 'comment' in low or 'text' in low or 'content' in low or 'tweet' in low:
            mapping[col] = 'Komentar'
        elif 'sentiment' in low or 'label' in low:
            mapping[col] = 'Sentimen'
    if mapping:
        df = df.rename(columns=mapping)
    return df

def run_full_analysis_worker():
    # Fungsi ini mengelola alur kerja utama aplikasi
    global global_best_model, global_best_vectorizer, global_best_preprocessor_type
    
    root.after(0, close_manual_test_window)
    selected_group_name = dataset_combo.get()
    
    if not selected_group_name:
        root.after(0, lambda: messagebox.showwarning("Peringatan", "Pilih dataset dulu!"))
        root.after(0, reset_gui_state)
        return

    files_to_process = DATASET_GROUPS.get(selected_group_name, [])
    dataset_name = selected_group_name
    
    try:
        root.after(0, lambda: update_status(f"Memuat data: {selected_group_name}..."))
        
        dfs = []
        for filename in files_to_process:
            full_path = os.path.join(BASE_PATH, filename)
            if os.path.exists(full_path):
                try:
                    if filename.lower().endswith('.csv'):
                        temp_df = pd.read_csv(full_path, encoding='utf-8', on_bad_lines='skip')
                    elif filename.lower().endswith('.tsv'):
                        temp_df = pd.read_csv(full_path, sep='\t', encoding='utf-8', on_bad_lines='skip')
                    else:
                        temp_df = pd.read_excel(full_path)
                    
                    temp_df = standardize_columns(temp_df)
                    dfs.append(temp_df)
                except Exception as e:
                    print(f"Error membaca {filename}: {e}")
        
        if not dfs:
            raise FileNotFoundError(f"File dataset tidak ditemukan di {BASE_PATH}")
            
        df = pd.concat(dfs, ignore_index=True)
        
        if 'Komentar' not in df.columns or 'Sentimen' not in df.columns:
             raise ValueError("Dataset harus punya kolom (Komentar/Text) dan (Sentimen/Label).")

        # Pembersihan Label Sentimen (Sangat Lengkap & Adaptif)
        df_cleaned = df.dropna(subset=['Komentar', 'Sentimen']).copy() 
        df_cleaned.loc[:, 'Sentimen'] = (
            df_cleaned['Sentimen'].astype(str).str.strip().str.lower()
            .replace({
                # VARIATION POSITIVE
                'positif': 'Positif', 'positive': 'Positif', 'pos': 'Positif', '1': 'Positif',
                # VARIATION NEGATIVE
                'negatif': 'Negatif', 'negative': 'Negatif', 'neg': 'Negatif', '0': 'Negatif', '-1': 'Negatif',
                # VARIATION NEUTRAL
                'netral': 'Netral', 'neutral': 'Netral', 'neut': 'Netral'
            })
        )

        valid_labels = ['Positif', 'Negatif']
        df_cleaned = df_cleaned[df_cleaned['Sentimen'].isin(valid_labels)].copy() 
        
        if df_cleaned.empty:
            raise ValueError("Data kosong setelah filter label.")
        
        dataset_results = []
        for model_name in MODEL_OPTIONS:
            results = run_single_model_analysis(df_cleaned.copy(), model_name, dataset_name)
            dataset_results.append(results)
        
        if not dataset_results:
            raise Exception("Semua model gagal.")
            
        best_result = max(dataset_results, key=lambda x: x['accuracy'])
        
        global_best_model = best_result['model_obj']
        global_best_vectorizer = best_result['vectorizer_obj']
        global_best_preprocessor_type = best_result['prepro_type']
        
        root.after(0, on_analysis_complete, best_result, dataset_results)

    except Exception as e:
        import traceback; print(traceback.format_exc())
        root.after(0, on_analysis_error, e)

def close_manual_test_window():
    global manual_test_window
    if manual_test_window is not None and manual_test_window.winfo_exists():
        manual_test_window.destroy()
        manual_test_window = None

def prediksi_manual_toplevel():
    global manual_entry_uji, manual_lbl_hasil_uji
    if manual_entry_uji is None or manual_lbl_hasil_uji is None: return
    input_text = manual_entry_uji.get("1.0", tk.END).strip()
    if not input_text:
        messagebox.showwarning("Peringatan", "Input kosong."); return
    if not global_best_model:
        messagebox.showerror("Error", "Model belum siap."); return

    try:
        processed_text = ""
        prepro_type = global_best_preprocessor_type
        if prepro_type == 'standard': processed_text = preprocess_standard(input_text)
        elif prepro_type == 'tokenize': processed_text = preprocess_tokenize(input_text)
        elif prepro_type == 'w2v_ft': processed_text = preprocess_w2v_ft(input_text)
        elif prepro_type == 'svm_custom': processed_text = preprocess_svm_tfidf_custom(input_text)
        elif prepro_type == 'w2v_svm': processed_text = preprocess_svm_w2v_extended(input_text)
        else: processed_text = preprocess_standard(input_text) 
            
        X_input = None
        if isinstance(global_best_vectorizer, (CountVectorizer, TfidfVectorizer)):
            X_input = global_best_vectorizer.transform([processed_text])
        elif isinstance(global_best_vectorizer, (Word2Vec, FastText)):
            tokens = processed_text.split() if isinstance(processed_text, str) else processed_text
            vec = vectorize_comments([tokens], global_best_vectorizer, 100)
            X_input = vec
        else: messagebox.showinfo("Info", "Vectorizer tidak support manual."); return

        pred = global_best_model.predict(X_input)[0]
        color = "green" if pred=="Positif" else "red" if pred=="Negatif" else "blue"
        manual_lbl_hasil_uji.config(text=f"Hasil Prediksi: {pred}", foreground=color)
    except Exception as e: messagebox.showerror("Error", f"Gagal: {e}")

def reset_manual_test_toplevel():
    if manual_entry_uji: manual_entry_uji.delete("1.0", tk.END)
    if manual_lbl_hasil_uji: manual_lbl_hasil_uji.config(text="Hasil Prediksi: Netral", foreground="gray")

def show_manual_test_window():
    global manual_test_window, manual_entry_uji, manual_lbl_hasil_uji
    if manual_test_window is not None and manual_test_window.winfo_exists(): manual_test_window.lift(); return
    if not global_best_model: messagebox.showerror("Error", "Jalankan analisis dulu."); return
        
    manual_test_window = tk.Toplevel(root)
    manual_test_window.title("Uji Manual")
    manual_test_window.geometry("550x300")
    manual_test_window.resizable(False, False)
    manual_test_window.attributes("-topmost", True)
    frame_main = ttk.Frame(manual_test_window, padding="15"); frame_main.pack(fill=tk.BOTH, expand=True)
    ttk.Label(frame_main, text="Masukkan Komentar", font=("Segoe UI", 11, "bold")).pack(pady=5)
    manual_entry_uji = tk.Text(frame_main, height=3, width=60); manual_entry_uji.pack(side=tk.TOP, padx=5, fill=tk.X, expand=True)
    frame_kontrol_uji = ttk.Frame(frame_main); frame_kontrol_uji.pack(pady=10)
    ttk.Button(frame_kontrol_uji, text="Cek", command=prediksi_manual_toplevel, width=15).pack(side=tk.LEFT, padx=10)
    ttk.Button(frame_kontrol_uji, text="Reset", command=reset_manual_test_toplevel, width=15).pack(side=tk.LEFT, padx=10)
    manual_lbl_hasil_uji = ttk.Label(frame_main, text="Hasil Prediksi: Netral", font=("Segoe UI", 13, "bold"), foreground="gray")
    manual_lbl_hasil_uji.pack(pady=10)
    manual_test_window.transient(root)

# FUNGSI TAMBAHAN (Tombol Peringkat Model)

def show_rankings_window():
    if not global_all_results:
        messagebox.showwarning("Info", "Belum ada hasil analisis. Silakan jalankan analisis terlebih dahulu.")
        return
    show_all_results_table(global_all_results)

def reset_gui_state():
    run_button.config(state="normal"); dataset_combo.config(state="readonly")
    btn_show_rankings.config(state="disabled")

def reset_result_labels():
    acc_label.config(text="Akurasi: ...")
    best_model_label.config(text="Model Terbaik: -")
    precision_label.config(text="Presisi: -"); recall_label.config(text="Recall: -"); f1_label.config(text="F1-Score: -")

def clear_graphs():
    global canvas_cm, canvas_dist, canvas_pie
    for canvas in [canvas_dist, canvas_cm, canvas_pie]:
        if canvas: canvas.get_tk_widget().destroy()
    canvas_dist = canvas_cm = canvas_pie = None

def plot_sentiment_distribution_gui(y_data):
    global canvas_dist
    if canvas_dist: canvas_dist.get_tk_widget().destroy()
    fig1, ax1 = plt.subplots(figsize=(4, 3.5))
    order = sorted([l for l in y_data.unique() if l in ['Positif', 'Negatif']])
    sns.countplot(x=y_data, ax=ax1, palette="viridis", order=order)
    ax1.set_title("Distribusi Data", fontsize=10)
    fig1.tight_layout()
    canvas_dist = FigureCanvasTkAgg(fig1, master=frame_grafik_kiri)
    canvas_dist.draw(); canvas_dist.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def plot_best_model_accuracy_gui(best_result):
    global canvas_pie
    if canvas_pie: canvas_pie.get_tk_widget().destroy()
    accuracy = best_result['accuracy']; model_name = best_result['model_name']
    sizes = [accuracy, 1 - accuracy]
    labels = [f'{model_name.split(" ")[0]} ({accuracy*100:.1f}%)', 'Salah']
    colors = ['#66b3ff', '#ff9999']
    fig_pie, ax_pie = plt.subplots(figsize=(4, 3.5))
    ax_pie.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors,
            wedgeprops={'edgecolor': 'black', 'linewidth': 0.5}, textprops={'fontsize': 8})
    ax_pie.set_title("Akurasi Terbaik", fontsize=10, fontweight='bold')
    fig_pie.tight_layout()
    canvas_pie = FigureCanvasTkAgg(fig_pie, master=frame_grafik_tengah)
    canvas_pie.draw(); canvas_pie.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def plot_confusion_matrix_gui(cm, labels, model_name):
    global canvas_cm
    if canvas_cm: canvas_cm.get_tk_widget().destroy()
    fig2, ax2 = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=labels, yticklabels=labels, annot_kws={"size": 8})
    ax2.set_title(f" ({model_name.split(' ')[0]})", fontsize=10)
    fig2.tight_layout()
    canvas_cm = FigureCanvasTkAgg(fig2, master=frame_grafik_kanan)
    canvas_cm.draw(); canvas_cm.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def update_status(message): acc_label.config(text=message)

def on_analysis_complete(best_result, all_results):
    global global_all_results
    global_all_results = all_results # Simpan hasil untuk tombol peringkat

    acc = best_result["accuracy"]; report = best_result["report"]
    cm = best_result["cm"]; labels = best_result["labels"]
    y_data = best_result["y_data_for_plot"]; model_name = best_result["model_name"]
    
    acc_label.config(text=f"Akurasi: {acc*100:.2f}%")
    best_model_label.config(text=f"Model Terbaik: {model_name}")
    precision_label.config(text=f"Presisi: {report['weighted avg']['precision']:.2f}")
    recall_label.config(text=f"Recall: {report['weighted avg']['recall']:.2f}")
    f1_label.config(text=f"F1-Score: {report['weighted avg']['f1-score']:.2f}")
    
    clear_graphs()
    plot_sentiment_distribution_gui(y_data)
    plot_best_model_accuracy_gui(best_result)
    plot_confusion_matrix_gui(cm, labels, model_name)
    show_all_results_table(all_results)
    
    reset_gui_state()
    btn_show_manual_test.config(state="normal")
    btn_show_rankings.config(state="normal") 
    
def on_analysis_error(error):
    messagebox.showerror("Error", f"Terjadi kesalahan:\n{error}")
    update_status("Error."); reset_gui_state(); 
    btn_show_manual_test.config(state="disabled")
    btn_show_rankings.config(state="disabled")

def show_all_results_table(all_results):
    toplevel = tk.Toplevel(root)
    toplevel.title(f"Hasil - {all_results[0]['dataset_name']}")
    toplevel.geometry("900x500")
    tree_frame = ttk.Frame(toplevel); tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    columns = ('Model', 'Akurasi', 'Presisi', 'Recall', 'F1-Score')
    tree = ttk.Treeview(tree_frame, columns=columns, show='headings')
    for col in columns: tree.heading(col, text=col)
    tree.column('Model', width=200, anchor=tk.W)
    for col in columns[1:]: tree.column(col, width=100, anchor=tk.CENTER)
    sorted_results = sorted(all_results, key=lambda x: x['accuracy'], reverse=True)
    for i, res in enumerate(sorted_results):
        tag = ('best',) if i == 0 else ()
        tree.insert('', tk.END, tags=tag, values=(
            res['model_name'], f"{res['accuracy']*100:.2f}%",
            f"{res['report']['weighted avg']['precision']:.2f}",
            f"{res['report']['weighted avg']['recall']:.2f}",
            f"{res['report']['weighted avg']['f1-score']:.2f}"
        ))
    tree.tag_configure('best', background='#aaffaa', font=('Arial', 10, 'bold'))
    tree.pack(fill=tk.BOTH, expand=True)

def on_closing():
    close_manual_test_window(); plt.close('all'); root.destroy(); os._exit(0)

def start_analysis_thread():
    run_button.config(state="disabled"); dataset_combo.config(state="disabled")
    btn_show_rankings.config(state="disabled")
    update_status("Menganalisis..."); reset_result_labels(); clear_graphs()
    threading.Thread(target=run_full_analysis_worker, daemon=True).start()

if __name__ == "__main__":
    load_resources()
    root = tk.Tk()
    root.title("Aplikasi Analisis Sentimen")
    root.geometry("1100x800") 
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    frame_utama = ttk.Frame(root, padding="10"); frame_utama.pack(pady=10, padx=10, expand=True, fill='both')
    
    frame_atas = ttk.Frame(frame_utama, padding="5"); frame_atas.pack(fill=tk.X)
    ttk.Label(frame_atas, text="Dashboard Analisis Sentimen", font=("Segoe UI", 16, "bold")).pack(pady=5)
    
    frame_ctrl = ttk.Frame(frame_atas); frame_ctrl.pack(pady=10)
    ttk.Label(frame_ctrl, text="Pilih Dataset:").pack(side=tk.LEFT, padx=5)
    dataset_combo = ttk.Combobox(frame_ctrl, values=list(DATASET_GROUPS.keys()), state="readonly", width=40)
    if DATASET_GROUPS: dataset_combo.current(0)
    dataset_combo.pack(side=tk.LEFT, padx=5)
    run_button = ttk.Button(frame_ctrl, text="Jalankan Analisis", command=start_analysis_thread, width=20)
    run_button.pack(side=tk.LEFT, padx=10)
    
    btn_show_manual_test = ttk.Button(frame_ctrl, text="Uji Manual", command=show_manual_test_window, state="disabled", width=20)
    btn_show_manual_test.pack(side=tk.LEFT, padx=10)

    # TOMBOL BARU: LIHAT PERINGKAT MODEL
    btn_show_rankings = ttk.Button(frame_ctrl, text="Lihat Peringkat Model", command=show_rankings_window, state="disabled", width=20)
    btn_show_rankings.pack(side=tk.LEFT, padx=10)

    ttk.Separator(frame_utama, orient='horizontal').pack(fill='x', padx=5, pady=5)
    
    frame_res = ttk.Frame(frame_utama, padding="5"); frame_res.pack(fill=tk.X)
    frame_res.columnconfigure((0,1,2,3,4), weight=1)
    best_model_label = ttk.Label(frame_res, text="Model Terbaik: -", font=("Segoe UI", 11, "bold")); best_model_label.grid(row=0, column=0)
    acc_label = ttk.Label(frame_res, text="Akurasi: -", font=("Segoe UI", 11, "bold"), foreground="blue"); acc_label.grid(row=0, column=1)
    precision_label = ttk.Label(frame_res, text="Presisi: -"); precision_label.grid(row=0, column=2)
    recall_label = ttk.Label(frame_res, text="Recall: -"); recall_label.grid(row=0, column=3)
    f1_label = ttk.Label(frame_res, text="F1-Score: -"); f1_label.grid(row=0, column=4)

    ttk.Separator(frame_utama, orient='horizontal').pack(fill='x', padx=5, pady=5)
    
    frame_bot = ttk.Frame(frame_utama, padding="5"); frame_bot.pack(fill=tk.BOTH, expand=True)
    frame_grafik_kiri = ttk.LabelFrame(frame_bot, text="Distribusi Data", padding=5)
    frame_grafik_kiri.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
    frame_grafik_tengah = ttk.LabelFrame(frame_bot, text="Performa Terbaik", padding=5)
    frame_grafik_tengah.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
    frame_grafik_kanan = ttk.LabelFrame(frame_bot, text="Matriks Kebingungan", padding=5)
    frame_grafik_kanan.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
    
    reset_result_labels()
    root.mainloop()