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

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from imblearn.over_sampling import SMOTE

# Hide warning biar output bersih
warnings.filterwarnings('ignore')

# Set path otomatis ikut lokasi file skrip
BASE_PATH = os.getcwd() 

SLANG_FILE = "slangwords.txt"
STOPWORDS_FILE = "stopwords.txt"

# List file dataset per kategori
DATASET_GROUPS = {
    "IndoNLU": ["indonlu_sentiment.xlsx"],
    "AION HYPTEC HT": ["youtube_aion_hyptecht_fitra.xlsx", "youtube_aion_hyptecht_fitra_eri.xlsx"],
    "BYD SEAL": ["youtube_byd_seal_otodriver.xlsx", "youtube_byd_seal_ridwan.xlsx"],
    "DENZA D9": ["youtube_denza_d9_motomobi.xlsx", "youtube_denza_d9_ridwan.xlsx"],
    "WULING AIR EV": ["youtube_wuling_airev_otodriver.xlsx"],
    "GABUNGAN SEMUA MOBIL": [
        "youtube_aion_hyptecht_fitra.xlsx", "youtube_aion_hyptecht_fitra_eri.xlsx",
        "youtube_byd_seal_otodriver.xlsx", "youtube_byd_seal_ridwan.xlsx",
        "youtube_denza_d9_motomobi.xlsx", "youtube_denza_d9_ridwan.xlsx",
        "youtube_wuling_airev_otodriver.xlsx"
    ],
    "INSTAGRAM CYBERBULLYING": ["dataset_komentar_instagram_cyberbullying.csv"],
    "TWITTER PROVIDER": ["dataset_tweet_sentiment_cellular_service_provider.csv"]
}

# Variabel global GUI
root = None 
canvas_cm = None; canvas_dist = None; canvas_pie = None
global_best_model = None; global_best_vectorizer = None; global_best_preprocessor_type = None 
global_all_results = None 
manual_test_window = None; manual_entry_uji = None; manual_lbl_hasil_uji = None

# Variabel NLP
nltk_stopwords_indonesian = set()
nltk_stopwords_english = set()
FINAL_STOPWORDS = set()
NEGATION_WORDS = ["tidak", "bukan", "jangan", "kurang", "belum", "tak", "tiada", "anti", "ga", "gak", "gk"]
KAMUS_ALAY = {}
SLANG_PATTERN = None

def load_resources():
    # Load stopwords & kamus alay dari file
    global KAMUS_ALAY, SLANG_PATTERN, FINAL_STOPWORDS, nltk_stopwords_indonesian, nltk_stopwords_english
    try:
        nltk.download('stopwords', quiet=True); nltk.download('punkt', quiet=True)
        nltk_stopwords_indonesian = set(stopwords.words('indonesian'))
        nltk_stopwords_english = set(stopwords.words('english'))
    except: pass

    try:
        slang_path = os.path.join(BASE_PATH, SLANG_FILE)
        if os.path.exists(slang_path):
            with open(slang_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if content:
                    KAMUS_ALAY = ast.literal_eval(content)
            if KAMUS_ALAY:
                sorted_keys = sorted(KAMUS_ALAY.keys(), key=len, reverse=True)
                pattern_str = r'\b(' + '|'.join(map(re.escape, sorted_keys)) + r')\b'
                SLANG_PATTERN = re.compile(pattern_str)
    except: pass

    try:
        stopwords_path = os.path.join(BASE_PATH, STOPWORDS_FILE)
        custom_stopwords = set()
        if os.path.exists(stopwords_path):
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                custom_stopwords = set(line.strip() for line in f if line.strip())
        FINAL_STOPWORDS = nltk_stopwords_indonesian.union(nltk_stopwords_english).union(custom_stopwords)
        for nw in NEGATION_WORDS:
            if nw in FINAL_STOPWORDS: FINAL_STOPWORDS.remove(nw)     
    except:
        FINAL_STOPWORDS = nltk_stopwords_indonesian.union(nltk_stopwords_english)

tqdm.pandas(desc="Memproses")

# Opsi model yg mau dites
MODEL_OPTIONS = [
    "LR + TF-IDF", "LR + CountVec",
    "NB + TF-IDF", "NB + CountVec",
    "Ensemble + TF-IDF", "Ensemble + CountVec"
]

# Ganti kata alay jadi baku
def normalize_slang(text):
    if SLANG_PATTERN: return SLANG_PATTERN.sub(lambda x: KAMUS_ALAY[x.group(0)], text)
    return ' '.join([KAMUS_ALAY.get(w, w) for w in text.split()])

# Ubah emoji jadi teks
def handle_emoji(text):
    return emoji.demojize(text, language='id', delimiters=(" emoji ", " ")).replace("_", " ")

# Hapus link & mention
def clean_base(text):
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    return re.sub(r'\@\w+|\#\w+', '', text) 

# Handle kata negasi (tidak_suka)
def handle_negation(text):
    words = text.split(); new_words = []; skip = False
    for i, w in enumerate(words):
        if skip: skip = False; continue
        if w in NEGATION_WORDS:
            if i+1 < len(words): new_words.append(f"{w}_{words[i+1]}"); skip = True
            else: new_words.append(w)
        else: new_words.append(w)
    return ' '.join(new_words)

# Preprocessing umum
def preprocess_standard(text, stopword_set=FINAL_STOPWORDS):
    text = str(text).lower()
    text = clean_base(text); text = handle_emoji(text); text = normalize_slang(text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    text = handle_negation(text)
    return ' '.join([w for w in text.split() if w not in stopword_set])

# Preprocessing buat NB (tokenized)
def preprocess_tokenize(text, stopword_set=FINAL_STOPWORDS):
    text = str(text).lower()
    text = clean_base(text); text = handle_emoji(text); text = normalize_slang(text)
    text = re.sub(r'\d+', '', text); text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = handle_negation(text)
    return " ".join([w for w in word_tokenize(text) if w not in stopword_set])

# Fungsi training & testing per model
def run_single_model_analysis(df, model_name, dataset_name):
    y = df['Sentimen']
    y_plot = y
    
    is_ens = "Ensemble" in model_name
    lbls = sorted(y.unique())
    
    root.after(0, lambda: update_status(f"Sedang Memproses {model_name}..."))
    
    acc = 0.0; report = {}; cm = None
    ret_vec = None; ret_model = None; ret_pre = None

    try: 
        if is_ens:
            # Setup Ensemble (LR + NB)
            X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
            ret_pre = 'standard'
            
            vec_type = ""
            if "TF-IDF" in model_name: vec_type = "tfidf"
            elif "CountVec" in model_name: vec_type = "count"

            idx_tr, idx_te, y_tr, y_te = train_test_split(df.index, y, test_size=0.2, random_state=42)
            X_tr = X.loc[idx_tr]; X_te = X.loc[idx_te]
            
            vectorizer = None
            if vec_type == "tfidf": vectorizer = TfidfVectorizer(max_features=5000)
            elif vec_type == "count": vectorizer = CountVectorizer(max_features=5000)
            
            X_tr_vec = vectorizer.fit_transform(X_tr)
            X_te_vec = vectorizer.transform(X_te)
            ret_vec = vectorizer

            # SMOTE biar data imbang
            min_s = y_tr.value_counts().min()
            kn = min(min_s - 1, 5)
            if kn > 0:
                sm = SMOTE(random_state=42, k_neighbors=kn)
                try: X_tr_res, y_tr_res = sm.fit_resample(X_tr_vec, y_tr)
                except: X_tr_res, y_tr_res = X_tr_vec, y_tr
            else: X_tr_res, y_tr_res = X_tr_vec, y_tr

            # Train LR & NB
            clf1 = LogisticRegression(max_iter=1000)
            clf2 = MultinomialNB() 
            clf1.fit(X_tr_res, y_tr_res)
            clf2.fit(X_tr_res, y_tr_res)

            p1 = clf1.predict(X_te_vec)
            p2 = clf2.predict(X_te_vec)

            # Voting hasil
            final_pred = []
            for i in range(len(y_te)):
                votes = [p1[i], p2[i]]
                final_pred.append(Counter(votes).most_common(1)[0][0])
            
            acc = accuracy_score(y_te, final_pred)
            report = classification_report(y_te, final_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_te, final_pred, labels=lbls)
            ret_model = (clf1, clf2, "ensemble") 

        else:
            # Model Tunggal
            vec = None; pre = ''; model = None 
            if "CountVec" in model_name:
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                pre = 'standard'
                vec = CountVectorizer(max_features=5000)
                if "LR" in model_name: model = LogisticRegression(max_iter=2000)
                elif "NB" in model_name: model = MultinomialNB()
            
            elif "TF-IDF" in model_name: 
                if "NB" in model_name: pre = 'tokenize'
                else: pre = 'standard'
                X = df['Komentar'].astype(str).progress_apply(preprocess_standard)
                vec = TfidfVectorizer(max_features=5000)
                if "LR" in model_name: model = LogisticRegression(max_iter=2000)
                elif "NB" in model_name: model = MultinomialNB()
            
            else: raise ValueError(f"Unknown: {model_name}")

            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            X_tr_rdy = vec.fit_transform(X_tr)
            X_te_rdy = vec.transform(X_te)

            min_s = y_tr.value_counts().min()
            kn = min(min_s - 1, 5) 
            if kn > 0:
                sm = SMOTE(random_state=42, k_neighbors=kn)
                try: X_tr_res, y_tr_res = sm.fit_resample(X_tr_rdy, y_tr)
                except: X_tr_res, y_tr_res = X_tr_rdy, y_tr
            else: X_tr_res, y_tr_res = X_tr_rdy, y_tr

            model.fit(X_tr_res, y_tr_res)
            y_pred = model.predict(X_te_rdy)
            
            acc = accuracy_score(y_te, y_pred)
            report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_te, y_pred, labels=lbls)
            ret_model = model; ret_pre = pre; ret_vec = vec

    except Exception as e: print(f"Err {model_name}: {e}")
        
    return {
        "dataset_name": dataset_name, "model_name": model_name, "is_ensemble": is_ens, 
        "accuracy": acc, "report": report, "cm": cm, "labels": lbls,
        "y_data_for_plot": y_plot, "model_obj": ret_model,
        "vectorizer_obj": ret_vec, "prepro_type": ret_pre
    }

# Standarisasi nama kolom biar seragam
def standardize_columns(df):
    cols = df.columns.astype(str).str.lower()
    mapping = {}
    
    # Cari kolom text
    for col in df.columns:
        low = str(col).lower()
        if any(x in low for x in ['comment', 'text', 'content', 'tweet', 'kalimat', 'review', 'ulasan']):
            mapping[col] = 'Komentar'
            break
            
    # Cari kolom label
    for col in df.columns:
        low = str(col).lower()
        if any(x in low for x in ['sentiment', 'label', 'kelas', 'category', 'sentimen']):
            mapping[col] = 'Sentimen'
            break
            
    if mapping: df = df.rename(columns=mapping)
    return df

# Worker utama analisis
def run_full_analysis_worker():
    global global_best_model, global_best_vectorizer, global_best_preprocessor_type
    
    root.after(0, close_manual_test_window)
    sel_grp = dataset_combo.get()
    
    if not sel_grp:
        root.after(0, lambda: messagebox.showwarning("Peringatan", "Pilih dataset terlebih dahulu!")); root.after(0, reset_gui_state); return

    files = DATASET_GROUPS.get(sel_grp, [])
    
    try:
        root.after(0, lambda: update_status(f"Memuat {sel_grp}..."))
        dfs = []
        for fn in files:
            fp = os.path.join(BASE_PATH, fn)
            if os.path.exists(fp):
                try:
                    if fn.endswith('.csv'): tmp = pd.read_csv(fp, encoding='utf-8', on_bad_lines='skip')
                    elif fn.endswith('.tsv'): tmp = pd.read_csv(fp, sep='\t', encoding='utf-8', on_bad_lines='skip')
                    else: tmp = pd.read_excel(fp)
                    dfs.append(standardize_columns(tmp))
                except: pass
            else:
                print(f"File tidak ditemukan: {fp}")
        
        if not dfs: raise FileNotFoundError(f"File dataset tidak ditemukan di folder: {BASE_PATH}")
        df = pd.concat(dfs, ignore_index=True)

        raw_count = len(df) 
        
        if 'Komentar' not in df.columns or 'Sentimen' not in df.columns: 
            raise ValueError(f"Kolom Wajib (Komentar, Sentimen) tidak ditemukan. Kolom yang ada: {list(df.columns)}")

        df_cln = df.dropna(subset=['Komentar', 'Sentimen']).copy() 
        df_cln.loc[:, 'Sentimen'] = (
            df_cln['Sentimen'].astype(str).str.strip().str.lower()
            .replace({'positif':'Positif','positive':'Positif','pos':'Positif','1':'Positif',
                      'negatif':'Negatif','negative':'Negatif','neg':'Negatif','0':'Negatif','-1':'Negatif',
                      'netral':'Netral','neutral':'Netral','neut':'Netral'})
        )
        df_cln = df_cln[df_cln['Sentimen'].isin(['Positif', 'Negatif'])].copy() 
        
        if df_cln.empty: raise ValueError("Data kosong setelah filter (Tidak ada label Positif/Negatif).")

        clean_count = len(df_cln)
        train_count = int(clean_count * 0.8)
        test_count = clean_count - train_count

        stats_text = f"Mentah: {raw_count} | Bersih: {clean_count} | Latih (80%): {train_count} | Uji (20%): {test_count}"
        root.after(0, lambda: stats_label.config(text=stats_text))
        
        res_list = []
        for m_name in MODEL_OPTIONS:
            res_list.append(run_single_model_analysis(df_cln.copy(), m_name, sel_grp))
        
        if not res_list: raise Exception("Analisis gagal total.")
        best = max(res_list, key=lambda x: x['accuracy'])
        
        global_best_model = best['model_obj']
        global_best_vectorizer = best['vectorizer_obj']
        global_best_preprocessor_type = best['prepro_type']
        
        root.after(0, on_analysis_complete, best, res_list)

    except Exception as e:
        import traceback; traceback.print_exc()
        root.after(0, on_analysis_error, e)

def close_manual_test_window():
    global manual_test_window
    if manual_test_window and manual_test_window.winfo_exists():
        manual_test_window.destroy(); manual_test_window = None

# Fungsi prediksi manual (Soft Voting buat Ensemble)
def prediksi_manual_toplevel():
    if not manual_entry_uji or not manual_lbl_hasil_uji: return
    txt = manual_entry_uji.get("1.0", tk.END).strip()
    if not txt: messagebox.showwarning("Peringatan", "Input kosong"); return
    if not global_best_model: messagebox.showerror("Error", "Model belum siap"); return

    try:
        # Preprocessing input
        proc = ""
        pt = global_best_preprocessor_type
        if pt == 'standard': proc = preprocess_standard(txt)
        elif pt == 'tokenize': proc = preprocess_tokenize(txt)
        else: proc = preprocess_standard(txt) 
            
        # Vectorize
        X_in = None
        if hasattr(global_best_vectorizer, "transform"):
            X_in = global_best_vectorizer.transform([proc])
        else: messagebox.showinfo("Info", "N/A"); return

        pred_label = ""; probs_str = ""

        # Cek tipe model
        if isinstance(global_best_model, tuple) and global_best_model[2] == "ensemble":
            clf1, clf2, _ = global_best_model
            
            # Ambil probabilitas
            prob1 = clf1.predict_proba(X_in)[0] 
            prob2 = clf2.predict_proba(X_in)[0]
            
            classes = clf1.classes_ 
            
            # Hitung rata-rata probabilitas
            avg_prob = (prob1 + prob2) / 2
            
            res_dict = {label: prob for label, prob in zip(classes, avg_prob)}
            
            pos_score = res_dict.get("Positif", 0) * 100
            neg_score = res_dict.get("Negatif", 0) * 100
            
            pred_label = "Positif" if pos_score > neg_score else "Negatif"
            probs_str = f"(Positif: {pos_score:.1f}% | Negatif: {neg_score:.1f}%)"

        else:
            if hasattr(global_best_model, "predict_proba"):
                probs = global_best_model.predict_proba(X_in)[0] 
                classes = global_best_model.classes_            
                res_dict = {label: prob for label, prob in zip(classes, probs)}
                
                pos_score = res_dict.get("Positif", 0) * 100
                neg_score = res_dict.get("Negatif", 0) * 100
                
                pred_label = "Positif" if pos_score > neg_score else "Negatif"
                probs_str = f"(Positif: {pos_score:.1f}% | Negatif: {neg_score:.1f}%)"
            else:
                pred = global_best_model.predict(X_in)[0]
                pred_label = pred
                probs_str = "(Probabilitas N/A)"

        col = "green" if pred_label == "Positif" else "red"
        manual_lbl_hasil_uji.config(text=f"Prediksi: {pred_label}\n{probs_str}", foreground=col)
        
    except Exception as e: messagebox.showerror("Error", str(e))

def reset_manual_test_toplevel():
    if manual_entry_uji: manual_entry_uji.delete("1.0", tk.END)
    if manual_lbl_hasil_uji: manual_lbl_hasil_uji.config(text="Prediksi: -", foreground="gray")

# GUI popup uji manual
def show_manual_test_window():
    global manual_test_window, manual_entry_uji, manual_lbl_hasil_uji
    if manual_test_window and manual_test_window.winfo_exists(): manual_test_window.lift(); return
    if not global_best_model: messagebox.showerror("Error", "Jalankan analisis dulu"); return
        
    manual_test_window = tk.Toplevel(root)
    manual_test_window.title("Uji Manual")
    manual_test_window.geometry("550x300")
    frame = ttk.Frame(manual_test_window, padding="15"); frame.pack(fill=tk.BOTH, expand=True)
    ttk.Label(frame, text="Masukkan Teks Komentar", font=("Segoe UI", 11, "bold")).pack(pady=5)
    manual_entry_uji = tk.Text(frame, height=3, width=60); manual_entry_uji.pack(fill=tk.X)
    btns = ttk.Frame(frame); btns.pack(pady=10)
    ttk.Button(btns, text="Cek Prediksi", command=prediksi_manual_toplevel).pack(side=tk.LEFT, padx=5)
    ttk.Button(btns, text="Reset", command=reset_manual_test_toplevel).pack(side=tk.LEFT, padx=5)
    manual_lbl_hasil_uji = ttk.Label(frame, text="Prediksi: -", font=("Segoe UI", 12, "bold"), foreground="gray", justify="center")
    manual_lbl_hasil_uji.pack(pady=10)

# GUI popup ranking
def show_rankings_window():
    if not global_all_results: return
    top = tk.Toplevel(root); top.title("Peringkat Model"); top.geometry("900x500")
    cols = ('Model', 'Akurasi', 'Presisi', 'Recall', 'F1-Score')
    tree = ttk.Treeview(top, columns=cols, show='headings')
    for c in cols: tree.heading(c, text=c)
    tree.column('Model', width=200); tree.pack(fill=tk.BOTH, expand=True)
    
    srt = sorted(global_all_results, key=lambda x: x['accuracy'], reverse=True)
    for i, r in enumerate(srt):
        tag = ('best',) if i==0 else ()
        tree.insert('', tk.END, tags=tag, values=(
            r['model_name'], f"{r['accuracy']*100:.2f}%",
            f"{r['report']['weighted avg']['precision']:.2f}",
            f"{r['report']['weighted avg']['recall']:.2f}",
            f"{r['report']['weighted avg']['f1-score']:.2f}"
        ))
    tree.tag_configure('best', background='#aaffaa')

def reset_gui_state():
    run_button.config(state="normal"); dataset_combo.config(state="readonly")
    btn_show_rankings.config(state="disabled")

def reset_result_labels():
    acc_label.config(text="Akurasi: ...")
    best_model_label.config(text="Terbaik: -")
    precision_label.config(text="Presisi: -"); recall_label.config(text="Recall: -"); f1_label.config(text="F1-Score: -")
    
    stats_label.config(text="Mentah: - | Bersih: - | Latih: - | Uji: -")

def clear_graphs():
    global canvas_cm, canvas_dist, canvas_pie
    for c in [canvas_dist, canvas_cm, canvas_pie]:
        if c: c.get_tk_widget().destroy()
    canvas_dist = canvas_cm = canvas_pie = None

def plot_sentiment_distribution_gui(y):
    global canvas_dist
    if canvas_dist: canvas_dist.get_tk_widget().destroy()
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.countplot(x=y, ax=ax, palette="viridis", order=sorted([l for l in y.unique() if l in ['Positif', 'Negatif']]))
    ax.set_title("Distribusi Data")
    fig.tight_layout()
    canvas_dist = FigureCanvasTkAgg(fig, master=frame_grafik_kiri)
    canvas_dist.draw(); canvas_dist.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def plot_best_model_accuracy_gui(res):
    global canvas_pie
    if canvas_pie: canvas_pie.get_tk_widget().destroy()
    acc = res['accuracy']
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.pie([acc, 1-acc], labels=[f'Benar', 'Salah'], autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'])
    ax.set_title("Akurasi Model Terbaik")
    fig.tight_layout()
    canvas_pie = FigureCanvasTkAgg(fig, master=frame_grafik_tengah)
    canvas_pie.draw(); canvas_pie.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def plot_confusion_matrix_gui(cm, lbls, name):
    global canvas_cm
    if canvas_cm: canvas_cm.get_tk_widget().destroy()
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=lbls, yticklabels=lbls)
    ax.set_title(f"Confusion Matrix: {name.split()[0]}")
    fig.tight_layout()
    canvas_cm = FigureCanvasTkAgg(fig, master=frame_grafik_kanan)
    canvas_cm.draw(); canvas_cm.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def update_status(msg): acc_label.config(text=msg)

def on_analysis_complete(best, all_res):
    global global_all_results
    global_all_results = all_res
    acc = best["accuracy"]; rep = best["report"]
    acc_label.config(text=f"Akurasi: {acc*100:.2f}%")
    best_model_label.config(text=f"Terbaik: {best['model_name']}")
    precision_label.config(text=f"Presisi: {rep['weighted avg']['precision']:.2f}")
    recall_label.config(text=f"Recall: {rep['weighted avg']['recall']:.2f}")
    f1_label.config(text=f"F1: {rep['weighted avg']['f1-score']:.2f}")
    
    clear_graphs()
    plot_sentiment_distribution_gui(best["y_data_for_plot"])
    plot_best_model_accuracy_gui(best)
    plot_confusion_matrix_gui(best["cm"], best["labels"], best["model_name"])
    
    reset_gui_state()
    btn_show_manual_test.config(state="normal")
    btn_show_rankings.config(state="normal") 

def on_analysis_error(err):
    messagebox.showerror("Error", str(err))
    update_status("Error"); reset_gui_state()

def on_closing():
    close_manual_test_window(); plt.close('all'); root.destroy(); os._exit(0)

# Main loop GUI
def start_analysis_thread():
    run_button.config(state="disabled"); dataset_combo.config(state="disabled")
    btn_show_rankings.config(state="disabled")
    update_status("Sedang Memproses..."); reset_result_labels(); clear_graphs()
    threading.Thread(target=run_full_analysis_worker, daemon=True).start()

if __name__ == "__main__":
    load_resources()
    root = tk.Tk(); root.title("Aplikasi Analisis Sentimen (Revisi Ensemble Soft Voting)"); root.geometry("1100x800")
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    main = ttk.Frame(root, padding="10"); main.pack(expand=True, fill='both')
    
    top = ttk.Frame(main); top.pack(fill=tk.X)
    ttk.Label(top, text="Dashboard Analisis Sentimen", font=("Segoe UI", 16, "bold")).pack(pady=5)
    
    ctrl = ttk.Frame(top); ctrl.pack(pady=10)
    ttk.Label(ctrl, text="Pilih Dataset:").pack(side=tk.LEFT)
    dataset_combo = ttk.Combobox(ctrl, values=list(DATASET_GROUPS.keys()), state="readonly", width=35)
    if DATASET_GROUPS: dataset_combo.current(0)
    dataset_combo.pack(side=tk.LEFT, padx=5)
    run_button = ttk.Button(ctrl, text="Mulai Analisis", command=start_analysis_thread); run_button.pack(side=tk.LEFT, padx=5)
    btn_show_manual_test = ttk.Button(ctrl, text="Uji Manual", command=show_manual_test_window, state="disabled"); btn_show_manual_test.pack(side=tk.LEFT, padx=5)
    btn_show_rankings = ttk.Button(ctrl, text="Lihat Peringkat", command=show_rankings_window, state="disabled"); btn_show_rankings.pack(side=tk.LEFT, padx=5)

    ttk.Separator(main, orient='horizontal').pack(fill='x', pady=5)
    
    res = ttk.Frame(main); res.pack(fill=tk.X)
    for i in range(5): res.columnconfigure(i, weight=1)
    
    best_model_label = ttk.Label(res, text="Terbaik: -", font=("Segoe UI", 10, "bold")); best_model_label.grid(row=0, column=0)
    acc_label = ttk.Label(res, text="Akurasi: -", font=("Segoe UI", 10, "bold"), foreground="blue"); acc_label.grid(row=0, column=1)
    precision_label = ttk.Label(res, text="Presisi: -"); precision_label.grid(row=0, column=2)
    recall_label = ttk.Label(res, text="Recall: -"); recall_label.grid(row=0, column=3)
    f1_label = ttk.Label(res, text="F1-Score: -"); f1_label.grid(row=0, column=4)

    stats_label = ttk.Label(res, text="Mentah: - | Bersih: - | Latih: - | Uji: -", font=("Segoe UI", 10, "bold"), foreground="darkgreen")
    stats_label.grid(row=1, column=0, columnspan=5, pady=10)
    

    ttk.Separator(main, orient='horizontal').pack(fill='x', pady=5)
    
    bot = ttk.Frame(main); bot.pack(fill=tk.BOTH, expand=True)
    frame_grafik_kiri = ttk.LabelFrame(bot, text="Distribusi Data"); frame_grafik_kiri.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
    frame_grafik_tengah = ttk.LabelFrame(bot, text="Akurasi Model"); frame_grafik_tengah.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
    frame_grafik_kanan = ttk.LabelFrame(bot, text="Confusion Matrix"); frame_grafik_kanan.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
    
    root.mainloop()