📊 Sentiment Analysis Dashboard: E-Commerce & Social Media
Aplikasi berbasis desktop yang dirancang untuk melakukan analisis sentimen otomatis pada berbagai dataset dari platform digital seperti YouTube, Instagram, dan Twitter. Proyek ini mengintegrasikan teknik Machine Learning tingkat lanjut dengan antarmuka grafis (GUI) untuk memudahkan pengolahan data bahasa alami (NLP).

🌟 Fitur Unggulan
🤖 Hybrid Ensemble Model: Menggunakan teknik Soft Voting yang menggabungkan kekuatan Multinomial Naive Bayes dan Logistic Regression untuk mencapai performa prediksi optimal dengan Vektorisasi TF-IDF dan Countvectorizer.

🛠️ Robust Preprocessing Pipeline:

Normalisasi Slang: Mengubah bahasa gaul/alay menjadi kata baku menggunakan kamus kustom.

Emoji Intelligence: Konversi emoji menjadi deskripsi teks bahasa Indonesia.

Negation Handling: Menangani konteks kalimat negatif agar tidak disalahpahami oleh model.

Stopwords Removal: Menggunakan gabungan NLTK dan daftar kata kustom.

📈 Interactive Dashboard: Visualisasi real-time untuk distribusi sentimen, akurasi model (Pie Chart), dan Confusion Matrix menggunakan Matplotlib & Seaborn.

⚖️ Class Balancing: Implementasi SMOTE (Synthetic Minority Over-sampling Technique) untuk menangani dataset yang tidak seimbang.

🧪 Manual Testing: Fitur uji coba mandiri di mana pengguna dapat memasukkan teks bebas untuk melihat prediksi sentimen dan probabilitas skornya.

🛠️ Tech Stack
Programming Language: Python 3.x

GUI Framework: Tkinter (Standard Library)

Data Processing: Pandas, NumPy, Scikit-Learn

NLP Libraries: NLTK, Emoji, Imbalanced-learn

Visualization: Matplotlib, Seaborn

📂 Struktur Dataset
Aplikasi mendukung pengolahan data dari berbagai sumber:

IndoNLU Benchmark

Otomotif (YouTube): BYD Seal, Wuling Air EV, Aion Hyptec HT, Denza D9.

Cyberbullying (Instagram)

Cellular Provider (Twitter)

🚀 Panduan Instalasi
Persiapan:
Pastikan Python sudah terinstal. Instal semua dependensi yang diperlukan:

Bash
pip install pandas scikit-learn matplotlib seaborn nltk emoji imbalanced-learn openpyxl tqdm
Aset Tambahan:
Pastikan file slangwords.txt dan stopwords.txt tersedia di folder yang sama dengan skrip utama.

Jalankan Aplikasi:

Bash
python main_analysis.py
📖 Alur Kerja Sistem
Data Loading: Membaca file Excel/CSV dan melakukan standarisasi nama kolom.

Cleaning: Menghapus noise, normalisasi teks, dan penanganan negasi.

Vectorization: Mengubah teks menjadi angka menggunakan TF-IDF atau Count Vectorizer.

Training: Melatih 6 kombinasi model berbeda secara paralel.

Selection: Memilih model dengan akurasi tertinggi sebagai model utama untuk fitur "Uji Manual".
