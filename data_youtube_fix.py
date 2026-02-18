import pandas as pd
import sys

# Nama file input
file_input = "youtube_wuling2 belum rapi.csv"
    
# Nama file output 
file_output_excel = "youtube_wuling_airev_ridwan.xlsx"

print(f"Membaca file: {file_input}")

try:
    # 1. Baca file CSV dengan pemisah koma (,)
    df = pd.read_csv(file_input, delimiter=',', encoding='utf-8')
    print("Berhasil membaca data. Ini 5 baris pertama:")
    print(df.head())
    print("-" * 50)

    # 2. Simpan ke file Excel (.xlsx)
    df.to_excel(file_output_excel, index=False, sheet_name="Data Komentar")
    
    print(f"Berhasil! File Excel Worksheet disimpan sebagai: {file_output_excel}")

except FileNotFoundError:
    print(f"ERROR: File '{file_input}' tidak ditemukan.")
    print("Pastikan file tersebut ada di folder yang sama dengan script ini.")
except ModuleNotFoundError:
    print("ERROR: Module 'openpyxl' tidak ditemukan.")
    print("Silakan jalankan: pip install openpyxl")
except Exception as e:
    print(f"Terjadi error: {e}")
    sys.exit(1)

print("\n🎉 Konversi Selesai. 🎉")