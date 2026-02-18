import os
import requests
import pandas as pd
import io
from openpyxl.styles import Font, Border, Side

# Konfigurasi
BASE_PATH = r"C:\Users\LENOVO\OneDrive\Documents\Skripsi\Program Skripsi\Fix 2 Program Skripsi"
URL_INDONLU = "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/train_preprocess.tsv"
OUTPUT_FILENAME = "indonlu_sentiment.xlsx"

def download_and_process():
    print("Sedang mendownload dataset...")
    
    try:
        # Ambil data dari URL
        response = requests.get(URL_INDONLU)
        response.raise_for_status()
        
        # Baca format TSV
        df = pd.read_csv(
            io.StringIO(response.text), 
            sep='\t', 
            header=None, 
            names=['Komentar', 'Sentimen'],
            engine='python',
            on_bad_lines='skip'
        )
        df['Komentar'] = df['Komentar'].astype(str)

        # Simpan ke Excel dengan formatting
        full_path = os.path.join(BASE_PATH, OUTPUT_FILENAME)
        print("Sedang memproses format Excel...")

        with pd.ExcelWriter(full_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Sheet1')
            
            workbook = writer.book
            worksheet = writer.sheets['Sheet1']
            
            # Style: 
            bold_font = Font(bold=True)
            thin_border = Border(
                left=Side(style='thin'), right=Side(style='thin'), 
                top=Side(style='thin'), bottom=Side(style='thin')
            )
            
            # Terapkan border ke semua sel & header tebal
            for row in range(1, worksheet.max_row + 1):
                for col in range(1, worksheet.max_column + 1):
                    cell = worksheet.cell(row=row, column=col)
                    cell.border = thin_border
                    
                    if row == 1:
                        cell.font = bold_font

            # Atur lebar kolom
            worksheet.column_dimensions['A'].width = 80 
            worksheet.column_dimensions['B'].width = 15 

        print(f"Sukses. File tersimpan: {full_path}")
        print(f"Total baris: {len(df)}")

    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

if __name__ == "__main__":
    if not os.path.exists(BASE_PATH):
        os.makedirs(BASE_PATH)
    download_and_process()