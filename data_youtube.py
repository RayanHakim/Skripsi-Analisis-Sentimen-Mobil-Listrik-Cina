import pandas as pd
from youtube_comment_downloader import YoutubeCommentDownloader
import traceback

video_url = "https://youtu.be/Pc65a1OeSpI?si=SL91gEHOUrknJa8J"
output_filename = "youtube_wuling2 belum rapi.csv"

print(" Program Scraping Komentar YouTube ")
print("-" * 60)
print(f" Mengambil komentar dari video: {video_url}")

downloader = YoutubeCommentDownloader()
comments_data = []

try:
    # Ambil komentar, urut berdasarkan relevansi (sort_by=0)
    comment_generator = downloader.get_comments_from_url(video_url, sort_by=0)

    limit = 2000  # jumlah maksimum komentar yang ingin diambil
    count = 0

    for comment in comment_generator:
        try:
            comments_data.append({
                "Nama": comment.get("author"),
                "Komentar": comment.get("text"),
                "Waktu": comment.get("time"),
                "Like": comment.get("votes")
            })
            count += 1

            # tampilkan progress setiap 100 komentar
            if count % 100 == 0:
                print(f" {count} komentar berhasil diambil...")

            # hentikan jika sudah mencapai batas
            if count >= limit:
                print(f" Batas {limit} komentar tercapai. Pengambilan dihentikan.")
                break

        except Exception as e_inner:
            print(f" Gagal parsing satu komentar: {e_inner}")
            continue

    if not comments_data:
        print(" Tidak ada komentar ditemukan. Pastikan video memiliki komentar aktif.")
        exit()

    # Simpan ke CSV
    df = pd.DataFrame(comments_data)
    df.to_csv(output_filename, index=False, encoding="utf-8-sig")

    print("-" * 60)
    print(f" Selesai! Total komentar tersimpan: {len(df)}")
    print(f" File disimpan sebagai: {output_filename}")

except Exception as e:
    print(f" Terjadi kesalahan saat mengambil komentar: {e}")
    traceback.print_exc()
