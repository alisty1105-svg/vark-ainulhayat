# Dashboard VARK SD Ainul Hayat

Aplikasi Streamlit untuk memetakan preferensi belajar siswa kelas IV, V, dan VI menggunakan instrumen adaptasi VARK 20 butir dan K-Means Clustering.

## File
- `app.py`: aplikasi dashboard.
- `requirements.txt`: dependensi Python.

## Cara menjalankan
1. Pastikan Python 3.10 atau lebih baru telah terpasang.
2. Buka terminal pada folder proyek.
3. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

5. Buka alamat lokal yang ditampilkan Streamlit di browser.
6. Unggah file Excel template SD Ainul Hayat. Aplikasi membaca sheet `Input_Data`.

## Format data
Kolom wajib:
- `ID_Siswa`
- `Kelas` (IV, V, atau VI)
- `Q01` sampai `Q20` (skor 1–5)

Skor VARK dihitung aplikasi:
- Visual = Q01–Q05
- Aural = Q06–Q10
- Read/Write = Q11–Q15
- Kinesthetic = Q16–Q20

## Catatan metodologis
- ID siswa dan kelas tidak menjadi fitur K-Means.
- Kandidat jumlah klaster diuji pada K=2 sampai K=6 (menyesuaikan jumlah data).
- Pemilihan K secara default menggunakan Silhouette Score tertinggi; tinjau juga Elbow, Davies-Bouldin Index, ukuran klaster, dan interpretasi substantif.
- Standardisasi Z-score tersedia sebagai opsi analisis sensitivitas. Default menggunakan skor mentah karena seluruh dimensi memiliki jumlah butir dan rentang yang sama.
- Dashboard tidak mengisi jawaban kosong secara otomatis.
- Gunakan kode anonim, bukan nama lengkap atau NISN siswa.
- Instrumen adaptasi perlu divalidasi dan diuji sebelum pengumpulan data utama.

## Logo sekolah
Logo resmi SD Ainul Hayat disimpan sebagai `logo_sd_ainul_hayat.webp` dan otomatis ditampilkan pada sidebar serta header dashboard. Jangan memindahkan file logo keluar dari folder yang sama dengan `app.py`.
