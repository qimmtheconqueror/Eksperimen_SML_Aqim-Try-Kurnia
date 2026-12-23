# Eksperimen Customer Churn

Proyek MSML Aqim Try Kurnia menggunakan data contoh [IBM Telco Customer Churn](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/tree/master/data). CSV mentah memiliki 7.043 baris dan 21 kolom. Fitur mencakup layanan, kontrak, masa berlangganan, tagihan, dan atribut pelanggan. Target 'Churn' diubah menjadi 1 (berhenti) atau 0 (tetap). Ukuran data memungkinkan training cepat di CPU. Salinan lisensi Apache 2.0 terdapat di folder data mentah.

Sebelas tagihan kosong milik pelanggan dengan masa berlangganan nol bulan. Aturan preprocessing mengisi nilainya dengan nol dan mengeluarkan ID pelanggan. Split disusun secara stratifikasi dengan rasio 80:20 dan seed 42. Notebook memperagakan standardisasi dan one-hot encoding dari data latih. CSV bersih mempertahankan kategori asli agar pipeline model dapat mempelajari transformasi tersebut di setiap fold.

## Menjalankan ulang

    uv venv --python 3.12.7
    uv pip install -r requirements.txt
    uv run python preprocessing/automate_Aqim-Try-Kurnia.py
    uv run python preprocessing/automate_Aqim-Try-Kurnia.py --validate-only

Buka 'preprocessing/Eksperimen_Aqim-Try-Kurnia.ipynb' dengan kernel environment tersebut untuk melihat eksperimen berdasarkan template resmi. Workflow 'Preprocessing dataset' menjalankan script dan memublikasikan split yang lolos validasi sebagai artefak 'telco-preprocessed'.
