# Tugas Besar 2 IF3070 - Dasar Intelegensi Artifisial

Kelompok 27 - Natural Stupidity

Wilson / 18223012

Mochamad Ikhbar Adiwinangun / 18223050

Darryl Rizqi Ramadhan / 18223084

Derick Amadeus Budiono / 18223090

Repository ini berisi implementasi algoritma Machine Learning From Scratch. Proyek ini bertujuan untuk menyelesaikan permasalahan klasifikasi pada dataset deteksi fraud.

## Algoritma yang Diimplementasikan
1.  Logistic Regression (dengan optimasi Gradient Descent)
2.  K-Nearest Neighbors (KNN)
3.  Decision Tree (Algoritma C4.5 dan CART)

## Struktur Folder
* `Datasets/` : Berisi dataset untuk training dan testing (`train.csv`, `test.csv`, dan `sample_submission.csv`).
* `src/` : Folder utama Source Code.
    * `IF3070_Dasar_Intelegensi_Artifisial_27.ipynb` : Notebook utama.
    * `models/` : Berisi implementasi algoritma (`logistic.py`, `knn.py`, `dtl_c45.py`, `dtl_cart.py`).
    * `viz/` : Berisi modul visualisasi (`tree_viz.py`, `LogReg_viz.ipynb`) dan hasil animasi pelatihan model (file `.gif`).
* `docs/` : Folder berisi laporan.
    * `IF3070_Dasar_Intelegensi_Artifisial_27.ipynb` : Laporan Tugas Besar.

### Pembagian Tugas

| Nama | NIM | Tugas |
| :--- | :---: | :--- |
| Wilson | 18223012 | Tuning model, prepro |
| Mochamad Ikhbar Adiwinangun | 18223050 | Membuat model DTL, tuning |
| Darryl Rizki Ramadhan | 18223084 | Membuat model logreg dan KNN |
| Derick Amadeus Budiono | 18223090 | Tuning model, prepro, modifikasi model |
