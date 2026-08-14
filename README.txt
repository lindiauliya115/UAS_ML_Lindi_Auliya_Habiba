UAS PEMBELAJARAN MESIN 2 - LINDI AULIYA HABIBA
NIM: 452024618089
Program Studi Teknik Informatika
Universitas Darussalam Gontor

TOPIK
Handwritten Digit Classification Using Convolutional Neural Networks: Effects of Dropout and Learning Rate

ISI FOLDER
1. 452024618089 - Lindi Auliya Habiba.pdf   -> paper final IEEE Conference A4 (3 halaman)
2. 452024618089 - Lindi Auliya Habiba.tex   -> source LaTeX
3. UAS_ML_Colab_Lindi_Auliya_Habiba.ipynb  -> notebook Google Colab
4. experiment_ml.py                          -> source eksperimen Python
5. metrics_ml.csv                            -> hasil semua eksperimen
6. per_class_metrics.csv                     -> metrik per kelas untuk model terbaik
7. dataset_info.json                         -> informasi dataset dan pembagian data
8. summary.json                              -> ringkasan hasil dan error analysis
9. digit_samples.png                         -> contoh dataset
10. training_curves.png                      -> kurva training dan validation
11. confusion_matrix.png                     -> confusion matrix model terbaik
12. misclassified_examples.png               -> lima sampel yang salah diprediksi
13. class_distribution.png                   -> distribusi train/validation/test

DESAIN EKSPERIMEN
E1: Logistic Regression baseline
E2: CNN, LR=0.001, dropout=0.00
E3: CNN, LR=0.001, dropout=0.30
E4: CNN, LR=0.0005, dropout=0.30
CNN: Adam, batch size 64, cross-entropy, 35 epoch
Random seed: 42
Split stratified: 70% train / 15% validation / 15% test

HASIL UTAMA
Model terbaik: E3
Accuracy: 0.981481 (98.15%)
Macro Precision: 0.982487 (98.25%)
Macro Recall: 0.980912 (98.09%)
Macro F1: 0.980808 (98.08%)
Total salah prediksi: 5 dari 270 test image
Error terbanyak berasal dari kelas 8 (4 error).

CARA MENJALANKAN DI GOOGLE COLAB
1. Buka colab.research.google.com
2. File > Upload notebook
3. Pilih UAS_ML_Colab_Lindi_Auliya_Habiba.ipynb
4. Runtime > Run all
5. Setelah selesai, cek metrics_ml.csv dan gambar hasil yang dihasilkan notebook.

PAPER
Paper menggunakan:
\documentclass[conference,a4paper]{IEEEtran}
Ukuran PDF terverifikasi: 595.276 x 841.89 pt (A4)
Jumlah halaman: 3 (maksimal UAS: 5)
