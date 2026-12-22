# P10B — Deteksi Fraud Transaksi dengan MLP (NumPy)

- **Nama:** Muhamad Arifin Hidayatullah
- **NIM:** 251552010046
- **Arsitektur:** MLP `16-8-4` (hidden `tanh`, output `sigmoid`), *weighted* BCE (`pos_weight = 18.1257`)
- **Hyperparameter:** `lr = 0.02`, `beta = 0.9` (dibandingkan dengan `beta = 0.0`), `batch_size = 64`, `epochs = 100`, *stratified split* 70/15/15 (`seed = 42`)
- **Gradient Check (rel err):** `4.852932558389178e-10`

## Cara Menjalankan

~~~bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
pip install -r requirements.txt
python src/train_fraud_mlp.py --data transaksi_fraud.csv --out hasil
~~~

## Ringkasan Hasil Uji (`threshold = 0.94` dari validasi, `val_f1 = 0.6744`)

| Varian | Confusion Matrix `[[TN, FP], [FN, TP]]` | Precision | Recall | F1 | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Momentum `beta = 0.9` | `[[1389, 33], [17, 61]]` | 0.6489 | 0.7821 | 0.7093 | 0.7077 |
| Tanpa Momentum `beta = 0.0` | `[[1390, 32], [17, 61]]` | 0.6559 | 0.7821 | 0.7135 | 0.6955 |

## Grafik Loss
![Kurva Loss Latih & Validasi](hasil/loss_curve.png)

## Analisis Singkat
- Pada *test set* (1.500 data), `beta = 0.0` sedikit lebih tinggi pada F1 (`0.7135` vs `0.7093`) dan precision (`0.6559` vs `0.6489`), sedangkan `beta = 0.9` unggul pada PR-AUC (`0.7077` vs `0.6955`).
- Kedua varian masih menyisakan 17 *false negative* dari 78 transaksi *fraud* aktual, sehingga *threshold* `0.94` perlu diturunkan jika prioritas utamanya menekan FN.
