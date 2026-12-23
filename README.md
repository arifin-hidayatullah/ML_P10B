# P10B - Deteksi Fraud Transaksi (MLP NumPy)

- **Nama / NIM:** Muhamad Arifin Hidayatullah / 251552010046
- **Model:** MLP `16-8-4` pakai NumPy (`tanh` di hidden layer, `sigmoid` di output), weighted BCE (`pos_weight = 18.1257`)
- **Setting:** `lr = 0.02`, `beta = 0.9` (dibanding `beta = 0.0`), `batch_size = 64`, `epochs = 100`, split 70/15/15 (`seed = 42`)
- **Cek gradien:** `4.852932558389178e-10` (aman, jauh di bawah `1e-5`)

## Cara Menjalankan

~~~bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
pip install -r requirements.txt
python src/train_fraud_mlp.py --data transaksi_fraud.csv --out hasil
~~~

## Hasil Uji (`threshold = 0.94`, `val_f1 = 0.6744`)

| Varian | Confusion Matrix `[[TN, FP], [FN, TP]]` | Precision | Recall | F1 | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Momentum `beta = 0.9` | `[[1389, 33], [17, 61]]` | 0.6489 | 0.7821 | 0.7093 | 0.7077 |
| Tanpa momentum `beta = 0.0` | `[[1390, 32], [17, 61]]` | 0.6559 | 0.7821 | 0.7135 | 0.6955 |

## Grafik Loss
![Kurva Loss Latih & Validasi](hasil/loss_curve.png)

## Catatan Singkat
- Di data uji (1.500 baris), `beta = 0.0` menang tipis di F1 (`0.7135` vs `0.7093`) dan precision (`0.6559` vs `0.6489`), tapi `beta = 0.9` lebih oke di PR-AUC (`0.7077` vs `0.6955`) buat ngurutin skor fraud.
- Masih ada 17 fraud yang kelewat (FN) dari 78 kasus asli. Jika ingin lebih ketat nangkep fraud, threshold-nya bisa diturunin dari `0.94`.
