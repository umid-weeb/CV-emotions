# CV-emotions

AI darsi uchun kameradagi yuz ifodasini to‘rt sinfga ajratadigan mahalliy demo: **Xursand, Oddiy, Jahldor, Xafa**. Apple Vision faqat yuzning joyini topadi. Ifodani noldan o‘qitilgan PyTorch CNN hisoblaydi. Bu model odamning ichki hissiyotini aniqlamaydi.

## macOS’da ishga tushirish

Python 3.12 va Xcode Command Line Tools kerak. Agar Swift o‘rnatilmagan bo‘lsa, avval `xcode-select --install` buyrug‘ini bajaring.

```sh
git clone https://github.com/umid-weeb/CV-emotions.git
cd CV-emotions
python3.12 -m venv train/.venv
train/.venv/bin/python -m pip install -r requirements.txt
swiftc -O train/face_detector.swift -o train/face_detector
train/.venv/bin/python train/camera_app.py
```

Brauzerda [127.0.0.1:8765](http://127.0.0.1:8765) manzilini oching va kameraga ruxsat bering. Oddiy demo kadrlarni saqlamaydi va tashqi xizmatga yubormaydi. Qasddan `/#namuna` rejimida rozilik bilan olingan namunalar faqat mahalliy papkaga yoziladi. Kamera yonida tanlangan ifodaga mos multfilm animatsiyasi chiqadi.

## Model va baholash

- **CameraCNNv2**: 130 556 parametr; 32×32 kulrang yuz kesimi → 4 sinf.
- 3 047 trening namunasi: 3 005 tashqi rasm va 42 sinf kadri. Batch: 64. 90 epochdan validatsiya bo‘yicha 46-epoch tanlangan.
- FER‑2013 test qismi: 170/300 (56,7%). Xursand 49/75, Oddiy 15/75, Jahldor 54/75, Xafa 52/75.
- Sinfdagi ajratilgan kadrlar: 5/11; bu ishtirokchilar bo‘yicha mustaqil test emas. Jonli ballar accuracy emas.

Saqlangan vazn `train/run90/best_model.pt`, umumiy metrikalar `train/run90/result.json`, trening kodi `train/train_full90.py` ichida. Demo uchun qayta o‘qitish shart emas. Asl sinf rasmlari, videolari va individual natijalar ommaga chiqarilmagan. [Dataset tafsilotlari](data/README.md).
