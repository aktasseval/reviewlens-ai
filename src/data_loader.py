import numpy as np
import pandas as pd
import os

def load_raw_data():
    veriler = []
    hedefler = [
        ("data/raw/aclImdb/train/pos", "positive"),
        ("data/raw/aclImdb/train/neg", "negative"),
        ("data/raw/aclImdb/test/pos", "positive"),
        ("data/raw/aclImdb/test/neg", "negative")
    ]
    for klasor_yolu, etiket in hedefler:
        print(f"{klasor_yolu} okunuyor...")
        dosyalar = os.listdir(klasor_yolu)
        for dosya_adi in dosyalar: 
            tam_yol = os.path.join(klasor_yolu, dosya_adi)
            with open(tam_yol, "r", encoding="utf-8") as f:
                 yorum = f.read()   
            veriler.append({"review": yorum, "sentiment": etiket})

    df = pd.DataFrame(veriler)
    return df  
          
if __name__ == "__main__":
    df = load_raw_data()
    print(df.shape)
    print(df.head())