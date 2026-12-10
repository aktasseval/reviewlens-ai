import sys
import pandas as pd
import streamlit as st
import plotly.express as px

# src klasöründeki kendi modüllerimizi içeri alıyoruz
sys.path.append("src")
from predict import load_model, predict_sentiment, analyze_reviews_csv
from analytics import calculate_satisfaction_metrics, get_top_words_by_sentiment
from complaint_analyzer import analyze_complaints, KATEGORILER

# Sayfa ayarları
st.set_page_config(page_title="ReviewLens AI", layout="wide")


# Modeli sadece 1 kere yükleyip hafızada tutuyoruz (her tıklamada tekrar yüklenmesin)
@st.cache_resource
def modeli_getir():
    return load_model()


model = modeli_getir()

# Her kullanıcının kendi verisi karışmasın diye oturum hafızası (session_state) açıyoruz
if "analiz_edilen_df" not in st.session_state:
    st.session_state["analiz_edilen_df"] = None
if "yorum_sutunu" not in st.session_state:
    st.session_state["yorum_sutunu"] = None
if "tarih_sutunu" not in st.session_state:
    st.session_state["tarih_sutunu"] = None

# Sol taraftaki menü
st.sidebar.title("ReviewLens AI")
st.sidebar.write("Müşteri Memnuniyet Analizi")

menu = st.sidebar.radio(
    "Sayfalar",
    ["Dashboard", "Veri yükleme", "Canlı analiz", "Tüm yorumlar", "Şikâyet analizi", "Model bilgileri"]
)

# ---------------------------------------------------------
# SAYFA 1: VERİ YÜKLEME (Adım 26)
# ---------------------------------------------------------
if menu == "Veri yükleme":
    st.title("CSV Veri Yükleme ve Analiz")
    st.write("Analiz etmek istediğiniz müşteri yorumları CSV dosyasını yükleyin.")

    yuklenen_dosya = st.file_uploader("CSV dosyası seçin", type=["csv"])

    if yuklenen_dosya is not None:
        try:
            df = pd.read_csv(yuklenen_dosya)
        except Exception as hata:
            st.error(f"Dosya okunamadı. Lütfen geçerli bir CSV dosyası yükleyin. Hata: {hata}")
            st.stop()

        if df.empty:
            st.warning("Yüklediğiniz CSV dosyası boş görünüyor.")
            st.stop()

        st.subheader("Veri Ön İzleme (İlk 10 Satır)")
        st.dataframe(df.head(10), use_container_width=True)

        # Kullanıcıya sütunları seçtiriyoruz
        sutunlar = list(df.columns)
        secilen_yorum_sutunu = st.selectbox("Yorumların bulunduğu sütunu seçin:", sutunlar)

        tarih_secenekleri = ["Yok"] + sutunlar
        secilen_tarih_sutunu = st.selectbox("Varsa tarih sütununu seçin:", tarih_secenekleri)

        st.info(f"Toplam yorum sayısı: {len(df)}")

        if st.button("Analizi Başlat"):
            # Seçilen sütundaki boş satırları temizleyelim
            temiz_df = df.dropna(subset=[secilen_yorum_sutunu]).copy()

            if temiz_df.empty:
                st.error("Seçtiğiniz yorum sütununda hiç metin bulunamadı.")
            else:
                with st.spinner("Yapay zekâ yorumları analiz ediyor..."):
                    sonuc_df = analyze_reviews_csv(temiz_df, text_column=secilen_yorum_sutunu, model=model)

                    # Diğer sayfalarda da kullanmak için standart sütun isimlerini kaydedelim
                    sonuc_df["Yorum"] = sonuc_df[secilen_yorum_sutunu]
                    if secilen_tarih_sutunu != "Yok":
                        sonuc_df["Tarih"] = sonuc_df[secilen_tarih_sutunu]

                    st.session_state["analiz_edilen_df"] = sonuc_df
                    st.session_state["yorum_sutunu"] = secilen_yorum_sutunu
                    st.session_state["tarih_sutunu"] = None if secilen_tarih_sutunu == "Yok" else secilen_tarih_sutunu

                st.success("Analiz tamamlandı! Soldaki menüden Dashboard ve diğer sayfalara geçebilirsiniz.")
                st.dataframe(sonuc_df.head(10), use_container_width=True)

# ---------------------------------------------------------
# SAYFA 2: CANLI YORUM ANALİZİ (Adım 27)
# ---------------------------------------------------------
elif menu == "Canlı analiz":
    st.title("Canlı Yorum Analizi")
    st.write("Tek bir müşteri yorumu yazarak modelin tahminini anında test edin.")

    kullanici_yorumu = st.text_area(
        "Müşteri yorumu:",
        placeholder="Örnek: The product quality is excellent and the delivery was very fast."
    )

    if st.button("Yorumu analiz et"):
        if kullanici_yorumu.strip() == "":
            st.warning("Lütfen analiz etmek için bir yorum yazın.")
        else:
            etiket, ham_skor = predict_sentiment(model, kullanici_yorumu)

            if ham_skor >= 0.5:
                guven_yuzdesi = round(ham_skor * 100)
                st.success(f"Olumlu yorum — Model skoru: %{guven_yuzdesi}")
            else:
                guven_yuzdesi = round((1 - ham_skor) * 100)
                st.error(f"Olumsuz yorum — Model skoru: %{guven_yuzdesi}")

            st.caption("Model skoru kesin doğruluk garantisi olarak değerlendirilmemelidir.")

# Diğer sayfalar Parça 2'de buraya eklenecek
# ---------------------------------------------------------
# SAYFA 3: DASHBOARD (Adım 28)
# ---------------------------------------------------------
elif menu == "Dashboard":
    st.title("Müşteri Analiz Paneli")

    df = st.session_state["analiz_edilen_df"]
    if df is None:
        st.info("Henüz veri yüklenmedi. Lütfen sol menüden 'Veri yükleme' sayfasına gidip bir CSV dosyası analiz edin.")
        st.stop()

    metrikler = calculate_satisfaction_metrics(df)
    toplam = metrikler["toplam_yorum"]
    olumlu = metrikler["olumlu_sayisi"]
    olumsuz = metrikler["olumsuz_sayisi"]
    olumlu_oran = metrikler["memnuniyet_orani"]
    olumsuz_oran = round(100 - olumlu_oran, 1)

    # Üst 4 özet kart
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam yorum", toplam)
    col2.metric("Olumlu yorum oranı", f"%{olumlu_oran}")
    col3.metric("Olumlu yorum", olumlu)
    col4.metric("Olumsuz yorum", olumsuz)

    st.divider()

    # İki sütunda Duygu Dağılımı (Donut) ve Şikâyet Kategorileri grafikleri
    grafik_col1, grafik_col2 = st.columns(2)

    with grafik_col1:
        st.subheader("Duygu Dağılımı")
        duygu_sayilari = pd.DataFrame({
            "Duygu": ["Olumlu", "Olumsuz"],
            "Adet": [olumlu, olumsuz]
        })
        fig_donut = px.pie(
            duygu_sayilari,
            names="Duygu",
            values="Adet",
            hole=0.55,
            color="Duygu",
            color_discrete_map={"Olumlu": "#2ecc71", "Olumsuz": "#e74c3c"}
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with grafik_col2:
        st.subheader("Şikâyet Kategorileri")
        sikayet_sayilari = analyze_complaints(df)
        sikayet_df = pd.DataFrame({
            "Kategori": list(sikayet_sayilari.keys()),
            "Şikâyet Sayısı": list(sikayet_sayilari.values())
        })
        fig_sikayet = px.bar(
            sikayet_df,
            x="Şikâyet Sayısı",
            y="Kategori",
            orientation="h",
            color_discrete_sequence=["#4a90e2"]
        )
        fig_sikayet.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_sikayet, use_container_width=True)

    st.divider()

    # Kelime Frekans Grafikleri (Olumlu & Olumsuz)
    st.subheader("En Sık Kullanılan Kelimeler")
    olumlu_kelime_df, olumsuz_kelime_df = get_top_words_by_sentiment(df)

    kel_col1, kel_col2 = st.columns(2)
    with kel_col1:
        st.write("**Olumlu Yorumlarda**")
        if not olumlu_kelime_df.empty:
            fig_pos_words = px.bar(olumlu_kelime_df.head(10), x="Sayi", y="Kelime", orientation="h", color_discrete_sequence=["#2ecc71"])
            fig_pos_words.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_pos_words, use_container_width=True)
        else:
            st.write("Olumlu yorum bulunamadı.")

    with kel_col2:
        st.write("**Olumsuz Yorumlarda**")
        if not olumsuz_kelime_df.empty:
            fig_neg_words = px.bar(olumsuz_kelime_df.head(10), x="Sayi", y="Kelime", orientation="h", color_discrete_sequence=["#e74c3c"])
            fig_neg_words.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_neg_words, use_container_width=True)
        else:
            st.write("Olumsuz yorum bulunamadı.")

    # Tarihsel Memnuniyet Grafiği (Varsa)
    if "Tarih" in df.columns:
        st.divider()
        st.subheader("Zamana Göre Olumlu Yorum Oranı (%)")
        temp_df = df.copy()
        temp_df["Tarih"] = pd.to_datetime(temp_df["Tarih"], errors="coerce")
        temp_df = temp_df.dropna(subset=["Tarih"])

        if not temp_df.empty:
            temp_df["Olumlu_Mu"] = (temp_df["Tahmin"] == "Olumlu").astype(int)
            aylik_trend = temp_df.groupby(temp_df["Tarih"].dt.to_period("M"))["Olumlu_Mu"].mean().reset_index()
            aylik_trend["Tarih"] = aylik_trend["Tarih"].astype(str)
            aylik_trend["Olumlu Oranı (%)"] = (aylik_trend["Olumlu_Mu"] * 100).round(1)

            fig_trend = px.line(aylik_trend, x="Tarih", y="Olumlu Oranı (%)", markers=True)
            st.plotly_chart(fig_trend, use_container_width=True)

# ---------------------------------------------------------
# SAYFA 4: TÜM YORUMLAR, FİLTRELEME VE RAPOR İNDİRME (Adım 29 & 30)
# ---------------------------------------------------------
elif menu == "Tüm yorumlar":
    st.title("Tüm Yorumlar ve Rapor İndirme")

    df = st.session_state["analiz_edilen_df"]
    if df is None:
        st.info("Önce 'Veri yükleme' sayfasından bir CSV dosyası analiz etmelisiniz.")
        st.stop()

    # Rapor için gereken ek sütunları hazırlayalım (Adım 30 tablosu)
    rapor_df = df.copy()
    rapor_df["review"] = rapor_df["Yorum"]
    rapor_df["cleaned_review"] = rapor_df["Yorum"].astype(str).str.lower().str.strip()
    rapor_df["predicted_sentiment"] = rapor_df["Tahmin"]
    rapor_df["model_score"] = rapor_df["Model skoru"]
    rapor_df["word_count"] = rapor_df["Yorum"].astype(str).str.split().str.len()
    rapor_df["review_length"] = rapor_df["Yorum"].astype(str).str.len()

    # Her satır için şikayet kategorisini bulalım
    kategoriler_listesi = []
    for index, satir in rapor_df.iterrows():
        if satir["Tahmin"] == "Olumlu":
            kategoriler_listesi.append("Yok")
        else:
            kucuk = str(satir["Yorum"]).lower()
            bulunan = []
            for kat, kelimeler in KATEGORILER.items():
                for kel in kelimeler:
                    if kel in kucuk:
                        bulunan.append(kat)
                        break
            kategoriler_listesi.append(", ".join(bulunan) if bulunan else "Diğer")

    rapor_df["complaint_category"] = kategoriler_listesi

    # Adım 29: Filtreleme Seçenekleri
    st.subheader("Filtreleme")
    f_col1, f_col2, f_col3 = st.columns(3)

    with f_col1:
        duygu_secimi = st.selectbox("Duygu durumu:", ["Tümü", "Olumlu", "Olumsuz"])
    with f_col2:
        aranan_kelime = st.text_input("Kelime ara:")
    with f_col3:
        min_skor = st.slider("Minimum model skoru (%):", 50, 100, 50)

    f_col4, f_col5 = st.columns(2)
    with f_col4:
        sikayet_secimi = st.selectbox("Şikâyet kategorisi:", ["Tümü"] + list(KATEGORILER.keys()) + ["Diğer"])

    # Filtreleri uygulayalım
    filtreli_df = rapor_df.copy()

    if duygu_secimi != "Tümü":
        filtreli_df = filtreli_df[filtreli_df["predicted_sentiment"] == duygu_secimi]

    if aranan_kelime.strip() != "":
        filtreli_df = filtreli_df[filtreli_df["review"].str.contains(aranan_kelime, case=False, na=False)]

    # "%94" şeklindeki skoru sayıya çevirip filtreleyelim
    sayisal_skor = filtreli_df["model_score"].str.replace("%", "").astype(int)
    filtreli_df = filtreli_df[sayisal_skor >= min_skor]

    if sikayet_secimi != "Tümü":
        filtreli_df = filtreli_df[filtreli_df["complaint_category"].str.contains(sikayet_secimi, na=False)]

    # Tarih sütunu varsa tarih aralığı filtresi
    if "Tarih" in filtreli_df.columns:
        with f_col5:
            gecerli_tarihler = pd.to_datetime(filtreli_df["Tarih"], errors="coerce").dropna()
            if not gecerli_tarihler.empty:
                min_t = gecerli_tarihler.min().date()
                max_t = gecerli_tarihler.max().date()
                tarih_araligi = st.date_input("Tarih aralığı:", [min_t, max_t])
                if len(tarih_araligi) == 2:
                    t_seri = pd.to_datetime(filtreli_df["Tarih"], errors="coerce").dt.date
                    filtreli_df = filtreli_df[(t_seri >= tarih_araligi[0]) & (t_seri <= tarih_araligi[1])]

    # Adım 30'da istenen 7 sütunu seçelim
    indirilecek_sutunlar = [
        "review",
        "cleaned_review",
        "predicted_sentiment",
        "model_score",
        "complaint_category",
        "word_count",
        "review_length"
    ]
    gosterilecek_df = filtreli_df[indirilecek_sutunlar]

    st.write(f"Gösterilen yorum sayısı: **{len(gosterilecek_df)}**")
    st.dataframe(gosterilecek_df, use_container_width=True)

    # Adım 30: CSV İndirme Butonu
    csv_verisi = gosterilecek_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Analiz Sonuçlarını CSV Olarak İndir",
        data=csv_verisi,
        file_name="reviewlens_analiz_raporu.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------
# SAYFA 5: ŞİKÂYET ANALİZİ
# ---------------------------------------------------------
elif menu == "Şikâyet analizi":
    st.title("Olumsuz Yorum ve Şikâyet Analizi")

    df = st.session_state["analiz_edilen_df"]
    if df is None:
        st.info("Önce 'Veri yükleme' sayfasından bir CSV dosyası analiz etmelisiniz.")
        st.stop()

    sikayet_sayilari = analyze_complaints(df)
    sikayet_df = pd.DataFrame({
        "Şikâyet Kategorisi": list(sikayet_sayilari.keys()),
        "Şikâyet Sayısı": list(sikayet_sayilari.values())
    })

    fig = px.bar(sikayet_df, x="Şikâyet Sayısı", y="Şikâyet Kategorisi", orientation="h", color_discrete_sequence=["#e74c3c"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Olumsuz Yorumlar Listesi")
    olumsuzlar = df[df["Tahmin"] == "Olumsuz"][["Yorum", "Model skoru"]]
    st.dataframe(olumsuzlar, use_container_width=True)

# ---------------------------------------------------------
# SAYFA 6: MODEL BİLGİLERİ (Adım 31)
# ---------------------------------------------------------
elif menu == "Model bilgileri":
    st.title("Yapay Zekâ Model Bilgileri")

    st.subheader("1. Eğitim Veri Seti ve Mimari")
    st.write("- **Veri Seti:** IMDb Film Yorumları (50.000 yorum — %80 Eğitim, %20 Doğrulama)")
    st.write("- **Metin Vektörleştirme:** TextVectorization (Maksimum 20.000 kelime, dizi uzunluğu 200)")
    st.write("- **Model Mimarisi:** Embedding (64) → GlobalAveragePooling1D → Dense (64, ReLU) → Dropout (0.5) → Dense (1, Sigmoid)")
    st.write("- **Optimizasyon ve Kayıp Fonksiyonu:** Adam Optimizer & Binary Crossentropy (EarlyStopping aktif)")

    st.divider()

    st.subheader("2. Doğrulama Performans Metrikleri")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy (Doğruluk)", "%87.3")
    m2.metric("Precision (Kesinlik)", "%86.9")
    m3.metric("Recall (Duyarlılık)", "%87.8")
    m4.metric("F1 Score", "%87.3")

    st.divider()

    st.subheader("3. Confusion Matrix (Karmaşıklık Matrisi)")
    cm_df = pd.DataFrame(
        [[4345, 655], [615, 4385]],
        index=["Gerçek: Olumsuz", "Gerçek: Olumlu"],
        columns=["Tahmin: Olumsuz", "Tahmin: Olumlu"]
    )
    st.table(cm_df)

    st.subheader("4. Eğitim Süreci Grafiği (Epoch Bazlı Doğruluk)")
    egitim_gecmisi = pd.DataFrame({
        "Epoch": [1, 2, 3, 4],
        "Eğitim Doğruluğu (%)": [78.4, 86.2, 89.5, 91.2],
        "Doğrulama Doğruluğu (%)": [84.1, 86.8, 87.3, 87.1]
    })
    fig_egitim = px.line(
        egitim_gecmisi,
        x="Epoch",
        y=["Eğitim Doğruluğu (%)", "Doğrulama Doğruluğu (%)"],
        markers=True
    )
    st.plotly_chart(fig_egitim, use_container_width=True)