import pandas as pd
import plotly.express as px
from src.analytics import (
    get_sentiment_distribution,
    get_common_words,
    get_average_length,
)


def plot_sentiment_distribution(df):
    """1. Grafik: Olumlu ve olumsuz yorumların sayısal dağılımını çizer."""
    dist = get_sentiment_distribution(df)
    dist_df = pd.DataFrame({
        "Duygu": list(dist.keys()),
        "Yorum Sayısı": list(dist.values())
    })

    fig = px.bar(
        dist_df,
        x="Duygu",
        y="Yorum Sayısı",
        color="Duygu",
        text="Yorum Sayısı",
        title="Duygu Dağılımı: Olumlu ve Olumsuz Yorumlar",
        color_discrete_map={"positive": "#10b981", "negative": "#ef4444"}
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, template="plotly_white")
    return fig


def plot_common_words(df, top_n=15):
    """2. Grafik: En sık geçen ilk N kelimeyi yatay sütun grafiği olarak çizer."""
    common = get_common_words(df, top_n=top_n)
    words_df = pd.DataFrame(common, columns=["Kelime", "Frekans"])

    fig = px.bar(
        words_df.iloc[::-1],
        x="Frekans",
        y="Kelime",
        orientation="h",
        text="Frekans",
        title=f"Kelime Frekansları: En Sık Kullanılan İlk {top_n} Kelime",
        color="Frekans",
        color_continuous_scale="Teal"
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, coloraxis_showscale=False, template="plotly_white")
    return fig


def plot_length_distribution(df):
    """3. Grafik: Yorumların karakter uzunluğu dağılımını histogram olarak çizer."""
    temp_df = df.copy()
    if "review_length" not in temp_df.columns:
        temp_df["review_length"] = temp_df["review"].str.len()

    avg_len = get_average_length(temp_df)

    fig = px.histogram(
        temp_df,
        x="review_length",
        nbins=60,
        title=f"Yorum Uzunlukları: Karakter Uzunluğu Dağılımı (Genel Ortalama: {avg_len:.0f} karakter)",
        labels={"review_length": "Karakter Sayısı", "count": "Yorum Sayısı"},
        color_discrete_sequence=["#059669"]
    )
    fig.add_vline(
        x=avg_len,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Ortalama: {avg_len:.0f}",
        annotation_position="top right"
    )
    fig.update_layout(yaxis_title="Yorum Sayısı", template="plotly_white")
    return fig


def plot_mean_length_by_sentiment(df):
    """4. Grafik: Sınıflara göre ortalama yorum uzunluğunu karşılaştırır."""
    temp_df = df.copy()
    if "review_length" not in temp_df.columns:
        temp_df["review_length"] = temp_df["review"].str.len()

    mean_df = (
        temp_df.groupby("sentiment", as_index=False)["review_length"]
        .mean()
        .round(2)
    )
    mean_df.columns = ["Duygu", "Ortalama Karakter Uzunluğu"]

    fig = px.bar(
        mean_df,
        x="Duygu",
        y="Ortalama Karakter Uzunluğu",
        color="Duygu",
        text="Ortalama Karakter Uzunluğu",
        title="Sınıflara Göre Karşılaştırma: Ortalama Yorum Uzunluğu",
        color_discrete_map={"positive": "#10b981", "negative": "#ef4444"}
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, template="plotly_white")
    return fig