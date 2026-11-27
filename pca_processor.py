import matplotlib
matplotlib.use("Agg")  # macOS/Linux ortamlarında GUI hatası vermeden arka planda çizim yapar
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from aspects import (
    aspect_logger,
    aspect_performance,
    aspect_validate_data,
    aspect_error_handler,
    logger
)


class IrisPCAProcessor:
    """Iris veri seti üzerinde ön işleme, PCA analizi ve görselleştirme yapan ana sınıf."""

    @aspect_error_handler(reraise=True)
    @aspect_performance
    @aspect_logger
    def load_and_inspect_data(self):
        """Iris veri setini yükler ve veri kapsamını analiz eder."""
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        target = iris.target
        target_names = iris.target_names

        logger.info("--- İRİS VERİ SETİ KAPSAM ÖZETİ ---")
        logger.info(f"Toplam Örnek (Satır) Sayısı : {df.shape[0]}")
        logger.info(f"Özellik (Sütun) Sayısı      : {df.shape[1]}")
        logger.info(f"Özellik İsimleri            : {list(df.columns)}")
        logger.info(f"Hedef Sınıflar (Türler)     : {list(target_names)} (Her birinden 50 örnek)")
        logger.info(f"Eksik Veri (Null) Sayısı    : {int(df.isnull().sum().sum())}")

        return df, target, target_names

    @aspect_error_handler(reraise=False)
    @aspect_performance
    @aspect_logger
    @aspect_validate_data(allow_negative=False)
    def preprocess_data(self, df: pd.DataFrame):
        """Veriyi Z-Score (StandardScaler) yöntemiyle ortalaması 0, standart sapması 1 olacak şekilde ölçekler."""
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df)
        logger.info(f"Ön işleme tamamlandı. Yeni ortalama: {scaled_data.mean():.4f}, Std Sapma: {scaled_data.std():.4f}")
        return scaled_data

    @aspect_error_handler(reraise=False)
    @aspect_performance
    @aspect_logger
    @aspect_validate_data(allow_negative=True)
    def apply_pca(self, scaled_data, n_components: int = 2):
        """4 boyutlu veriyi n_components (varsayılan 2) temel bileşene indirger."""
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(scaled_data)

        var_ratios = pca.explained_variance_ratio_ * 100
        eigenvalues = pca.explained_variance_

        logger.info("--- PCA ANALİZ SONUÇLARI ---")
        logger.info(f"PC1 Açıklanan Varyans Oranı : %{var_ratios[0]:.2f} (Özdeğer: {eigenvalues[0]:.4f})")
        logger.info(f"PC2 Açıklanan Varyans Oranı : %{var_ratios[1]:.2f} (Özdeğer: {eigenvalues[1]:.4f})")
        logger.info(f"Toplam Korunan Bilgi Oranı  : %{sum(var_ratios):.2f}")

        return pca_result, pca

    @aspect_error_handler(reraise=False)
    @aspect_performance
    @aspect_logger
    @aspect_validate_data(allow_negative=True)
    def visualize_results(self, pca_result, target, target_names, pca_model, output_file: str = "iris_pca_sonuc.png"):
        """PCA sonrası 2 boyutlu bileşen dağılımını saçılım grafiği (scatter plot) olarak kaydeder."""
        var_ratios = pca_model.explained_variance_ratio_ * 100
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

        plt.figure(figsize=(9, 6))
        for idx, species in enumerate(target_names):
            plt.scatter(
                pca_result[target == idx, 0],
                pca_result[target == idx, 1],
                c=colors[idx],
                label=f"Iris-{species}",
                alpha=0.85,
                edgecolors="k",
                s=65
            )

        plt.title("Iris Veri Seti - PCA (2 Temel Bileşen) Dağılım Grafiği", fontsize=13, fontweight="bold")
        plt.xlabel(f"1. Temel Bileşen - PC1 (Varyans: %{var_ratios[0]:.2f})", fontsize=11)
        plt.ylabel(f"2. Temel Bileşen - PC2 (Varyans: %{var_ratios[1]:.2f})", fontsize=11)
        plt.legend(title="Çiçek Türleri")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_file, dpi=150)
        plt.close()

        logger.info(f"Görselleştirme grafiği '{output_file}' olarak kaydedildi.")