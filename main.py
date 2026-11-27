import numpy as np
import pandas as pd
from pca_processor import IrisPCAProcessor
from aspects import tracker, logger


def main():
    processor = IrisPCAProcessor()

    logger.info(">>> SENARYO 1: NORMAL İRİS PCA İŞLEM AKIŞI BAŞLIYOR <<<")
    df, target, target_names = processor.load_and_inspect_data()
    scaled_data = processor.preprocess_data(df)
    pca_result, pca_model = processor.apply_pca(scaled_data, n_components=2)
    processor.visualize_results(pca_result, target, target_names, pca_model)

    logger.info("")
    logger.info(">>> SENARYO 2: AOP VERİ DOĞRULAMA VE HATA YÖNETİMİ TESTİ <<<")
    # Bilinçli olarak eksik (NaN) ve negatif değer içeren hatalı veri oluşturuluyor
    corrupted_df = df.copy()
    corrupted_df.iloc[0, 0] = np.nan
    corrupted_df.iloc[1, 2] = -5.4

    # AOP katmanı metot çalışmadan önce hatayı yakalayıp loglayacak ve programı çökertmeyecek
    result = processor.preprocess_data(corrupted_df)
    if result is None:
        logger.info("Hatalı veri AOP katmanı tarafından güvenli şekilde engellendi.")

    logger.info("")
    tracker.print_summary()


if __name__ == "__main__":
    main()