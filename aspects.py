import functools
import logging
import time
import tracemalloc
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler("uygulama.log", mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("IrisPCA_AOP")


class PerformanceTracker:
    """Tüm metot çağrılarının süre, bellek ve durum metriklerini toplayan sınıf."""

    def __init__(self):
        self.records = []

    def add_record(self, method_name: str, duration_ms: float, memory_kb: float, status: str):
        self.records.append({
            "method": method_name,
            "duration_ms": round(duration_ms, 3),
            "memory_kb": round(memory_kb, 2),
            "status": status
        })

    def print_summary(self):
        logger.info("=" * 65)
        logger.info("AOP PERFORMANS METRİKLERİ ÖZET RAPORU")
        logger.info("-" * 65)
        header = f"{'Metot Adı':<26} | {'Süre (ms)':<10} | {'Bellek (KB)':<11} | {'Durum'}"
        logger.info(header)
        logger.info("-" * 65)

        total_time = 0.0
        for rec in self.records:
            total_time += rec["duration_ms"]
            row = (
                f"{rec['method']:<26} | "
                f"{rec['duration_ms']:<10.3f} | "
                f"{rec['memory_kb']:<11.2f} | "
                f"{rec['status']}"
            )
            logger.info(row)

        logger.info("-" * 65)
        logger.info(f"Toplam Çağrı Sayısı: {len(self.records)} | Toplam İşlem Süresi: {total_time:.3f} ms")
        logger.info("=" * 65)


# Ortak metrik toplayıcı nesne
tracker = PerformanceTracker()


def aspect_logger(func):
    """[BEFORE / AFTER ADVICE] Metot giriş ve çıkış adımlarını loglar."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger.info(f"[GİRİŞ] '{func.__name__}' metodu çağrıldı.")
        result = func(*args, **kwargs)
        logger.info(f"[ÇIKIŞ] '{func.__name__}' metodu başarıyla tamamlandı.")
        return result
    return wrapper


def aspect_performance(func):
    """[AROUND ADVICE] Metodun çalışma süresini (ms) ve bellek kullanımını (KB) ölçer."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        mem_before, _ = tracemalloc.get_traced_memory()
        start_time = time.perf_counter()

        try:
            result = func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            mem_after, _ = tracemalloc.get_traced_memory()
            mem_used_kb = max(0.0, (mem_after - mem_before) / 1024)

            tracker.add_record(func.__name__, elapsed_ms, mem_used_kb, "BAŞARILI")
            logger.info(f"[METRİK] {func.__name__} -> Süre: {elapsed_ms:.3f} ms | Bellek Artışı: {mem_used_kb:.2f} KB")
            return result
        except Exception:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            tracker.add_record(func.__name__, elapsed_ms, 0.0, "HATA")
            raise
        finally:
            if not was_tracing:
                tracemalloc.stop()

    return wrapper


def aspect_validate_data(allow_negative: bool = False):
    """[BEFORE ADVICE] Veri setinin boş, NaN veya geçersiz değer içerip içermediğini denetler."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for arg in args:
                if isinstance(arg, (pd.DataFrame, np.ndarray)):
                    arr = arg.values if isinstance(arg, pd.DataFrame) else arg

                    if arr.size == 0:
                        raise ValueError(f"Veri Doğrulama Hatası ({func.__name__}): Veri seti boş!")
                    if np.issubdtype(arr.dtype, np.number):
                        if np.isnan(arr).any() or np.isinf(arr).any():
                            raise ValueError(f"Veri Doğrulama Hatası ({func.__name__}): Eksik (NaN) veya sonsuz değer var!")
                        if not allow_negative and (arr < 0).any():
                            raise ValueError(f"Veri Doğrulama Hatası ({func.__name__}): Fiziksel ölçümlerde negatif değer olamaz!")

            logger.info(f"[DOĞRULAMA] '{func.__name__}' için veri kontrolleri geçti.")
            return func(*args, **kwargs)
        return wrapper
    return decorator


def aspect_error_handler(reraise: bool = False):
    """[AFTER-THROWING ADVICE] Oluşan istisnaları yakalar, loglar ve programın çökmesini önler."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(f"[HATA YAKALANDI] {func.__name__} -> {type(e).__name__}: {e}")
                if reraise:
                    raise
                return None
        return wrapper
    return decorator