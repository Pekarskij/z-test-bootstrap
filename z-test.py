from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from scipy.stats import norm


def proportions_ztest(
    count_test: int,
    nobs_test: int,
    count_ctrl: int,
    nobs_ctrl: int,
    alternative: str = 'two-sided',
) -> tuple[float, float]:
    """Двухвыборочный Z-тест для долей без поправки на непрерывность.

    Returns:
        Кортеж (z_stat, p_value).
    """
    if nobs_test <= 0 or nobs_ctrl <= 0:
        raise ValueError('Размеры выборок должны быть положительными.')
    if not (0 <= count_test <= nobs_test and 0 <= count_ctrl <= nobs_ctrl):
        raise ValueError(
            'Число успехов должно находиться в пределах [0, размер выборки].'
        )

    p_test = count_test / nobs_test
    p_ctrl = count_ctrl / nobs_ctrl
    diff = p_test - p_ctrl

    # Стандартная ошибка при H0 через объединённую долю
    p_pooled = (count_test + count_ctrl) / (nobs_test + nobs_ctrl)
    se_h0 = np.sqrt(
        p_pooled * (1 - p_pooled) * (1 / nobs_test + 1 / nobs_ctrl)
    )

    if se_h0 == 0:
        return 0.0, 1.0

    z_stat = float(diff / se_h0)

    if alternative == 'two-sided':
        p_value = float(2 * norm.sf(abs(z_stat)))
    elif alternative == 'greater':
        p_value = float(norm.sf(z_stat))
    elif alternative == 'less':
        p_value = float(norm.cdf(z_stat))
    else:
        raise ValueError(
            "Параметр alternative должен быть 'two-sided', 'greater' или"
            " 'less'."
        )

    return z_stat, p_value


def bootstrap_2samp(
    sample_test: np.ndarray,
    sample_ctrl: np.ndarray,
    *,
    n_boot: int = 5000,
    batch_size: int = 500,
    alternative: Literal['two-sided', 'greater', 'less'] = 'two-sided',
    random_state: int | None = None,
) -> float:
    """Векторизованный батчевый бутстрэп для разницы средних (возвращает p-value)."""
    n_t, n_c = len(sample_test), len(sample_ctrl)
    rng = np.random.default_rng(random_state)
    boot_diffs = np.empty(n_boot, dtype=float)

    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        curr_batch = end - start
        idx_t = rng.integers(0, n_t, size=(curr_batch, n_t))
        idx_c = rng.integers(0, n_c, size=(curr_batch, n_c))
        boot_diffs[start:end] = np.mean(sample_test[idx_t], axis=1) - np.mean(
            sample_ctrl[idx_c], axis=1
        )

    p_left = float(np.mean(boot_diffs <= 0.0))
    p_right = float(np.mean(boot_diffs >= 0.0))

    if alternative == 'two-sided':
        p_value = float(min(1.0, 2.0 * min(p_left, p_right)))
    elif alternative == 'greater':
        p_value = p_left
    elif alternative == 'less':
        p_value = p_right
    else:
        raise ValueError(
            "alternative должен быть 'two-sided', 'greater' или 'less'."
        )

    return p_value


# 1. Загрузка данных (CSV лежит в одной папке со скриптом)
csv_path = Path(__file__).resolve().parent / 'Cookie_Cats_cleaned_v01.csv'
df = pd.read_csv(csv_path)

alpha = 0.05
metrics = ['retention_1', 'retention_7']
results = []

# 2. Расчёт Z-теста для долей и бутстрэпа по каждой метрике
for metric in metrics:
    ctrl = df.loc[df['version'] == 'gate_30', metric].astype(int).to_numpy()
    test = df.loc[df['version'] == 'gate_40', metric].astype(int).to_numpy()

    k_ctrl, n_ctrl = int(ctrl.sum()), len(ctrl)
    k_test, n_test = int(test.sum()), len(test)
    p_ctrl, p_test = k_ctrl / n_ctrl, k_test / n_test

    z_stat, p_val_z = proportions_ztest(
        count_test=k_test,
        nobs_test=n_test,
        count_ctrl=k_ctrl,
        nobs_ctrl=n_ctrl,
        alternative='two-sided',
    )

    p_val_boot = bootstrap_2samp(
        test,
        ctrl,
        alternative='two-sided',
        random_state=42,
    )

    results.append({
        'metric': metric,
        'gate_30_%': round(p_ctrl * 100, 2),
        'gate_40_%': round(p_test * 100, 2),
        'diff_pp': round((p_test - p_ctrl) * 100, 2),
        'z_stat': round(z_stat, 3),
        'z_pvalue': round(p_val_z, 4),
        'boot_pvalue': round(p_val_boot, 4),
        'significant': (p_val_z < alpha) and (p_val_boot < alpha),
    })

res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))