#!/usr/bin/env python3
"""
Simulación experimental verificada para:
1. Data Leakage (selección de características antes del split y target proxy leakage)
2. Métricas de error (MAE, MSE, RMSE, MAPE, MBE, MASE) y sensibilidad a outliers
3. Impacto del Análisis del Sistema de Medición (MSA / Gauge R&R) en errores e inferencia
4. Curva de sesgo-varianza (subajuste vs. sobreajuste)
"""

import math
import random
import statistics


def solve_linear_system(A, b):
    """Eliminación gaussiana con pivoteo parcial y regularización ridge mínima."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot_row] = M[pivot_row], M[col]
        pivot = M[col][col]
        if abs(pivot) < 1e-12:
            pivot = 1e-12
        for j in range(col, n + 1):
            M[col][j] /= pivot
        for r in range(n):
            if r != col:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_ols(X, y, ridge=1e-6):
    """Ajuste lineal y = w0 + w1*x1 + ... con regularización L2 mínima para estabilidad."""
    n = len(X)
    p = len(X[0])
    # Añadir columna de intercepto
    Xd = [[1.0] + row for row in X]
    m = p + 1
    XtX = [[0.0] * m for _ in range(m)]
    Xty = [0.0] * m
    for i in range(n):
        xi = Xd[i]
        yi = y[i]
        for j in range(m):
            Xty[j] += xi[j] * yi
            for k in range(m):
                XtX[j][k] += xi[j] * xi[k]
    for j in range(1, m):
        XtX[j][j] += ridge
    return solve_linear_system(XtX, Xty)


def predict_ols(X, beta):
    return [beta[0] + sum(beta[j + 1] * row[j] for j in range(len(row))) for row in X]


def metrics(y_true, y_pred):
    n = len(y_true)
    errs = [y_pred[i] - y_true[i] for i in range(n)]
    abs_errs = [abs(e) for e in errs]
    sq_errs = [e * e for e in errs]
    mae = sum(abs_errs) / n
    mse = sum(sq_errs) / n
    rmse = math.sqrt(mse)
    mbe = sum(errs) / n
    mape = 100.0 * sum(abs(errs[i]) / abs(y_true[i]) for i in range(n) if abs(y_true[i]) > 1e-9) / n
    y_mean = sum(y_true) / n
    ss_tot = sum((yi - y_mean) ** 2 for yi in y_true)
    ss_res = sum(sq_errs)
    r2 = 1.0 - (ss_res / ss_tot if ss_tot > 1e-12 else 0.0)
    naive_diffs = [abs(y_true[i] - y_true[i - 1]) for i in range(1, n)]
    mase = mae / (sum(naive_diffs) / len(naive_diffs)) if naive_diffs else float("nan")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape, "MBE": mbe, "R2": r2, "MASE": mase}


def pearson_r(x, y):
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    den = math.sqrt(sum((xi - mx) ** 2 for xi in x) * sum((yi - my) ** 2 for yi in y))
    return num / den if den > 1e-12 else 0.0


def experiment_1_leakage():
    print("=" * 72)
    print("EXPERIMENTO 1A: FEATURE SELECTION LEAKAGE (p=1000 ruido, n=100, k=10)")
    print("=" * 72)
    rng = random.Random(202611)
    n_total, p, k_top = 100, 1000, 10
    n_train = 70
    # Datos puramente aleatorios independientes (señal real = 0)
    X = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n_total)]
    y = [50.0 + rng.gauss(0.0, 5.0) for _ in range(n_total)]

    # MODO CON FUGA: seleccionar top-k correlacionadas usando TODO el dataset antes del split
    corrs_all = [(abs(pearson_r([row[j] for row in X], y)), j) for j in range(p)]
    corrs_all.sort(reverse=True)
    top_leak = [j for _, j in corrs_all[:k_top]]

    X_train_leak = [[X[i][j] for j in top_leak] for i in range(n_train)]
    X_test_leak = [[X[i][j] for j in top_leak] for i in range(n_train, n_total)]
    y_train = y[:n_train]
    y_test = y[n_train:]

    beta_leak = fit_ols(X_train_leak, y_train)
    pred_test_leak = predict_ols(X_test_leak, beta_leak)
    m_leak = metrics(y_test, pred_test_leak)

    # MODO SIN FUGA: seleccionar top-k SOLO con n_train
    corrs_train = [(abs(pearson_r([X[i][j] for i in range(n_train)], y_train)), j) for j in range(p)]
    corrs_train.sort(reverse=True)
    top_clean = [j for _, j in corrs_train[:k_top]]

    X_train_clean = [[X[i][j] for j in top_clean] for i in range(n_train)]
    X_test_clean = [[X[i][j] for j in top_clean] for i in range(n_train, n_total)]
    beta_clean = fit_ols(X_train_clean, y_train)
    pred_test_clean = predict_ols(X_test_clean, beta_clean)
    m_clean = metrics(y_test, pred_test_clean)

    # Línea base (media de train)
    mean_tr = sum(y_train) / len(y_train)
    m_base = metrics(y_test, [mean_tr] * len(y_test))

    # Producción real independiente (n_prod = 200)
    X_prod = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(200)]
    y_prod = [50.0 + rng.gauss(0.0, 5.0) for _ in range(200)]
    pred_prod_leak = predict_ols([[row[j] for j in top_leak] for row in X_prod], beta_leak)
    m_prod_leak = metrics(y_prod, pred_prod_leak)

    print(f"Con Fuga (Test contaminado)   -> MAE={m_leak['MAE']:.4f}, MSE={m_leak['MSE']:.4f}, RMSE={m_leak['RMSE']:.4f}, R2={m_leak['R2']:.4f}")
    print(f"Sin Fuga (Test honesto)       -> MAE={m_clean['MAE']:.4f}, MSE={m_clean['MSE']:.4f}, RMSE={m_clean['RMSE']:.4f}, R2={m_clean['R2']:.4f}")
    print(f"Modelo Base (Media constante) -> MAE={m_base['MAE']:.4f}, MSE={m_base['MSE']:.4f}, RMSE={m_base['RMSE']:.4f}, R2={m_base['R2']:.4f}")
    print(f"Con Fuga en Producción real   -> MAE={m_prod_leak['MAE']:.4f}, MSE={m_prod_leak['MSE']:.4f}, RMSE={m_prod_leak['RMSE']:.4f}, R2={m_prod_leak['R2']:.4f}")

    print("\n" + "=" * 72)
    print("EXPERIMENTO 1B: TARGET PROXY LEAKAGE (Variable post-evento)")
    print("=" * 72)
    # Consumo energético industrial (kWh) = 12 + 0.45*temp + 1.8*carga + ruido
    n_s = 150
    temp = [rng.uniform(20, 45) for _ in range(n_s)]
    carga = [rng.uniform(1, 10) for _ in range(n_s)]
    y_kwh = [12.0 + 0.45 * temp[i] + 1.8 * carga[i] + rng.gauss(0, 1.2) for i in range(n_s)]
    # Variable proxy fugada: registro contable post-consumo
    proxy_post = [0.92 * y_kwh[i] + rng.gauss(0, 0.25) for i in range(n_s)]

    X_fuga = [[temp[i], carga[i], proxy_post[i]] for i in range(n_s)]
    X_limpio = [[temp[i], carga[i]] for i in range(n_s)]

    b_fuga = fit_ols(X_fuga[:100], y_kwh[:100])
    b_limpio = fit_ols(X_limpio[:100], y_kwh[:100])

    m_fuga_val = metrics(y_kwh[100:], predict_ols(X_fuga[100:], b_fuga))
    m_limpio_val = metrics(y_kwh[100:], predict_ols(X_limpio[100:], b_limpio))

    # En producción real antes del cierre contable, proxy_post vale 0 o su promedio histórico (~37.5)
    mean_proxy = sum(proxy_post[:100]) / 100.0
    X_prod_real = [[temp[i], carga[i], mean_proxy] for i in range(100, n_s)]
    m_fuga_prod = metrics(y_kwh[100:], predict_ols(X_prod_real, b_fuga))

    print(f"Modelo con Target Leakage (validación offline) -> MAE={m_fuga_val['MAE']:.4f}, MSE={m_fuga_val['MSE']:.4f}, RMSE={m_fuga_val['RMSE']:.4f}, R2={m_fuga_val['R2']:.4f}")
    print(f"Modelo con Target Leakage (producción real)    -> MAE={m_fuga_prod['MAE']:.4f}, MSE={m_fuga_prod['MSE']:.4f}, RMSE={m_fuga_prod['RMSE']:.4f}, R2={m_fuga_prod['R2']:.4f}")
    print(f"Modelo Limpio sin Fuga (validación = prod.)    -> MAE={m_limpio_val['MAE']:.4f}, MSE={m_limpio_val['MSE']:.4f}, RMSE={m_limpio_val['RMSE']:.4f}, R2={m_limpio_val['R2']:.4f}")


def experiment_2_error_metrics():
    print("\n" + "=" * 72)
    print("EXPERIMENTO 2: SENSIBILIDAD DE MÉTRICAS DE ERROR (MAE, MSE, RMSE, MAPE, MASE)")
    print("=" * 72)
    y_true = [20.0, 22.0, 25.0, 24.0, 28.0, 30.0, 29.0, 33.0, 35.0, 36.0]
    y_pred_clean = [20.5, 21.4, 24.2, 24.8, 27.3, 30.9, 28.1, 32.4, 35.8, 35.2]
    # Introducimos un único outlier severo en el dato 8 (error de +18 unidades)
    y_pred_outlier = y_pred_clean[:]
    y_pred_outlier[7] = 51.0  # real=33.0 -> error=+18.0
    # Error sistemático (sesgo positivo constante de +3.0 en todas las predicciones)
    y_pred_bias = [v + 3.0 for v in y_true]

    for label, yp in [
        ("Errores uniformes pequeños", y_pred_clean),
        ("Un único outlier (+18 u.)", y_pred_outlier),
        ("Sesgo instrumental (+3 u.)", y_pred_bias),
    ]:
        m = metrics(y_true, yp)
        print(
            f"{label:28s} | MAE={m['MAE']:6.3f} | MSE={m['MSE']:7.3f} | RMSE={m['RMSE']:6.3f} | "
            f"RMSE/MAE={m['RMSE']/m['MAE']:5.3f} | MAPE={m['MAPE']:6.2f}% | MBE={m['MBE']:+6.3f} | MASE={m['MASE']:5.3f}"
        )


def experiment_3_msa():
    print("\n" + "=" * 72)
    print("EXPERIMENTO 3: IMPACTO DE ERRORES MSA (GAUGE R&R Y ATENUACIÓN)")
    print("=" * 72)
    rng = random.Random(202611)
    n = 400
    x_true = [rng.uniform(10.0, 50.0) for _ in range(n)]
    sigma_proc = 1.0
    beta_true = 2.5
    alpha_true = 10.0
    y_true = [alpha_true + beta_true * x + rng.gauss(0.0, sigma_proc) for x in x_true]
    var_x = statistics.pvariance(x_true)
    sigma_total_y = statistics.pstdev(y_true)

    print(f"Pendiente verdadera beta = {beta_true:.4f}, Var(X_real) = {var_x:.2f}, std(Y_real) = {sigma_total_y:.3f}")
    # Variamos el ruido del sistema de medición en X (sigma_rep^2 + sigma_reprod^2) y en lectura Y
    configs = [
        ("Sistema Ideal (sin ruido MSA)", 0.0, 0.0),
        ("MSA Excelente (%GRR < 10%)", 0.8, 0.6),
        ("MSA Marginal (%GRR 10%-30%)", 2.4, 1.8),
        ("MSA Inaceptable (%GRR > 30%)", 5.5, 4.2),
    ]
    for nombre, sig_rep, sig_reprod in configs:
        sig_msa = math.sqrt(sig_rep**2 + sig_reprod**2)
        # Error MSA tanto en sensor X como en medición Y (en escala proporcional)
        x_meas = [x + rng.gauss(0.0, sig_rep) + rng.gauss(0.0, sig_reprod) for x in x_true]
        y_meas = [y + rng.gauss(0.0, sig_msa * 0.8) for y in y_true]
        X_m = [[xm] for xm in x_meas[:300]]
        b = fit_ols(X_m, y_meas[:300], ridge=0.0)
        # Evaluamos contra el valor medido y contra el valor real
        pred_test_meas = predict_ols([[xm] for xm in x_meas[300:]], b)
        m_vs_true = metrics(y_true[300:], pred_test_meas)
        grr_pct = 100.0 * sig_msa / math.sqrt(var_x + sig_msa**2)
        print(
            f"{nombre:30s} | sigma_MSA={sig_msa:5.3f} | %GRR={grr_pct:5.2f}% | "
            f"beta_hat={b[1]:5.3f} | MSE_real={m_vs_true['MSE']:7.3f} | RMSE_real={m_vs_true['RMSE']:6.3f}"
        )


def experiment_4_bias_variance():
    print("\n" + "=" * 72)
    print("EXPERIMENTO 4: CURVA SESGO-VARIANZA (GRADO POLINÓMICO d=1..9)")
    print("=" * 72)
    rng = random.Random(202611)
    n_tr, n_te = 13, 100
    x_tr = [-3.0 + 6.0 * i / (n_tr - 1) for i in range(n_tr)]
    y_tr = [10.0 + 3.0 * math.sin(0.9 * x) + 0.4 * x + rng.gauss(0.0, 0.9) for x in x_tr]
    x_te = [-3.0 + 6.0 * rng.random() for _ in range(n_te)]
    y_te = [10.0 + 3.0 * math.sin(0.9 * x) + 0.4 * x + rng.gauss(0.0, 0.9) for x in x_te]

    for deg in [1, 2, 3, 5, 7, 9]:
        Xtr_poly = [[(x / 3.0) ** k for k in range(1, deg + 1)] for x in x_tr]
        Xte_poly = [[(x / 3.0) ** k for k in range(1, deg + 1)] for x in x_te]
        beta = fit_ols(Xtr_poly, y_tr, ridge=1e-9)
        m_tr = metrics(y_tr, predict_ols(Xtr_poly, beta))
        m_te = metrics(y_te, predict_ols(Xte_poly, beta))
        print(
            f"Grado d={deg} | MSE_train={m_tr['MSE']:7.4f} | RMSE_train={m_tr['RMSE']:6.4f} | "
            f"MSE_test={m_te['MSE']:7.4f} | RMSE_test={m_te['RMSE']:6.4f}"
        )


if __name__ == "__main__":
    experiment_1_leakage()
    experiment_2_error_metrics()
    experiment_3_msa()
    experiment_4_bias_variance()
