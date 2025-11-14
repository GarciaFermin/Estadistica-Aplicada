import numpy as np
from scipy.stats import chi2

def prueba_bondad_ajuste_prob(observada, probabilidades, alpha, parametros_estimados):
    observada = np.array(observada, dtype=float)
    probabilidades = np.array(probabilidades, dtype=float)

    # Validaciones
    if len(observada) != len(probabilidades):
        raise ValueError("Las listas observada y probabilidades deben tener la misma longitud.")

    if np.any(probabilidades < 0):
        raise ValueError("Todas las probabilidades deben ser >= 0.")

    if abs(probabilidades.sum() - 1) > 1e-6:
        raise ValueError("Las probabilidades deben sumar 1.")

    # Total observado
    n = observada.sum()

    # Frecuencias esperadas
    esperada = n * probabilidades

    if np.any(esperada == 0):
        raise ValueError("Las frecuencias esperadas no pueden ser 0. Revisa tus probabilidades.")

    # Chi-cuadrado observado
    chi2_obs = np.sum((observada - esperada)**2 / esperada)

    # Grados de libertad
    k = len(observada)
    grados_libertad = k - 1 - parametros_estimados
    if grados_libertad <= 0:
        raise ValueError("Los grados de libertad deben ser positivos. Revisa los parámetros estimados.")

    # Valor crítico
    chi2_critico = chi2.ppf(1 - alpha, grados_libertad)

    # Resultados
    print("=== PRUEBA DE BONDAD DE AJUSTE ===")
    print("Frecuencias observadas:", observada)
    print("Probabilidades teóricas:", probabilidades)
    print("Frecuencias esperadas:", esperada)

    print(f"\nChi-cuadrado observado: {chi2_obs:.4f}")
    print(f"Grados de libertad: {grados_libertad}")
    print(f"Valor crítico (alpha={alpha}): {chi2_critico:.4f}")

    # Decisión
    if chi2_obs > chi2_critico:
        print("\nConclusión: Se RECHAZA H0 (los datos no siguen esa distribución).")
    else:
        print("\nConclusión: NO se rechaza H0 (los datos se ajustan bien a la distribución).")


# ================================
# EJEMPLO DE USO
# ================================

observada = [85, 65, 50]               # Datos observados
probabilidades = [0.4, 0.4, 0.2]        # Probabilidades teóricas del modelo
alpha = 0.05                            # Nivel de significancia
parametros_estimados = 0                # Ej: estimaste la media

prueba_bondad_ajuste_prob(observada, probabilidades, alpha, parametros_estimados)
