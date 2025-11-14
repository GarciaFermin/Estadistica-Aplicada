import numpy as np
from scipy.stats import chi2_contingency, chi2

# Matriz observada
observada = np.array([
    [450, 680, 320],
    [45,  80,  40],
    [5,   40,  40]
])

alpha = 0.01 # Nivel de significancia

# Chi-cuadrado con SciPy (sin corrección Yates ya que no es 2x2)
chi2_obs, p_value, grados_libertad, esperada = chi2_contingency(observada, correction=False)

# Valor crítico de chi-cuadrado
chi2_critico = chi2.ppf(1 - alpha, grados_libertad)

# Resultados
print("=== MATRIZ OBSERVADA ===")
print(observada)

print("\n=== MATRIZ ESPERADA ===")
print(esperada)

print("\n=== RESULTADOS ===")
print(f"Chi-cuadrado observado: {chi2_obs:.4f}")
print(f"Grados de libertad: {grados_libertad}")
print(f"Valor crítico (alpha={alpha}): {chi2_critico:.4f}")

# Decisión con valor crítico
if chi2_obs > chi2_critico:
    print("\nConclusión: Se RECHAZA H0 (chi observado es mayor al crítico).")
else:
    print("\nConclusión: NO se rechaza H0 (chi observado es menor o igual al crítico).")
