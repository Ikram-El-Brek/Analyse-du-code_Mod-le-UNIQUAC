import numpy as np #  Bibliothèque pour les calculs numériques
import matplotlib.pyplot as plt #  Bibliothèque pour les graphiques; pour tracer les courbes des coefficients d’activité et del’énergie de Gibbs excédentaire
from scipy.integrate import simpson #  la méthode de Simpson pour faire une intégration numérique, utilisée dans la vérification de Gibbs–Duhem


def uniquac_binary(x1, T, r1, r2, q1, q2, a12, a21): # Définition de la fonction qui calcule les coefficients d’activité γ₁ et γ₂ pour un mélange binaire selon le modèle UNIQUAC
    """
    Calcul des coefficients d'activité avec le modèle UNIQUAC binaire
    """

    R = 8.314          # J/(mol·K)
    z = 10             # Nombre de coordination du modèle UNIQUAC (typiquement 10)
    x2 = 1.0 - x1     # Fraction molaire du composant 2

    # Fractions de volume ;Représentent la contribution volumique de chaque composant ils dépendent des paramètres de volume r
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)

    # Fractions de surface ; Représentent la contribution de surface de chaque composant ils dépendent des paramètres de surface q
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    # Paramètres l pour la partie combinatorielle du modèle UNIQUAC binaire ; ils sont liés à la forme et taille des molécules
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    # Partie combinatorielle du modèle UNIQUAC binaire ; elle prend en compte les différences de taille et de forme des molécules dans le mélange
    ln_gamma1_comb = (
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    ) # Calcul du coefficient d'activité combinatoire pour le composant 1

    ln_gamma2_comb = (
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    ) # Calcul du coefficient d'activité combinatoire pour le composant 2

    # Paramètres tau ;interactions énergétiques réduites entre les composants du modèle UNIQUAC
    tau12 = np.exp(-a12 / T) 
    tau21 = np.exp(-a21 / T)

    # Partie résiduelle 
    ln_gamma1_res = q1 * (
        1
        - np.log(theta1 + theta2 * tau21)
        - theta1 / (theta1 + theta2 * tau21)
        - theta2 * tau12 / (theta2 + theta1 * tau12)
    ) # Calcul du coefficient d'activité résiduel pour le composant 1

    ln_gamma2_res = q2 * (
        1
        - np.log(theta2 + theta1 * tau12)
        - theta2 / (theta2 + theta1 * tau12)
        - theta1 * tau21 / (theta1 + theta2 * tau21)
    ) # Calcul du coefficient d'activité résiduel pour le composant 2

    # Coefficients d'activité totaux 
    ln_gamma1 = ln_gamma1_comb + ln_gamma1_res # Coefficient d'activité total pour le composant 1 
    ln_gamma2 = ln_gamma2_comb + ln_gamma2_res # Coefficient d'activité total pour le composant 2

    gamma1 = np.exp(ln_gamma1) # Conversion du logarithme naturel du coefficient d'activité en coefficient d'activité pour le composant 1
    gamma2 = np.exp(ln_gamma2) # Conversion du logarithme naturel du coefficient d'activité en coefficient d'activité pour le composant 2

    return gamma1, gamma2 # Retourne les coefficients d'activité pour les deux composants du mélange binaire


# =================================================
# Exemple : Acétone (1) – Chloroforme (2) à 50 °C
# =================================================

T = 323.15  # K

# Paramètres structurels
r1, q1 = 2.574, 2.336   # Acétone
r2, q2 = 2.870, 2.410   # Chloroforme

# Paramètres d’énergie (K)
a12 = -52.39 # Acétone -> Chloroforme 
a21 = 340.35 # Chloroforme -> Acétone

# Calcul des coefficients d’activité sur toute la gamme de compositions
x1_range = np.linspace(0.001, 0.999, 100)
gamma1_vals, gamma2_vals = uniquac_binary(
    x1_range, T, r1, r2, q1, q2, a12, a21
) # Appel de la fonction pour obtenir les coefficients d’activité pour chaque fraction molaire d’acétone et de chloroforme 

# =================================================
# Affichage des résultats
# =================================================

print("Résultats UNIQUAC pour Acétone (1) - Chloroforme (2) à T = 50 °C") # Affichage de l’en-tête des résultats 
print("=" * 60) #  Ligne de séparation de 60 caractères pour la mise en forme 
print(f"{'x_acetone':<12} {'gamma_acetone':<18} {'gamma_chloroforme':<18}") # Affichage des en-têtes des colonnes avec un formatage pour l’alignement
print("-" * 60) #  Ligne de séparation de 60 caractères pour la mise en forme

for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<18.4f} {gamma2_vals[i]:<18.4f}") #  Affichage des valeurs de fraction molaire d’acétone et des coefficients d’activité correspondants pour des indices spécifiques avec un formatage pour l’alignement

# =================================================
# Vérification de Gibbs–Duhem
# =================================================

area1 = simpson(np.log(gamma1_vals) * x1_range, x1_range) # Intégration numérique de ln(γ₁) * x₁ sur la gamme de fractions molaires d’acétone
area2 = simpson(np.log(gamma2_vals) * (1 - x1_range), x1_range) # Intégration numérique de ln(γ₂) * x₂ sur la gamme de fractions molaires de chloroforme

print("\nVérification Gibbs–Duhem :")  # Affichage de l’en-tête pour la vérification de Gibbs–Duhem
print(f"Aire ln(gamma1) = {area1:.6f}") # Affichage de l’aire sous la courbe de ln(γ₁) * x₁ 
print(f"Aire ln(gamma2) = {area2:.6f}") # Affichage de l’aire sous la courbe de ln(γ₂) * x₂ 
print(f"Différence = {abs(area1 - area2):.6e} (doit être proche de 0)") # Affichage de la différence entre les deux aires, qui doit être proche de zéro selon l’équation de Gibbs–Duhem

# =================================================
# Graphiques
# =================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5)) # Création d’une figure avec deux sous-graphiques côte à côte 

# Coefficients d'activité
ax1.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='γ acétone') # Tracé du coefficient d’activité de l’acétone en fonction de sa fraction molaire
ax1.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='γ chloroforme') # Tracé du coefficient d’activité du chloroforme en fonction de la fraction molaire d’acétone
ax1.axhline(y=1, linestyle='--', alpha=0.3) # Ligne horizontale à y=1 pour référence 
ax1.set_xlabel("Fraction molaire acétone, x₁") # Étiquette de l’axe des x pour la fraction molaire d’acétone
ax1.set_ylabel("Coefficient d'activité γ") # Étiquette de l’axe des y pour le coefficient d’activité
ax1.set_title("UNIQUAC – Coefficients d'activité", fontweight='bold') # Titre du graphique avec mise en gras 
ax1.legend() # Affichage de la légende pour les courbes de gamma1 et gamma2
ax1.grid(True, alpha=0.3) # Activation de la grille avec une transparence de 0.3 pour une meilleure lisibilité 

# Énergie de Gibbs excédentaire
GE_RT = x1_range * (1 - x1_range) * (
    np.log(gamma1_vals) + np.log(gamma2_vals)
) # Calcul de l’énergie de Gibbs excédentaire normalisée par RT en utilisant les coefficients d’activité 
ax2.plot(x1_range, GE_RT, 'g-', linewidth=2) # Tracé de l’énergie de Gibbs excédentaire en fonction de la fraction molaire d’acétone
ax2.axhline(y=0, color='k', linewidth=0.5) # Ligne horizontale à y=0 pour référence 
ax2.set_xlabel("Fraction molaire acétone, x₁") # Étiquette de l’axe des x pour la fraction molaire d’acétone
ax2.set_ylabel(r"$G^E / RT$") # Étiquette de l’axe des y pour l’énergie de Gibbs excédentaire normalisée
ax2.set_title("Énergie de Gibbs excédentaire", fontweight='bold') # Titre du graphique avec mise en gras
ax2.grid(True, alpha=0.3) # Activation de la grille avec une transparence de 0.3 pour une meilleure lisibilité

plt.tight_layout() # Ajustement de la disposition pour éviter le chevauchement des éléments
plt.savefig("uniquac_acetone_chloroforme.png", dpi=300, bbox_inches='tight') # Sauvegarde de la figure en haute résolution
plt.show() # Affichage de la figure avec les graphiques des coefficients d’activité et de l’énergie de Gibbs excédentaire
