import pandas as pd
import numpy as np

def generate_synthetic_perovskites(num_samples=1000):
    np.random.seed(42)

    # Generate A-site, B-site, X-site elements randomly
    a_sites = ['Cs', 'Rb', 'K', 'Na', 'Li', 'MA', 'FA']
    b_sites = ['Pb', 'Sn', 'Ge', 'Bi', 'Sb']
    x_sites = ['I', 'Br', 'Cl']

    data = []

    # Ionic radii roughly (in Angstroms)
    radii = {
        'Cs': 1.67, 'Rb': 1.52, 'K': 1.38, 'Na': 1.02, 'Li': 0.76, 'MA': 2.17, 'FA': 2.53,
        'Pb': 1.19, 'Sn': 0.93, 'Ge': 0.73, 'Bi': 1.03, 'Sb': 0.76,
        'I': 2.20, 'Br': 1.96, 'Cl': 1.81
    }

    # Electronegativity roughly
    en = {
        'Cs': 0.79, 'Rb': 0.82, 'K': 0.82, 'Na': 0.93, 'Li': 0.98, 'MA': 2.5, 'FA': 2.5,
        'Pb': 2.33, 'Sn': 1.96, 'Ge': 2.01, 'Bi': 2.02, 'Sb': 2.05,
        'I': 2.66, 'Br': 2.96, 'Cl': 3.16
    }

    space_groups = [221, 62, 167, 186, 12]

    for _ in range(num_samples):
        A = np.random.choice(a_sites)
        B = np.random.choice(b_sites)
        X = np.random.choice(x_sites)

        rA = radii[A]
        rB = radii[B]
        rX = radii[X]

        # Calculate Goldschmidt tolerance factor
        t = (rA + rX) / (np.sqrt(2) * (rB + rX))

        # Calculate Octahedral factor
        mu = rB / rX

        # Stability is generally favored for 0.8 < t < 1.05 and 0.44 < mu < 0.90
        # Add some random noise to the stability criteria
        stable_t = 0.8 <= t <= 1.05
        stable_mu = 0.41 <= mu <= 0.90

        stability_score = float(stable_t) + float(stable_mu) + np.random.normal(0, 0.5)
        stable = 1 if stability_score >= 1.0 else 0

        # Formation energy: negative means stable
        formation_energy = np.random.normal(loc=-1.0 if stable else 0.5, scale=0.5)

        # Band gap: typically 1.0 - 3.0 eV for stable, wider for unstable
        band_gap = np.clip(np.random.normal(loc=2.0 if stable else 4.0, scale=1.0), 0, 10)

        # Density: usually 4-7 g/cm^3
        density = np.random.normal(loc=5.5, scale=1.0)

        # Electronegativity difference
        en_diff = abs(en[A] - en[B])

        # Lattice parameters and cell volume
        a = np.random.normal(loc=6.0, scale=0.5)
        V = a ** 3

        # SG
        sg = np.random.choice(space_groups)

        # Introduce some missing values randomly (5% chance)
        def maybe_missing(val):
            return np.nan if np.random.rand() < 0.05 else val

        data.append({
            'A_site': A,
            'B_site': B,
            'X_site': X,
            'Formation_Energy': maybe_missing(formation_energy),
            'Band_Gap': maybe_missing(band_gap),
            'Density': maybe_missing(density),
            'Tolerance_Factor': maybe_missing(t),
            'Octahedral_Factor': maybe_missing(mu),
            'Electronegativity_Diff': maybe_missing(en_diff),
            'Atomic_Radius_Ratio': maybe_missing(rA / rB),
            'Lattice_Parameter_a': maybe_missing(a),
            'Cell_Volume': maybe_missing(V),
            'Space_Group': maybe_missing(sg),
            'Stability': stable
        })

    df = pd.DataFrame(data)
    df.to_csv('data/raw/synthetic_perovskites.csv', index=False)
    print(f"Generated {num_samples} samples and saved to data/raw/synthetic_perovskites.csv")
    print(f"Stability balance: {df['Stability'].mean():.2f}")

if __name__ == "__main__":
    generate_synthetic_perovskites(1200)
