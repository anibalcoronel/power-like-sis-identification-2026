# power-like-sis-identification-2026
MATLAB code to reproduce the 1D and 2D numerical examples for parameter identification in a reaction-diffusion SIS model with power-like incidence (Coronel, Huancas &amp; Sepúlveda, 2026).
# Identification of a Power-Like Reaction Term in a Reaction-Diffusion SIS Model

This repository contains the official MATLAB scripts to reproduce all 1D and 2D numerical experiments presented in the paper:

> **Identification of a power-like reaction term in a reaction-diffusion SIS model**  
> Aníbal Coronel, Fernando Huancas, and Mauricio Sepúlveda (2026).

---

## Repository Structure

* `main_examples_for_SeMA.m` — Interactive master script to execute any individual numerical example or run the entire suite sequentially.
* `SeMA_journal_1D_example_1.m` — **Example 1 (1D):** Identification of nonlinear incidence exponents $(p, q)$ via Quasi-Newton (BFGS) and exact discrete adjoint gradients.
* `SeMA_journal_1D_example_2.m` — **Example 2 (1D):** Identification of 8 space-time dependent reaction coefficients $(\beta, \gamma)$.
* `SeMA_journal_1D_example_3.m` — **Example 3 (1D):** Simultaneous identification of all 10 parameters $(\beta, \gamma, q, p)$ in 1D.
* `SeMA_journal_1D_example_4.m` — **Example 4 (2D):** Simultaneous 10-parameter identification on the unit square $[0,1]^2$ with unitary incidence $(q=p=1)$.
* `SeMA_journal_1D_example_5.m` — **Example 5 (2D):** Comparative 2D study across non-unitary incidence regimes ($p > q$ and $p < q$).

---

## Requirements

* **MATLAB** (tested on R2022b or newer).
* **Optimization Toolbox** (required for `fminunc` and `fmincon`).

---

## How to Run

1. Clone this repository and open MATLAB in the root folder:
   ```bash
   git clone https://github.com<tu-usuario>/power-like-sis-identification-2026.git
   cd power-like-sis-identification-2026
   ```
2. Run the master script in the MATLAB Command Window:
   ```matlab
   main_examples_for_SeMA
   ```
3. Choose an option `[0-6]` from the interactive menu:
   * `[1]` – `[5]`: Run a specific numerical example.
   * `[6]`: Run all 5 examples sequentially.

### Generated Outputs
* **1D Figures (`Examples 1–3`):** Saved automatically as `.eps` and `.pdf` inside `FIGURAS_SEMA/`.
* **2D Figures (`Examples 4–5`):** Saved automatically as `.eps` and `.pdf` inside `FIGURAS_SEMA_2D/`.

---

## Citation

If you use this code in your research, please cite our work:

```bibtex
@article{Coronel2026SIS,
  title   = {Identification of a power-like reaction term in a reaction-diffusion SIS model},
  author  = {Coronel, An\({\'\i}\)bal and Huancas, Fernando and Sep{\'u}lveda, Mauricio},
  journal = {SeMA Journal},
  year    = {2026}
}
```
