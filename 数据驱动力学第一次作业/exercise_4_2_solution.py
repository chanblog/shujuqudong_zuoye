from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, CubicSpline
from scipy.optimize import least_squares

out_dir = Path(".")
x = np.arange(1, 25, dtype=float)
y = np.array(
    [75, 77, 76, 73, 69, 68, 63, 59, 57, 55, 54, 52,
     50, 50, 49, 49, 49, 50, 54, 56, 59, 63, 67, 72],
    dtype=float
)

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 180,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.0,
})

Xq = np.column_stack([x**2, x, np.ones_like(x)])
coef_quad, *_ = np.linalg.lstsq(Xq, y, rcond=None)
Aq, Bq, Cq = coef_quad
y_quad_nodes = Xq @ coef_quad
res_quad = y - y_quad_nodes
E2_quad = np.linalg.norm(res_quad, 2)



x_fine = np.linspace(1.0, 24.0, 2301)
linear_interp = interp1d(x, y, kind="linear")
spline_interp = CubicSpline(x, y, bc_type="natural")
y_linear = linear_interp(x_fine)
y_spline = spline_interp(x_fine)
y_quad_fine = Aq * x_fine**2 + Bq * x_fine + Cq


def model_cos(xv, p):
    A, B, C = p
    return A * np.cos(B * xv) + C

def residual_cos(p, xv, yv):
    return model_cos(xv, p) - yv

def jacobian_cos(p, xv, yv):
    A, B, C = p
    J = np.empty((xv.size, 3), dtype=float)
    J[:, 0] = np.cos(B * xv)
    J[:, 1] = -A * xv * np.sin(B * xv)
    J[:, 2] = 1.0
    return J

p0 = np.array([14.0, 2.0 * np.pi / 24.0, 63.0], dtype=float)
nlres = least_squares(
    residual_cos,
    p0,
    jac=jacobian_cos,
    args=(x, y),
    method="lm",
    max_nfev=2000,
)
Ac, Bc, Cc = nlres.x
y_cos_fine = model_cos(x_fine, nlres.x)
E2_cos = np.linalg.norm(nlres.fun, 2)


A0_grid = np.linspace(-20.0, 20.0, 9)
B0_grid = np.linspace(0.05, 0.50, 10)
C0_grid = np.linspace(50.0, 70.0, 5)

rows = []
for A0 in A0_grid:
    for B0 in B0_grid:
        for C0 in C0_grid:
            res0 = least_squares(
                residual_cos,
                np.array([A0, B0, C0], dtype=float),
                jac=jacobian_cos,
                args=(x, y),
                method="lm",
                max_nfev=2000,
            )
            rows.append({
                "A0": A0, "B0": B0, "C0": C0,
                "A_final": res0.x[0],
                "B_final": res0.x[1],
                "C_final": res0.x[2],
                "E2_final": float(np.linalg.norm(res0.fun, 2)),
                "success": bool(res0.success),
                "nfev": int(res0.nfev),
            })

scan_df = pd.DataFrame(rows)
best_E2 = scan_df["E2_final"].min()
scan_df["is_global_minimum"] = np.isclose(scan_df["E2_final"], best_E2, atol=1e-6)

summary_B0 = (
    scan_df.groupby("B0")
    .agg(
        global_rate=("is_global_minimum", "mean"),
        mean_E2=("E2_final", "mean"),
        min_E2=("E2_final", "min"),
        max_E2=("E2_final", "max"),
    )
    .reset_index()
)

summary_A0 = (
    scan_df.groupby("A0")
    .agg(global_rate=("is_global_minimum", "mean"), mean_E2=("E2_final", "mean"))
    .reset_index()
)

summary_C0 = (
    scan_df.groupby("C0")
    .agg(global_rate=("is_global_minimum", "mean"), mean_E2=("E2_final", "mean"))
    .reset_index()
)


pd.DataFrame({
    "x_fine": x_fine,
    "linear_interp": y_linear,
    "natural_cubic_spline": y_spline,
    "quadratic_fit": y_quad_fine,
    "cosine_fit": y_cos_fine,
}).to_csv(out_dir / "exercise_4_2_dense_curves.csv", index=False)

scan_df.to_csv(out_dir / "exercise_4_2_initial_guess_scan.csv", index=False)


fig = plt.figure(figsize=(8.2, 5.4))
ax = fig.add_subplot(111)
ax.plot(x, y, "o", label=r"Measured data")
ax.plot(x_fine, y_quad_fine, label=r"Quadratic LS fit: $Ax^2+Bx+C$")
ax.plot(x_fine, y_linear, label=r"Linear interpolation")
ax.plot(x_fine, y_spline, label=r"Natural cubic spline")
ax.plot(x_fine, y_cos_fine, label=r"Nonlinear LS fit: $A\cos(Bx)+C$")
ax.set_xlabel(r"Time, $x$ (hour)")
ax.set_ylabel(r"Temperature")
ax.set_title(r"Exercise 4-2: data fitting and interpolation")
ax.legend(frameon=True)
fig.tight_layout()
fig.savefig(out_dir / "exercise_4_2_fit_comparison.png", bbox_inches="tight")
plt.close(fig)


fig = plt.figure(figsize=(7.8, 5.0))
ax = fig.add_subplot(111)
ax.plot(summary_B0["B0"], summary_B0["mean_E2"], "o-", label=r"Mean final $E_2$")
ax.plot(summary_B0["B0"], summary_B0["min_E2"], "s--", label=r"Minimum final $E_2$")
ax.plot(summary_B0["B0"], summary_B0["max_E2"], "d-.", label=r"Maximum final $E_2$")
ax.set_xlabel(r"Initial guess $B_0$")
ax.set_ylabel(r"Final $E_2$")
ax.set_title(r"Sensitivity of the cosine fit to the initial frequency guess $B_0$")
ax.legend(frameon=True)
fig.tight_layout()
fig.savefig(out_dir / "exercise_4_2_sensitivity_B0.png", bbox_inches="tight")
plt.close(fig)


fig = plt.figure(figsize=(7.8, 5.0))
ax = fig.add_subplot(111)
ax.plot(summary_A0["A0"], summary_A0["global_rate"], "o-")
ax.set_xlabel(r"Initial guess $A_0$")
ax.set_ylabel(r"Probability of reaching global minimum")
ax.set_title(r"Global-convergence rate versus initial amplitude $A_0$")
fig.tight_layout()
fig.savefig(out_dir / "exercise_4_2_sensitivity_A0.png", bbox_inches="tight")
plt.close(fig)


fig = plt.figure(figsize=(7.8, 5.0))
ax = fig.add_subplot(111)
ax.plot(summary_C0["C0"], summary_C0["global_rate"], "o-")
ax.set_xlabel(r"Initial guess $C_0$")
ax.set_ylabel(r"Probability of reaching global minimum")
ax.set_title(r"Global-convergence rate versus initial offset $C_0$")
fig.tight_layout()
fig.savefig(out_dir / "exercise_4_2_sensitivity_C0.png", bbox_inches="tight")
plt.close(fig)

print("Quadratic coefficients [A, B, C] =", coef_quad)
print("Quadratic E2 =", E2_quad)
print("Cosine coefficients [A, B, C] =", nlres.x)
print("Cosine E2 =", E2_cos)
