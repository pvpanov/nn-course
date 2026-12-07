"""C1 numbers: one-component tanh cell after a 4-sigma shock, then quiet days (zero input)."""
import math
for w in (0.9, 1.5):
    h = math.tanh(0.25 * 4)  # shock day from h=0
    hs = [h]
    for _ in range(40):
        h = math.tanh(w * h); hs.append(h)
    print(f"w={w}: shock-day h={hs[0]:.4f}, after 40 quiet days h={hs[40]:.5f}, forecast 0.1-0.4h={0.1-0.4*hs[40]:.5f}, factor at end w(1-h^2)={w*(1-hs[40]**2):.4f}")
    print("   h at quiet days 1,5,10,20,40:", [round(hs[k],4) for k in (1,5,10,20,40)])
# fixed point of h = tanh(1.5 h)
h = 0.9
for _ in range(200): h = math.tanh(1.5*h)
print(f"fixed point w=1.5: h*={h:.4f}, factor={1.5*(1-h*h):.4f}, 40-day product={(1.5*(1-h*h))**40:.3e}")
# product of local factors along the w=0.9 quiet path (forward = backward sensitivity)
h = math.tanh(1.0); p = 1.0
for _ in range(40):
    h = math.tanh(0.9*h); p *= 0.9*(1-h*h)
print(f"w=0.9 quiet path: product of 40 factors = {p:.3e}")
# same w=1.5 path product
h = math.tanh(1.0); p = 1.0
for _ in range(40):
    h = math.tanh(1.5*h); p *= 1.5*(1-h*h)
print(f"w=1.5 quiet path: product of 40 factors = {p:.3e}")
# no-shock start: w=1.5 from h=0 stays 0
print("w=1.5 from h=0 with no shock stays", math.tanh(1.5*0))
print("0.99^40 =", 0.99**40, " 0.97^40 =", 0.97**40, " 0.97^40/2.87e-7 =", 0.97**40/2.87e-7)
print("0.8 benchmark rho0.9 lag40: (0.72)^40 =", 0.72**40)
print("--- stable non-zero fixed points of h = tanh(w h) (quiet days), and per-day factor there")
for w in (1.05, 1.1, 1.2, 1.5, 2.0, 3.0):
    h = 0.9
    for _ in range(5000): h = math.tanh(w*h)
    f = w*(1-h*h)
    print(f"w={w}: h*={h:.4f}  factor w(1-h*^2)={f:.4f}  factor^40={f**40:.2e}  forecast 0.1-0.4h*={0.1-0.4*h:.3f}")
print("w=0.9 path: forecast after 40 quiet days", 0.1-0.4*0.00688, "shift from 0.1:", 0.4*0.00688)
print("--- w = 1 exactly: power-law decay from the shock")
h = math.tanh(1.0)
for k in range(1, 41):
    h = math.tanh(h)
    if k in (1, 5, 10, 20, 40): print(f"  w=1 lag {k}: h={h:.4f}")
print("--- L2a bounds 0.2 x lag-40 medians:", [f"{0.2*x:.2e}" for x in (2.87e-7, 7.35e-6, 1.47e-3)])
print("--- gate initialised at 0.5: 0.5^40 =", f"{0.5**40:.2e}")
