"""Numbers for the stateful-nets gates session (Part 3, Q3, Part 4): every value quoted on the page or in the key.

    python -I s3_numbers.py            # prints; output kept in out/s3_numbers.txt
"""
import math


def sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def logit(p):
    return math.log(p / (1.0 - p))


print("== Part 3 opener: exponentially weighted variance, decay 0.94")
print("half-life ln(0.5)/ln(0.94) =", round(math.log(0.5) / math.log(0.94), 2), "days")
for n in (5, 10, 20):
    print(f"0.94^{n} = {0.94 ** n:.4f}")

print("== gate curve marks")
for z in (0.0, 1.0, 2.0, 4.05, 6.0):
    print(f"z = {z}: sigma = {sig(z):.4f}, sigma^40 = {sig(z) ** 40:.3g}")
print("f with f^40 = 0.5:", round(0.5 ** (1 / 40), 5), "logit:", round(logit(0.5 ** (1 / 40)), 3))
for target in (0.1, 0.9):
    f = target ** (1 / 40)
    print(f"f^40 = {target}: f = {f:.5f}, z = {logit(f):.2f}")

print("== Q3")
print("logit(0.001) =", round(logit(0.001), 3))
print("w >= ", round((logit(0.5 ** (1 / 40)) - logit(0.001)) / 2, 3))
for b, w in ((-1.5, 5.6), (-1.5, 6.0), (-1.0, 10.0), (0.0, 7.0), (0.0, 5.0)):
    print(f"(b, w) = ({b}, {w}): f(1) = {sig(b + w):.4f}, f(1)^40 = {sig(b + w) ** 40:.3f}, f(-1) = {sig(b - w):.2e}")
print("leaky alpha that keeps half over 40:", round(0.5 ** (1 / 40), 4), "; forget bias 1:", round(sig(1), 4),
      f"{sig(1) ** 40:.2e}")

print("== Part 4: gated recurrent unit as a weighted average with an event reset")
b = logit(0.94)
print("b with sigma(b) = 0.94:", round(b, 3))
for w in (8.0, 10.0):
    print(f"u on an event day, sigma({b:.2f} - {w}) = {sig(b - w):.2e}")
# trace: content y = 0.2 on ordinary days, event on day 6 with y = 0.9
h, u_ord, u_ev = 0.2, sig(b), sig(b - 10.0)
fixed = 0.2
rows = []
for t in range(1, 11):
    e = 1 if t == 6 else 0
    y = 0.9 if t >= 6 else 0.2
    u = u_ev if e else u_ord
    h = u * h + (1 - u) * y
    fixed = 0.94 * fixed + 0.06 * y
    rows.append((t, e, y, round(u, 4), round(h, 4), round(fixed, 4)))
print("t, e, y, u, gated h, fixed-0.94 average")
for r in rows:
    print(r)

print("== Part 4 key: counter")
print("tanh(5) =", round(math.tanh(5), 5), "tanh(3) =", round(math.tanh(3), 5))
print("f = 0.99, g c = 1: limit of s =", round(1 / (1 - 0.99), 1), "; s_40 =", round((1 - 0.99 ** 40) / (1 - 0.99), 2))
print("f = 0.983, g c = 1: s_40 =", round((1 - 0.983 ** 40) / (1 - 0.983), 2))

print("== reviews")
M = [[0.9, 10.0], [0.0, 0.9]]


def mul(a, c):
    return [[sum(a[i][k] * c[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


P = M
for _ in range(4):
    P = mul(P, M)
# 2-norm of a 2x2: sqrt of the largest eigenvalue of P^T P
a = P[0][0] ** 2 + P[1][0] ** 2
d = P[0][1] ** 2 + P[1][1] ** 2
c = P[0][0] * P[0][1] + P[1][0] * P[1][1]
lam = (a + d) / 2 + math.sqrt(((a - d) / 2) ** 2 + c * c)
print("W = [[0.9, 10], [0, 0.9]]: W^5 =", [[round(x, 3) for x in r] for r in P], "2-norm =", round(math.sqrt(lam), 2))
fac = 0.7 + 0.3 * 0.9 * 0.8
print("r022: factor", round(fac, 3), "^40 =", f"{fac ** 40:.3g}", "; 0.7^40 =", f"{0.7 ** 40:.2e}")
