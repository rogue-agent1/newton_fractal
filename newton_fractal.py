#!/usr/bin/env python3
"""Newton fractal generator — visualize Newton's method convergence basins.

Applies Newton's method for root-finding across a complex plane grid.
Colors pixels by which root they converge to. Outputs PPM image.

Usage: python newton_fractal.py [--width W] [--height H] [--output FILE] [--test]
"""

import sys, math

def complex_mul(a, b):
    return (a[0]*b[0] - a[1]*b[1], a[0]*b[1] + a[1]*b[0])

def complex_div(a, b):
    denom = b[0]**2 + b[1]**2
    if denom < 1e-30:
        return (1e10, 1e10)
    return ((a[0]*b[0] + a[1]*b[1]) / denom, (a[1]*b[0] - a[0]*b[1]) / denom)

def complex_abs(a):
    return math.sqrt(a[0]**2 + a[1]**2)

def newton_z3_minus_1(z, max_iter=50, tol=1e-6):
    """Newton's method for z^3 - 1 = 0. Roots: 1, e^(2πi/3), e^(4πi/3)."""
    roots = [
        (1.0, 0.0),
        (-0.5, math.sqrt(3)/2),
        (-0.5, -math.sqrt(3)/2),
    ]
    for iteration in range(max_iter):
        # f(z) = z^3 - 1, f'(z) = 3z^2
        z2 = complex_mul(z, z)
        z3 = complex_mul(z2, z)
        fz = (z3[0] - 1.0, z3[1])
        fpz = (3.0 * z2[0], 3.0 * z2[1])
        step = complex_div(fz, fpz)
        z = (z[0] - step[0], z[1] - step[1])
        for ri, root in enumerate(roots):
            if complex_abs((z[0]-root[0], z[1]-root[1])) < tol:
                return ri, iteration
    return -1, max_iter

def newton_z4_minus_1(z, max_iter=50, tol=1e-6):
    """Newton's method for z^4 - 1 = 0."""
    roots = [(1,0), (-1,0), (0,1), (0,-1)]
    for iteration in range(max_iter):
        z2 = complex_mul(z, z)
        z3 = complex_mul(z2, z)
        z4 = complex_mul(z3, z)
        fz = (z4[0] - 1.0, z4[1])
        fpz = (4.0*z3[0], 4.0*z3[1])
        step = complex_div(fz, fpz)
        z = (z[0] - step[0], z[1] - step[1])
        for ri, root in enumerate(roots):
            if complex_abs((z[0]-root[0], z[1]-root[1])) < tol:
                return ri, iteration
    return -1, max_iter

PALETTES = [
    [(255, 50, 50), (50, 255, 50), (50, 50, 255), (255, 255, 50)],  # primary
    [(200, 100, 255), (100, 255, 200), (255, 200, 100), (150, 150, 255)],
]

def generate_fractal(width=200, height=200, xrange=(-2, 2), yrange=(-2, 2),
                     func=newton_z3_minus_1, palette_idx=0):
    """Generate Newton fractal as list of (r,g,b) tuples."""
    palette = PALETTES[palette_idx % len(PALETTES)]
    pixels = []
    for py in range(height):
        for px in range(width):
            x = xrange[0] + (xrange[1] - xrange[0]) * px / width
            y = yrange[1] - (yrange[1] - yrange[0]) * py / height
            root_idx, iters = func((x, y))
            if root_idx >= 0:
                base = palette[root_idx % len(palette)]
                shade = max(0.2, 1.0 - iters * 0.03)
                pixels.append(tuple(int(c * shade) for c in base))
            else:
                pixels.append((0, 0, 0))
    return pixels

def save_ppm(pixels, width, height, filename):
    with open(filename, 'wb') as f:
        f.write(f"P6\n{width} {height}\n255\n".encode())
        for r, g, b in pixels:
            f.write(bytes([r, g, b]))

def fractal_ascii(width=60, height=30, func=newton_z3_minus_1):
    """Generate ASCII art Newton fractal."""
    chars = ".:-=+*#%@"
    root_chars = "RGB*"
    lines = []
    for py in range(height):
        line = ""
        for px in range(width):
            x = -2.0 + 4.0 * px / width
            y = 2.0 - 4.0 * py / height
            root_idx, iters = func((x, y))
            if root_idx >= 0:
                shade_idx = min(iters, len(chars) - 1)
                line += root_chars[root_idx % len(root_chars)]
            else:
                line += " "
        lines.append(line)
    return "\n".join(lines)

# --- Tests ---

def test_roots_z3():
    roots = [(1.0, 0.0), (-0.5, math.sqrt(3)/2), (-0.5, -math.sqrt(3)/2)]
    for i, root in enumerate(roots):
        # Start near root, should converge to it
        near = (root[0] + 0.01, root[1] + 0.01)
        ri, iters = newton_z3_minus_1(near)
        assert ri == i, f"Near root {i}, got root {ri}"
        assert iters < 10

def test_roots_z4():
    roots = [(1,0), (-1,0), (0,1), (0,-1)]
    for i, root in enumerate(roots):
        near = (root[0] + 0.01, root[1] + 0.01)
        ri, iters = newton_z4_minus_1(near)
        assert ri == i, f"Near root {i}, got root {ri}"

def test_symmetry():
    r1, _ = newton_z3_minus_1((0.5, 0.5))
    r2, _ = newton_z3_minus_1((0.5, -0.5))
    # Complex conjugate points should converge to conjugate roots
    assert r1 != r2  # different basins

def test_fractal_generation():
    pixels = generate_fractal(20, 20)
    assert len(pixels) == 400
    assert all(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255 for r, g, b in pixels)

def test_ascii():
    art = fractal_ascii(20, 10)
    lines = art.split('\n')
    assert len(lines) == 10
    assert all(len(l) == 20 for l in lines)

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--test" in args or not args:
        test_roots_z3()
        test_roots_z4()
        test_symmetry()
        test_fractal_generation()
        test_ascii()
        print("All tests passed!")
    else:
        w = int(args[args.index("--width") + 1]) if "--width" in args else 400
        h = int(args[args.index("--height") + 1]) if "--height" in args else 400
        out = args[args.index("--output") + 1] if "--output" in args else "newton.ppm"
        print(f"Generating {w}x{h} Newton fractal...")
        pixels = generate_fractal(w, h)
        save_ppm(pixels, w, h, out)
        print(f"Saved to {out}")
