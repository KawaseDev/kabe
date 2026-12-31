use glam::Vec3;

/// Standard 256-entry permutation table (Ken Perlin), doubled to 512 entries
/// to eliminate modulo wrapping in hot loops.
#[rustfmt::skip]
const PERM_BASE: [u8; 256] = [
    151, 160, 137,  91,  90,  15, 131,  13, 201,  95,  96,  53, 194, 233,   7, 225,
    140,  36, 103,  30,  69, 142,   8,  99,  37, 240,  21,  10,  23, 190,   6, 148,
    247, 120, 234,  75,   0,  26, 197,  62,  94, 252, 219, 203, 117,  35,  11,  32,
     57, 177,  33,  88, 237, 149,  56,  87, 174,  20, 125, 136, 171, 168,  68, 175,
     74, 165,  71, 134, 139,  48,  27, 166,  77, 146, 158, 231,  83, 111, 229, 122,
     60, 211, 133, 230, 220, 105,  92,  41,  55,  46, 245,  40, 244, 102, 143,  54,
     65,  25,  63, 161,   1, 216,  80,  73, 209,  76, 132, 187, 208,  89,  18, 169,
    200, 196, 135, 130, 116, 188, 159,  86, 164, 100, 109, 198, 173, 186,   3,  64,
     52, 217, 226, 250, 124, 123,   5, 202,  38, 147, 118, 126, 255,  82,  85, 212,
    207, 206,  59, 227,  47,  16,  58,  17, 182, 189,  28,  42, 223, 183, 170, 213,
    119, 248, 152,   2,  44, 154, 163,  70, 221, 153, 101, 155, 167,  43, 172,   9,
    129,  22,  39, 253,  19,  98, 108, 110,  79, 113, 224, 232, 178, 185, 112, 104,
    218, 246,  97, 228, 251,  34, 242, 193, 238, 210, 144,  12, 191, 179, 162, 241,
     81,  51, 145, 235, 249,  14, 239, 107,  49, 192, 214,  31, 181, 199, 106, 157,
    184,  84, 204, 176, 115, 121,  50,  45, 127,   4, 150, 254, 138, 236, 205,  93,
    222, 114,  67,  29,  24,  72, 243, 141, 128, 195,  78,  66, 215,  61, 156, 180,
];

const PERM: [u8; 512] = {
    let mut out = [0u8; 512];
    let mut i = 0;
    while i < 256 {
        out[i] = PERM_BASE[i];
        out[i + 256] = PERM_BASE[i];
        i += 1;
    }
    out
};

/// 12 edge midpoints of a unit cube used as 3D simplex gradients.
const GRAD3: [[f32; 3]; 12] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
];

const F3: f32 = 1.0 / 3.0;
const G3: f32 = 1.0 / 6.0;

#[inline(always)]
fn grad_index(i: i32, j: i32, k: i32) -> usize {
    let ii = (i & 255) as usize;
    let jj = (j & 255) as usize;
    let kk = (k & 255) as usize;
    let h = PERM[ii + PERM[jj + PERM[kk] as usize] as usize];
    (h as usize) % 12
}

/// Evaluates 3D Simplex noise and its analytical gradient `(value, grad)`.
/// Output value is approximately in `[-1.0, 1.0]`. Guaranteed finite for finite inputs.
#[inline]
pub fn simplex3d_grad(p: Vec3) -> (f32, Vec3) {
    if !p.is_finite() {
        return (0.0, Vec3::ZERO);
    }

    // Wrap very large coordinates to avoid i32 conversion overflow while staying C2-continuous:
    // 768 = 256 * 3 so both lattice indices and the skew offset (x+y+z)/3 shift by multiples of 256.
    let x = p.x.rem_euclid(768.0);
    let y = p.y.rem_euclid(768.0);
    let z = p.z.rem_euclid(768.0);

    let s = (x + y + z) * F3;
    let i = (x + s).floor() as i32;
    let j = (y + s).floor() as i32;
    let k = (z + s).floor() as i32;

    let t = (i + j + k) as f32 * G3;
    let x0 = x - (i as f32 - t);
    let y0 = y - (j as f32 - t);
    let z0 = z - (k as f32 - t);

    // Determine which simplex we are in.
    let (i1, j1, k1, i2, j2, k2) = if x0 >= y0 {
        if y0 >= z0 {
            (1, 0, 0, 1, 1, 0)
        } else if x0 >= z0 {
            (1, 0, 0, 1, 0, 1)
        } else {
            (0, 0, 1, 1, 0, 1)
        }
    } else if y0 < z0 {
        (0, 0, 1, 0, 1, 1)
    } else if x0 < z0 {
        (0, 1, 0, 0, 1, 1)
    } else {
        (0, 1, 0, 1, 1, 0)
    };

    let x1 = x0 - i1 as f32 + G3;
    let y1 = y0 - j1 as f32 + G3;
    let z1 = z0 - k1 as f32 + G3;

    let x2 = x0 - i2 as f32 + 2.0 * G3;
    let y2 = y0 - j2 as f32 + 2.0 * G3;
    let z2 = z0 - k2 as f32 + 2.0 * G3;

    let x3 = x0 - 1.0 + 3.0 * G3;
    let y3 = y0 - 1.0 + 3.0 * G3;
    let z3 = z0 - 1.0 + 3.0 * G3;

    let mut value = 0.0f32;
    let mut gx = 0.0f32;
    let mut gy = 0.0f32;
    let mut gz = 0.0f32;

    let corners = [
        (x0, y0, z0, grad_index(i, j, k)),
        (x1, y1, z1, grad_index(i + i1, j + j1, k + k1)),
        (x2, y2, z2, grad_index(i + i2, j + j2, k + k2)),
        (x3, y3, z3, grad_index(i + 1, j + 1, k + 1)),
    ];

    for (dx, dy, dz, gi) in corners {
        let tt = 0.6 - dx * dx - dy * dy - dz * dz;
        if tt > 0.0 {
            let g = GRAD3[gi];
            let dot = g[0] * dx + g[1] * dy + g[2] * dz;
            let t2 = tt * tt;
            let t3 = t2 * tt;
            let t4 = t2 * t2;
            value += t4 * dot;
            let temp = -8.0 * t3 * dot;
            gx += temp * dx + t4 * g[0];
            gy += temp * dy + t4 * g[1];
            gz += temp * dz + t4 * g[2];
        }
    }

    const SCALE: f32 = 32.0;
    (value * SCALE, Vec3::new(gx * SCALE, gy * SCALE, gz * SCALE))
}

/// Evaluates scalar 3D Simplex noise in approximately `[-1.0, 1.0]`.
#[inline]
pub fn simplex3d(p: Vec3) -> f32 {
    simplex3d_grad(p).0
}

/// Fast analytical divergence-free 3D curl noise using 3 offset simplex fields.
/// Uses analytical gradients (3 evaluations instead of 18 finite-difference evaluations).
#[inline]
pub fn curl_noise3d(p: Vec3) -> Vec3 {
    const OFFSET_B: Vec3 = Vec3::new(31.416, -47.853, 12.793);
    const OFFSET_C: Vec3 = Vec3::new(-93.172, 19.631, -61.247);

    let (_, ga) = simplex3d_grad(p);
    let (_, gb) = simplex3d_grad(p + OFFSET_B);
    let (_, gc) = simplex3d_grad(p + OFFSET_C);

    // curl(A, B, C) = (dC/dy - dB/dz, dA/dz - dC/dx, dB/dx - dA/dy)
    // Scale to roughly unit amplitude for particle turbulence.
    Vec3::new(gc.y - gb.z, ga.z - gc.x, gb.x - ga.y) * 0.25
}

/// Independent fractal noise per axis, each roughly in `-1..1`.
pub fn fbm3d(p: Vec3, octaves: u32) -> Vec3 {
    let mut sum = Vec3::ZERO;
    let (mut amplitude, mut frequency, mut total) = (1.0, 1.0, 0.0);
    for _ in 0..octaves {
        let q = p * frequency;
        sum += amplitude
            * Vec3::new(
                simplex3d(q),
                simplex3d(q + Vec3::new(31.4, -47.8, 12.7)),
                simplex3d(q + Vec3::new(-93.1, 19.6, -61.2)),
            );
        total += amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    sum / total
}
