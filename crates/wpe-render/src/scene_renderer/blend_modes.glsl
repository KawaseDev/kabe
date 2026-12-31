// Port of the stock common_blending.h with the blend mode as a runtime value.
vec3 _to_hsl(vec3 c) {
    float lo = min(min(c.r, c.g), c.b), hi = max(max(c.r, c.g), c.b), d = hi - lo;
    float l = (hi + lo) * 0.5;
    if (d <= 0.0) return vec3(0.0, 0.0, l);
    float s = l < 0.5 ? d / (hi + lo) : d / (2.0 - hi - lo);
    vec3 k = ((hi - c) / 6.0 + d * 0.5) / d;
    float h = c.r == hi ? k.b - k.g : c.g == hi ? 1.0 / 3.0 + k.r - k.b : 2.0 / 3.0 + k.g - k.r;
    return vec3(fract(h), s, l);
}
float _hue(float a, float b, float h) {
    h = fract(h);
    if (6.0 * h < 1.0) return a + (b - a) * 6.0 * h;
    if (2.0 * h < 1.0) return b;
    if (3.0 * h < 2.0) return a + (b - a) * (2.0 / 3.0 - h) * 6.0;
    return a;
}
vec3 _to_rgb(vec3 c) {
    float b = c.z < 0.5 ? c.z * (1.0 + c.y) : c.z + c.y - c.y * c.z;
    float a = 2.0 * c.z - b;
    return vec3(_hue(a, b, c.x + 1.0 / 3.0), _hue(a, b, c.x), _hue(a, b, c.x - 1.0 / 3.0));
}
float _overlay(float a, float b) { return a < 0.5 ? 2.0 * a * b : 1.0 - 2.0 * (1.0 - a) * (1.0 - b); }
float _soft(float a, float b) {
    return b < 0.5 ? 2.0 * a * b + a * a * (1.0 - 2.0 * b) : sqrt(a) * (2.0 * b - 1.0) + 2.0 * a * (1.0 - b);
}
float _dodge(float a, float b) { return b >= 1.0 ? 1.0 : min(a / (1.0 - b), 1.0); }
float _burn(float a, float b) { return b <= 0.0 ? 0.0 : max(1.0 - (1.0 - a) / b, 0.0); }
float _vivid(float a, float b) { return b < 0.5 ? _burn(a, 2.0 * b) : _dodge(a, 2.0 * b - 1.0); }
float _linear(float a, float b) { return b < 0.5 ? max(a + 2.0 * b - 1.0, 0.0) : a + 2.0 * b - 1.0; }
float _pin(float a, float b) { return b < 0.5 ? min(a, 2.0 * b) : max(a, 2.0 * b - 1.0); }
float _reflect(float a, float b) { return b >= 1.0 ? 1.0 : min(a * a / (1.0 - b), 1.0); }
#define PER_CHANNEL(F, X, Y) vec3(F(X.x, Y.x), F(X.y, Y.y), F(X.z, Y.z))

vec3 _apply_blend(int mode, vec3 a, vec3 b, float o) {
    vec3 r = b;
    switch (mode) {
        case 1: r = min(a, b); break;
        case 2: r = a * b; break;
        case 3: r = PER_CHANNEL(_burn, a, b); break;
        case 4: case 20: r = max(a + b - 1.0, vec3(0.0)); break;
        case 5: return min(a, b);
        case 6: r = max(a, b); break;
        case 7: r = 1.0 - (1.0 - a) * (1.0 - b); break;
        case 8: r = PER_CHANNEL(_dodge, a, b); break;
        case 9: r = min(a + b, vec3(1.0)); break;
        case 10: return max(a, b);
        case 11: r = PER_CHANNEL(_overlay, a, b); break;
        case 12: r = PER_CHANNEL(_soft, a, b); break;
        case 13: r = PER_CHANNEL(_overlay, b, a); break;
        case 14: r = PER_CHANNEL(_vivid, a, b); break;
        case 15: r = PER_CHANNEL(_linear, a, b); break;
        case 16: r = PER_CHANNEL(_pin, a, b); break;
        case 17: r = step(vec3(0.5), PER_CHANNEL(_vivid, a, b)); break;
        case 18: r = abs(a - b); break;
        case 19: r = a + b - 2.0 * a * b; break;
        case 21: r = PER_CHANNEL(_reflect, a, b); break;
        case 22: r = PER_CHANNEL(_reflect, b, a); break;
        case 23: r = min(a, b) - max(a, b) + 1.0; break;
        case 24: r = (a + b) * 0.5; break;
        case 25: r = 1.0 - abs(1.0 - a - b); break;
        case 26: r = _to_rgb(vec3(_to_hsl(b).x, _to_hsl(a).yz)); break;
        case 27: { vec3 h = _to_hsl(a); r = _to_rgb(vec3(h.x, _to_hsl(b).y, h.z)); break; }
        case 28: r = _to_rgb(vec3(_to_hsl(b).xy, _to_hsl(a).z)); break;
        case 29: r = _to_rgb(vec3(_to_hsl(a).xy, _to_hsl(b).z)); break;
        case 30: r = max(a.r, max(a.g, a.b)) * b; break;
        case 31: return a + b * o;
        case 32: r = a + a * b; break;
    }
    return mix(a, r, o);
}
