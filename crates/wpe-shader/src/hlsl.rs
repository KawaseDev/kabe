//! Typed pass from Wallpaper Engine's shader dialect to strict GLSL 450.
//!
//! WE authors write GLSL syntax but the editor compiles it as HLSL, so real shaders rely on HLSL's
//! implicit conversions (truncation, scalar promotion, bool/int/float mixing), component-wise
//! comparisons, C casts and brace initializers. This parses every function, resolves the type of
//! each expression and prints GLSL with those conversions spelled out. Functions that are not
//! reachable from `main` are dropped.

use std::rc::Rc;

use ahash::{AHashMap, AHashSet};

use crate::typefix::{tokenize, TokKind, Token};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Base {
    Bool,
    Int,
    Uint,
    Float,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ty {
    Unknown,
    Void,
    /// Scalar (width 1) or vector.
    Vec(Base, u8),
    /// Columns, rows.
    Mat(u8, u8),
    /// Width of the coordinate the sampler takes.
    Sampler(u8),
    Struct(Rc<str>),
    Array(Box<Ty>),
}

const FLOAT: Ty = Ty::Vec(Base::Float, 1);
const INT: Ty = Ty::Vec(Base::Int, 1);
const BOOL: Ty = Ty::Vec(Base::Bool, 1);
const VEC4: Ty = Ty::Vec(Base::Float, 4);

impl Ty {
    pub(crate) fn from_name(name: &str) -> Option<Ty> {
        let sized = |prefix: &str, base: Base| -> Option<Ty> {
            match name.strip_prefix(prefix)? {
                "2" => Some(Ty::Vec(base, 2)),
                "3" => Some(Ty::Vec(base, 3)),
                "4" => Some(Ty::Vec(base, 4)),
                _ => None,
            }
        };
        Some(match name {
            "void" => Ty::Void,
            "bool" => BOOL,
            "int" => INT,
            "uint" => Ty::Vec(Base::Uint, 1),
            "float" => FLOAT,
            "sampler1D" => Ty::Sampler(1),
            "sampler2D" => Ty::Sampler(2),
            "sampler3D" | "samplerCube" | "sampler2DArray" | "sampler2DShadow" => Ty::Sampler(3),
            _ => {
                if let Some(dims) = name.strip_prefix("mat") {
                    let b = dims.as_bytes();
                    let ok = |c: u8| (b'2'..=b'4').contains(&c);
                    return match *b {
                        [n] if ok(n) => Some(Ty::Mat(n - b'0', n - b'0')),
                        [c, b'x', r] if ok(c) && ok(r) => Some(Ty::Mat(c - b'0', r - b'0')),
                        _ => None,
                    };
                }
                return sized("vec", Base::Float)
                    .or_else(|| sized("ivec", Base::Int))
                    .or_else(|| sized("uvec", Base::Uint))
                    .or_else(|| sized("bvec", Base::Bool));
            }
        })
    }

    fn name(&self) -> String {
        match self {
            Ty::Vec(Base::Bool, 1) => "bool".into(),
            Ty::Vec(Base::Int, 1) => "int".into(),
            Ty::Vec(Base::Uint, 1) => "uint".into(),
            Ty::Vec(Base::Float, 1) => "float".into(),
            Ty::Vec(base, w) => {
                let p = match base {
                    Base::Bool => "b",
                    Base::Int => "i",
                    Base::Uint => "u",
                    Base::Float => "",
                };
                format!("{p}vec{w}")
            }
            Ty::Mat(c, r) if c == r => format!("mat{c}"),
            Ty::Mat(c, r) => format!("mat{c}x{r}"),
            Ty::Struct(n) => n.to_string(),
            _ => String::new(),
        }
    }
}

/// Printed expression with its resolved type.
#[derive(Debug, Clone)]
struct Ex {
    s: String,
    ty: Ty,
    /// Can take a postfix (`.x`, `[i]`) without parentheses.
    atom: bool,
    int_lit: bool,
}

impl Ex {
    fn atom(s: impl Into<String>, ty: Ty) -> Ex {
        Ex { s: s.into(), ty, atom: true, int_lit: false }
    }
    fn op(s: String, ty: Ty) -> Ex {
        Ex { s, ty, atom: false, int_lit: false }
    }
    fn postfix(&self) -> String {
        if self.atom {
            self.s.clone()
        } else {
            format!("({})", self.s)
        }
    }
}

/// HLSL implicit conversion (also used for explicit casts, which allow the same shapes).
fn convert(e: Ex, to: &Ty) -> Ex {
    if e.ty == *to {
        return e;
    }
    match (&e.ty, to) {
        (&Ty::Vec(fb, fw), &Ty::Vec(tb, tw)) => {
            if fw > 1 && fw > tw {
                let cut = Ex::atom(
                    format!("{}.{}", e.postfix(), &"xyzw"[..tw as usize]),
                    Ty::Vec(fb, tw),
                );
                return convert(cut, to);
            }
            if fw > 1 && fw < tw {
                let zeros = ", 0".repeat((tw - fw) as usize);
                return Ex::atom(format!("{}({}{zeros})", to.name(), e.s), to.clone());
            }
            if e.int_lit && tb == Base::Float && tw == 1 && e.s.bytes().all(|b| b.is_ascii_digit()) {
                return Ex::atom(format!("{}.0", e.s), to.clone());
            }
            Ex::atom(format!("{}({})", to.name(), e.s), to.clone())
        }
        (Ty::Vec(_, 1), Ty::Mat(..)) => Ex::atom(format!("{}({})", to.name(), e.s), to.clone()),
        (Ty::Mat(..), Ty::Mat(..)) => Ex::atom(format!("{}({})", to.name(), e.s), to.clone()),
        _ => e,
    }
}

fn condition(e: Ex) -> Ex {
    match e.ty {
        Ty::Vec(_, 1) => convert(e, &BOOL),
        Ty::Vec(_, w) => {
            let v = convert(e, &Ty::Vec(Base::Bool, w));
            Ex::atom(format!("all({})", v.s), BOOL)
        }
        _ => e,
    }
}

/// Vector width both operands end up with: scalars promote, wider vectors truncate.
fn common_width(a: u8, b: u8) -> u8 {
    match (a, b) {
        (1, w) | (w, 1) => w,
        _ => a.min(b),
    }
}

fn arith_base(a: Base, b: Base) -> Base {
    a.max(b).max(Base::Int)
}

fn is_unknown(e: &Ex) -> bool {
    !matches!(e.ty, Ty::Vec(..) | Ty::Mat(..))
}

fn arithmetic(l: Ex, op: &str, r: Ex) -> Ex {
    let raw = |l: &Ex, r: &Ex, ty: Ty| Ex::op(format!("{} {op} {}", l.s, r.s), ty);
    match (&l.ty, &r.ty) {
        (&Ty::Vec(lb, lw), &Ty::Vec(rb, rw)) => {
            let w = common_width(lw, rw);
            let mut base = arith_base(lb, rb);
            if matches!(op, "&" | "|" | "^" | "<<" | ">>") && base == Base::Float {
                base = Base::Int;
            }
            // A scalar operand stays scalar, GLSL broadcasts it.
            let fit = |e: Ex, ew: u8| convert(e, &Ty::Vec(base, if ew == 1 { 1 } else { w }));
            if op == "%" && base == Base::Float {
                let full = Ty::Vec(base, w);
                let (l, r) = (convert(l, &full), convert(r, &full));
                return Ex::atom(format!("_we_fmod({}, {})", l.s, r.s), full);
            }
            let (l, r) = (fit(l, lw), fit(r, rw));
            raw(&l, &r, Ty::Vec(base, w))
        }
        (&Ty::Mat(c, rows), &Ty::Vec(_, w)) if op == "*" && w > 1 => {
            let n = c.min(w);
            let m = convert(l, &Ty::Mat(n, rows));
            let v = convert(r, &Ty::Vec(Base::Float, n));
            raw(&m, &v, Ty::Vec(Base::Float, rows))
        }
        (&Ty::Vec(_, w), &Ty::Mat(c, rows)) if op == "*" && w > 1 => {
            let n = rows.min(w);
            let v = convert(l, &Ty::Vec(Base::Float, n));
            let m = convert(r, &Ty::Mat(c, n));
            raw(&v, &m, Ty::Vec(Base::Float, c))
        }
        (&Ty::Mat(c1, r1), &Ty::Mat(c2, r2)) if op == "*" => {
            let n = c1.min(r2);
            let a = convert(l, &Ty::Mat(n, r1));
            let b = convert(r, &Ty::Mat(c2, n));
            raw(&a, &b, Ty::Mat(c2, r1))
        }
        (Ty::Mat(..), _) => {
            let ty = l.ty.clone();
            let r = if matches!(r.ty, Ty::Vec(_, 1)) { convert(r, &FLOAT) } else { r };
            raw(&l, &r, ty)
        }
        (_, Ty::Mat(..)) => {
            let ty = r.ty.clone();
            let l = if matches!(l.ty, Ty::Vec(_, 1)) { convert(l, &FLOAT) } else { l };
            raw(&l, &r, ty)
        }
        _ => raw(&l, &r, Ty::Unknown),
    }
}

/// `mul(a, b)`: HLSL row vectors map to GLSL column vectors with the operands swapped.
fn mul(a: Ex, b: Ex) -> Ex {
    let wrap = |e: Ex| if e.atom { e } else { Ex::atom(format!("({})", e.s), e.ty) };
    // HLSL treats vector * vector here as a dot product.
    if let (&Ty::Vec(_, aw), &Ty::Vec(_, bw)) = (&a.ty, &b.ty) {
        if aw > 1 && bw > 1 {
            return genf("dot", vec![a, b], Some(FLOAT));
        }
    }
    let e = arithmetic(wrap(b), "*", wrap(a));
    Ex::atom(format!("({})", e.s), e.ty)
}

fn compare(l: Ex, op: &str, r: Ex) -> Ex {
    if let (&Ty::Vec(lb, lw), &Ty::Vec(rb, rw)) = (&l.ty, &r.ty) {
        let w = common_width(lw, rw);
        let base = if lb == Base::Bool && rb == Base::Bool && matches!(op, "==" | "!=") {
            Base::Bool
        } else {
            arith_base(lb, rb)
        };
        let to = Ty::Vec(base, w);
        let (l, r) = (convert(l, &to), convert(r, &to));
        if w == 1 {
            return Ex::op(format!("{} {op} {}", l.s, r.s), BOOL);
        }
        let f = match op {
            "<" => "lessThan",
            "<=" => "lessThanEqual",
            ">" => "greaterThan",
            ">=" => "greaterThanEqual",
            "==" => "equal",
            _ => "notEqual",
        };
        return Ex::atom(format!("{f}({}, {})", l.s, r.s), Ty::Vec(Base::Bool, w));
    }
    Ex::op(format!("{} {op} {}", l.s, r.s), BOOL)
}

fn logical(l: Ex, op: &str, r: Ex) -> Ex {
    let w = match (&l.ty, &r.ty) {
        (&Ty::Vec(_, a), &Ty::Vec(_, b)) => common_width(a, b),
        _ => 1,
    };
    if w > 1 {
        let to = Ty::Vec(Base::Bool, w);
        let f = if op == "&&" { "_we_and" } else { "_we_or" };
        let (l, r) = (convert(l, &to), convert(r, &to));
        return Ex::atom(format!("{f}({}, {})", l.s, r.s), to);
    }
    let (l, r) = (condition(l), condition(r));
    Ex::op(format!("{} {op} {}", l.s, r.s), BOOL)
}

fn call_text(name: &str, args: &[Ex]) -> String {
    let list: Vec<&str> = args.iter().map(|a| a.s.as_str()).collect();
    format!("{name}({})", list.join(", "))
}

/// Component-wise float intrinsic: every argument gets the common width.
fn genf(name: &str, args: Vec<Ex>, ret: Option<Ty>) -> Ex {
    let mut w = 1;
    for a in &args {
        match a.ty {
            Ty::Vec(_, aw) => w = common_width(w, aw),
            _ => return Ex::atom(call_text(name, &args), ret.unwrap_or(Ty::Unknown)),
        }
    }
    let ty = Ty::Vec(Base::Float, w);
    let args: Vec<Ex> = args.into_iter().map(|a| convert(a, &ty)).collect();
    Ex::atom(call_text(name, &args), ret.unwrap_or(ty))
}

/// Intrinsic that keeps integers (`min`, `max`, `clamp`, `abs`, `sign`).
fn geni(name: &str, args: Vec<Ex>) -> Ex {
    let mut base = Base::Int;
    let mut w = 1;
    for a in &args {
        match a.ty {
            Ty::Vec(b, aw) => {
                base = arith_base(base, b);
                w = common_width(w, aw);
            }
            _ => return Ex::atom(call_text(name, &args), Ty::Unknown),
        }
    }
    if name == "abs" || name == "sign" {
        if base == Base::Uint {
            base = Base::Int;
        }
    }
    let ty = Ty::Vec(base, w);
    let args: Vec<Ex> = args.into_iter().map(|a| convert(a, &ty)).collect();
    Ex::atom(call_text(name, &args), ty)
}

const VEC_CAP: &str = "xyzwrgbastpq";

/// Functions this pass prints or that GLSL reserves. A shader may use these names for its own
/// functions and variables, which then get a prefix.
fn is_glsl_builtin(name: &str) -> bool {
    matches!(
        name,
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh"
            | "acosh" | "atanh" | "exp" | "log" | "exp2" | "log2" | "sqrt" | "inversesqrt"
            | "floor" | "ceil" | "fract" | "trunc" | "round" | "roundEven" | "normalize"
            | "radians" | "degrees" | "dFdx" | "dFdy" | "fwidth" | "abs" | "sign" | "pow" | "mod"
            | "step" | "reflect" | "min" | "max" | "clamp" | "mix" | "smoothstep" | "fma"
            | "refract" | "faceforward" | "dot" | "distance" | "length" | "cross" | "any" | "all"
            | "not" | "equal" | "notEqual" | "lessThan" | "lessThanEqual" | "greaterThan"
            | "greaterThanEqual" | "transpose" | "determinant" | "inverse" | "matrixCompMult"
            | "outerProduct" | "isnan" | "isinf" | "texture" | "textureLod" | "textureGrad"
            | "textureProj" | "textureProjLod" | "textureSize" | "textureOffset" | "texelFetch"
            | "textureGather" | "floatBitsToInt" | "floatBitsToUint" | "intBitsToFloat"
            | "uintBitsToFloat" | "modf" | "ldexp" | "frexp" | "bitCount" | "bitfieldReverse"
            | "findMSB" | "findLSB" | "packHalf2x16" | "unpackHalf2x16" | "noise1" | "noise2"
            | "noise3" | "noise4"
    )
}

#[derive(Debug, Clone)]
struct Param {
    ty: Ty,
    writes: bool,
}

#[derive(Debug, Clone)]
struct Func {
    ret: Ty,
    params: Vec<Param>,
    emitted: String,
}

#[derive(Debug, Clone)]
struct Var {
    ty: Ty,
    emitted: String,
}

/// A printed top-level item. Functions carry their name and the functions they call.
struct Item {
    func: Option<String>,
    calls: Vec<String>,
    text: String,
}

struct Fail;
type Res<T> = Result<T, Fail>;

struct Parser<'a> {
    src: &'a str,
    toks: &'a [Token],
    pos: usize,
    funcs: AHashMap<String, Vec<Func>>,
    structs: AHashMap<String, Vec<(String, Ty)>>,
    scopes: Vec<AHashMap<String, Var>>,
    ret: Ty,
    calls: Vec<String>,
}

/// Translate all functions and globals left in `src`. `globals` holds the hoisted uniforms and
/// stage inputs/outputs.
pub(crate) fn translate(src: &str, globals: &AHashMap<String, Ty>) -> String {
    let toks = tokenize(src);
    let mut scope: AHashMap<String, Var> = AHashMap::new();
    let mut add = |name: &str, ty: Ty| {
        scope.insert(name.to_string(), Var { ty, emitted: name.to_string() });
    };
    for (name, ty) in globals {
        add(name, ty.clone());
    }
    for name in ["gl_Position", "gl_FragCoord", "_wpe_fragColor"] {
        add(name, VEC4);
    }
    add("gl_PointCoord", Ty::Vec(Base::Float, 2));
    add("gl_PointSize", FLOAT);
    add("gl_FragDepth", FLOAT);
    add("gl_FrontFacing", BOOL);
    for name in ["gl_VertexID", "gl_InstanceID", "gl_ViewportIndex", "gl_PrimitiveID"] {
        add(name, INT);
    }

    let mut p = Parser {
        src,
        toks: &toks,
        pos: 0,
        funcs: AHashMap::new(),
        structs: AHashMap::new(),
        scopes: vec![scope],
        ret: Ty::Void,
        calls: Vec::new(),
    };
    p.collect_signatures();

    let mut items = Vec::new();
    while p.pos < toks.len() {
        let start = p.pos;
        items.push(p.top_level_item());
        if p.pos == start {
            p.pos += 1;
        }
    }

    let mut live: AHashSet<String> = AHashSet::new();
    let mut queue: Vec<String> = vec!["main".into()];
    queue.extend(items.iter().filter(|i| i.func.is_none()).flat_map(|i| i.calls.clone()));
    while let Some(name) = queue.pop() {
        if live.insert(name.clone()) {
            for it in items.iter().filter(|i| i.func.as_ref() == Some(&name)) {
                queue.extend(it.calls.iter().cloned());
            }
        }
    }
    let mut out = String::with_capacity(src.len());
    for it in &items {
        if it.func.as_ref().is_none_or(|f| live.contains(f)) {
            out.push_str(&it.text);
        }
    }
    out
}

impl<'a> Parser<'a> {
    fn text_at(&self, i: usize) -> &'a str {
        self.toks.get(i).map(|t| t.text.as_str()).unwrap_or("")
    }
    fn peek(&self) -> &'a str {
        self.text_at(self.pos)
    }
    fn at(&self, s: &str) -> bool {
        self.peek() == s
    }
    fn eat(&mut self, s: &str) -> bool {
        let hit = self.at(s);
        if hit {
            self.pos += 1;
        }
        hit
    }
    fn expect(&mut self, s: &str) -> Res<()> {
        if self.eat(s) { Ok(()) } else { Err(Fail) }
    }
    fn is_ident(&self, i: usize) -> bool {
        self.toks.get(i).is_some_and(|t| t.kind == TokKind::Ident)
    }
    fn raw(&self, from: usize, to: usize) -> &'a str {
        if from >= to || from >= self.toks.len() {
            return "";
        }
        &self.src[self.toks[from].start..self.toks[to - 1].end]
    }
    fn type_at(&self, i: usize) -> Option<Ty> {
        if !self.is_ident(i) {
            return None;
        }
        let name = self.text_at(i);
        Ty::from_name(name)
            .or_else(|| self.structs.contains_key(name).then(|| Ty::Struct(name.into())))
    }

    /// Index of the token closing the bracket at `open`.
    fn matching(&self, open: usize) -> usize {
        let mut depth = 0i32;
        for i in open..self.toks.len() {
            match self.text_at(i) {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => {
                    depth -= 1;
                    if depth == 0 {
                        return i;
                    }
                }
                _ => {}
            }
        }
        self.toks.len().saturating_sub(1)
    }

    fn lookup(&self, name: &str) -> Option<&Var> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn declare(&mut self, name: &str, ty: Ty) -> String {
        let emitted = if is_glsl_builtin(name) || self.funcs.contains_key(name) {
            format!("_wpe_v_{name}")
        } else {
            name.to_string()
        };
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name.to_string(), Var { ty, emitted: emitted.clone() });
        emitted
    }

    /// Function signatures and structs up front, so calls resolve wherever they are defined.
    fn collect_signatures(&mut self) {
        let mut i = 0;
        while i < self.toks.len() {
            if self.text_at(i) == "struct" && self.is_ident(i + 1) && self.text_at(i + 2) == "{" {
                self.collect_struct(i + 1);
                i = self.matching(i + 2) + 1;
                continue;
            }
            if self.type_at(i).is_some() && self.is_ident(i + 1) && self.text_at(i + 2) == "(" {
                let name = self.text_at(i + 1).to_string();
                let close = self.matching(i + 2);
                let ret = self.type_at(i).unwrap_or(Ty::Unknown);
                let params: Vec<Param> = self
                    .params(i + 3, close)
                    .into_iter()
                    .map(|(quals, _, ty, _)| Param { ty, writes: quals.contains("out") })
                    .collect();
                let emitted = if is_glsl_builtin(&name) {
                    format!("_wpe_f_{name}")
                } else {
                    name.clone()
                };
                let list = self.funcs.entry(name).or_default();
                let same = |f: &Func| {
                    f.params.len() == params.len()
                        && f.params.iter().zip(&params).all(|(a, b)| a.ty == b.ty)
                };
                if !list.iter().any(same) {
                    list.push(Func { ret, params, emitted });
                }
                i = close + 1;
                continue;
            }
            if self.text_at(i) == "{" {
                i = self.matching(i);
            }
            i += 1;
        }
    }

    fn collect_struct(&mut self, name_idx: usize) {
        let name = self.text_at(name_idx).to_string();
        let end = self.matching(name_idx + 1);
        let mut fields = Vec::new();
        let mut i = name_idx + 2;
        while i < end {
            let Some(ty) = self.type_at(i) else {
                i += 1;
                continue;
            };
            i += 1;
            while i < end && self.text_at(i) != ";" {
                if self.is_ident(i) {
                    let arr = self.text_at(i + 1) == "[";
                    let fty = if arr { Ty::Array(Box::new(ty.clone())) } else { ty.clone() };
                    fields.push((self.text_at(i).to_string(), fty));
                    if arr {
                        i = self.matching(i + 1);
                    }
                }
                i += 1;
            }
        }
        self.structs.insert(name, fields);
    }

    /// `(qualifiers, type text, type, name + array suffix index range)` per parameter.
    #[allow(clippy::type_complexity)]
    fn params(&self, start: usize, end: usize) -> Vec<(String, String, Ty, (usize, usize))> {
        let mut out = Vec::new();
        let mut i = start;
        while i < end {
            let mut j = i;
            let mut depth = 0i32;
            while j < end {
                match self.text_at(j) {
                    "(" | "[" => depth += 1,
                    ")" | "]" => depth -= 1,
                    "," if depth == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            let mut quals = String::new();
            let mut k = i;
            while matches!(self.text_at(k), "in" | "out" | "inout" | "const" | "highp" | "mediump" | "lowp" | "uniform") {
                if matches!(self.text_at(k), "in" | "out" | "inout" | "const") {
                    quals.push_str(self.text_at(k));
                    quals.push(' ');
                }
                k += 1;
            }
            if k < j && !(self.text_at(k) == "void" && k + 1 == j) {
                let mut ty = self.type_at(k).unwrap_or(Ty::Unknown);
                let mut type_text = self.text_at(k).to_string();
                k += 1;
                if self.text_at(k) == "[" {
                    let close = self.matching(k);
                    type_text.push_str(self.raw(k, close + 1));
                    ty = Ty::Array(Box::new(ty));
                    k = close + 1;
                }
                if self.text_at(k + 1) == "[" && k + 1 < j {
                    ty = Ty::Array(Box::new(ty));
                }
                out.push((quals, type_text, ty, (k, j)));
            }
            i = j + 1;
        }
        out
    }

    // --- top level ---

    fn top_level_item(&mut self) -> Item {
        let start = self.pos;
        self.calls.clear();
        if self.at("struct") {
            let mut i = start;
            while i < self.toks.len() && self.text_at(i) != "{" {
                i += 1;
            }
            let mut end = self.matching(i) + 1;
            while end < self.toks.len() && self.text_at(end) != ";" {
                end += 1;
            }
            self.pos = (end + 1).min(self.toks.len());
            return Item { func: None, calls: Vec::new(), text: format!("{}\n", self.raw(start, self.pos)) };
        }

        let mut t = start;
        while matches!(self.text_at(t), "const" | "static" | "inline" | "highp" | "mediump" | "lowp" | "precise") {
            t += 1;
        }
        let is_func = self.is_ident(t) && self.is_ident(t + 1) && self.text_at(t + 2) == "(";
        if is_func {
            return self.function(t);
        }
        if self.type_at(t).is_some() {
            let mut out = String::new();
            if self.declaration(&mut out, 0).is_ok() {
                return Item { func: None, calls: std::mem::take(&mut self.calls), text: out };
            }
        }
        // Not something we model (layout qualifiers, extensions): keep it as written.
        self.pos = start;
        while self.pos < self.toks.len() && !self.at(";") {
            if self.toks[self.pos].kind == TokKind::Directive {
                self.pos += 1;
                return Item { func: None, calls: Vec::new(), text: format!("{}\n", self.raw(start, self.pos)) };
            }
            self.pos = if self.at("{") { self.matching(self.pos) + 1 } else { self.pos + 1 };
        }
        self.pos = (self.pos + 1).min(self.toks.len());
        let stray = matches!(self.raw(start, self.pos), ";" | "}" | "};");
        let text = if stray { String::new() } else { format!("{}\n", self.raw(start, self.pos)) };
        Item { func: None, calls: Vec::new(), text }
    }

    fn function(&mut self, t: usize) -> Item {
        let name = self.text_at(t + 1).to_string();
        let ret_text = self.text_at(t).to_string();
        let ret = self.type_at(t).unwrap_or(Ty::Unknown);
        let emitted = if is_glsl_builtin(&name) { format!("_wpe_f_{name}") } else { name.clone() };
        let close = self.matching(t + 2);
        let params = self.params(t + 3, close);

        self.scopes.push(AHashMap::new());
        let mut list = Vec::new();
        for (quals, type_text, ty, (from, to)) in params {
            if from >= to {
                list.push(format!("{quals}{type_text}"));
                continue;
            }
            let pname = self.declare(self.text_at(from), ty);
            // HLSL default values have no GLSL form, drop them.
            let stop = (from + 1..to).find(|&i| self.text_at(i) == "=").unwrap_or(to);
            list.push(format!("{quals}{type_text} {pname}{}", self.raw(from + 1, stop)));
        }
        let mut text = format!("{ret_text} {emitted}({})", list.join(", "));
        self.pos = close + 1;
        if self.at("{") {
            self.ret = ret;
            text.push('\n');
            self.block(&mut text, 0);
            text.push('\n');
        } else {
            text.push_str(";\n");
            self.eat(";");
        }
        self.scopes.pop();
        Item { func: Some(name), calls: std::mem::take(&mut self.calls), text }
    }

    // --- statements ---

    fn indent(out: &mut String, depth: usize) {
        for _ in 0..depth {
            out.push_str("    ");
        }
    }

    fn block(&mut self, out: &mut String, depth: usize) {
        self.pos += 1;
        self.scopes.push(AHashMap::new());
        out.push_str("{\n");
        while self.pos < self.toks.len() && !self.at("}") {
            let before = self.pos;
            Self::indent(out, depth + 1);
            self.statement(out, depth + 1);
            out.push('\n');
            if self.pos == before {
                self.pos += 1;
            }
        }
        self.pos += 1;
        self.scopes.pop();
        Self::indent(out, depth);
        out.push('}');
    }

    /// Statement that is the body of a control-flow keyword, always printed as a block.
    fn body(&mut self, out: &mut String, depth: usize) {
        if self.at("{") {
            self.block(out, depth);
            return;
        }
        self.scopes.push(AHashMap::new());
        out.push_str("{\n");
        Self::indent(out, depth + 1);
        self.statement(out, depth + 1);
        out.push('\n');
        Self::indent(out, depth);
        out.push('}');
        self.scopes.pop();
    }

    fn statement(&mut self, out: &mut String, depth: usize) {
        let start = self.pos;
        let len = out.len();
        if self.try_statement(out, depth).is_err() {
            // Unsupported syntax: keep the source text of this statement.
            out.truncate(len);
            self.pos = start;
            let mut i = start;
            while i < self.toks.len() && !matches!(self.text_at(i), ";" | "}") {
                i = if matches!(self.text_at(i), "(" | "[" | "{") { self.matching(i) + 1 } else { i + 1 };
            }
            let end = if self.text_at(i) == ";" { i + 1 } else { i };
            for t in &self.toks[start..end.min(self.toks.len())] {
                if t.kind == TokKind::Ident {
                    self.calls.push(t.text.clone());
                }
            }
            out.push_str(self.raw(start, end));
            self.pos = end.max(start + 1);
        }
    }

    fn try_statement(&mut self, out: &mut String, depth: usize) -> Res<()> {
        // `[unroll]`, `[branch]`, ...
        while self.at("[") {
            self.pos = self.matching(self.pos) + 1;
        }
        match self.peek() {
            "{" => {
                self.block(out, depth);
                return Ok(());
            }
            ";" => {
                self.pos += 1;
                out.push(';');
                return Ok(());
            }
            "if" | "while" => {
                let kw = self.peek();
                self.pos += 1;
                self.expect("(")?;
                let c = condition(self.expr()?);
                self.expect(")")?;
                out.push_str(&format!("{kw} ({}) ", c.s));
                self.body(out, depth);
                if kw == "if" && self.eat("else") {
                    out.push_str(" else ");
                    if self.at("if") {
                        self.try_statement(out, depth)?;
                    } else {
                        self.body(out, depth);
                    }
                }
                return Ok(());
            }
            "for" => {
                self.pos += 1;
                self.expect("(")?;
                self.scopes.push(AHashMap::new());
                let r = self.for_statement(out, depth);
                self.scopes.pop();
                return r;
            }
            "do" => {
                self.pos += 1;
                out.push_str("do ");
                self.body(out, depth);
                self.expect("while")?;
                self.expect("(")?;
                let c = condition(self.expr()?);
                self.expect(")")?;
                self.expect(";")?;
                out.push_str(&format!(" while ({});", c.s));
                return Ok(());
            }
            "switch" => {
                self.pos += 1;
                self.expect("(")?;
                let e = self.expr()?;
                let e = if matches!(e.ty, Ty::Vec(Base::Uint, 1)) { e } else { convert(e, &INT) };
                self.expect(")")?;
                out.push_str(&format!("switch ({}) ", e.s));
                self.block(out, depth);
                return Ok(());
            }
            "case" => {
                self.pos += 1;
                let e = self.expr()?;
                self.expect(":")?;
                out.push_str(&format!("case {}:", e.s));
                return Ok(());
            }
            "default" => {
                self.pos += 1;
                self.expect(":")?;
                out.push_str("default:");
                return Ok(());
            }
            "return" => {
                self.pos += 1;
                if self.eat(";") {
                    out.push_str("return;");
                    return Ok(());
                }
                let ret = self.ret.clone();
                let e = convert(self.expr()?, &ret);
                self.expect(";")?;
                out.push_str(&format!("return {};", e.s));
                return Ok(());
            }
            "break" | "continue" | "discard" => {
                out.push_str(&format!("{};", self.peek()));
                self.pos += 1;
                return self.expect(";");
            }
            _ => {}
        }
        if self.starts_declaration() {
            return self.declaration(out, depth);
        }
        let e = self.expr()?;
        self.expect(";")?;
        out.push_str(&e.s);
        out.push(';');
        Ok(())
    }

    fn for_statement(&mut self, out: &mut String, depth: usize) -> Res<()> {
        let mut init = String::new();
        if self.starts_declaration() {
            self.declaration(&mut init, 0)?;
            init.truncate(init.trim_end().len());
        } else if self.eat(";") {
            init.push(';');
        } else {
            init = self.expr()?.s;
            self.expect(";")?;
            init.push(';');
        }
        let mut cond = String::new();
        if !self.at(";") {
            cond = condition(self.expr()?).s;
        }
        self.expect(";")?;
        let mut step = String::new();
        if !self.at(")") {
            step = self.expr()?.s;
        }
        self.expect(")")?;
        out.push_str(&format!("for ({init} {cond}; {step}) "));
        self.body(out, depth);
        Ok(())
    }

    fn starts_declaration(&self) -> bool {
        let mut i = self.pos;
        while matches!(self.text_at(i), "const" | "static" | "highp" | "mediump" | "lowp" | "precise") {
            i += 1;
        }
        if self.type_at(i).is_none() {
            return false;
        }
        self.is_ident(i + 1)
            || (self.text_at(i + 1) == "[" && self.is_ident(self.matching(i + 1) + 1))
    }

    fn declaration(&mut self, out: &mut String, depth: usize) -> Res<()> {
        let global = self.scopes.len() == 1;
        let mut constant = false;
        while matches!(self.peek(), "const" | "static" | "highp" | "mediump" | "lowp" | "precise") {
            constant |= self.at("const");
            self.pos += 1;
        }
        let ty = self.type_at(self.pos).ok_or(Fail)?;
        self.pos += 1;
        let mut type_dims = String::new();
        while self.at("[") {
            let close = self.matching(self.pos);
            type_dims.push_str(self.raw(self.pos, close + 1));
            self.pos = close + 1;
        }
        let qual = if constant { "const " } else { "" };
        let mut first = true;
        loop {
            if !self.is_ident(self.pos) {
                return Err(Fail);
            }
            let name = self.peek();
            self.pos += 1;
            let mut dims = type_dims.clone();
            while self.at("[") {
                let close = self.matching(self.pos);
                dims.push_str(self.raw(self.pos, close + 1));
                self.pos = close + 1;
            }
            let vty = if dims.is_empty() { ty.clone() } else { Ty::Array(Box::new(ty.clone())) };
            let init = if self.eat("=") {
                Some(self.initializer(&vty)?)
            } else {
                None
            };
            let emitted = self.declare(name, vty.clone());
            if !first {
                out.push('\n');
                Self::indent(out, depth);
            }
            first = false;
            out.push_str(&format!("{qual}{} {emitted}{dims}", ty.name()));
            match init {
                Some(e) => out.push_str(&format!(" = {}", e.s)),
                // fxc reads never-written components as zero.
                None if !constant && matches!(vty, Ty::Vec(..)) => {
                    out.push_str(&format!(" = {}(0)", vty.name()));
                }
                None => {}
            }
            // One statement per variable, except in a `for` header where only commas are legal.
            if self.eat(",") {
                if self.in_for_header() {
                    return self.rest_of_for_init(out, &ty);
                }
                out.push(';');
                continue;
            }
            self.expect(";")?;
            out.push(';');
            if global {
                out.push('\n');
            }
            return Ok(());
        }
    }

    /// True while parsing `for (<here>; ...)`: an unmatched `(` precedes on the same statement.
    fn in_for_header(&self) -> bool {
        let mut depth = 0i32;
        for i in (0..self.pos).rev() {
            match self.text_at(i) {
                ")" | "]" => depth += 1,
                "[" => depth -= 1,
                "(" => {
                    if depth == 0 {
                        return i > 0 && self.text_at(i - 1) == "for";
                    }
                    depth -= 1;
                }
                ";" | "{" | "}" if depth == 0 => return false,
                _ => {}
            }
        }
        false
    }

    fn rest_of_for_init(&mut self, out: &mut String, ty: &Ty) -> Res<()> {
        loop {
            if !self.is_ident(self.pos) {
                return Err(Fail);
            }
            let name = self.peek();
            self.pos += 1;
            let init = if self.eat("=") { Some(self.initializer(ty)?) } else { None };
            let emitted = self.declare(name, ty.clone());
            out.push_str(&format!(", {emitted}"));
            if let Some(e) = init {
                out.push_str(&format!(" = {}", e.s));
            }
            if !self.eat(",") {
                self.expect(";")?;
                out.push(';');
                return Ok(());
            }
        }
    }

    fn initializer(&mut self, ty: &Ty) -> Res<Ex> {
        if !self.at("{") {
            return Ok(convert(self.assign()?, ty));
        }
        self.pos += 1;
        let mut items = Vec::new();
        while !self.at("}") {
            let elem = match ty {
                Ty::Array(e) => (**e).clone(),
                Ty::Struct(n) => self
                    .structs
                    .get(n.as_ref())
                    .and_then(|f| f.get(items.len()))
                    .map(|f| f.1.clone())
                    .unwrap_or(Ty::Unknown),
                _ => Ty::Unknown,
            };
            items.push(self.initializer(&elem)?);
            if !self.eat(",") {
                break;
            }
        }
        self.expect("}")?;
        let ctor = match ty {
            Ty::Array(e) => format!("{}[]", e.name()),
            Ty::Unknown => return Err(Fail),
            t => t.name(),
        };
        Ok(Ex::atom(call_text(&ctor, &items), ty.clone()))
    }

    // --- expressions ---

    fn expr(&mut self) -> Res<Ex> {
        let mut e = self.assign()?;
        while self.eat(",") {
            let r = self.assign()?;
            e = Ex::op(format!("{}, {}", e.s, r.s), r.ty);
        }
        Ok(e)
    }

    fn assign(&mut self) -> Res<Ex> {
        let l = self.ternary()?;
        let op = self.peek();
        if op == "=" {
            self.pos += 1;
            let r = convert(self.assign()?, &l.ty);
            return Ok(Ex::op(format!("{} = {}", l.s, r.s), l.ty));
        }
        if !matches!(op, "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=") {
            return Ok(l);
        }
        self.pos += 1;
        let r = self.assign()?;
        let bin = &op[..op.len() - 1];
        if let (&Ty::Vec(lb, lw), &Ty::Vec(_, rw)) = (&l.ty, &r.ty) {
            let whole = Ex::atom(l.s.clone(), l.ty.clone());
            let rhs = if r.atom { r } else { Ex::atom(format!("({})", r.s), r.ty) };
            let wide = arithmetic(whole, bin, rhs.clone());
            let keeps_base = matches!(wide.ty, Ty::Vec(b, _) if b == lb);
            if keeps_base && !(bin == "%" && lb == Base::Float) {
                let r = convert(rhs, &Ty::Vec(lb, if rw == 1 { 1 } else { lw }));
                return Ok(Ex::op(format!("{} {op} {}", l.s, r.s), l.ty));
            }
            let v = convert(wide, &l.ty);
            return Ok(Ex::op(format!("{} = {}", l.s, v.s), l.ty));
        }
        Ok(Ex::op(format!("{} {op} {}", l.s, r.s), l.ty))
    }

    fn ternary(&mut self) -> Res<Ex> {
        let c = self.binary(0)?;
        if !self.eat("?") {
            return Ok(c);
        }
        let mut a = self.assign()?;
        self.expect(":")?;
        let mut b = self.assign()?;
        let cw = match c.ty {
            Ty::Vec(_, w) => w,
            _ => 1,
        };
        let mut ty = if a.ty != Ty::Unknown { a.ty.clone() } else { b.ty.clone() };
        if let (&Ty::Vec(ab, aw), &Ty::Vec(bb, bw)) = (&a.ty, &b.ty) {
            let w = common_width(common_width(aw, bw), cw);
            let base = if ab == bb { ab } else { arith_base(ab, bb) };
            ty = Ty::Vec(base, w);
            a = convert(a, &ty);
            b = convert(b, &ty);
            if cw > 1 {
                let c = convert(c, &Ty::Vec(Base::Bool, w));
                return Ok(Ex::atom(format!("mix({}, {}, {})", b.s, a.s, c.s), ty));
            }
        }
        let c = condition(c);
        Ok(Ex::op(format!("{} ? {} : {}", c.s, a.s, b.s), ty))
    }

    fn binary(&mut self, min: u8) -> Res<Ex> {
        let mut l = self.unary()?;
        loop {
            let op = self.peek();
            let prec = match op {
                "||" => 1,
                "^^" => 2,
                "&&" => 3,
                "|" => 4,
                "^" => 5,
                "&" => 6,
                "==" | "!=" => 7,
                "<" | ">" | "<=" | ">=" => 8,
                "<<" | ">>" => 9,
                "+" | "-" => 10,
                "*" | "/" | "%" => 11,
                _ => return Ok(l),
            };
            if prec <= min {
                return Ok(l);
            }
            self.pos += 1;
            let r = self.binary(prec)?;
            l = match prec {
                1 | 3 => logical(l, op, r),
                2 => {
                    let (l, r) = (condition(l), condition(r));
                    Ex::op(format!("{} ^^ {}", l.s, r.s), BOOL)
                }
                7 | 8 => compare(l, op, r),
                _ => arithmetic(l, op, r),
            };
        }
    }

    fn unary(&mut self) -> Res<Ex> {
        let op = self.peek();
        match op {
            "-" | "+" => {
                self.pos += 1;
                let mut e = self.unary()?;
                if let Ty::Vec(Base::Bool, w) = e.ty {
                    e = convert(e, &Ty::Vec(Base::Int, w));
                }
                let gap = if e.s.starts_with(op) { " " } else { "" };
                Ok(Ex::op(format!("{op}{gap}{}", e.s), e.ty))
            }
            "!" => {
                self.pos += 1;
                let e = self.unary()?;
                if let Ty::Vec(_, w) = e.ty {
                    if w > 1 {
                        let v = convert(e, &Ty::Vec(Base::Bool, w));
                        return Ok(Ex::atom(format!("not({})", v.s), v.ty));
                    }
                }
                let c = condition(e);
                Ok(Ex::op(format!("!{}", c.postfix()), BOOL))
            }
            "~" => {
                self.pos += 1;
                let e = self.unary()?;
                Ok(Ex::op(format!("~{}", e.s), e.ty))
            }
            "++" | "--" => {
                self.pos += 1;
                let e = self.unary()?;
                Ok(Ex::op(format!("{op}{}", e.s), e.ty))
            }
            "(" if self.text_at(self.pos + 2) == ")" && self.starts_operand(self.pos + 3) => {
                match self.type_at(self.pos + 1) {
                    Some(ty) => {
                        self.pos += 3;
                        let e = self.unary()?;
                        Ok(convert(e, &ty))
                    }
                    None => self.postfix(),
                }
            }
            _ => self.postfix(),
        }
    }

    fn starts_operand(&self, i: usize) -> bool {
        self.toks.get(i).is_some_and(|t| {
            matches!(t.kind, TokKind::Ident | TokKind::Number)
                || matches!(t.text.as_str(), "(" | "-" | "+" | "!")
        })
    }

    fn postfix(&mut self) -> Res<Ex> {
        let mut e = self.primary()?;
        loop {
            match self.peek() {
                "." => {
                    let member = self.text_at(self.pos + 1);
                    if !self.is_ident(self.pos + 1) {
                        return Err(Fail);
                    }
                    self.pos += 2;
                    if member == "length" && self.at("(") {
                        self.pos = self.matching(self.pos) + 1;
                        e = Ex::atom(format!("{}.length()", e.postfix()), INT);
                        continue;
                    }
                    e = self.member(e, member);
                }
                "[" => {
                    self.pos += 1;
                    let i = self.expr()?;
                    self.expect("]")?;
                    let i = match i.ty {
                        Ty::Vec(Base::Int | Base::Uint, 1) => i,
                        _ => convert(i, &INT),
                    };
                    let ty = match &e.ty {
                        Ty::Array(t) => (**t).clone(),
                        Ty::Vec(b, _) => Ty::Vec(*b, 1),
                        Ty::Mat(_, r) => Ty::Vec(Base::Float, *r),
                        _ => Ty::Unknown,
                    };
                    e = Ex::atom(format!("{}[{}]", e.postfix(), i.s), ty);
                }
                "++" | "--" => {
                    let op = self.peek();
                    self.pos += 1;
                    e = Ex::op(format!("{}{op}", e.s), e.ty);
                }
                _ => return Ok(e),
            }
        }
    }

    fn member(&self, e: Ex, member: &str) -> Ex {
        let swizzle = member.len() <= 4 && member.chars().all(|c| VEC_CAP.contains(c));
        let n = member.len() as u8;
        match &e.ty {
            &Ty::Vec(b, w) if swizzle => {
                let ty = Ty::Vec(b, n);
                if w > 1 {
                    return Ex::atom(format!("{}.{member}", e.postfix()), ty);
                }
                if n == 1 {
                    return e;
                }
                Ex::atom(format!("{}({})", ty.name(), e.s), ty)
            }
            Ty::Struct(name) => {
                let ty = self
                    .structs
                    .get(name.as_ref())
                    .and_then(|f| f.iter().find(|(n, _)| n == member))
                    .map(|(_, t)| t.clone())
                    .unwrap_or(Ty::Unknown);
                Ex::atom(format!("{}.{member}", e.postfix()), ty)
            }
            _ => {
                let ty = if swizzle { Ty::Vec(Base::Float, n) } else { Ty::Unknown };
                Ex::atom(format!("{}.{member}", e.postfix()), ty)
            }
        }
    }

    fn primary(&mut self) -> Res<Ex> {
        let Some(tok) = self.toks.get(self.pos) else {
            return Err(Fail);
        };
        if tok.text == "(" {
            self.pos += 1;
            let e = self.expr()?;
            self.expect(")")?;
            return Ok(Ex { s: format!("({})", e.s), ty: e.ty, atom: true, int_lit: false });
        }
        match tok.kind {
            TokKind::Number => {
                self.pos += 1;
                Ok(number(&tok.text))
            }
            TokKind::Ident => {
                let name = tok.text.as_str();
                if name == "true" || name == "false" {
                    self.pos += 1;
                    return Ok(Ex::atom(name, BOOL));
                }
                if let Some(ty) = self.type_at(self.pos) {
                    self.pos += 1;
                    return self.constructor(ty);
                }
                self.pos += 1;
                if self.at("(") {
                    let args = self.args()?;
                    return Ok(self.call(name, args));
                }
                Ok(match self.lookup(name) {
                    Some(v) => Ex::atom(v.emitted.clone(), v.ty.clone()),
                    None => Ex::atom(name, Ty::Unknown),
                })
            }
            _ => Err(Fail),
        }
    }

    fn args(&mut self) -> Res<Vec<Ex>> {
        self.expect("(")?;
        let mut args = Vec::new();
        while !self.at(")") {
            args.push(self.assign()?);
            if !self.eat(",") {
                break;
            }
        }
        self.expect(")")?;
        Ok(args)
    }

    fn constructor(&mut self, ty: Ty) -> Res<Ex> {
        if self.at("[") {
            let close = self.matching(self.pos);
            let dims = self.raw(self.pos, close + 1);
            self.pos = close + 1;
            let args: Vec<Ex> = self.args()?.into_iter().map(|a| convert(a, &ty)).collect();
            let text = call_text(&format!("{}{dims}", ty.name()), &args);
            return Ok(Ex::atom(text, Ty::Array(Box::new(ty))));
        }
        let mut args = self.args()?;
        if let Ty::Struct(name) = &ty {
            if let Some(fields) = self.structs.get(name.as_ref()) {
                args = args
                    .into_iter()
                    .zip(fields)
                    .map(|(a, (_, t))| convert(a, t))
                    .collect();
            }
        }
        if let (Ty::Vec(..), 1) = (&ty, args.len()) {
            let a = args.pop().unwrap();
            if a.ty == ty {
                return Ok(Ex::atom(format!("{}({})", ty.name(), a.s), ty));
            }
            if !is_unknown(&a) && !matches!(a.ty, Ty::Mat(..)) {
                return Ok(convert(a, &ty));
            }
            args.push(a);
        }
        Ok(Ex::atom(call_text(&ty.name(), &args), ty))
    }

    /// Overload with the cheapest conversions, `None` when no overload takes these arguments.
    fn resolve(&self, name: &str, args: &[Ex]) -> Option<Func> {
        let cost = |from: &Ty, to: &Ty| -> Option<u32> {
            if from == to {
                return Some(0);
            }
            match (from, to) {
                (Ty::Unknown, _) | (_, Ty::Unknown) => Some(1),
                (&Ty::Vec(fb, fw), &Ty::Vec(tb, tw)) => {
                    let base = match (fb, tb) {
                        _ if fb == tb => 0,
                        (Base::Float, _) => 3,
                        _ => 1,
                    };
                    match (fw, tw) {
                        _ if fw == tw => Some(base),
                        (1, _) => Some(base + 10),
                        _ if fw > tw => Some(base + 20),
                        _ => Some(base + 1000),
                    }
                }
                (Ty::Mat(..), Ty::Mat(..)) => Some(20),
                (Ty::Array(_), Ty::Array(_)) => Some(1),
                (Ty::Sampler(_), Ty::Sampler(_)) => Some(1),
                _ => None,
            }
        };
        self.funcs
            .get(name)?
            .iter()
            .filter(|f| f.params.len() == args.len())
            .filter_map(|f| {
                let total: Option<u32> =
                    f.params.iter().zip(args).map(|(p, a)| cost(&a.ty, &p.ty)).sum();
                total.map(|c| (c, f))
            })
            .min_by_key(|(c, _)| *c)
            .map(|(_, f)| f.clone())
    }

    fn call(&mut self, name: &str, args: Vec<Ex>) -> Ex {
        if let Some(f) = self.resolve(name, &args) {
            self.calls.push(name.to_string());
            let args: Vec<Ex> = args
                .into_iter()
                .zip(&f.params)
                .map(|(a, p)| if p.writes { a } else { convert(a, &p.ty) })
                .collect();
            return Ex::atom(call_text(&f.emitted, &args), f.ret);
        }
        self.intrinsic(name, args)
    }

    fn intrinsic(&mut self, name: &str, mut args: Vec<Ex>) -> Ex {
        let vec_width = |e: &Ex| if let Ty::Vec(_, w) = e.ty { w } else { 1 };
        match (name, args.len()) {
            ("saturate", 1) => {
                let a = args.pop().unwrap();
                let Ty::Vec(_, w) = a.ty else {
                    return Ex::atom(format!("clamp({}, 0.0, 1.0)", a.s), a.ty);
                };
                let a = convert(a, &Ty::Vec(Base::Float, w));
                Ex::atom(format!("clamp({}, 0.0, 1.0)", a.s), a.ty)
            }
            (
                "sin" | "cos" | "tan" | "asin" | "acos" | "sinh" | "cosh" | "tanh" | "asinh"
                | "acosh" | "atanh" | "exp" | "log" | "exp2" | "log2" | "sqrt" | "inversesqrt"
                | "floor" | "ceil" | "fract" | "trunc" | "round" | "roundEven" | "normalize"
                | "radians" | "degrees" | "dFdx" | "dFdy" | "fwidth" | "atan",
                1,
            ) => genf(name, args, None),
            ("frac", 1) => genf("fract", args, None),
            ("rsqrt", 1) => genf("inversesqrt", args, None),
            ("ddx" | "ddx_fine" | "ddx_coarse", 1) => genf("dFdx", args, None),
            ("ddy" | "ddy_fine" | "ddy_coarse", 1) => genf("dFdy", args, None),
            ("log10", 1) => {
                let e = genf("log", args, None);
                Ex::atom(format!("({} * 0.4342944819)", e.s), e.ty)
            }
            ("rcp", 1) => {
                let a = args.pop().unwrap();
                let w = vec_width(&a);
                let a = convert(a, &Ty::Vec(Base::Float, w));
                Ex::atom(format!("(1.0 / {})", a.postfix()), a.ty)
            }
            ("abs" | "sign", 1) | ("min" | "max", 2) | ("clamp", 3) => geni(name, args),
            ("pow" | "mod" | "step" | "reflect" | "atan", 2) => genf(name, args, None),
            ("atan2", 2) => genf("atan", args, None),
            ("fmod", 2) => genf("_we_fmod", args, None),
            ("mix", 3) if matches!(args[2].ty, Ty::Vec(Base::Bool, _)) && !is_unknown(&args[0]) => {
                let c = args.pop().unwrap();
                let w = vec_width(&args[0]).max(vec_width(&args[1])).max(vec_width(&c));
                let ty = Ty::Vec(Base::Float, w);
                let c = convert(c, &Ty::Vec(Base::Bool, w));
                let b = convert(args.pop().unwrap(), &ty);
                let a = convert(args.pop().unwrap(), &ty);
                Ex::atom(format!("mix({}, {}, {})", a.s, b.s, c.s), ty)
            }
            ("mix" | "lerp", 3) => genf("mix", args, None),
            ("smoothstep", 3) => {
                // With both edges 0, fxc turns `0.0 - e0` into `-e0` and divides by -0, so a
                // falloff written as `smoothstep(size, 0.0, d)` is empty at size 0.
                let falls = args[1].s.parse::<f32>() == Ok(0.0);
                let e = genf("_we_smoothstep", args, None);
                let same = if falls { "0.0" } else { "1.0" };
                Ex::atom(format!("{}, {same})", &e.s[..e.s.len() - 1]), e.ty)
            }
            ("mad" | "fma", 3) => genf("fma", args, None),
            ("faceforward", 3) => genf(name, args, None),
            ("refract", 3) => {
                let eta = convert(args.pop().unwrap(), &FLOAT);
                let v = common_width(vec_width(&args[0]), vec_width(&args[1]));
                let ty = Ty::Vec(Base::Float, v);
                let mut args: Vec<Ex> = args.into_iter().map(|a| convert(a, &ty)).collect();
                args.push(eta);
                Ex::atom(call_text(name, &args), ty)
            }
            ("dot" | "distance", 2) => genf(name, args, Some(FLOAT)),
            ("length", 1) => genf(name, args, Some(FLOAT)),
            ("cross", 2) => {
                let v3 = Ty::Vec(Base::Float, 3);
                let args: Vec<Ex> = args.into_iter().map(|a| convert(a, &v3)).collect();
                Ex::atom(call_text(name, &args), v3)
            }
            ("any" | "all", 1) => {
                let a = args.pop().unwrap();
                let Ty::Vec(_, w) = a.ty else {
                    return Ex::atom(format!("{name}({})", a.s), BOOL);
                };
                let a = convert(a, &Ty::Vec(Base::Bool, w));
                if w == 1 {
                    return Ex::atom(format!("({})", a.s), BOOL);
                }
                Ex::atom(format!("{name}({})", a.s), BOOL)
            }
            ("not", 1) => {
                let w = vec_width(&args[0]);
                Ex::atom(call_text(name, &args), Ty::Vec(Base::Bool, w))
            }
            ("lessThan", 2) => compare(args.remove(0), "<", args.remove(0)),
            ("lessThanEqual", 2) => compare(args.remove(0), "<=", args.remove(0)),
            ("greaterThan", 2) => compare(args.remove(0), ">", args.remove(0)),
            ("greaterThanEqual", 2) => compare(args.remove(0), ">=", args.remove(0)),
            ("equal", 2) => compare(args.remove(0), "==", args.remove(0)),
            ("notEqual", 2) => compare(args.remove(0), "!=", args.remove(0)),
            ("isnan" | "isinf", 1) => {
                let w = vec_width(&args[0]);
                Ex::atom(call_text(name, &args), Ty::Vec(Base::Bool, w))
            }
            ("mul", 2) => {
                let b = args.pop().unwrap();
                mul(args.pop().unwrap(), b)
            }
            ("transpose", 1) => {
                let ty = match args[0].ty {
                    Ty::Mat(c, r) => Ty::Mat(r, c),
                    _ => Ty::Unknown,
                };
                Ex::atom(call_text(name, &args), ty)
            }
            ("inverse" | "matrixCompMult", _) => {
                let ty = args.first().map(|a| a.ty.clone()).unwrap_or(Ty::Unknown);
                Ex::atom(call_text(name, &args), ty)
            }
            ("determinant", 1) => Ex::atom(call_text(name, &args), FLOAT),
            ("clip", 1) => {
                let w = vec_width(&args[0]);
                let a = convert(args.pop().unwrap(), &Ty::Vec(Base::Float, w));
                Ex::atom(format!("_we_clip({})", a.s), Ty::Void)
            }
            ("sincos", 3) => Ex::atom(call_text("_we_sincos", &args), Ty::Void),
            ("asfloat", 1) => {
                let f = if matches!(args[0].ty, Ty::Vec(Base::Uint, _)) { "uintBitsToFloat" } else { "intBitsToFloat" };
                Ex::atom(call_text(f, &args), Ty::Vec(Base::Float, vec_width(&args[0])))
            }
            ("asint" | "floatBitsToInt", 1) => {
                Ex::atom(call_text("floatBitsToInt", &args), Ty::Vec(Base::Int, vec_width(&args[0])))
            }
            ("asuint" | "floatBitsToUint", 1) => {
                Ex::atom(call_text("floatBitsToUint", &args), Ty::Vec(Base::Uint, vec_width(&args[0])))
            }
            _ => self.sample(name, args),
        }
    }

    fn sample(&mut self, name: &str, mut args: Vec<Ex>) -> Ex {
        let coord = match args.first().map(|a| &a.ty) {
            Some(Ty::Sampler(w)) => *w,
            _ => 2,
        };
        let fits = |args: &mut Vec<Ex>, i: usize, ty: Ty| {
            if i < args.len() {
                let a = std::mem::replace(&mut args[i], Ex::atom("", Ty::Unknown));
                args[i] = convert(a, &ty);
            }
        };
        let uv = Ty::Vec(Base::Float, coord);
        match name {
            "texSample2D" | "texSample3D" | "texture" | "texture2D" | "texture3D" | "textureCube"
            | "texture1D"
                if args.len() >= 2 =>
            {
                fits(&mut args, 1, uv);
                fits(&mut args, 2, FLOAT);
                Ex::atom(call_text("texture", &args), VEC4)
            }
            "texSample2DLod" | "textureLod" | "texture2DLod" | "texture2DLodEXT" | "texture3DLod"
            | "textureCubeLod"
                if args.len() == 3 =>
            {
                fits(&mut args, 1, uv);
                fits(&mut args, 2, FLOAT);
                Ex::atom(call_text("textureLod", &args), VEC4)
            }
            "texSample2DBackBuffer" if args.len() >= 2 => {
                fits(&mut args, 1, uv);
                args.truncate(2);
                Ex::atom(call_text("texture", &args), VEC4)
            }
            "texLoad2D" if args.len() == 3 => {
                let uv2 = Ty::Vec(Base::Float, 2);
                let r = convert(args.pop().unwrap(), &uv2);
                let u = convert(args.pop().unwrap(), &uv2);
                let s = &args[0].s;
                Ex::atom(format!("texelFetch({s}, ivec2(({}) * ({})), 0)", u.s, r.s), VEC4)
            }
            "texSample2DCompare" if args.len() == 3 => {
                let d = convert(args.pop().unwrap(), &FLOAT);
                let u = convert(args.pop().unwrap(), &Ty::Vec(Base::Float, 2));
                Ex::atom(format!("textureLod({}, vec3({}, {}), 0.0)", args[0].s, u.s, d.s), FLOAT)
            }
            "texture2DProj" | "textureProj" => Ex::atom(call_text("textureProj", &args), VEC4),
            "texture2DProjLod" | "textureProjLod" => {
                Ex::atom(call_text("textureProjLod", &args), VEC4)
            }
            "texture2DGrad" | "texture2DGradEXT" | "textureGrad" if args.len() == 4 => {
                for i in 1..4 {
                    fits(&mut args, i, uv.clone());
                }
                Ex::atom(call_text("textureGrad", &args), VEC4)
            }
            "texelFetch" if args.len() == 3 => {
                fits(&mut args, 1, Ty::Vec(Base::Int, coord));
                fits(&mut args, 2, INT);
                Ex::atom(call_text(name, &args), VEC4)
            }
            "textureSize" => {
                fits(&mut args, 1, INT);
                Ex::atom(call_text(name, &args), Ty::Vec(Base::Int, coord))
            }
            _ => {
                self.calls.push(name.to_string());
                Ex::atom(call_text(name, &args), Ty::Unknown)
            }
        }
    }
}

fn number(text: &str) -> Ex {
    if text.starts_with("0x") || text.starts_with("0X") {
        let t = text.trim_end_matches(['l', 'L']);
        let uint = t.ends_with(['u', 'U']);
        return Ex::atom(t, if uint { Ty::Vec(Base::Uint, 1) } else { INT });
    }
    let body = text.trim_end_matches(['f', 'F', 'h', 'H', 'l', 'L']);
    let float_suffix = text.ends_with(['f', 'F', 'h', 'H']);
    if body.contains(['.', 'e', 'E']) {
        return Ex::atom(body, FLOAT);
    }
    if float_suffix {
        return Ex::atom(format!("{body}.0"), FLOAT);
    }
    if body.ends_with(['u', 'U']) {
        return Ex::atom(body, Ty::Vec(Base::Uint, 1));
    }
    // C reads a leading zero as octal and GLSL does too, but `00` or `08` are typos for decimals.
    let dec = body.trim_start_matches('0');
    let dec = if dec.is_empty() { "0" } else { dec };
    Ex { s: dec.to_string(), ty: INT, atom: true, int_lit: true }
}

/// Helpers the translated code may call, each emitted only when used.
pub(crate) fn helpers(body: &str) -> String {
    let mut out = String::new();
    let widths = ["float", "vec2", "vec3", "vec4"];
    if body.contains("_we_fmod(") {
        for t in widths {
            out.push_str(&format!("{t} _we_fmod({t} a, {t} b) {{ return a - b * trunc(a / b); }}\n"));
        }
    }
    if body.contains("_we_smoothstep(") {
        // GLSL leaves edge0 >= edge1 undefined, HLSL does not. `same` is the value above equal edges.
        out.push_str(
            "float _we_smoothstep(float e0, float e1, float x, float same) { float d = e1 - e0; \
             float t = d == 0.0 ? (x > e0 ? same : 0.0) : clamp((x - e0) / d, 0.0, 1.0); \
             return t * t * (3.0 - 2.0 * t); }\n",
        );
        for w in 2..=4usize {
            let parts: Vec<String> = "xyzw"[..w]
                .chars()
                .map(|c| format!("_we_smoothstep(e0.{c}, e1.{c}, x.{c}, same)"))
                .collect();
            out.push_str(&format!(
                "vec{w} _we_smoothstep(vec{w} e0, vec{w} e1, vec{w} x, float same) {{ return vec{w}({}); }}\n",
                parts.join(", ")
            ));
        }
    }
    for (name, op) in [("_we_and", "&&"), ("_we_or", "||")] {
        if body.contains(&format!("{name}(")) {
            for w in 2..=4usize {
                let parts: Vec<String> =
                    "xyzw"[..w].chars().map(|c| format!("a.{c} {op} b.{c}")).collect();
                out.push_str(&format!(
                    "bvec{w} {name}(bvec{w} a, bvec{w} b) {{ return bvec{w}({}); }}\n",
                    parts.join(", ")
                ));
            }
        }
    }
    if body.contains("_we_clip(") {
        out.push_str("void _we_clip(float x) { if (x < 0.0) discard; }\n");
        for w in 2..=4 {
            out.push_str(&format!(
                "void _we_clip(vec{w} x) {{ if (any(lessThan(x, vec{w}(0.0)))) discard; }}\n"
            ));
        }
    }
    if body.contains("_we_sincos(") {
        for t in widths {
            out.push_str(&format!(
                "void _we_sincos({t} a, out {t} s, out {t} c) {{ s = sin(a); c = cos(a); }}\n"
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(stmts: &str) -> String {
        let src = format!(
            "vec3 tint(vec3 c, float k) {{ return c * k; }}\nfloat unused() {{ return 1.0; }}\nvoid main() {{\n{stmts}\n}}"
        );
        let mut globals = AHashMap::new();
        globals.insert("uv".to_string(), VEC4);
        globals.insert("tex".to_string(), Ty::Sampler(2));
        translate(&src, &globals)
    }

    #[test]
    fn spells_out_hlsl_conversions() {
        let out = body(
            "vec2 a = uv;\nvec3 b = 0;\nfloat f = a.x > 0.5;\nf += a.y < 0.0 && f > 1;\n\
             b = max(b, 0);\nint i = 2;\ni *= 0.5;\nif (i) b *= uv;\n\
             b = tint(texSample2D(tex, uv), uv);\nf = f % 2;\nvec2 s = step(a, uv);\n\
             float w = (float)uv;\nvec3 texture = f.xxx;",
        );
        for want in [
            "vec2 a = uv.xy;",
            "vec3 b = vec3(0);",
            "float f = float(a.x > 0.5);",
            "f += float((a.y < 0.0 && f > 1.0));",
            "b = max(b, vec3(0));",
            "i = int(float(i) * 0.5);",
            "if (bool(i)) {",
            "b *= uv.xyz;",
            "b = tint(texture(tex, uv.xy).xyz, uv.x);",
            "f = _we_fmod(f, 2.0);",
            "vec2 s = step(a, uv.xy);",
            "float w = uv.x;",
            "vec3 _wpe_v_texture = vec3(f);",
        ] {
            assert!(out.contains(want), "missing `{want}` in:\n{out}");
        }
        assert!(!out.contains("unused"), "dead function kept:\n{out}");
    }

    #[test]
    fn vector_conditions_select_per_component() {
        let out = body("vec3 c = uv.xyz > 0.5 ? 1.0 : uv.xyz;\nif (uv.xy == uv.zw) discard;");
        assert!(out.contains("mix(uv.xyz, vec3(1.0), greaterThan(uv.xyz, vec3(0.5)))"), "{out}");
        assert!(out.contains("if (all(equal(uv.xy, uv.zw))) {"), "{out}");
    }

    #[test]
    fn falloff_to_zero_is_empty_at_size_zero() {
        let out = body("float a = smoothstep(uv.x, 0.0, uv.y);\nfloat b = smoothstep(0.0, uv.x, uv.y);");
        assert!(out.contains("_we_smoothstep(uv.x, 0.0, uv.y, 0.0)"), "{out}");
        assert!(out.contains("_we_smoothstep(0.0, uv.x, uv.y, 1.0)"), "{out}");
    }
}
